import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from torch_geometric.loader import DataLoader

from av2.datasets.motion_forecasting.data_schema import ObjectType, TrackCategory
from av2.datasets.motion_forecasting.scenario_serialization import load_argoverse_scenario_parquet
from av2.map.map_api import ArgoverseStaticMap
from datasets import ArgoverseV2Dataset
from predictors import Donut


OBS_STEPS = 50
PRED_STEPS = 60

STATIC_OBJECT_TYPES = {
    ObjectType.STATIC,
    ObjectType.BACKGROUND,
    ObjectType.CONSTRUCTION,
    ObjectType.RIDERLESS_BICYCLE,
}

DRIVABLE_AREA_COLOR = '#7A7A7A'
LANE_SEGMENT_COLOR = '#E0E0E0'
DEFAULT_ACTOR_COLOR = '#D3E8EF'
FOCAL_AGENT_COLOR = '#ECA25B'
FOCAL_AGENT_FUTURE_COLOR = '#FF6B6B'
AV_COLOR = '#007672'
PRED_COLORS = ['#0D47A1', '#1565C0', '#1976D2', '#1E88E5', '#42A5F5', '#90CAF9']
BOUNDING_BOX_ZORDER = 100
ESTIMATED_VEHICLE_LENGTH_M = 4.0
ESTIMATED_VEHICLE_WIDTH_M = 2.0
ESTIMATED_CYCLIST_LENGTH_M = 2.0
ESTIMATED_CYCLIST_WIDTH_M = 0.7


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize DONUT trajectory predictions.')
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='ckpts/cross_cache_s0/epoch=0-step=3124.ckpt',
        help='Path to DONUT checkpoint.',
    )
    parser.add_argument('--data_root', type=str, default='data/av2')
    parser.add_argument('--split', type=str, default='val', choices=['train', 'val', 'test'])
    parser.add_argument('--idx', type=int, default=0)
    parser.add_argument('--scene_id', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_dir', type=str, default='viz_donut')
    parser.add_argument('--width', type=float, default=110.0)
    parser.add_argument('--height', type=float, default=70.0)
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(device_arg)


def load_model(checkpoint_path, device):
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f'Checkpoint not found: {checkpoint_path}')

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if not isinstance(ckpt, dict):
        raise TypeError(f'Unsupported checkpoint format: expected dict, got {type(ckpt)!r}')

    hparams = ckpt.get('hyper_parameters')
    if hparams is None:
        # Original upstream checkpoints may store only weights without Lightning hparams.
        # In that case, instantiate DONUT with repository defaults.
        parser = argparse.ArgumentParser(add_help=False)
        Donut.add_model_specific_args(parser)
        hparams = {
            key: value
            for key, value in vars(parser.parse_args([])).items()
            if key != 'acc_batch_size'
        }

    state_dict = ckpt.get('state_dict')
    if state_dict is None:
        # Support raw weight dictionaries in addition to Lightning checkpoints.
        state_dict = ckpt

    model = Donut(**dict(hparams))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def get_checkpoint_label(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    parent_name = checkpoint_path.parent.name
    if parent_name:
        return parent_name
    return checkpoint_path.stem


def find_scene_index(dataset, scene_id):
    processed_stems = [Path(path).stem for path in dataset.processed_paths]
    if scene_id in processed_stems:
        return processed_stems.index(scene_id)

    raw_dir_names = [Path(path).name for path in dataset.raw_paths]
    if scene_id in raw_dir_names:
        return raw_dir_names.index(scene_id)

    raise ValueError(f"Scenario ID '{scene_id}' not found in split '{dataset.split}'")


def load_scene(data_root, split, idx=None, scene_id=None):
    dataset = ArgoverseV2Dataset(root=data_root, split=split)
    if scene_id is not None:
        print(f'Locating scenario_id={scene_id} in split={split}...', flush=True)
        idx = find_scene_index(dataset, scene_id)
        print(f'Found scenario at idx={idx}', flush=True)
    if idx is None:
        raise ValueError('Either idx or scene_id must be provided')
    if idx < 0 or idx >= len(dataset):
        raise ValueError(f'idx {idx} out of range, valid: 0-{len(dataset)-1}')

    print(f'Loading processed scene idx={idx}...', flush=True)
    scene = dataset[idx]
    scenario_id = scene['scenario_id']
    dataloader = DataLoader([scene], batch_size=1, shuffle=False, num_workers=0)
    batch = next(iter(dataloader))
    raw_scene_dir = Path(data_root) / split / 'raw' / scenario_id
    scenario_file = raw_scene_dir / f'scenario_{scenario_id}.parquet'
    map_file = next(raw_scene_dir.glob('log_map_archive_*.json'))

    return scene, batch, scenario_id, scenario_file, map_file


def predict_focal_trajectories(model, batch, scene, device):
    batch = batch.to(device) if hasattr(batch, 'to') else batch
    with torch.no_grad():
        pred, pi = model(batch)
        prob = torch.softmax(pi, dim=-1).detach().cpu().numpy()

    focal_indices = torch.nonzero(scene['agent']['category'] == 3, as_tuple=False).flatten()
    if len(focal_indices) == 0:
        raise ValueError('No focal agent found in this scene')
    focal_idx = int(focal_indices[0].item())

    pred_focal = pred[-1]['pos'][0][focal_idx].detach().cpu().numpy()
    prob_focal = prob[focal_idx]
    history_focal = scene['agent']['position'][focal_idx, :OBS_STEPS, :2].numpy()
    future_focal = scene['agent']['position'][focal_idx, OBS_STEPS:OBS_STEPS + PRED_STEPS, :2].numpy()
    return pred_focal, prob_focal, history_focal, future_focal


def get_track_bbox_size(track):
    if track.object_type == ObjectType.VEHICLE:
        return ESTIMATED_VEHICLE_LENGTH_M, ESTIMATED_VEHICLE_WIDTH_M
    if track.object_type in [ObjectType.CYCLIST, ObjectType.MOTORCYCLIST]:
        return ESTIMATED_CYCLIST_LENGTH_M, ESTIMATED_CYCLIST_WIDTH_M
    return None, None


def plot_static_map(ax, static_map):
    for drivable_area in static_map.vector_drivable_areas.values():
        ax.fill(
            drivable_area.xyz[:, 0], drivable_area.xyz[:, 1],
            color=DRIVABLE_AREA_COLOR, alpha=0.5, zorder=1
        )
    for lane_segment in static_map.vector_lane_segments.values():
        ax.plot(
            lane_segment.left_lane_boundary.xyz[:, 0],
            lane_segment.left_lane_boundary.xyz[:, 1],
            color=LANE_SEGMENT_COLOR, linewidth=0.5, zorder=2
        )
        ax.plot(
            lane_segment.right_lane_boundary.xyz[:, 0],
            lane_segment.right_lane_boundary.xyz[:, 1],
            color=LANE_SEGMENT_COLOR, linewidth=0.5, zorder=2
        )


def plot_tracks(ax, scenario):
    for track in scenario.tracks:
        timesteps = np.array([state.timestep for state in track.object_states])
        if len(timesteps) == 0 or track.object_type in STATIC_OBJECT_TYPES:
            continue

        trajectory = np.array([list(state.position) for state in track.object_states])
        headings = np.array([state.heading for state in track.object_states])
        history_mask = timesteps < OBS_STEPS
        future_mask = timesteps >= OBS_STEPS
        history = trajectory[history_mask]
        future = trajectory[future_mask]

        is_focal = track.category == TrackCategory.FOCAL_TRACK
        is_av = track.track_id == 'AV'

        if is_focal:
            if len(history) > 0:
                ax.plot(
                    history[:, 0], history[:, 1],
                    color=FOCAL_AGENT_COLOR, linewidth=3.2, label='History', zorder=5
                )
            if len(future) > 0:
                ax.plot(
                    future[:, 0], future[:, 1],
                    color=FOCAL_AGENT_FUTURE_COLOR, linewidth=3.2, label='Ground Truth', zorder=5
                )
            track_color = FOCAL_AGENT_COLOR
        elif is_av:
            track_color = AV_COLOR
            if len(history) > 0:
                ax.plot(history[:, 0], history[:, 1], color=track_color, linewidth=1.5, alpha=0.7, zorder=3)
        else:
            track_color = DEFAULT_ACTOR_COLOR
            if len(history) > 0:
                ax.plot(history[:, 0], history[:, 1], color=track_color, linewidth=1.0, alpha=0.35, zorder=2)

        if len(history) == 0:
            continue

        last_pos = history[-1]
        last_heading = headings[history_mask][-1]
        bbox_length, bbox_width = get_track_bbox_size(track)
        if bbox_length is None:
            ax.plot(last_pos[0], last_pos[1], 'o', color=track_color, markersize=4, zorder=BOUNDING_BOX_ZORDER)
            continue

        diag = np.hypot(bbox_length, bbox_width)
        theta = math.atan2(bbox_width, bbox_length)
        pivot_x = last_pos[0] - (diag / 2) * math.cos(last_heading + theta)
        pivot_y = last_pos[1] - (diag / 2) * math.sin(last_heading + theta)
        ax.add_patch(Rectangle(
            (pivot_x, pivot_y),
            bbox_length,
            bbox_width,
            angle=np.degrees(last_heading),
            color=track_color,
            zorder=BOUNDING_BOX_ZORDER,
        ))


def plot_predictions(ax, predictions, probabilities):
    order = np.argsort(probabilities)[::-1]
    for rank, mode_idx in enumerate(order):
        traj = predictions[mode_idx]
        prob = probabilities[mode_idx]
        color = PRED_COLORS[min(rank, len(PRED_COLORS) - 1)]
        label = f'Pred mode {rank + 1} ({prob:.3f})'
        ax.plot(
            traj[:, 0], traj[:, 1],
            color=color, linewidth=2.8 if rank == 0 else 2.0,
            alpha=0.95 if rank == 0 else 0.7,
            linestyle='-',
            label=label,
            zorder=10 + rank,
        )
        if len(traj) >= 2:
            look_back = min(5, len(traj))
            dx = traj[-1, 0] - traj[-look_back, 0]
            dy = traj[-1, 1] - traj[-look_back, 1]
            magnitude = np.hypot(dx, dy)
            if magnitude > 0.1:
                arrow_length = 2.0
                dx_norm = (dx / magnitude) * arrow_length
                dy_norm = (dy / magnitude) * arrow_length
                ax.arrow(
                    traj[-1, 0] - dx_norm,
                    traj[-1, 1] - dy_norm,
                    dx_norm,
                    dy_norm,
                    head_width=1.5,
                    head_length=2.0,
                    fc=color,
                    ec=color,
                    linewidth=1.8,
                    alpha=0.8,
                    zorder=11 + rank,
                )


def visualize_scene(
    scenario_id,
    scenario_file,
    map_file,
    predictions,
    probabilities,
    checkpoint_label,
    save_dir,
    fig_width,
    fig_height,
):
    scenario = load_argoverse_scenario_parquet(scenario_file)
    static_map = ArgoverseStaticMap.from_json(map_file)

    focal_track = None
    for track in scenario.tracks:
        if track.category == TrackCategory.FOCAL_TRACK:
            focal_track = track
            break
    if focal_track is None:
        raise ValueError('No focal track found in raw scenario')

    focal_positions = np.array([list(state.position) for state in focal_track.object_states])
    center_x = focal_positions[:, 0].mean()
    center_y = focal_positions[:, 1].mean()
    x_min = center_x - fig_width / 2
    x_max = center_x + fig_width / 2
    y_min = center_y - fig_height / 2
    y_max = center_y + fig_height / 2

    aspect_ratio = fig_width / fig_height
    fig, ax = plt.subplots(figsize=(12, 12 / aspect_ratio))
    plot_static_map(ax, static_map)
    plot_tracks(ax, scenario)
    plot_predictions(ax, predictions, probabilities)

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f'{scenario_id}\nDONUT {checkpoint_label}', fontsize=12)
    ax.legend(loc='upper right', fontsize=8, framealpha=0.95)

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f'vis_{checkpoint_label}_{scenario_id}.png'
    fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    return save_path


def main():
    args = parse_args()
    if args.scene_id is not None:
        args.idx = None

    print('=' * 72)
    print('DONUT Visualization')
    print('=' * 72)
    print(f'Checkpoint: {args.checkpoint}')
    print(f'Split: {args.split}')
    print(f'Scene selector: scene_id={args.scene_id}' if args.scene_id else f'Scene selector: idx={args.idx}')
    print(f'Device: {args.device}')
    print('Loading model...', flush=True)
    device = resolve_device(args.device)
    checkpoint_label = get_checkpoint_label(args.checkpoint)
    model = load_model(args.checkpoint, device)
    print('Model loaded.', flush=True)
    scene, batch, scenario_id, scenario_file, map_file = load_scene(
        data_root=args.data_root,
        split=args.split,
        idx=args.idx,
        scene_id=args.scene_id,
    )
    print('Running forward pass...', flush=True)
    predictions, probabilities, _, _ = predict_focal_trajectories(model, batch, scene, device)
    print(f'Scenario ID: {scenario_id}')
    print(f'Device: {device}')
    print(f'Prediction shape: {predictions.shape}')
    print(f'Probabilities: {np.array2string(probabilities, precision=4)}')

    save_path = visualize_scene(
        scenario_id=scenario_id,
        scenario_file=scenario_file,
        map_file=map_file,
        predictions=predictions,
        probabilities=probabilities,
        checkpoint_label=checkpoint_label,
        save_dir=args.save_dir,
        fig_width=args.width,
        fig_height=args.height,
    )
    print(f'Saved visualization to: {save_path}')


if __name__ == '__main__':
    main()
