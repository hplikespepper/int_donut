from argparse import ArgumentParser
from pathlib import Path
from multiprocessing import get_context
import warnings

import torch

from datamodules import ArgoverseV2DataModule
from predictors import Donut


def parse_args():
    parser = ArgumentParser()
    parser.add_argument(
        '--run_names',
        nargs='+',
        default=['full_s0', 'full_s42', 'cross_cache_s0', 'cross_cache_s42'],
    )
    parser.add_argument('--data_root', type=str, default='data/av2')
    parser.add_argument('--ckpt_root', type=str, default='ckpts')
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda:4')
    parser.add_argument(
        '--devices',
        nargs='+',
        type=str,
        default=['cuda:4', 'cuda:5', 'cuda:6', 'cuda:7'],
    )
    parser.add_argument('--max_batches', type=int, default=None)
    parser.add_argument('--log_every', type=int, default=50)
    parser.add_argument(
        '--temperatures',
        nargs='+',
        type=float,
        default=[0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0],
    )
    return parser.parse_args()


def resolve_device(device_arg):
    if device_arg == 'cuda' and not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device(device_arg)


def split_runs(run_names, devices):
    assignments = {device: [] for device in devices}
    for i, run_name in enumerate(run_names):
        assignments[devices[i % len(devices)]].append(run_name)
    return [(device, runs) for device, runs in assignments.items() if runs]


def load_model(ckpt_root, run_name, device):
    ckpt_dir = Path(ckpt_root) / run_name
    ckpt_paths = sorted(ckpt_dir.glob('*'), key=lambda p: p.stat().st_mtime)
    if not ckpt_paths:
        raise FileNotFoundError(f'No checkpoints found in {ckpt_dir}')
    ckpt = torch.load(ckpt_paths[-1], map_location='cpu', weights_only=False)
    hparams = dict(ckpt['hyper_parameters'])
    model = Donut(**hparams)
    model.load_state_dict(ckpt['state_dict'])
    model.to(device)
    model.eval()
    return model


def collect_logits_and_targets(model, dataloader, device, max_batches=None):
    logits_all = []
    target_all = []
    seen_batches = 0

    with torch.no_grad():
        for batch in dataloader:
            if hasattr(batch, 'to'):
                batch = batch.to(device)

            pred, pi = model(batch)
            eval_mask = batch['agent']['category'] >= 3
            valid_mask = batch['agent']['predict_mask'][:, -model.t_pred:][eval_mask]
            gt = batch['agent']['position'][:, -model.t_pred:, :2][eval_mask]
            pred_eval = pred[-1]['pos'][0][eval_mask]

            best = best_mode_by_final_displacement(
                pred_eval=pred_eval,
                gt=gt,
                valid_mask=valid_mask,
                device=device,
            )

            logits_all.append(pi[eval_mask].detach().cpu())
            target_all.append(best.detach().cpu())

            seen_batches += 1
            if max_batches is not None and seen_batches >= max_batches:
                break

    return torch.cat(logits_all, dim=0), torch.cat(target_all, dim=0), seen_batches


def evaluate_temperature(logits, target, temperature):
    prob = torch.softmax(logits / temperature, dim=-1)
    pbest = prob[torch.arange(prob.size(0)), target]
    entropy = (-(prob * prob.clamp_min(1e-12).log()).sum(dim=-1)).mean().item()
    brier = ((1.0 - pbest) ** 2).mean().item()
    return {
        'temperature': temperature,
        'brier': brier,
        'pbest_mean': pbest.mean().item(),
        'entropy_mean': entropy,
    }


def best_mode_by_final_displacement(pred_eval, gt, valid_mask, device):
    inds_last = (
        valid_mask * torch.arange(1, valid_mask.size(-1) + 1, device=device)
    ).argmax(dim=-1)
    pred_last = pred_eval.gather(
        dim=2,
        index=inds_last[:, None, None, None].expand(
            -1, pred_eval.size(1), 1, pred_eval.size(-1))
    ).squeeze(2)
    gt_last = gt[torch.arange(gt.size(0), device=device), inds_last].unsqueeze(1)
    dists = torch.norm(pred_last - gt_last, dim=-1)
    return dists.argmin(dim=-1)


def main():
    args = parse_args()
    warnings.filterwarnings(
        'ignore',
        message='You are using `torch.load` with `weights_only=False`',
        category=FutureWarning,
    )
    devices = args.devices or [args.device]

    print(f'devices={devices}')
    print(f'data_root={args.data_root}')
    print(f'run_names={args.run_names}')
    print(f'max_batches={args.max_batches}')
    print(f'log_every={args.log_every}')
    print(f'temperatures={args.temperatures}')

    tasks = [(devices[i % len(devices)], run_name) for i, run_name in enumerate(args.run_names)]
    if len(tasks) == 1:
        outputs = [run_worker(
            tasks[0][0],
            tasks[0][1],
            args.data_root,
            args.ckpt_root,
            args.batch_size,
            args.num_workers,
            args.max_batches,
            args.temperatures,
            args.log_every,
        )]
    else:
        ctx = get_context('spawn')
        outputs = []
        with ctx.Pool(processes=min(len(tasks), len(devices))) as pool:
            async_results = [
                pool.apply_async(
                    run_worker,
                    (
                        device,
                        run_name,
                        args.data_root,
                        args.ckpt_root,
                        args.batch_size,
                        args.num_workers,
                        args.max_batches,
                        args.temperatures,
                        args.log_every,
                    ),
                )
                for device, run_name in tasks
            ]
            for async_result in async_results:
                outputs.append(async_result.get())

    for worker_output in sorted(outputs):
        print(worker_output, end='' if worker_output.endswith('\n') else '\n')


def run_worker(
    device_name,
    run_name,
    data_root,
    ckpt_root,
    batch_size,
    num_workers,
    max_batches,
    temperatures,
    log_every,
):
    device = resolve_device(device_name)
    # Pool workers are daemonic; DataLoader workers cannot spawn under them.
    num_workers = 0
    print(f'[start] device={device} run={run_name}', flush=True)
    datamodule = ArgoverseV2DataModule(
        data_root=data_root,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    datamodule.setup('fit')
    dataloader = datamodule.val_dataloader()

    model = load_model(ckpt_root, run_name, device)
    logits_all = []
    target_all = []
    seen_batches = 0
    with torch.no_grad():
        for batch in dataloader:
            if hasattr(batch, 'to'):
                batch = batch.to(device)

            pred, pi = model(batch)
            eval_mask = batch['agent']['category'] >= 3
            valid_mask = batch['agent']['predict_mask'][:, -model.t_pred:][eval_mask]
            gt = batch['agent']['position'][:, -model.t_pred:, :2][eval_mask]
            pred_eval = pred[-1]['pos'][0][eval_mask]

            best = best_mode_by_final_displacement(
                pred_eval=pred_eval,
                gt=gt,
                valid_mask=valid_mask,
                device=device,
            )

            logits_all.append(pi[eval_mask].detach().cpu())
            target_all.append(best.detach().cpu())
            seen_batches += 1

            if seen_batches == 1 or (log_every and seen_batches % log_every == 0):
                print(f'[progress] device={device} run={run_name} batches={seen_batches}', flush=True)
            if max_batches is not None and seen_batches >= max_batches:
                break

    logits = torch.cat(logits_all, dim=0)
    target = torch.cat(target_all, dim=0)
    rows = [evaluate_temperature(logits, target, t) for t in temperatures]
    base = next((r for r in rows if abs(r['temperature'] - 1.0) < 1e-9), rows[0])
    best = min(rows, key=lambda r: r['brier'])

    lines = [f'\n=== worker device={device} run={run_name} ===']
    lines.append(f'[{run_name}] batches={seen_batches} samples={logits.size(0)}')
    lines.append(
        'base '
        f"T={base['temperature']:.2f} "
        f"Brier={base['brier']:.6f} "
        f"p_best={base['pbest_mean']:.6f} "
        f"entropy={base['entropy_mean']:.6f}"
    )
    lines.append(
        'best '
        f"T={best['temperature']:.2f} "
        f"Brier={best['brier']:.6f} "
        f"p_best={best['pbest_mean']:.6f} "
        f"entropy={best['entropy_mean']:.6f}"
    )
    lines.append(
        'grid ' +
        str([(round(r['temperature'], 4), round(r['brier'], 6)) for r in rows])
    )
    print(f'[done] device={device} run={run_name}', flush=True)
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    main()
