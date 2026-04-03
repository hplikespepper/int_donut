# Copyright (c) 2025, Markus Knoche. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from argparse import ArgumentParser
import pytorch_lightning as pl
from datamodules import ArgoverseV2DataModule
from predictors import Donut
from pathlib import Path
import torch
import json
import time

def count_parameters(model, only_trainable=True):
    params = (
        p for p in model.parameters() if p.requires_grad
    ) if only_trainable else model.parameters()
    total = sum(p.numel() for p in params)
    # 友好展示：百万参数
    print(f"Total params ({'trainable' if only_trainable else 'all'}): "
          f"{total:,} ({total/1e6:.2f} M)")
    return total

def load_args():

    parser = ArgumentParser()
    parser.add_argument('--name', type=str, default='donut_baseline')
    parser.add_argument('--data_root', type=str, default='data/av2')
    parser.add_argument('--ckpt_root', type=str, default='ckpts')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=15)
    parser.add_argument('--devices', type=int, default=1)
    parser.add_argument('--result_file', type=str, default='')
    Donut.add_model_specific_args(parser)
    args = parser.parse_args()
    return args


if __name__ == '__main__':
    torch.set_float32_matmul_precision('medium')
    pl.seed_everything(0)

    args = load_args()

    model = Donut(**vars(args))
    total_params = count_parameters(model)          # 只算可训练参数
    datamodule = ArgoverseV2DataModule(**vars(args))

    ckpt_root = Path(args.ckpt_root) / args.name

    # get newest ckpt
    if ckpt_root.exists():
        ckpt_paths = list(
            sorted(
                ckpt_root.glob('*'),
                key=lambda x: x.lstat().st_mtime
            ))
        if len(ckpt_paths) > 0:
            ckpt_path = ckpt_paths[-1]
            map_location = None if torch.cuda.is_available() else torch.device('cpu')
            ckpt = torch.load(ckpt_path, map_location=map_location)
            model.load_state_dict(ckpt['state_dict'])
            print(f'Loaded checkpoint {ckpt_path}.')
        else:
            raise FileNotFoundError(
                f'Checkpoint directory {ckpt_root} is empty.')
    else:
        raise FileNotFoundError(
            f'Checkpoint directory {ckpt_root} does not exist.')

    trainer = pl.Trainer(
        accelerator='gpu' if torch.cuda.is_available() else 'cpu',
        devices=args.devices,
    )
    start = time.time()
    metrics = trainer.validate(model, datamodule)
    elapsed = time.time() - start

    if args.result_file and trainer.is_global_zero:
        result = dict(metrics[0]) if metrics else {}
        result['eval_time_sec'] = round(elapsed, 2)
        result['gpu_peak_memory_MB'] = round(
            torch.cuda.max_memory_allocated() / 1024 / 1024, 2
        ) if torch.cuda.is_available() else 0.0
        result['total_params'] = total_params
        result_path = Path(args.result_file)
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2))
        print(f'Saved eval results to {result_path}.')
