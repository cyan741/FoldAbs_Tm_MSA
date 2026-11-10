#!/usr/bin/env python3
"""Paired length-stratified frozen encoder probe; never writes feature caches."""
import argparse
import gc
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from benchmark_tmp_diffusion import validate_features
from train_mini_esm_online_ddp import OnlineFeatures, atomic_json
from foldabs_repro.tmp_prediction.encoder_numerics import install_deterministic_atom_mean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-result', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--lengths', type=int, default=6)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--chunks', type=int, nargs='+', default=[5, 32])
    parser.add_argument('--fusion', action='store_true')
    args = parser.parse_args()
    if args.lengths < 2 or args.repeats < 1 or min(args.chunks) < 1:
        parser.error('Need >=2 lengths, >=1 repeat and positive chunks')
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'result.json').exists():
        raise FileExistsError('Use a fresh output directory')
    cfg = json.loads(args.baseline_result.read_text())['config']
    for key in ('output_dir', 'splits_dir', 'esm_cache_dir', 'local_esm_cache'):
        cfg[key] = Path(cfg[key])
    cfg.update(output_dir=args.output, joint_cache_dir=None, cpu_workers=0)
    frames = []
    for split in ('train', 'val', 'test'):
        frame = pd.read_csv(cfg['splits_dir'] / f'{split}.csv').rename(
            columns={'tcra_v': 'tcra', 'tcrb_v': 'tcrb', 'hla_clip': 'hla_sequence'})
        frame['source_split'] = split
        frame['source_row'] = np.arange(len(frame))
        frames.append(frame)
    frame = pd.concat(frames, ignore_index=True)
    columns = ['tcra', 'tcrb', 'peptide', 'hla_sequence']
    frame['tokens'] = sum(frame[c].str.len() for c in columns)
    ordered = frame.sort_values('tokens', kind='stable').drop_duplicates('tokens')
    selected = ordered.iloc[np.linspace(0, len(ordered)-1, min(args.lengths, len(ordered))).astype(int)].copy()
    selected.to_csv(args.output / 'selected.csv', index=False)
    report = {'status': 'running', 'scope': 'frozen_encoder_only', 'joint_cache': False,
              'samples': cfg['diffusion_samples'], 'steps': cfg['diffusion_steps'],
              'fusion': args.fusion, 'length_range': [int(frame.tokens.min()), int(frame.tokens.max())],
              'selection': 'evenly spaced distinct lengths across actual train/val/test; one complex per length',
              'selected_sha256': hashlib.sha256((args.output / 'selected.csv').read_bytes()).hexdigest(),
              'cases': []}
    atomic_json(report, args.output / 'result.json')
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    provider = OnlineFeatures(SimpleNamespace(**cfg), 0, torch.device('cuda', 0))
    install_deterministic_atom_mean()
    model = provider.runner.model
    stage = {}
    desired = args.chunks[0]

    def wrap(name, original):
        def measured(*a, **kw):
            if name == 'get_pairformer_output':
                model.enable_efficient_fusion = args.fusion
            if name == 'sample_diffusion':
                model.configs.infer_setting.sample_diffusion_chunk_size = desired
            torch.cuda.synchronize()
            start = time.perf_counter()
            result = original(*a, **kw)
            torch.cuda.synchronize()
            stage[name] = time.perf_counter() - start
            return result
        return measured

    for name in ('get_pairformer_output', 'sample_diffusion', 'run_confidence_head'):
        setattr(model, name, wrap(name, getattr(model, name)))
    report['runtime'] = {'shared_vars_cache': model.enable_diffusion_shared_vars_cache,
                         'tf32': torch.backends.cuda.matmul.allow_tf32,
                         'triangle_attention': model.configs.triangle_attention,
                         'triangle_multiplicative': model.configs.triangle_multiplicative,
                         'torch': str(torch.__version__)}
    for index, (_, source) in enumerate(selected.iterrows()):
        # Alternate paired order to reduce one-sided order/temperature bias.
        chunks = args.chunks if index % 2 == 0 else args.chunks[::-1]
        for desired in chunks:
            rows = pd.DataFrame([source] * (args.repeats + 1)).reset_index(drop=True)
            rows['sample_id'] = [f'length_{index}_chunk_{desired}_rep_{r}' for r in range(len(rows))]
            case = {'tokens': int(source.tokens), 'chunk': desired, 'rows': [], 'status': 'running'}
            report['cases'].append(case)
            atomic_json(report, args.output / 'result.json')
            try:
                batches = iter(provider.batches(rows))
                for i, row in enumerate(rows.itertuples(index=False)):
                    batch = next(batches)
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    stage.clear()
                    start = time.perf_counter()
                    values = provider.infer(batch, row.sample_id)
                    torch.cuda.synchronize()
                    seconds = time.perf_counter() - start
                    info = validate_features(values, row)
                    case['rows'].append({'warmup': i == 0, 'seconds': seconds, 'stages': dict(stage),
                        'allocated_gib': torch.cuda.max_memory_allocated()/2**30,
                        'reserved_gib': torch.cuda.max_memory_reserved()/2**30, 'iptm': info['iptm']})
                    del values, batch
                    atomic_json(report, args.output / 'result.json')
                case['status'] = 'complete'
            except Exception as error:
                case.update(status='failed', error=repr(error))
                gc.collect()
                torch.cuda.empty_cache()
            atomic_json(report, args.output / 'result.json')
            print(json.dumps(case), flush=True)
    report['status'] = 'complete' if all(c['status'] == 'complete' for c in report['cases']) else 'failed'
    atomic_json(report, args.output / 'result.json')


if __name__ == '__main__':
    main()
