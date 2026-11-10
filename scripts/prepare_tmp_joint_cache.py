#!/usr/bin/env python3
"""Precompute lossless frozen features, validation first, then train positives.

--plan-only audits the sampling protocol and estimates uncompressed capacity on CPU.
No head logits or train negatives are cached. --limit allows a small GPU pilot.
"""
import argparse
import json
from pathlib import Path
import time

import pandas as pd
import torch

from train_mini_esm_online_ddp import OnlineFeatures, atomic_json
from train_tmp_specificity import PeptideMismatchSampling


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('splits-dir', 'esm-cache-dir', 'local-esm-cache', 'output-dir', 'joint-cache-dir'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--use-d-geom', action='store_true')
    parser.add_argument('--diffusion-samples', type=int, default=32)
    parser.add_argument('--diffusion-steps', type=int, default=20)
    parser.add_argument('--cpu-workers', type=int, default=1)
    parser.add_argument('--joint-cache-budget-gib', type=float, default=500)
    parser.add_argument('--joint-cache-min-free-gib', type=float, default=100)
    parser.add_argument('--include-test', action='store_true')
    parser.add_argument('--plan-only', action='store_true')
    parser.add_argument('--limit', type=int, default=0)
    args = parser.parse_args()
    if min(args.diffusion_samples, args.diffusion_steps) < 1 or args.limit < 0:
        parser.error('Invalid diffusion configuration or limit')
    if args.esm_cache_dir.resolve() == args.local_esm_cache.resolve():
        parser.error('Source and local ESM caches must differ')
    args.negatives_per_positive = 2
    args.negative_sampling_seed = 42
    args.joint_cache_mode = 'readwrite'
    sampling = PeptideMismatchSampling(args)
    frames = []
    report = {'use_d_geom': args.use_d_geom, 'splits': {}, 'precision': 'native; lossless gzip'}
    for split in ('val', 'train', 'test') if args.include_test else ('val', 'train'):
        frame = sampling.manifest(sampling.frames[split], split)
        n = sum(frame[c].str.len() for c in ('tcra', 'tcrb', 'peptide', 'hla_sequence'))
        # Assumes s/z BF16, probabilities FP32, asym int64; actual GPU dtypes are audited separately.
        size = int((n*n*(768 if args.use_d_geom else 512) + n*776 + 4).sum())
        report['splits'][split] = {'count': len(frame), 'n_min': int(n.min()), 'n_max': int(n.max()),
                                   'estimated_native_bytes': size}
        frames.append(frame)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(args.output_dir / 'cache_manifest.csv', index=False)
    atomic_json(report, args.output_dir / 'capacity_plan.json')
    print(json.dumps(report), flush=True)
    if args.plan_only:
        return
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    provider = OnlineFeatures(args, 0, torch.device('cuda', 0))
    if args.limit:
        frame = frame.iloc[:args.limit]
    start = time.monotonic()
    done = 0
    stopped = False
    for offset in range(0, len(frame), 24):
        chunk = frame.iloc[offset:offset+24]
        for row, batch in zip(chunk.itertuples(index=False), provider.batches(chunk), strict=True):
            features = provider.infer(batch, row.sample_id)
            if done == 0:
                report['actual_tensors'] = [None if t is None else {
                    'shape': list(t.shape), 'dtype': str(t.dtype)} for t in features]
            del features
            done += 1
            if provider.cache_stats['capacity_skips']:
                stopped = True
                break
        report.update(processed=done, complete=done == len(frame) and not stopped,
                      capacity_stop=stopped, seconds=time.monotonic()-start,
                      cache_stats=provider.cache_stats, fingerprint=provider.joint_cache.fingerprint,
                      requested=len(frame), limited_pilot=bool(args.limit))
        atomic_json(report, args.output_dir / 'progress.json')
        print(json.dumps(report), flush=True)
        if stopped:
            break


if __name__ == '__main__':
    main()
