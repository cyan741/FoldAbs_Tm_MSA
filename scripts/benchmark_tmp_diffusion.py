#!/usr/bin/env python3
"""Single-GPU online diffusion resource probe; uses the training CLI arguments.

No joint cache or training checkpoint is written. --smoke-samples controls the
length-stratified group count (divide by three); --max-steps caps measured groups.
--warmup-groups defaults to two disjoint groups; training resets after warmup.
--inference-only skips training; --check-bce adds an untimed interface check.
--smoke-evaluation-samples adds fixed positive and negative validation records.
TMP_PROFILE_STAGES=1 adds synchronized component timings, separately from throughput.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import traceback

import numpy as np
import pandas as pd
import torch

from train_mini_esm_online_ddp import OnlineFeatures, atomic_json, forward, parse_args
from train_tmp_specificity import PeptideMismatchSampling, set_seed
from foldabs_repro.tmp_prediction.group_rank import sample_groups, group_rank_loss
from foldabs_repro.tmp_prediction.model import TMPTrunkSpecificityHead


def select_groups(groups, count, warmup_count=2):
    ordered = sorted(groups, key=lambda group: max(
        sum(len(getattr(row, column)) for column in ('tcra', 'tcrb', 'peptide', 'hla_sequence'))
        for row in group.itertuples()))
    if count < 1 or warmup_count < 1 or count + warmup_count > len(ordered):
        raise ValueError('Measured groups and independent warmups must fit the input')
    indices = [len(ordered) - 1] if count == 1 else np.linspace(0, len(ordered) - 1, count).astype(int).tolist()
    remaining = [index for index in range(len(ordered)) if index not in indices]
    warmup_indices = np.linspace(0, len(remaining) - 1, warmup_count).astype(int)
    return [ordered[index] for index in indices], [ordered[remaining[index]] for index in warmup_indices]


def validate_features(values, row):
    lengths = [len(getattr(row, column)) for column in ('tcra', 'tcrb', 'peptide', 'hla_sequence')]
    single, pair, probability, asym = values[:4]
    tokens = sum(lengths)
    if single.shape != (tokens, 384) or pair.shape != (tokens, tokens, 128):
        raise ValueError('Unexpected trunk feature shapes')
    chains, counts = torch.unique_consecutive(asym, return_counts=True)
    if len(chains) != 4 or len(torch.unique(chains)) != 4 or counts.tolist() != lengths:
        raise ValueError('Four-chain token order does not match the input')
    for tensor in (single, pair, probability):
        if tensor is not None and not torch.isfinite(tensor).all():
            raise ValueError('Non-finite trunk features')
    if len(values) == 7:
        for tensor in values[4:6]:
            if (tensor.shape != (tokens, tokens, 64) or not torch.isfinite(tensor).all()
                    or (tensor < 0).any() or not torch.allclose(
                        tensor.sum(-1), torch.ones_like(tensor[..., 0]), atol=1e-5)):
                raise ValueError('Invalid geometry/PAE distribution')
        iptm = values[6]
        if iptm.numel() != 1 or not torch.isfinite(iptm).all() or not 0 <= iptm.item() <= 1:
            raise ValueError('Invalid ipTM')
    return {'tokens': tokens, 'chain_lengths': lengths, 'chain_ids': chains.tolist(),
            'shapes': [list(tensor.shape) for tensor in values],
            'dtypes': [str(tensor.dtype) for tensor in values],
            'iptm': values[6].item() if len(values) == 7 else None}


def main():
    probe_parser = argparse.ArgumentParser(add_help=False)
    probe_parser.add_argument('--warmup-groups', type=int, default=2)
    probe_parser.add_argument('--inference-only', action='store_true')
    probe_parser.add_argument('--check-bce', action='store_true')
    probe_parser.add_argument('--persistent-loader', action='store_true')
    probe_args, training_arguments = probe_parser.parse_known_args()
    args = parse_args(training_arguments)
    vars(args).update(vars(probe_args))
    if args.joint_cache_dir:
        raise ValueError('Resource probe requires joint cache disabled')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / 'result.json').exists():
        raise FileExistsError('Use a new benchmark output directory')
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    set_seed(args.seed)
    report = {'config': vars(args), 'status': 'running', 'groups': [], 'inference': [],
              'stages': [], 'joint_cache': False, 'gpu': torch.cuda.get_device_name(0),
              'torch': str(torch.__version__), 'cuda': torch.version.cuda,
              'profile_stages': os.environ.get('TMP_PROFILE_STAGES') == '1',
              'protocol': 'persistent_loader_v3' if args.persistent_loader else 'independent_warmup_reset_v2',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'inference_only' if args.inference_only else 'group_training',
              'validation': [], 'active_sample': None}
    atomic_json(report, args.output_dir / 'result.json')
    monitor_file = (args.output_dir / 'gpu.csv').open('w')
    monitor = subprocess.Popen(['nvidia-smi', '-i', os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0],
        '--query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu,power.draw',
        '--format=csv,noheader,nounits', '-lms', '200'], stdout=monitor_file)
    phase = 'initialization'
    try:
        start = time.perf_counter()
        sampling = PeptideMismatchSampling(args)
        groups, sampling_report = sample_groups(sampling, 1, args.group_negatives, args.group_require_full)
        count = max(1, args.smoke_samples // 3) if args.smoke_samples else 12
        if args.max_steps:
            count = min(count, args.max_steps)
        selected, warmups = select_groups(groups, count, args.warmup_groups)
        report['sampling'] = sampling_report
        pd.concat(selected, ignore_index=True).to_csv(args.output_dir / 'groups.csv', index=False)
        pd.concat(warmups, ignore_index=True).to_csv(args.output_dir / 'warmup_groups.csv', index=False)
        report['groups_sha256'] = hashlib.sha256((args.output_dir / 'groups.csv').read_bytes()).hexdigest()
        provider = OnlineFeatures(args, 0, torch.device('cuda', 0))
        from foldabs_repro.tmp_prediction.encoder_numerics import install_deterministic_atom_mean
        install_deterministic_atom_mean()
        report['stable_aggregate'] = True
        if report['profile_stages']:
            def wrap(name, fn):
                def measured(*a, **kw):
                    report['active_stage'] = name
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    result = fn(*a, **kw)
                    torch.cuda.synchronize()
                    report['stages'].append({'phase': phase, 'name': name, 'seconds': time.perf_counter()-t})
                    return result
                return measured
            for name in ('get_pairformer_output', 'sample_diffusion', 'run_confidence_head'):
                setattr(provider.runner.model, name, wrap(name, getattr(provider.runner.model, name)))
        head = TMPTrunkSpecificityHead(c_s=384, c_z=128, c_dist=64, pairformer_blocks=4,
            pooling_mode='C', hidden_dim=512, dropout=.1, triangle_multiplicative=args.head_kernel,
            triangle_attention=args.head_kernel, activation_checkpoint=args.activation_checkpoint,
            use_d_geom=args.use_d_geom).cuda()
        optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        initial_model = {name: tensor.detach().cpu().clone() for name, tensor in head.state_dict().items()}
        initial_optimizer = copy.deepcopy(optimizer.state_dict())
        torch.cuda.synchronize()
        report['initialization_seconds'] = time.perf_counter()-start

        def memory():
            return {'peak_allocated_mib': torch.cuda.max_memory_allocated()/2**20,
                    'peak_reserved_mib': torch.cuda.max_memory_reserved()/2**20}

        report['initialization_memory'] = memory()

        def activate(row, stage):
            report['active_stage'] = stage
            report['active_sample'] = {'sample_id': row.sample_id,
                'tokens': sum(len(getattr(row, column)) for column in ('tcra', 'tcrb', 'peptide', 'hla_sequence'))}
            atomic_json(report, args.output_dir / 'result.json')

        def reset_training():
            optimizer.zero_grad(set_to_none=True)
            head.load_state_dict(initial_model)
            optimizer.load_state_dict(copy.deepcopy(initial_optimizer))
            set_seed(args.seed)
            torch.cuda.synchronize()

        head.eval()
        inference_frames = []
        for group in warmups + selected:
            lengths = sum(group[column].str.len() for column in ('tcra', 'tcrb', 'peptide', 'hla_sequence'))
            inference_frames.append(group.loc[[lengths.idxmax()]])
        inference_iterator = None
        if args.persistent_loader:
            setup_start = time.perf_counter()
            inference_iterator = iter(provider.batches(pd.concat(inference_frames, ignore_index=True)))
            report['inference_setup_seconds'] = time.perf_counter() - setup_start
        inference_measured_start = None
        for index, frame in enumerate(inference_frames):
            warmup = index < len(warmups)
            phase = 'inference_warmup' if warmup else 'inference'
            if index == len(warmups):
                inference_measured_start = time.perf_counter()
            row = next(frame.itertuples(index=False))
            activate(row, 'preprocessing')
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            start_inference = time.perf_counter()
            batch = next(inference_iterator) if inference_iterator is not None else next(iter(provider.batches(frame)))
            torch.cuda.synchronize()
            t = time.perf_counter()
            report['active_stage'] = 'encoder'
            values = provider.infer(batch, row.sample_id)
            torch.cuda.synchronize()
            encoder_seconds = time.perf_counter()-t
            with torch.no_grad():
                report['active_stage'] = 'head_forward'
                t = time.perf_counter()
                score = forward(head, values)
                torch.cuda.synchronize()
                head_seconds = time.perf_counter()-t
            elapsed = time.perf_counter()-start_inference
            peaks = memory()
            if not torch.isfinite(score):
                raise ValueError('Non-finite inference score')
            report['inference'].append({'warmup': warmup, 'sample_id': row.sample_id,
                'seconds': elapsed, 'encoder_seconds': encoder_seconds,
                'head_seconds': head_seconds, **validate_features(values, row), **peaks})
            del values, score, batch
            atomic_json(report, args.output_dir / 'result.json')
        report['inference_measured_wall_seconds'] = time.perf_counter() - inference_measured_start
        del inference_iterator

        head.train()
        training_groups = [] if args.inference_only else warmups + selected
        training_iterator = None
        if args.persistent_loader and training_groups:
            setup_start = time.perf_counter()
            training_iterator = iter(provider.batches(pd.concat(training_groups, ignore_index=True)))
            report['training_setup_seconds'] = time.perf_counter() - setup_start
        training_measured_start = None
        for index, group in enumerate(training_groups):
            warmup = index < len(warmups)
            phase = 'train_warmup' if warmup else 'train'
            if index == len(warmups):
                reset_training()
                report['reset_after_warmup'] = True
                training_measured_start = time.perf_counter()
            report['active_group_id'] = group.iloc[0].group_id
            activate(next(group.itertuples(index=False)), 'preprocessing')
            optimizer.zero_grad(set_to_none=True)
            watched = {name: parameter.detach().cpu().clone() for name, parameter in head.named_parameters()
                       if any(prefix in name for prefix in ('specificity_project', 'iptm_embedding', 'classifier'))}
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            t = time.perf_counter()
            iterator = training_iterator if training_iterator is not None else iter(provider.batches(group))
            logits = []
            encoder_seconds, head_seconds, loader_seconds = 0., 0., 0.
            for row in group.itertuples(index=False):
                report['active_sample'] = {'sample_id': row.sample_id,
                    'tokens': sum(len(getattr(row, column)) for column in ('tcra', 'tcrb', 'peptide', 'hla_sequence'))}
                t0 = time.perf_counter(); batch = next(iterator)
                loader_seconds += time.perf_counter()-t0
                report['active_stage'] = 'encoder'
                t0 = time.perf_counter(); values = provider.infer(batch, row.sample_id)
                if report['profile_stages']:
                    torch.cuda.synchronize()
                encoder_seconds += time.perf_counter()-t0
                report['active_stage'] = 'head_forward'
                t0 = time.perf_counter(); logits.append(forward(head, values))
                if report['profile_stages']:
                    torch.cuda.synchronize()
                head_seconds += time.perf_counter()-t0
                del values, batch
            logits = torch.stack(logits)
            loss = group_rank_loss(logits[0], logits[1:], args.group_margin)
            report['active_stage'] = 'backward_optimizer'
            t0 = time.perf_counter(); loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step(); torch.cuda.synchronize()
            update_seconds = time.perf_counter()-t0
            elapsed = time.perf_counter()-t
            if any(p.grad is not None for p in provider.runner.model.parameters()):
                raise ValueError('Frozen encoder received gradients')
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            updated = {name: not torch.equal(watched[name], parameter.detach().cpu())
                       for name, parameter in head.named_parameters() if name in watched}
            for prefix in (('specificity_project', 'iptm_embedding', 'classifier') if args.use_d_geom else ('classifier',)):
                if not any(changed for name, changed in updated.items() if prefix in name):
                    raise ValueError(f'No parameter update in {prefix}')
            report['groups'].append({'warmup': warmup, 'group_id': group.iloc[0].group_id,
                'samples': len(group), 'seconds': elapsed, 'encoder_seconds': encoder_seconds,
                'head_forward_seconds': head_seconds, 'backward_optimizer_seconds': update_seconds,
                'component_timings_synchronized': report['profile_stages'],
                'loader_seconds': loader_seconds, 'loss': loss.item(), 'gradient_norm': norm.item(),
                'updated_parameters': updated, 'frozen_encoder_has_grad': False, **memory()})
            del logits, loss
            optimizer.zero_grad(set_to_none=True)
            atomic_json(report, args.output_dir / 'result.json')
        if training_measured_start is not None:
            report['training_measured_wall_seconds'] = time.perf_counter() - training_measured_start
        del training_iterator
        if args.check_bce and not args.inference_only:
            phase = 'bce_smoke'
            reset_training()
            row = next(selected[-1].itertuples(index=False))
            activate(row, 'encoder')
            batch = next(iter(provider.batches(selected[-1].iloc[:1])))
            values = provider.infer(batch, row.sample_id)
            report['active_stage'] = 'bce_head_update'
            logit = forward(head, values)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))
            if not torch.isfinite(loss):
                raise ValueError('Non-finite BCE loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(head.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
            torch.cuda.synchronize()
            if any(parameter.grad is not None for parameter in provider.runner.model.parameters()):
                raise ValueError('Frozen encoder received BCE gradients')
            report['bce_smoke'] = {'loss': loss.item(), 'gradient_norm': norm.item()}
            del values, batch, logit, loss
            optimizer.zero_grad(set_to_none=True)
        if args.smoke_evaluation_samples:
            phase = 'fixed_validation'
            head.eval()
            validation = sampling.manifest(sampling.frames['val'], 'val')
            selected_validation = []
            for label in (1, 0):
                candidates = validation.loc[validation.label.eq(label)].copy()
                candidates['tokens'] = sum(candidates[column].str.len() for column in
                                          ('tcra', 'tcrb', 'peptide', 'hla_sequence'))
                candidates = candidates.sort_values(['tokens', 'sample_id'])
                validation_count = min(len(candidates), args.smoke_evaluation_samples // 2)
                positions = np.linspace(0, len(candidates) - 1, validation_count).astype(int)
                selected_validation.append(candidates.iloc[positions])
            validation = pd.concat(selected_validation, ignore_index=True)
            validation.to_csv(args.output_dir / 'fixed_validation.csv', index=False)
            for row, batch in zip(validation.itertuples(index=False), provider.batches(validation), strict=True):
                activate(row, 'encoder')
                values = provider.infer(batch, row.sample_id)
                with torch.no_grad():
                    score = forward(head, values)
                if not torch.isfinite(score):
                    raise ValueError('Non-finite fixed validation score')
                report['validation'].append({'sample_id': row.sample_id, 'label': row.label,
                    'logit': score.item(), **validate_features(values, row)})
                del values, score, batch
                atomic_json(report, args.output_dir / 'result.json')
        report['status'] = 'complete'
    except Exception as error:
        report.update(status='failed', failed_phase=phase, error=repr(error), traceback=traceback.format_exc(),
                      failure_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                      failure_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        raise
    finally:
        atomic_json(report, args.output_dir / 'result.json')
        monitor.terminate()
        monitor.wait(timeout=10)
        monitor_file.close()


if __name__ == '__main__':
    main()
