#!/usr/bin/env python3
"""One head per GPU, synchronized gradients, local CUDA IPC encoder pools."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from queue import Empty
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from datetime import timedelta
from train_mini_esm_online_ddp import OnlineFeatures, forward, atomic_json
from train_tmp_specificity import PeptideMismatchSampling, set_seed
from foldabs_repro.tmp_prediction.group_rank import sample_groups, group_rank_loss
from foldabs_repro.tmp_prediction.model import TMPTrunkSpecificityHead


def setup():
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    set_seed(42)


def receive(queue, children, timeout):
    """Surface producer failures (including OOM) instead of waiting a full timeout."""
    deadline = time.monotonic() + timeout
    while True:
        for child in children:
            if child.exitcode is not None and child.exitcode != 0:
                raise RuntimeError(f'Encoder producer {child.pid} exited with {child.exitcode}')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Encoder feature queue')
        try:
            return queue.get(timeout=min(1., remaining))
        except Empty:
            pass


def producer(rank,cfg,groups,warm,out,ack,gate,finish,directory):
    setup()
    cfg=dict(cfg,output_dir=Path(directory)/f'encoder{rank}',cpu_workers=1)
    provider=OnlineFeatures(SimpleNamespace(**cfg),rank,torch.device('cuda',0))
    if cfg.get('stable_aggregate',False):
        from foldabs_repro.tmp_prediction.encoder_numerics import install_deterministic_atom_mean
        install_deterministic_atom_mean()
    assigned=list(range(rank,len(groups),cfg['pool_size']))
    iterator=iter(provider.batches(pd.concat([warm]+[groups[i] for i in assigned],ignore_index=True)))
    records=[]
    for index in [-1]+assigned:
        if index!=-1 and not gate.wait(cfg['timeout_seconds']):raise TimeoutError('start gate')
        group=warm if index==-1 else groups[index]
        start=time.perf_counter();features=[]
        for row in group.itertuples(index=False):
            features.append(provider.infer(next(iterator),row.sample_id))
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        # Warmup checksum verifies all tensor values after IPC, outside timed section.
        checksum=[[None if t is None else t.double().sum().item() for t in f] for f in features] if index==-1 else None
        out.put((index,features,checksum))
        if ack.get(timeout=cfg['timeout_seconds'])!=index:raise RuntimeError('ack index mismatch')
        del features
        if index==-1:
            torch.cuda.reset_peak_memory_stats()
        else:records.append({'index':index,'produce_seconds':elapsed})
    atomic_json({'rank':rank,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,
        'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,
        'encoder_has_grad':any(p.grad is not None for p in provider.runner.model.parameters()),
        'records':records},Path(directory)/f'encoder{rank}.json')
    # IPC exporting processes must outlive all consumer references.
    if not finish.wait(cfg['timeout_seconds']):raise TimeoutError('consumer finish')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--encoders',type=int,default=4)
    ap.add_argument('--rank',type=int,required=True)
    ap.add_argument('--world-size',type=int,default=2)
    ap.add_argument('--init-method',required=True)
    ap.add_argument('--groups',type=int,default=24)
    ap.add_argument('--activation-checkpoint',action='store_true')
    ap.add_argument('--verify',action='store_true')
    ap.add_argument('--stable-aggregate',action='store_true')
    ap.add_argument('--deterministic-head',action='store_true')
    ap.add_argument('--head-kernel',choices=['torch','cuequivariance'],default='cuequivariance')
    ap.add_argument('--use-d-geom', action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument('--diffusion-samples', type=int, default=32)
    ap.add_argument('--diffusion-steps', type=int, default=20)
    ap.add_argument('--fresh-head', action='store_true', help='Initialize a new head and optimizer for paired benchmarks')
    ap.add_argument('--timeout-seconds', type=int, default=1200)
    args=ap.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    if not 1<=args.encoders<=args.groups:raise ValueError('encoder count')
    setup()
    dist.init_process_group('nccl',init_method=args.init_method,rank=args.rank,world_size=args.world_size,timeout=timedelta(seconds=args.timeout_seconds))
    # Allocate NCCL's communicator before model warmup fills the CUDA caching
    # allocator. Lazy initialization after a large Torch attention backward can
    # fail even on tiny NCCL allocations because cached blocks are unavailable.
    communication_warmup=torch.zeros(1,device='cuda')
    dist.all_reduce(communication_warmup)
    torch.cuda.synchronize()
    del communication_warmup
    saved=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    cfg=saved['run_config'].copy()
    original_geometry = cfg.get('use_d_geom', False)
    cfg['use_d_geom'] = original_geometry if args.use_d_geom is None else args.use_d_geom
    cfg['diffusion_samples'], cfg['diffusion_steps'] = args.diffusion_samples, args.diffusion_steps
    cfg['joint_cache_dir'] = None  # This benchmark measures pure online encoder cost.
    if cfg['use_d_geom'] != original_geometry and not args.fresh_head:
        raise ValueError('Feature topology changed: use --fresh-head')
    if min(args.diffusion_samples, args.diffusion_steps) < 1:
        raise ValueError('Diffusion samples/steps must be positive')
    for k in ('output_dir','splits_dir','esm_cache_dir','local_esm_cache'):cfg[k]=Path(cfg[k])
    cfg['pool_size']=args.encoders
    cfg['timeout_seconds']=args.timeout_seconds
    cfg['stable_aggregate']=args.stable_aggregate
    all_groups,_=sample_groups(PeptideMismatchSampling(SimpleNamespace(**cfg)),9,2,False)
    ordered=sorted(all_groups,key=lambda g:max(sum(len(getattr(r,c)) for c in ('tcra','tcrb','peptide','hla_sequence')) for r in g.itertuples()))
    groups=[ordered[int(i)] for i in np.linspace(0,len(ordered)-1,args.groups)]
    global_ids=[g.iloc[0].group_id for g in groups]
    measured_ids = set(global_ids)
    warm = next(group for group in reversed(ordered) if group.iloc[0].group_id not in measured_ids)
    if len(groups)%args.world_size:raise ValueError('Groups must divide evenly across ranks')
    groups=groups[args.rank::args.world_size]
    ids=[g.iloc[0].group_id for g in groups]
    ctx=mp.get_context('spawn');gate=ctx.Event();finish=ctx.Event()
    outputs=[ctx.Queue(maxsize=1) for _ in range(args.encoders)]
    acks=[ctx.Queue(maxsize=1) for _ in range(args.encoders)]
    children=[]
    try:
        for r in range(args.encoders):
            p=ctx.Process(target=producer,args=(r,cfg,groups,warm,outputs[r],acks[r],gate,finish,str(args.output)))
            p.start();children.append(p)
        if args.deterministic_head:torch.use_deterministic_algorithms(True)
        head_kernel='torch' if args.deterministic_head else args.head_kernel
        head=TMPTrunkSpecificityHead(c_s=384,c_z=128,c_dist=64,pairformer_blocks=4,
            pooling_mode='C',hidden_dim=512,dropout=.1,triangle_multiplicative=head_kernel,
            triangle_attention=head_kernel,activation_checkpoint=args.activation_checkpoint,
            use_d_geom=cfg['use_d_geom']).cuda().train()
        if not args.fresh_head:
            head.load_state_dict(saved['model'])
        if args.verify:
            for module in head.modules():
                if isinstance(module,torch.nn.Dropout):module.p=0
        optimizer=torch.optim.AdamW(head.parameters(),lr=1e-4,weight_decay=.01)
        if not args.fresh_head:
            optimizer.load_state_dict(saved['optimizer'])
        initial_model = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
        initial_optimizer = optimizer.state_dict() if args.fresh_head else saved['optimizer']
        def update(features):
            optimizer.zero_grad(set_to_none=True)
            logits=torch.stack([forward(head,f) for f in features])
            loss=group_rank_loss(logits[0],logits[1:],1.)
            loss.backward()
            gradients=[p.grad for p in head.parameters() if p.grad is not None]
            flat=torch._utils._flatten_dense_tensors(gradients)
            dist.all_reduce(flat,op=dist.ReduceOp.SUM)
            flat.div_(args.world_size)
            for gradient,averaged in zip(gradients,torch._utils._unflatten_dense_tensors(flat,gradients)):
                gradient.copy_(averaged)
            norm=torch.nn.utils.clip_grad_norm_(head.parameters(),float('inf'),error_if_nonfinite=True)
            optimizer.step();torch.cuda.synchronize()
            return {'loss':loss.item(),'gradient_norm':norm.item(),'logits':logits.detach().cpu().tolist()}
        for r in range(args.encoders):
            index,features,checksum=receive(outputs[r],children,args.timeout_seconds)
            assert index==-1
            received=[[None if t is None else t.double().sum().item() for t in f] for f in features]
            assert received==checksum,'IPC checksum differs'
            if r==0:update(features)
            del features
            acks[r].put(-1)
        head.load_state_dict(initial_model);optimizer.load_state_dict(initial_optimizer)
        del initial_model, initial_optimizer
        del saved
        optimizer.zero_grad(set_to_none=True);set_seed(123+args.rank)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        dist.barrier();torch.cuda.synchronize()
        records=[];start_epoch=time.time();start=time.perf_counter();gate.set()
        for i,g in enumerate(groups):
            r=i%args.encoders;t=time.perf_counter()
            index,features,_=receive(outputs[r],children,args.timeout_seconds)
            wait=time.perf_counter()-t
            assert index==i
            if args.verify and i==0:
                torch.save([[t.cpu() for t in f] for f in features],args.output/'first_features.pt')
            t=time.perf_counter();result=update(features);compute=time.perf_counter()-t
            del features
            acks[r].put(i)
            result.update(index=i,group_id=ids[i],wait_seconds=wait,head_seconds=compute)
            records.append(result)
            print(json.dumps(result),flush=True)
        dist.barrier();torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        end_epoch=time.time()
        digest=hashlib.sha256()
        for name,tensor in head.state_dict().items():
            digest.update(name.encode());digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
        checksums=[None]*args.world_size
        dist.all_gather_object(checksums,digest.hexdigest())
        if len(set(checksums))!=1:raise RuntimeError('Synchronized head parameters diverged')
        finish.set()
        for p in children:
            p.join(60)
            if p.exitcode!=0:raise RuntimeError(f'producer exit {p.exitcode}')
        reports=[json.loads((args.output/f'encoder{r}.json').read_text()) for r in range(args.encoders)]
        atomic_json({'world_size':args.world_size,'rank':args.rank,'synchronized_model':True,'parameter_checksums':checksums,'parameter_checksums_equal':True,'encoders':args.encoders,'activation_checkpoint':args.activation_checkpoint,'verification_run':args.verify,'stable_aggregate':args.stable_aggregate,'deterministic_head':args.deterministic_head,'head_kernel':head_kernel,
            'use_d_geom': cfg['use_d_geom'], 'diffusion_samples': cfg['diffusion_samples'],
            'diffusion_steps': cfg['diffusion_steps'], 'fresh_head': args.fresh_head, 'joint_cache': False,
            'groups':len(groups),'samples':sum(len(g) for g in groups),'seconds':elapsed,
            'start_epoch':start_epoch,'end_epoch':end_epoch,
            'samples_per_second':sum(len(g) for g in groups)/elapsed,
            'wait_seconds':sum(r['wait_seconds'] for r in records),
            'head_seconds':sum(r['head_seconds'] for r in records),
            'head_peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,
            'head_peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,
            'global_groups_hash':hashlib.sha256('\n'.join(global_ids).encode()).hexdigest(),'group_ids':ids,
            'ipc_warmup_checksums_equal':True,'trainable_heads':args.world_size,'optimizer_updates':len(records),
            'encoder_reports':reports,'records':records},args.output/'result.json')
    finally:
        finish.set()
        for p in children:
            if p.is_alive():p.terminate()
        for p in children:p.join(20)
        for q in outputs+acks:q.close();q.cancel_join_thread()
        if dist.is_initialized():dist.destroy_process_group()

if __name__=='__main__':main()
