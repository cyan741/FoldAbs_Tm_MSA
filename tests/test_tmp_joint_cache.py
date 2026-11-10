from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from foldabs_repro.tmp_prediction.joint_cache import JointFeatureCache, cacheable, sequence_key


def features(geometry=True):
    values = (torch.randn(4, 384).bfloat16(), torch.randn(4, 4, 128).bfloat16(),
              torch.softmax(torch.randn(4, 4, 64), -1), torch.arange(4))
    return values + (torch.ones(4, 4, 64)/64, torch.ones(4, 4, 64)/64, torch.tensor(.7)) if geometry else values


def row(sample_id='positive', label=1, peptide='AC'):
    return SimpleNamespace(sample_id=sample_id, label=label, tcra='AA', tcrb='CC',
                           peptide=peptide, hla_sequence='DD')


@pytest.mark.parametrize('geometry', [True, False])
def test_exact_roundtrip_and_rng_preservation(tmp_path, geometry):
    cache = JointFeatureCache(tmp_path, {'samples': 32}, min_free_gib=0)
    values = features(geometry)
    key = sequence_key(row())
    state = torch.get_rng_state().clone()
    assert cache.save(key, values)
    restored = cache.load(key, 'cpu')
    assert torch.equal(state, torch.get_rng_state())
    for i, (before, after) in enumerate(zip(values, restored)):
        if geometry and i == 2:
            assert after is None
        else:
            assert before.dtype == after.dtype and torch.equal(before, after)
    changed = JointFeatureCache(tmp_path, {'samples': 8}, min_free_gib=0)
    assert not changed.contains(key)
    assert not cache.contains(sequence_key(row(peptide='DC')))


def test_capacity_does_not_leave_partial_file(tmp_path):
    cache = JointFeatureCache(tmp_path, {}, budget_gib=1e-6, min_free_gib=0)
    assert not cache.save(sequence_key(row()), features())
    assert not list(tmp_path.rglob('*.pt.gz'))
    assert not list(tmp_path.rglob('.pending-*'))


def test_policy_excludes_dynamic_negatives():
    assert cacheable(row())
    assert cacheable(row('pepneg_val_000001', 0))
    assert cacheable(row('pepneg_test_000001', 0))
    assert not cacheable(row('pepneg_train_000001', 0))


def test_mixed_hits_preserve_order_and_skip_preprocessing(tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    from train_mini_esm_online_ddp import OnlineFeatures
    provider = OnlineFeatures.__new__(OnlineFeatures)
    provider.device = 'cpu'
    provider.args = SimpleNamespace(joint_cache_mode='readwrite')
    provider.joint_cache = JointFeatureCache(tmp_path, {}, min_free_gib=0)
    provider.cache_stats = dict(hits=0, misses=0, writes=0, capacity_skips=0)
    rows = [row(), row('pepneg_train_1', 0, 'DE'), row('pepneg_val_1', 0, 'FG')]
    frame = pd.DataFrame([vars(r) for r in rows])
    values = features()
    provider.joint_cache.save(sequence_key(rows[0]), values)
    prepared, inferred = [], []
    def batches(frame):
        prepared.extend(frame.sample_id)
        return iter(frame.sample_id)
    def infer(batch, expected):
        assert batch == expected
        inferred.append(expected)
        return values
    provider._uncached_batches = batches
    provider._infer_uncached = infer
    for r, batch in zip(rows, provider.batches(frame), strict=True):
        provider.infer(batch, r.sample_id)
    assert prepared == inferred == ['pepneg_train_1', 'pepneg_val_1']
    assert provider.cache_stats == dict(hits=1, misses=2, writes=1, capacity_skips=0)
    assert not provider.joint_cache.contains(sequence_key(rows[1]))
    assert provider.joint_cache.contains(sequence_key(rows[2]))
    prepared.clear()
    for r, batch in zip([rows[0], rows[2]], provider.batches(frame.iloc[[0, 2]]), strict=True):
        provider.infer(batch, r.sample_id)
    assert not prepared
