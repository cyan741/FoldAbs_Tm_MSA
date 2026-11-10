import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from benchmark_tmp_diffusion import select_groups, validate_features


def test_probe_selection_keeps_longest_and_independent_warmups():
    groups = [pd.DataFrame([{'tcra': 'A' * length, 'tcrb': 'A', 'peptide': 'A',
                            'hla_sequence': 'A', 'group_id': str(length)}]) for length in range(1, 11)]
    selected, warmups = select_groups(groups, 4, 2)
    selected_ids = {group.iloc[0].group_id for group in selected}
    warmup_ids = {group.iloc[0].group_id for group in warmups}
    assert selected_ids == {'1', '4', '7', '10'}
    assert len(warmup_ids) == 2
    assert not selected_ids & warmup_ids
    selected, _ = select_groups(groups, 1, 2)
    assert selected[0].iloc[0].group_id == '10'
    with pytest.raises(ValueError):
        select_groups(groups, 9, 2)


def test_probe_feature_checks_cover_geometry_and_chain_order():
    row = SimpleNamespace(tcra='AA', tcrb='A', peptide='A', hla_sequence='AA')
    values = (torch.zeros(6, 384), torch.zeros(6, 6, 128), torch.full((6, 6, 64), 1 / 64),
              torch.tensor([1, 1, 2, 3, 4, 4]), torch.full((6, 6, 64), 1 / 64),
              torch.full((6, 6, 64), 1 / 64), torch.tensor(.5))
    assert validate_features(values, row)['chain_lengths'] == [2, 1, 1, 2]
    with pytest.raises(ValueError, match='Four-chain'):
        validate_features((*values[:3], torch.tensor([1, 2, 2, 3, 4, 4]), *values[4:]), row)
    with pytest.raises(ValueError, match='ipTM'):
        validate_features((*values[:6], torch.tensor(1.1)), row)
    with pytest.raises(ValueError, match='distribution'):
        validate_features((*values[:5], torch.zeros(6, 6, 64), values[6]), row)
