"""Post-run integration check: deliberate corruption of the saved arithmetic report."""
from copy import deepcopy
import pytest

from hsi_v2_b_equal_pass_readout import ROOT, load_sources, read
from hsi_v2_b_equal_pass_verify import verify


def test_full_saved_readout_and_corruption_rejection():
    path = ROOT / 'hsi_agents_project/results/hsi_v2/equal_pass/B6ah_all_common_20261028/equal_pass.json'
    if not path.exists():
        pytest.skip('Requires the completed local B6ai descriptive readout')
    cases, _, _ = load_sources()
    data = read(path)
    assert verify(data, cases)['policy_effects'] == 416
    for defect in ('fraction', 'decimal', 'coverage', 'k', 'sign', 'interaction'):
        bad = deepcopy(data)
        row = bad['rows'][0]
        if defect == 'fraction': row['original']['effect']['numerator'] += 1
        if defect == 'decimal': row['original']['effect']['decimal'] += 1
        if defect == 'coverage': bad['rows'].pop()
        if defect == 'k': bad['common_k'] += 1
        if defect == 'sign': row['original']['sign'] = 7
        if defect == 'interaction': row['interaction']['numerator'] += 1
        with pytest.raises(ValueError):
            verify(bad, cases)
