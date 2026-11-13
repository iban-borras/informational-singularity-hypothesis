"""Integration verification and adversarial corruption of the completed B6aj readout."""
from copy import deepcopy
import pytest

from hsi_v2_b_inherited_current_readout import read, reconcile, verify_arithmetic, sha, ROOT


def test_completed_factorial_and_corruption_rejection():
    run=ROOT/'hsi_agents_project/results/hsi_v2/inherited_current_policy/B23_B24_crossed_20261028'
    if not (run/'manifest.json').exists():
        pytest.skip('Requires the completed local B6aj run')
    result=reconcile(run,sha(run/'manifest.json'))
    assert result['complete_cells']==20 and result['prior_diagonal_recovered']
    report=read(run/'factorial.json')
    cells=read(run/'diagonal_reused.json')+[read(p) for p in sorted(run.glob('*_result.json'))]
    assert verify_arithmetic(report,cells)==18*len(report['rows'])
    for defect in ('fraction','decimal','interaction','k','missing_row','sign','conditional_sign'):
        bad=deepcopy(report);row=bad['rows'][0]
        if defect=='fraction':row['cells']['OS']['effect']['numerator']+=1
        if defect=='decimal':row['cells']['OS']['effect']['decimal']+=1
        if defect=='interaction':row['contrasts']['interaction']['numerator']+=1
        if defect=='k':bad['common_k']+=1
        if defect=='missing_row':bad['rows'].pop()
        if defect=='sign':row['cells']['OS']['sign']=7
        if defect=='conditional_sign':row['sign_flips']['current_at_O']=not row['sign_flips']['current_at_O']
        with pytest.raises(ValueError):verify_arithmetic(bad,cells)
    with pytest.raises(ValueError,match='Twenty-cell coverage'):verify_arithmetic(report,cells[:-1])
    with pytest.raises(ValueError,match='manifest identity'):reconcile(run,'0'*64)
