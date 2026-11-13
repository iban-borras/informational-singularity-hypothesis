from copy import deepcopy
import pytest

import hsi_v2_b_terminal_excess_readout as readout


def test_completed_diagnostic_and_independent_verification():
    run=readout.run
    folder=run.BASE/'B6aj_twenty_cells_patch1_20261029'
    report,summary=readout.reconcile(folder,'2CE9006B1740ADAF61FB630F8EE82FFDC1CC99BB91BD8968DB3F62C69F3B4798')
    assert summary['checked_fractions']==3692
    assert summary['prefix_effect_count']==416
    assert summary['negative_excess_cells']==summary['nonmonotone_cells']==0
    cells,previous,_=run.load_cells()
    bad=deepcopy(report)
    next(r for r in bad['rows'] if r['k']=='stopped')['included_pass_counts']['OO']['control']+=1
    with pytest.raises(ValueError,match='Own stopping counts'):run.core.verify(bad,cells,previous)
    with pytest.raises(ValueError,match='Manifest identity'):readout.reconcile(folder,'0'*64)
