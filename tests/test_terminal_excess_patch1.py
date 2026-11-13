"""JSON admission regression: preserve the certified experiment's cell order."""
import hsi_v2_b_terminal_excess_patch1 as run
from v2.predictive_growth.policy_cross import analyse


def test_saved_inventory_recovers_complete_published_factorial():
    cells, previous, inputs=run.load_cells()
    assert analyse(cells)==previous
    inventory=run.read(run.SOURCE/'source_inventory.json')
    assert [(c['subject'],c['inherited'],c['current']) for c in cells[10:]]==[
        (s['subject'],s['inherited'],s['current']) for s in inventory]
    assert str(run.SOURCE/'source_inventory.json') in inputs
