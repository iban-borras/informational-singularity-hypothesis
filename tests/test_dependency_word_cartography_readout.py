from copy import deepcopy
import pytest

import hsi_v2_b_dependency_word_cartography as cli
from tests.test_dependency_word_cartography import closed_runs
from v2.predictive_growth import dependency_word_cartography_readout as reader


def row():
    a = {k: 0 for k in reader.SUMS}
    a.update(n=2, loss_sum_M0=6., loss_sum_M1=5., loss_sum_MG=3., loss_sum_QA=4.,
             raw_gain_sum=2., smoothing_gain_sum=1., context_gain_sum=1.,
             context_gain=.5, gain_positive=1, gain_zero=1)
    for unit in ('char', 'bit'):
        a.update({unit+'_union_sum': 8, unit+'_hull_sum': 10, unit+'_gap_sum': 2})
    return a


def test_signed_reduction_conservation_and_failures():
    a = row()
    reader.valid(a)
    total = reader.pooled([a, a])
    reader.conservation([a, a], total)
    assert total['context_gain_sum'] == 2. and total['context_gain'] == .5
    for field in ('n', 'loss_sum_MG', 'bit_gap_sum'):
        bad = deepcopy(total)
        bad[field] += 1
        with pytest.raises(ValueError):
            reader.conservation([a, a], bad)
    bad = deepcopy(a)
    bad['context_gain'] = 2.
    with pytest.raises(ValueError):
        reader.valid(bad)


def test_empty_mean_and_support_identity():
    a = {k: 0 for k in reader.SUMS}
    a['context_gain'] = None
    reader.valid(a)
    assert reader.pooled([a])['context_gain'] is None
    bad = dict(a, context_gain=0.)
    with pytest.raises(ValueError, match='null'):
        reader.valid(bad)
    bad = dict(a, char_hull_sum=1)
    with pytest.raises(ValueError, match='Support'):
        reader.valid(bad)


def test_difference_uses_propagated_primitive_loss_tolerance():
    a = row()
    a.update(loss_sum_M0=4e5, loss_sum_M1=4e5, loss_sum_MG=399000., loss_sum_QA=399500.,
             raw_gain_sum=1000., smoothing_gain_sum=500., context_gain_sum=500., context_gain=250.)
    total = reader.pooled([a, a])
    total['loss_sum_M1'] += 1e-7
    total['raw_gain_sum'] += 1e-7
    total['smoothing_gain_sum'] += 1e-7
    reader.conservation([a, a], total)
    bad = dict(total, raw_gain_sum=total['raw_gain_sum']+.01)
    with pytest.raises(ValueError, match='loss difference'):
        reader.conservation([a, a], bad)
    total['loss_sum_M1'] += .01
    total['raw_gain_sum'] += .01
    total['smoothing_gain_sum'] += .01
    with pytest.raises(ValueError):
        reader.conservation([a, a], total)


@pytest.fixture
def cartography(tmp_path, closed_runs):
    root = tmp_path/'cartography'
    args = ['--run-dir', str(root), '--workers', '1', '--execute']
    for name, path in closed_runs.items():
        args += ['--'+name+'-run', str(path)]
    cli.main(args)
    return root


def test_complete_synthetic_readout_preserves_inputs_and_empty_rows(tmp_path, cartography):
    before = {p.relative_to(cartography).as_posix(): reader.sha(p)
              for p in cartography.rglob('*') if p.is_file()}
    output = tmp_path/'cartography_readout'
    stats = reader.analyse(cartography, output, reader.sha(cartography/'manifest.json'))
    assert stats['rows'] == 16 and stats['scored_rows'] == 12
    assert stats['all_partitions_conserved'] and stats['original_paired_losses_checked']
    assert stats['independent_probability_or_matcher_replay'] is False
    rows = list(reader.table(output/'panels.csv'))
    assert len(rows) == 16
    assert all(r['context_gain'] is None for r in rows if not r['n'])
    after = {p.relative_to(cartography).as_posix(): reader.sha(p)
             for p in cartography.rglob('*') if p.is_file()}
    assert before == after
    with pytest.raises(ValueError, match='existing readout'):
        reader.analyse(cartography, output, reader.sha(cartography/'manifest.json'))
    manifest = reader.read(output/'manifest.json')
    assert all(reader.sha(output/name) == digest for name, digest in manifest['artifacts'].items())


def test_changed_closed_artifact_stops_before_output(tmp_path, cartography):
    expected = reader.sha(cartography/'manifest.json')
    (cartography/'rows.csv').write_text('altered', encoding='utf-8')
    output = tmp_path/'should-not-exist'
    with pytest.raises(ValueError, match='Artifact differs'):
        reader.analyse(cartography, output, expected)
    assert not output.exists()
