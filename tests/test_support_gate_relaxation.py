from copy import deepcopy
from fractions import Fraction as F
from random import Random
import pytest
from v2.predictive_growth import support_gate_relaxation as s


def fixture(bins=None, ids=None):
    ids = ids or [10, 20, 30]
    bins = bins or [[[1, 1], [1, 3], [3, 1]], [[0, 0], [0, 1], [0, 1]],
                    [[0, 0], [0, 0], [0, 2]], [[0, 0], [0, 0], [0, 0]]]
    records = []
    for j, bs in enumerate(bins):
        loss = [i for i, (a, b) in zip(ids, bs) if a+b == 0]
        records.append(dict(index=j, bins=bs, lost_support_inventory_ids=loss,
                            score=str(sum((F(b, a+b) for a, b in bs), F())/len(ids)) if not loss else None))
    sample = dict(status='completed', inventory_ids=ids, planned_attempts=len(records), records=records,
                  directed=False, top_up=False, original_inserted=False)
    selected = [r for r in records if not r['lost_support_inventory_ids']]
    means = [str(sum((F(r['bins'][i][1], sum(r['bins'][i])) for r in selected), F())/len(selected)) if selected else None for i in range(len(ids))]
    pilots = {b: {d: deepcopy(sample) for d in s.DEPTHS} for b in s.BANKS}
    ref = dict(status='completed', inventory_ids=ids, cells={b: {d: dict(joint_support=len(selected), joint=means.copy()) for d in s.DEPTHS} for b in s.BANKS})
    return pilots, ref


def test_single_and_pair_mixtures_and_triple_not_admitted():
    p, ref = fixture(); r = s.build(p, ref); v = s.verify(p, ref, r)
    single, pair = r['cells']['old']['22']['removals'][0], r['cells']['old']['22']['removals'][3]
    assert single['removed'] == [10] and single['added_indices'] == [1]
    assert single['baseline'] == '1/2' and single['relaxed'] == '3/4' and single['added'] == '1'
    assert pair['removed'] == [10, 20] and pair['added_indices'] == [1, 2]
    assert pair['baseline'] == '1/4' and pair['relaxed'] == '3/4'
    assert pair['omission'] == '-1/4' and pair['selection'] == '1/2'
    assert v['records_checked'] == 24 and v['contrasts_checked'] == 36
    assert r['cells']['old']['22']['loss_patterns'][-1]['ratio_sums'] is None


def test_no_added_population_and_no_zero_imputation():
    p, ref = fixture([[[1, 1], [1, 3], [3, 1]]]); r = s.build(p, ref); s.verify(p, ref, r)
    assert all(x['baseline'] == x['relaxed'] and x['added'] is None and x['selection'] == '0' for x in r['cells']['old']['22']['removals'])


def test_empty_joint_and_empty_relaxed_are_undefined():
    p, ref = fixture([[[0, 0], [1, 3], [0, 1]]]); r = s.build(p, ref); s.verify(p, ref, r)
    row = r['cells']['old']['22']['removals'][0]
    assert row['baseline'] is None and row['relaxed'] == '7/8' and row['selection'] is None
    assert r['cells']['old']['22']['removals'][1]['relaxed'] is None
    assert r['profiles']['old'][0]['strict_b23_peak']['baseline'] is None


def test_repetitions_and_mean_of_ratios_not_pooling():
    p, ref = fixture([[[1, 0], [1, 0], [1, 0]], [[0, 9], [0, 9], [0, 9]], [[0, 9], [0, 9], [0, 9]]])
    r = s.build(p, ref); s.verify(p, ref, r)
    assert r['cells']['old']['22']['joint_mean'] == '2/3'
    assert r['cells']['old']['22']['removals'][0]['baseline'] == '2/3'


def test_score_composition_alone_does_not_count_as_selection_loss():
    p, ref = fixture([[[0, 1], [1, 0], [1, 0]]])
    for bank in s.BANKS:
        for depth in ('22', '24'):
            pp, rr = fixture([[[1, 0], [1, 0], [1, 0]]]); p[bank][depth] = pp[bank][depth]; ref['cells'][bank][depth] = rr['cells'][bank][depth]
    r = s.build(p, ref); s.verify(p, ref, r)
    assert r['profiles']['old'][0]['strict_b23_peak']['baseline'] is False
    assert r['peak_lost_after_selection']['old'] == []


def test_real_selection_peak_loss_and_oriented_edges():
    p, ref = fixture([[[1, 1], [1, 1], [1, 1]]])
    pp, rr = fixture([[[1, 0], [0, 1], [0, 1]], [[0, 0], [1, 0], [1, 0]], [[0, 0], [1, 0], [1, 0]]])
    p['old']['23'] = pp['old']['23']; ref['cells']['old']['23'] = rr['cells']['old']['23']
    r = s.build(p, ref); s.verify(p, ref, r)
    assert [10] in r['peak_lost_after_selection']['old']
    assert r['edges']['old'][0]['values']['23-22']['relaxed'] == '-1/6'
    assert r['edges']['old'][0]['values']['24-23']['relaxed'] == '1/6'


@pytest.mark.parametrize('bad', ['indices', 'counts', 'pattern', 'sums', 'baseline', 'relaxed', 'added', 'omission', 'selection', 'order', 'profile', 'edge', 'peak', 'scope'])
def test_corruption_is_rejected(bad):
    p, ref = fixture(); r = s.build(p, ref); cell = r['cells']['old']['22']; row = cell['removals'][0]
    if bad == 'indices': row['added_indices'] = [2]
    elif bad == 'counts': row['relaxed_count'] += 1
    elif bad == 'pattern': cell['loss_patterns'][-1]['count'] += 1
    elif bad == 'sums': cell['loss_patterns'][0]['ratio_sums'].reverse()
    elif bad in s.KINDS: row[bad] = str(F(row[bad])+1)
    elif bad == 'order': cell['removals'].reverse()
    elif bad == 'profile': r['profiles']['old'][0]['values']['baseline'][0] = '0'
    elif bad == 'edge': r['edges']['old'][0]['values']['23-22']['selection'] = '1'
    elif bad == 'peak': r['peak_lost_after_selection']['old'] = [[10]]
    else: r['physical_intervention'] = True
    with pytest.raises(ValueError): s.verify(p, ref, r)


@pytest.mark.parametrize('bad', ['loss', 'score', 'negative', 'boolean', 'directed', 'index', 'reference'])
def test_source_integrity(bad):
    p, ref = fixture(); r = s.build(p, ref); row = p['old']['22']['records'][0]
    if bad == 'loss': row['lost_support_inventory_ids'] = [10]
    elif bad == 'score': row['score'] = '0'
    elif bad == 'negative': row['bins'][0][0] = -1
    elif bad == 'boolean': row['bins'][0][0] = True
    elif bad == 'directed': p['old']['22']['directed'] = True
    elif bad == 'index': row['index'] = 1
    else: ref['cells']['old']['22']['joint'].reverse()
    with pytest.raises(ValueError): s.verify(p, ref, r)


def test_independent_verifier_and_resource_stop(monkeypatch):
    p, ref = fixture(); r = s.build(p, ref)
    def stop(*args, **kwargs): raise MemoryError('ceiling')
    with pytest.raises(MemoryError): s.build(p, ref, stop)
    with pytest.raises(MemoryError): s.verify(p, ref, r, stop)
    monkeypatch.setattr(s, 'build', stop)
    assert s.verify(p, ref, r)['producer_reused'] is False


def test_runner_inherits_limits_and_adds_three_identities():
    import hsi_v2_b_support_gate_relaxation as r
    assert r.LIMITS['removal_sets_per_lot'] == 210 and r.LIMITS['new_attempts'] == 0
    assert len(r.CODE) == len(r.previous.CODE)+3
    assert all(r.LIMITS[k] == r.previous.LIMITS[k] for k in ('seconds', 'rss_bytes', 'output_bytes', 'workers'))


def cost_fixture(attempts=8192, inventories=20):
    rng = Random(20261105); bins = []
    for j in range(attempts):
        missing = set(rng.sample(range(inventories), j % 5))
        bins.append([[0, 0] if i in missing else [rng.randrange(1, 40), rng.randrange(1, 40)] for i in range(inventories)])
    return fixture(bins, list(range(inventories)))
