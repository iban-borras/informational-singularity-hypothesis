import copy
import json
import subprocess
import sys

import pytest

import hsi_v2_interval_provenance as cli
import hsi_v2_interval_provenance_verify as independent_cli
from v2.predictive_growth import interval_provenance as core
from v2.predictive_growth import interval_provenance_oracle as oracle
from v2.predictive_growth.ordered_provenance_cases import registry
from v2.predictive_growth.ordered_provenance_oracle import expand_atoms


def bundle(case):
    p, start, root = cli.build(case)
    eager, _, eager_root = cli.baseline.build(case)
    a, b = case.get('query', [0, p.size(root)])
    plan = cli.plan(a, b)
    payload = p.encode([start, root])
    queries = [dict(label=label, certificate=p.certificate(root, lo, hi)) for label, lo, hi in plan]
    refs = [eager.certificate(eager_root, lo, hi) for _, lo, hi in plan]
    return p, root, payload, dict(queries=queries, eager_reference=refs)


@pytest.mark.parametrize('case', registry(), ids=lambda c: c['name'])
def test_full_fixed_bank_ordered_parents_and_independent_relative_templates(case):
    p, root, payload, result = bundle(case)
    assert oracle.verify(case, payload, result)['status'] == 'verified'
    loaded, roots = core.decode(payload)
    for item in reversed(result['queries']):
        cert = item['certificate']
        assert loaded.certificate(roots[-1], *cert['query_chars']) == cert
    assert loaded.encode(roots) == payload


def test_queries_do_not_allocate_history_or_depend_on_query_order():
    case = registry()[8]
    p, start, root = cli.build(case)
    before = p.encode([start, root])
    counts = len(p.views), len(p.templates), len(p.g.nodes)
    a, b = 0, p.size(root)
    full = p.certificate(root, a, b)
    mid = (a+b)//2
    right = p.certificate(root, mid, b)
    left = p.certificate(root, a, mid)
    assert expand_atoms(left['atoms'])+expand_atoms(right['atoms']) == expand_atoms(full['atoms'])
    assert p.encode([start, root]) == before
    assert counts == (len(p.views), len(p.templates), len(p.g.nodes))


def test_decoded_template_continuation_keeps_semantics_not_allocator_identity():
    case = registry()[8]
    p, start, root = cli.build(case)
    loaded, roots = core.decode(p.encode([start, root]))
    eager, _, eroot = cli.baseline.build(case)
    following = loaded.hybrid(roots[-1], (31, 13, 3), 'continued-H')
    following = loaded.prune(following, 'continued-P')
    eroot = eager.prune(eager.hybrid(eroot, (31, 13, 3), 'continued-H'), 'continued-P')
    actual = loaded.certificate(following)
    cli.same(actual, eager.certificate(eroot))
    reader = oracle.Reader(loaded.encode([roots[0], following]))
    assert reader.replay(following, 0, loaded.size(following)) == expand_atoms(actual['atoms'])


def test_shared_large_structural_word_demands_only_the_tail_without_eager_expansion():
    p = core.Demand()
    unit = p.g.join([p.g.add(1), p.g.add(3, (2, 2)), p.g.add(2)])
    content = unit
    for _ in range(31):
        content = p.g.cat(content, content)
    source = p.source(content, 'synthetic/periodic-large', 11, 7)
    root = p.prune(source, 'P1')
    n = 2**31
    cert = p.certificate(root, n-2, n)
    assert len(p.views) == 3 and len(p.templates) < 40
    assert len(p.g.nodes) < 110 and len(p.encode([source, root])) < 20_000
    assert cert['query_bits'] == [n-2, n]
    assert p.last_query_stats['collapse_parent_chars'] == 8
    for i, r in enumerate(cert['atoms'], n-2):
        assert r['kind'] == 'collapse' and r['input_chars'] == [4*i, 4*i+4]
        atoms = expand_atoms(r['parents'])
        assert ''.join(a['symbol'] for a in atoms) == '(11)'
        assert [a['char'] for a in atoms] == list(range(11+4*i, 15+4*i))
        assert [a['bit'] for a in atoms] == [7+2*i, 7+2*i, 8+2*i, 9+2*i]


def test_unknown_never_acquires_an_origin_through_a_shared_template():
    _, _, payload, result = bundle(registry()[4])
    assert oracle.verify(registry()[4], payload, result)['status'] == 'verified'
    def walk(rows):
        for row in rows:
            yield row
            yield from walk(row.get('parents', []))
    assert not any(r['kind'] == 'copied' for r in walk(result['queries'][0]['certificate']['atoms']))


def test_equal_values_do_not_merge_distinct_origins_and_same_source_keeps_repetitions():
    p, _, _, result = bundle(registry()[1])
    sources = [v for v in p.views if v.kind == 'source']
    assert sources[0].content == sources[1].content and sources[0].data != sources[1].data
    tokens = expand_atoms(result['queries'][0]['certificate']['atoms'])
    assert {x['origin'] for t in tokens for x in t.get('parents', [])} == {'synthetic/S', 'synthetic/T'}
    _, _, _, result = bundle(registry()[2])
    tokens = expand_atoms(result['queries'][0]['certificate']['atoms'])
    assert sum(t.get('char') == 4 for t in tokens) == 2


def test_tampered_relative_copy_order_is_not_rescued_by_equal_value():
    case = registry()[2]
    _, _, payload, result = bundle(case)
    value = json.loads(payload)
    t = next(t for t in value['templates'] if len(t['parts']) == 2 and all(x[0] == 'child' for x in t['parts']))
    t['parts'].reverse()
    payload = (json.dumps(value, sort_keys=True, separators=(',', ':'))+'\n').encode()
    with pytest.raises(ValueError, match='mapping'):
        oracle.verify(case, payload, result)


def test_tampered_nested_ancestry_stops_even_with_correct_output_value():
    case = registry()[3]
    _, _, payload, result = bundle(case)
    damaged = copy.deepcopy(result)
    r = next(r for r in damaged['queries'][0]['certificate']['atoms'] if r['kind'] == 'collapse')
    r['parents'].reverse()
    with pytest.raises(ValueError, match='ordered parents'):
        oracle.verify(case, payload, damaged)


def test_tampered_h_witness_does_not_pass_on_matching_values():
    case = registry()[8]
    _, _, payload, result = bundle(case)
    value = json.loads(payload)
    h = next(v for v in value['views'] if v['kind'] == 'hybrid')
    h['data'][4][0][1] += 1
    payload = (json.dumps(value, sort_keys=True, separators=(',', ':'))+'\n').encode()
    with pytest.raises(ValueError, match='dispatch'):
        oracle.verify(case, payload, result)


@pytest.mark.parametrize('change', ['version', 'forward-template', 'forward-view', 'source-overflow'])
def test_malformed_codec_stops(change):
    _, _, payload, _ = bundle(registry()[3])
    value = json.loads(payload)
    if change == 'version':
        value['schema'] = 'unknown'
    elif change == 'forward-template':
        t = next(t for t in value['templates'] if any(p[0] == 'child' for p in t['parts']))
        next(p for p in t['parts'] if p[0] == 'child')[1] = len(value['templates'])
    elif change == 'forward-view':
        value['views'][-1]['parents'][0] = len(value['views'])
    else:
        next(v for v in value['views'] if v['kind'] == 'source')['data'][1] = 2**63
    payload = (json.dumps(value, sort_keys=True, separators=(',', ':'))+'\n').encode()
    with pytest.raises(ValueError):
        core.decode(payload)
    with pytest.raises(ValueError):
        oracle.Reader(payload)


def test_explicit_guards_never_return_truncated_success():
    p = core.Demand(max_nodes=4)
    with pytest.raises(core.CapabilityLimit):
        p.literal('0', 'guard')
    p, _, root = cli.build(registry()[3])
    with pytest.raises(core.CapabilityLimit, match='row-ceiling'):
        p.certificate(root, max_rows=1)
    with pytest.raises(core.CapabilityLimit, match='byte-ceiling'):
        p.encode([root], max_bytes=1)


def test_reader_does_not_import_executor_graph_or_runtime():
    program = '''
import sys
from v2.predictive_growth import interval_provenance_oracle
assert not any(name in sys.modules for name in (
    "hsi_v2_interval_provenance", "v2.predictive_growth.interval_provenance",
    "v2.predictive_growth.operation_state_graph", "v2.predictive_growth.ordered_provenance",
    "v2.predictive_growth.runtime"))
'''
    subprocess.run([sys.executable, '-c', program], check=True)


def test_complete_small_checkpoint_bank_and_separate_review(tmp_path, monkeypatch):
    cases = [registry()[i] for i in (1, 3, 8)]
    monkeypatch.setattr(cli, 'registry', lambda: cases)
    monkeypatch.setattr(independent_cli, 'registry', lambda: cases)
    run = tmp_path/'bank'
    cli.execute(run, 2)
    assert independent_cli.verify_run(run)['queries'] == 24
    saved = (run.with_name('bank_review.json')).read_bytes()
    cli.execute(run, 2)
    independent_cli.verify_run(run)
    assert (run.with_name('bank_review.json')).read_bytes() == saved
    with pytest.raises(ValueError, match='outside'):
        independent_cli.verify_run(run, run/'illegal_review.json')
