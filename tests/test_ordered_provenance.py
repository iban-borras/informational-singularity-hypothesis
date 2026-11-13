from collections import Counter
import copy
import json
import subprocess
import sys

import pytest

import hsi_v2_ordered_provenance as cli
import hsi_v2_ordered_provenance_verify as independent_cli
from v2.predictive_growth import ordered_provenance as core
from v2.predictive_growth.ordered_provenance_cases import registry
from v2.predictive_growth import ordered_provenance_oracle as oracle


def result(case):
    p, start, root = cli.build(case)
    a, b = case.get('query', [0, p.size(root)])
    return p, root, p.encode([start, root]), p.certificate(root, a, b)


@pytest.mark.parametrize('case', registry(), ids=lambda c: c['name'])
def test_complete_ordered_parents_codec_and_independent_reader(case):
    p, root, payload, certificate = result(case)
    decoded, roots = core.decode(payload)
    assert decoded.encode(roots) == payload
    assert decoded.certificate(roots[-1], *certificate['query_chars']) == certificate
    checked = oracle.verify(case, payload, certificate)
    assert checked['status'] == 'verified'
    assert checked['output_atoms'] == certificate['query_chars'][1]-certificate['query_chars'][0]


def test_equal_content_never_merges_distinct_origins():
    case = registry()[1]
    p, _, payload, certificate = result(case)
    sources = [n for n in p.views if n.kind == 'source']
    assert sources[0].content == sources[1].content
    assert sources[0].data[0] != sources[1].data[0]
    tokens = oracle.expand_atoms(certificate['atoms'])
    origins = {t['origin'] for r in tokens for t in r.get('parents', []) if t['kind'] == 'copied'}
    assert origins == {'synthetic/S', 'synthetic/T'}
    assert oracle.verify(case, payload, certificate)['status'] == 'verified'


def test_repeated_same_source_keeps_multiplicity_and_order():
    _, _, _, cert = result(registry()[2])
    tokens = oracle.expand_atoms(cert['atoms'])
    copied = Counter((t['origin'], t['char']) for t in tokens if t['kind'] == 'copied')
    assert copied['synthetic/S', 4] == copied['synthetic/S', 5] == 2
    tokens[0], tokens[-1] = tokens[-1], tokens[0]
    assert tokens != oracle.expected(registry()[2])[0]


def test_nested_collapse_retains_transformed_parent_not_just_leaf_mass():
    _, _, _, cert = result(registry()[3])
    def depth(rows):
        return max((1+depth(r['parents']) if r['kind'] == 'collapse' else 0 for r in rows), default=0)
    assert depth(cert['atoms']) >= 3


def test_unknown_content_stays_unknown_even_when_its_value_is_known():
    _, _, payload, cert = result(registry()[4])
    assert any(r['kind'] == 'unknown' for r in cert['atoms'])
    assert not any(r['kind'] == 'copied' for r in cert['atoms'])
    assert oracle.verify(registry()[4], payload, cert)['status'] == 'verified'


def test_large_coordinates_remain_large_without_expansion():
    case = registry()[-1]
    p, _, payload, cert = result(case)
    assert len(p.g.nodes)+len(p.views) < 100
    assert len(payload) < 10_000
    assert cert['atoms'][0]['input_chars'][0] > 2**32
    assert cert['query_bits'][0] > 2**32


def test_profile_prices_provenance_separately_from_shared_input_content():
    case = next(c for c in registry() if c.get('profile_chars') == 1024)
    p, _, payload, cert = result(case)
    checked = oracle.verify(case, payload, cert)
    assert checked['input_content_nodes'] < checked['input_chars']//2
    assert checked['views'] > checked['input_content_nodes']


@pytest.mark.parametrize('case_id', [6, 8, 9, 20])
def test_hybrid_dispatch_has_locked_input_overlap_and_post_prune_trim(case_id):
    p, _, payload, cert = result(registry()[case_id])
    hybrid = [n for n in p.views if n.kind == 'hybrid']
    assert hybrid
    assert any(row[5] for n in hybrid for row in n.data[4])
    assert oracle.verify(registry()[case_id], payload, cert)['status'] == 'verified'


def test_manipulated_ordered_certificate_is_not_rescued_by_correct_marginals():
    case = registry()[0]
    _, _, payload, cert = result(case)
    cert = copy.deepcopy(cert)
    cert['atoms'].reverse()
    with pytest.raises(ValueError, match='parents|atom'):
        oracle.verify(case, payload, cert)


def test_certificate_is_bound_to_encoded_parent_origin():
    case = registry()[1]
    _, _, payload, cert = result(case)
    value = json.loads(payload)
    source = next(v for v in value['views'] if v['kind'] == 'source')
    source['data'][0] = 'wrong-but-equal-content'
    damaged = cli.canonical(value)
    with pytest.raises(ValueError, match='encoded provenance'):
        oracle.verify(case, damaged, cert)


def test_nested_parent_tamper_is_detected():
    case = registry()[3]
    _, _, payload, cert = result(case)
    cert = copy.deepcopy(cert)
    first = next(r for r in cert['atoms'] if r['kind'] == 'collapse')
    first['input_chars'][0] += 1
    with pytest.raises(ValueError, match='encoded provenance'):
        oracle.verify(case, payload, cert)


@pytest.mark.parametrize('damage', ['forward', 'root', 'schema', 'slice', 'trailing', 'byte-limit'])
def test_codec_rejects_invalid_structure(damage):
    _, _, payload, _ = result(registry()[3])
    value = json.loads(payload)
    if damage == 'forward':
        i = next(i for i, n in enumerate(value['views']) if n['parents'])
        value['views'][i]['parents'][0] = i
    elif damage == 'root':
        value['roots'][-1] = len(value['views'])
    elif damage == 'schema':
        value['schema'] = 'unreviewed-version'
    elif damage == 'slice':
        v = next(n for n in value['views'] if n['kind'] == 'slice')
        v['data'][1] = 2**63
    if damage == 'trailing':
        damaged = payload+b'junk'
    else:
        damaged = cli.canonical(value)
    with pytest.raises(ValueError):
        core.decode(damaged, max_bytes=1 if damage == 'byte-limit' else 32 << 20)


def test_node_and_certificate_limits_do_not_guess_ancestry():
    p, root, _, _ = result(registry()[0])
    p.max_nodes = len(p.views)+len(p.g.nodes)
    with pytest.raises(core.CapabilityLimit, match='node'):
        p.literal('0', 'new-insertion')
    with pytest.raises(core.CapabilityLimit, match='row'):
        p.certificate(root, max_rows=0)


def test_guard_exception_is_not_converted_to_success():
    def stop():
        raise RuntimeError('synthetic resource stop')
    with pytest.raises(RuntimeError, match='resource stop'):
        cli.build(registry()[3], stop)


@pytest.mark.parametrize('case_id', [1, 3, 6, 7, 8, 31])
def test_overlay_value_matches_unchanged_graph_pruning(case_id):
    p, root, _, _ = result(registry()[case_id])
    old = p.g.prune(p.views[root].content)
    following = p.prune(root, 'additional-P')
    reader = oracle.Reader(p.encode([root, following]))
    assert reader.rle(old) == reader.rle(p.views[following].content)


def test_decoded_state_can_continue_without_changing_ancestral_meaning():
    p, root, payload, _ = result(registry()[3])
    q, roots = core.decode(payload)
    left, right = p.prune(root, 'continued-P'), q.prune(roots[-1], 'continued-P')
    assert p.certificate(left) == q.certificate(right)


def test_checkpoint_resume_and_independent_report_outside_run(tmp_path, monkeypatch):
    cases = registry()[:2]+registry()[-1:]
    monkeypatch.setattr(cli, 'registry', lambda: cases)
    monkeypatch.setattr(independent_cli, 'registry', lambda: cases)
    run = tmp_path/'bank'
    cli.execute(run, 2)
    old = (run/'manifest.json').read_bytes()
    cli.execute(run, 2)
    assert (run/'manifest.json').read_bytes() == old
    report = independent_cli.verify_run(run)
    assert len(report['cases']) == 3
    with pytest.raises(ValueError, match='outside'):
        independent_cli.verify_run(run, run/'review.json')
    path = run/cases[0]['name']/'certificate.json'
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError, match='artifact differs'):
        independent_cli.verify_run(run, tmp_path/'another_review.json')


def test_independent_reader_does_not_import_executor_or_graph():
    code = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.endswith(('ordered_provenance', 'operation_state_graph', 'organisation_trace')) or name == 'hsi_v2_ordered_provenance':
        raise AssertionError('Independent verifier imported executor: '+name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import hsi_v2_ordered_provenance_verify
print('independent imports passed')
"""
    done = subprocess.run([sys.executable, '-c', code], cwd=cli.REPO, capture_output=True, text=True, check=True)
    assert 'independent imports passed' in done.stdout


def test_public_runner_has_no_hsi_stage_or_snapshot_argument():
    with pytest.raises(SystemExit):
        cli.main(['--run-dir', 'not-used', '--stage', 'source', '--execute'])
