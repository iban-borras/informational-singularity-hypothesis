import ast
import builtins
from copy import deepcopy
from pathlib import Path

import pytest

import hsi_v2_b_ancestral_module_action as cli
from v2.predictive_growth import ancestral_module_action as core
from v2.predictive_growth import ancestral_module_oracle as oracle
from v2.predictive_growth.ancestral_module_cases import registry
from v2.predictive_growth.runtime import atomic, check_manifest, digest, read, sha


@pytest.fixture(scope='module')
def bank():
    return {c['name']: [core.record(c, p) for p in core.assignments(c)] for c in registry()}


@pytest.mark.parametrize('case', registry(), ids=lambda c: c['name'])
def test_every_assignment_full_content_ancestry_dispatch_and_group_law(case, bank):
    records = bank[case['name']]
    checked = oracle.verify_case(case, records, core.summarize(case, records))
    assert checked['status'] in ('active', 'flat', 'immobile')
    assert checked['assignments'] == len(core.assignments(case))
    assert checked['group_compositions'] == len(records)**2


def test_hand_worked_witness_and_full_duplicate_domain(bank):
    rows = bank['witness']
    assert len(rows) == 24 and len({r['texts']['source'] for r in rows}) == 6
    first = rows[0]
    second = next(r for r in rows if r['assignment'] == [0, 2, 1, 3])
    assert (first['texts']['P1'], second['texts']['P1']) == ('0011', '0101')
    assert (first['texts']['H'], second['texts']['H']) == ('000111', '011001')
    assert first['dispatch']['H'] == [[0, 16, 16, 0, 8, 0, 0, 2],
                                     [0, 16, 16, 4, 12, 0, 2, 4],
                                     [0, 16, 16, 8, 16, 0, 4, 6]]
    for r in (first, second):
        assert r['observations']['recipe']['bits'] == 27
        assert r['observations']['recipe']['ones'] == 13
    assert {r['observations']['source']['ones'] for r in rows} == {4}
    assert {r['observations']['recipe']['ones'] for r in rows} == {12, 13, 14}


def test_flat_and_immobile_remain_distinct(bank):
    cases = {c['name']: c for c in registry()}
    flat, immobile = core.summarize(cases['flat-identical'], bank['flat-identical']), core.summarize(
        cases['singleton-classes'], bank['singleton-classes'])
    assert flat['status'] == 'flat' and flat['declared_assignments'] == 24
    assert immobile['status'] == 'immobile' and immobile['declared_assignments'] == 1


def test_source_reordering_alone_cannot_pass_activity(bank):
    rows = deepcopy(bank['witness'])
    for row in rows:
        for name in ('P1', 'H'):
            row['texts'][name] = rows[0]['texts'][name]
            row['observations'][name] = rows[0]['observations'][name]
    with pytest.raises(ValueError, match='activity requires'):
        core.summarize(registry()[0], rows)


def test_all_six_deliberate_defects_are_rejected(bank):
    results = oracle.tamper_checks(registry(), bank)
    assert len(results) == 6 and all(r['rejected'] for r in results)


@pytest.mark.parametrize('assignment', ([2, 1, 0, 3], [0, 0, 2, 3], [False, 1, 2, 3]))
def test_incompatible_incomplete_or_noninteger_assignments_stop(assignment):
    case = next(c for c in registry() if c['name'] == 'split-classes')
    with pytest.raises(ValueError):
        core.record(case, assignment)
    with pytest.raises(ValueError):
        oracle.assigned_source(case, assignment)


def test_group_action_uses_labelled_occurrences_not_equal_words():
    case = registry()[0]
    identity = list(range(4))
    for a in core.assignments(case):
        inverse = [a.index(i) for i in identity]
        assert core.act(a, inverse) == identity
        for b in core.assignments(case):
            assert core.act(core.act(identity, a), b) == core.act(identity, [a[i] for i in b])


def test_shifted_grid_is_locked_but_source_assignment_is_active(bank):
    assert core.shifted_grid_witness() == oracle.shifted_grid_witness()
    grid = core.shifted_grid_witness()
    assert grid['ancestor_components'] == 1 and grid['component_sizes'] == [11]
    assert grid['old_rigid_action_distinct_maps'] == 1
    assert len({r['texts']['P1'] for r in bank['witness']}) == 6


def test_h_covers_nonzero_output_drop_and_partial_outer_end(bank):
    rows = bank['bit-overlap-drop']
    assert any(row[5] > 0 for row in rows[0]['dispatch']['H'])
    case = next(c for c in registry() if c['name'] == 'bit-overlap-drop')
    assert any(row[1]-row[0] < case['geometry'][0] for row in rows[0]['dispatch']['H'])


def test_budget_guard_and_literal_ceiling_never_return_partial_success(monkeypatch):
    def stop():
        raise RuntimeError('guard stopped')
    with pytest.raises(RuntimeError, match='guard stopped'):
        core.record(registry()[0], [0, 1, 2, 3], stop)
    monkeypatch.setattr(core, 'LIMIT', 8)
    with pytest.raises(ValueError, match='domain'):
        core.record(registry()[0], [0, 1, 2, 3])


def test_pure_producer_and_oracle_cannot_open_hsi_or_any_payload(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('in-memory synthetic kernels opened a file')
    monkeypatch.setattr(builtins, 'open', forbidden)
    monkeypatch.setattr(Path, 'open', forbidden)
    c = registry()[0]
    r = core.record(c, [0, 2, 1, 3])
    assert oracle.verify_record(c, r)['status'] == 'verified'


def test_independent_oracle_has_no_producer_graph_or_executor_import():
    tree = ast.parse(Path(oracle.__file__).read_text(encoding='utf-8'))
    forbidden = {'ancestral_module_action', 'interval_provenance', 'operation_state_graph',
                 'hsi_v2_b_ancestral_module_action'}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert all(n.name not in forbidden for n in node.names)
        if isinstance(node, ast.Import):
            assert all(n.name.split('.')[-1] not in forbidden for n in node.names)


def test_independent_missing_assignment_does_not_pass_on_same_distinct_texts(bank):
    c = registry()[0]
    with pytest.raises(ValueError, match='assignment domain'):
        oracle.verify_case(c, bank['witness'][:-1], core.summarize(c, bank['witness']))


def test_cli_dry_run_and_output_confinement(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'identity', lambda: pytest.fail('dry run read inputs'))
    assert cli.main(['--stage', 'run', '--run-dir', str(tmp_path)]) == 0
    monkeypatch.setattr(cli, 'OUTPUTS', tmp_path/'allowed')
    with pytest.raises(ValueError, match='dedicated'):
        cli.main(['--stage', 'run', '--run-dir', str(tmp_path/'outside'), '--execute'])


def test_short_canonical_roundtrip_resume_and_integrity(tmp_path, monkeypatch):
    cases = [c for c in registry() if c['name'] in ('witness', 'flat-identical', 'split-classes')]
    monkeypatch.setattr(cli, 'registry', lambda: cases)
    monkeypatch.setattr(cli, 'OUTPUTS', tmp_path/'allowed')
    run = cli.OUTPUTS/'synthetic'
    assert cli.main(['--stage', 'run', '--run-dir', str(run), '--execute']) == 0
    manifest_sha = sha(run/'manifest.json')
    assert cli.main(['--stage', 'run', '--run-dir', str(run), '--execute']) == 0
    assert sha(run/'manifest.json') == manifest_sha
    assert cli.main(['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', manifest_sha, '--execute']) == 0
    report = run.with_name(run.name+'_review.json')
    assert read(report)['assignments'] == 52
    assert check_manifest(run)['synthetic_only']
    report_sha = sha(report)
    assert cli.main(['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', manifest_sha, '--execute']) == 0
    assert sha(report) == report_sha
    with (run/'witness'/'records.json').open('ab') as f:
        f.write(b' ')
    with pytest.raises(ValueError, match='integrity'):
        cli.main(['--stage', 'verify', '--run-dir', str(run), '--manifest-sha256', manifest_sha, '--execute'])


def test_unidentified_nonempty_directory_is_preserved(tmp_path):
    run = tmp_path/'old'
    run.mkdir()
    artifact = run/'unrelated.txt'
    artifact.write_bytes(b'preserve')
    with pytest.raises(ValueError, match='nonempty'):
        cli.run_bank(run)
    assert artifact.read_bytes() == b'preserve'


def test_incomplete_checkpoint_cannot_skip_a_case(tmp_path, monkeypatch):
    cases = [registry()[0]]
    monkeypatch.setattr(cli, 'registry', lambda: cases)
    run = tmp_path/'incomplete'
    folder = run/'witness'
    folder.mkdir(parents=True)
    identity = cli.identity()
    atomic(run/'identity.json', identity)
    atomic(folder/'checkpoint.json', dict(identity_sha256=digest(identity), artifacts={}))
    with pytest.raises(ValueError, match='checkpoint'):
        cli.run_bank(run)
