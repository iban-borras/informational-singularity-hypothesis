import argparse
from dataclasses import asdict
import itertools
from pathlib import Path
import re
import struct

import pytest

import hsi_v2_b_operation_state_adapter as cli
from v2.predictive_growth import operation_state as op
from v2.predictive_growth import operation_state_graph as gmod
from v2.predictive_growth import operation_state_adapter as adapter
from v2.predictive_growth import operation_state_bench as bench
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.organisation_prediction import encode_state
from v2.predictive_growth.runtime import atomic, check_manifest, digest, read, sha


def direct(text):
    return re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', text)


def direct_summary(text):
    return op.Summary(**bench.direct_summary(text))


def exact(text):
    g = gmod.Graph()
    g.root = g.join([g.add(gmod.RUN, (1, int(c))) if c in '01' else
                     g.add(gmod.OPEN if c == '(' else gmod.CLOSE) for c in text])
    return g.encode(262144)


def expand(g, i=None, limit=20000):
    i = g.root if i is None else i
    if g.summaries[i].chars > limit:
        raise ValueError('Bounded fixture only')
    tag, data = g.nodes[i]
    if tag == gmod.EMPTY:
        return ''
    if tag in (gmod.OPEN, gmod.CLOSE):
        return '(' if tag == gmod.OPEN else ')'
    if tag == gmod.RUN:
        n, u = data
        assert u in (0, n)
        return str(int(u > 0))*n
    if tag == gmod.CONCAT:
        return expand(g, data[0])+expand(g, data[1])
    raise AssertionError('Not lossless')


def allwords(maximum):
    for n in range(maximum+1):
        yield from map(''.join, itertools.product('01()', repeat=n))


def test_exhaustive_codec_joins_three_passes_and_slices():
    for text in allwords(5):
        payload = exact(text)
        g = gmod.decode(payload, len(payload))
        assert g.summaries[g.root] == direct_summary(text)
        assert expand(g) == text
        for cut in range(len(text)+1):
            a = g.sub(g.root, 0, cut)
            b = g.sub(g.root, cut, len(text))
            assert g.summaries[g.cat(a, b)] == direct_summary(text)
        for _ in range(3):
            payload, reason = gmod.advance(payload, 262144, 'P', adapter.GEOMETRY)
            assert payload is not None, reason
            text = direct(text)
            g = gmod.decode(payload, 262144)
            assert g.summaries[g.root] == direct_summary(text)
            assert expand(g) == text


def test_weighted_extrema_all_small_binary_counts_intervals_and_pairs():
    for n in range(9):
        words = list(itertools.product((0, 1), repeat=n))
        for u in range(n+1):
            compatible = [word for word in words if sum(word) == u]
            selectors = [[(a, b, 1)] for a in range(n+1) for b in range(a, n+1)]
            selectors += [[(0, n//2, 1), (n//3, n, 2)],
                          [(0, min(1, n), 2)], [(0, n, 1), (0, n, 1)]]
            for selected in selectors:
                truth = [sum(sum(word[a:b])*w for a, b, w in selected) for word in compatible]
                assert gmod.weighted_bounds(n, u, u, selected) == (min(truth), max(truth))
    assert gmod.weighted_bounds(2, 1, 1, [(0, 1, 2)]) == (0, 2)
    assert gmod.weighted_bounds(2, 1, 1, [(0, 2, 1)]) == (1, 1)
    assert gmod.weighted_bounds(5, 1, 4, [(0, 2, 3)]) == (0, 6)


def test_shared_opaque_words_are_not_independent_equal_summaries():
    g = gmod.Graph()
    s = direct_summary('(01)')
    a = g.add(gmod.OPAQUE, s)
    g.root = g.cat(a, a)
    g = gmod.decode(g.encode(1024), 1024)
    assert g.count([(0, 1, 1), (3, 4, 1)]) == (1, 1)
    assert g.count([(0, 1, 1), (2, 3, 1)]) == (0, 2)
    h = gmod.Graph()
    a, b = h.add(gmod.OPAQUE, s), h.add(gmod.OPAQUE, s)
    h.root = h.cat(a, b)
    h = gmod.decode(h.encode(1024), 1024)
    assert h.count([(0, 1, 1), (3, 4, 1)]) == (0, 2)


def test_opaque_compatible_words_never_false_exact():
    groups = {}
    for word in allwords(5):
        groups.setdefault(direct_summary(word), []).append(word)
    for summary, words in groups.items():
        g = gmod.Graph()
        g.root = g.add(*adapter.compact(summary))
        payload = g.encode(256)
        out, reason = gmod.advance(payload, 256, 'P', adapter.GEOMETRY)
        if out is not None:
            result = gmod.decode(out, 256)
            for word in words:
                assert result.summaries[result.root] == direct_summary(direct(word))
        else:
            assert reason
        for a in range(summary.bits+1):
            for b in range(a, summary.bits+1):
                lo, hi = g.count([(a, b, 1)])
                for word in words:
                    bits = ''.join(c for c in word if c in '01')
                    assert lo <= bits[a:b].count('1') <= hi


@pytest.mark.parametrize('outer,inner,overlap', [(251, 53, 7), (307, 71, 7), (11, 5, 2)])
def test_historical_dispatch_independent_oracle(outer, inner, overlap):
    from v2.predictive_growth.organisation_oracle import hybrid, labelled_source
    texts = ['((01)11)'*80, ')(000)(111)((10))('*30, '(((11)))'*40,
             '01'*250, '(1)'*83, '0', '', '((00)(11))'*30]
    for text in texts:
        payload = exact(text)
        for _ in range(3):
            payload, reason = gmod.advance(payload, 262144, 'H', (outer, inner, overlap))
            assert payload is not None, reason
            expected = hybrid(labelled_source(text, 'synthetic'), outer, inner, overlap)
            text = ''.join(row[0] for row in expected)
            decoded = gmod.decode(payload, 262144)
            assert decoded.summaries[decoded.root] == direct_summary(text)
            assert expand(decoded) == text


def test_all_B1_witnesses_remain_honest():
    # Same summaries can diverge; refinement may resolve only by paying for order.
    for a, b in [('((00)11)', '((01)01)'), ('((00)(11))', '(00)((11))'), ('01', '10')]:
        sa, sb = direct_summary(a), direct_summary(b)
        assert sa == sb
        for text in (a, b):
            rope = Rope()
            root = rope.text(text)
            payload, _ = adapter.allocate(rope, root, 4096)
            assert expand(gmod.decode(payload, 4096)) == text
    for depth in (0, 1, 2, 4, 8):
        assert op.encode(op.from_text('01', depth=depth)) == op.encode(op.from_text('10', depth=depth))


def test_codec_rejects_malformed_noncanonical_and_excess_budget():
    payload = exact('(01)')
    for size in range(len(payload)):
        with pytest.raises(ValueError):
            gmod.decode(payload[:size], 1024)
    with pytest.raises(ValueError):
        gmod.decode(payload, len(payload)-1)
    with pytest.raises(ValueError):
        gmod.decode(payload+b'junk', 1024)
    for pos, value in [(0, 0), (8, 7), (20, 1), (24, 255)]:
        altered = bytearray(payload)
        altered[pos] = value
        with pytest.raises(ValueError):
            gmod.decode(bytes(altered), 1024)
    forward = gmod.HEADER.pack(gmod.MAGIC, 1, 1, 0, 0)+bytes([gmod.CONCAT])+struct.pack('<II', 0, 0)
    with pytest.raises(ValueError):
        gmod.decode(forward, 1024)
    unreachable = gmod.HEADER.pack(gmod.MAGIC, 1, 2, 1, 0)+bytes([gmod.OPEN, gmod.CLOSE])
    with pytest.raises(ValueError):
        gmod.decode(unreachable, 1024)


def test_large_coordinates_sharing_and_no_expansion():
    g = gmod.Graph()
    a = g.add(gmod.RUN, (2**34, 2**33))
    g.root = g.cat(a, a)
    decoded = gmod.decode(g.encode(1024), 1024)
    assert decoded.count([(0, 2**35, 1)]) == (2**34, 2**34)
    assert decoded.count([(0, 1, 2)]) == (0, 2)
    with pytest.raises(ValueError):
        decoded.count([(0, 1, 1)], units='structural-chars')
    with pytest.raises(gmod.Unresolved):
        decoded.sub(decoded.root, 0, 1)
    with pytest.raises(ValueError):
        decoded.count([(0, 2**36, 1)])


def test_source_allocation_bfs_budgets_and_deterministic_disconnection(monkeypatch):
    rope = Rope()
    root = rope.text('((01)11)'*128)
    for budget in (107, 200, 512, 4096):
        payload, trace = adapter.allocate(rope, root, budget)
        assert len(payload) <= budget
        assert (payload, trace) == adapter.allocate(rope, root, budget)
        state = gmod.decode(payload, budget)
        assert state.summaries[state.root] == adapter.node_summary(rope.nodes[root])
        for a, b in ((0, 20), (1, 9), (100, 300)):
            lo, hi = state.count([(a, b, 1)])
            true = rope.prefix_ones(root, b)-rope.prefix_ones(root, a)
            assert lo <= true <= hi
    frozen = adapter.allocate(rope, root, 4096)[0]
    def denied(*args, **kwargs):
        raise AssertionError('Source callback reached')
    monkeypatch.setattr(rope, 'sub', denied)
    monkeypatch.setattr(rope, 'prefix_ones', denied)
    decoded = gmod.decode(frozen, 4096)
    assert decoded.count([(0, 4, 1)]) == (3, 3)
    advanced, _ = gmod.advance(frozen, 4096, 'P', adapter.GEOMETRY)
    assert advanced is not None


def test_annotation_control_and_budget_stop():
    payload = exact('((01)11)')
    assert gmod.advance(payload, 1024, 'P', adapter.GEOMETRY, False) == (None, 'operation-annotations-withheld')
    g = gmod.Graph()
    g.root = g.add(gmod.RUN, (9, 4))
    assert gmod.advance(g.encode(1024), 1024, 'H', (5, 3, 1))[0] is None
    with pytest.raises(gmod.Unresolved):
        g.encode(24)


def test_density_bounds_same_rules():
    segments = [(0, 2, 1), (2, 5, 3)]
    assert adapter.density_count(5, segments, [2, 5], 1, 4) == (2, 3)
    assert adapter.density_count(5, segments, [2, 5], 0, 5) == (4, 4)


def test_checkpoint_corruption_and_immutability(tmp_path):
    path = tmp_path/'saved.json'
    assert adapter.checkpoint(path, 'id') is None
    adapter.checkpoint(path, 'id', dict(x=3))
    assert adapter.checkpoint(path, 'id') == dict(x=3)
    with pytest.raises(ValueError):
        adapter.checkpoint(path, 'other')
    with pytest.raises(ValueError):
        adapter.checkpoint(path, 'id', dict(x=4))
    record = read(path)
    record['payload']['x'] = 5
    atomic(path, record)
    with pytest.raises(ValueError):
        adapter.checkpoint(path, 'id')


def setup_fake_inputs(tmp_path, monkeypatch):
    old, truth = tmp_path/'old', tmp_path/'truth'
    old.mkdir()
    truth.mkdir()
    text = '((01)11)'*8
    rope = Rope()
    root = rope.text(text)
    n, u = rope.nodes[root].bits, rope.nodes[root].ones
    monkeypatch.setattr(cli, 'OLD', old)
    monkeypatch.setattr(cli, 'TRUTH', truth)
    monkeypatch.setattr(cli, 'SOURCE_COUNTS', (n, u))
    monkeypatch.setattr(cli, 'SUPPORT_COUNT', 1)
    states = []
    for model in ('M_D', 'M_A'):
        for budget in adapter.BUDGETS:
            name = f'{model}_{budget//1024}KiB.bin'
            atomic(old/name, encode_state(n, [(0, n, u)], budget))
            states.append(dict(model=model, budget_bytes=budget, file=name, sha256=sha(old/name)))
    plan = [dict(window=w, cell=c, target_start=0, source_cells=[[0, 1]],
                 mass=dict(copied=1, transformed=0, literal=0, unknown=0))
            for w in range(6) for c in range(256)]
    atomic(old/'plan.json', plan)
    old_manifest = dict(stage='prepare', artifacts={p.name: sha(p) for p in old.iterdir()})
    atomic(old/'manifest.json', old_manifest)
    monkeypatch.setattr(cli, 'OLD_SHA', sha(old/'manifest.json'))
    monkeypatch.setattr(cli, 'input_metadata', lambda: (old_manifest, dict(state_info=states)))
    means = dict(records=[dict(cell=0, start=0, stop=n, ones=u)])
    atomic(truth/'source_means.json', dict(payload=means, payload_sha256=digest(means)))
    atomic(truth/'manifest.json', dict(artifacts={'source_means.json': sha(truth/'source_means.json')}))
    monkeypatch.setattr(cli, 'TRUTH_SHA', sha(truth/'manifest.json'))
    import hsi_v2_b_organisation_prediction as prediction
    monkeypatch.setattr(prediction, 'source_b23', lambda: (rope, root))
    # Test only: execute workers inline to inject a tiny source, never public HSI overrides.
    monkeypatch.setattr(cli, 'schedule', lambda function, tasks, *args: [function(t) for t in tasks])
    monkeypatch.setattr(cli, 'synthetic_checks', lambda: dict(passed=True))
    return text, rope, root


def args(stage, run, prepared=None, workers=2):
    return argparse.Namespace(stage=stage, run_dir=run, workers=workers, execute=True,
        prepared_run=prepared, prepared_manifest_sha256=sha(prepared/'manifest.json') if prepared else None)


def test_stages_end_to_end_no_truth_in_prepare_and_immutable_resume(tmp_path, monkeypatch):
    setup_fake_inputs(tmp_path, monkeypatch)
    prepared, evaluated = tmp_path/'prepared', tmp_path/'evaluated'
    truth = cli.TRUTH
    monkeypatch.setattr(cli, 'TRUTH', tmp_path/'inaccessible-truth')
    assert cli.run_stage(args('prepare', prepared)) == 'source-operation-predictions-frozen'
    before = sha(prepared/'manifest.json')
    assert len(cli.csv_rows(prepared/'source_queries.csv')) == 9
    assert len(read(prepared/'operator_paths.json')) == 48
    assert cli.run_stage(args('prepare', prepared)) == 'source-operation-predictions-frozen'
    assert sha(prepared/'manifest.json') == before
    monkeypatch.setattr(cli, 'TRUTH', truth)
    assert cli.run_stage(args('evaluate', evaluated, prepared)) == 'source-operation-state-feasibility-completed'
    summary = read(evaluated/'summary.json')
    assert summary['valid'] and summary['no_B24_prediction']
    check_manifest(prepared)
    check_manifest(evaluated)
    atomic(prepared/'supports.json', [[0, 0, 1]])
    with pytest.raises(ValueError):
        cli.run_stage(args('prepare', prepared))


def test_query_workers_equivalent_resume_and_operator_stops(tmp_path):
    payload = exact('((01)11)'*4)
    state = tmp_path/'state.bin'
    atomic(state, payload)
    common = dict(run=str(tmp_path), identity='synthetic', seconds=60, rss=2**30,
                  model='G', budget=16384, state=str(state), state_sha256=sha(state))
    query = dict(common, supports=[(0, 0, 3), (1, 2, 8)])
    assert adapter.query_worker(query) == adapter.query_worker(query)
    task = dict(common, operator='P', control=True)
    rows = adapter.operator_worker(task)
    assert rows[0]['status'] == 'support-unresolved'
    assert all(r['status'] == 'not-attempted-after-stop' for r in rows[1:])
    assert adapter.operator_worker(task) == rows


def test_production_evaluation_requires_explicit_separate_stage(tmp_path):
    with pytest.raises(ValueError, match='requires --execute'):
        arguments = args('prepare', tmp_path/'p')
        arguments.execute = False
        cli.run_stage(arguments)
    with pytest.raises(ValueError, match='requires --prepared'):
        cli.run_stage(args('evaluate', tmp_path/'e'))


def test_true_enclosure_violation_becomes_invalid(tmp_path, monkeypatch):
    setup_fake_inputs(tmp_path, monkeypatch)
    prepared = tmp_path/'prepare'
    cli.run_stage(args('prepare', prepared))
    path = cli.TRUTH/'source_means.json'
    saved = read(path)
    saved['payload']['records'][0]['ones'] -= 1
    saved['payload_sha256'] = digest(saved['payload'])
    atomic(path, saved)
    atomic(cli.TRUTH/'manifest.json', dict(artifacts={'source_means.json': sha(path)}))
    monkeypatch.setattr(cli, 'TRUTH_SHA', sha(cli.TRUTH/'manifest.json'))
    assert cli.run_stage(args('evaluate', tmp_path/'eval', prepared)) == 'implementation-invalid'


def test_resource_ceiling_and_reference_empty(tmp_path):
    from v2.predictive_growth.runtime import Budget
    with pytest.raises(RuntimeError, match='Resource ceiling'):
        Budget(tmp_path, rss_limit=1).sample()
    result = adapter.reference_worker(dict(run=str(tmp_path), seconds=60, rss=2**30,
                                          rows=[], identity='x'))
    assert result['source_builds'] == 0


def test_real_process_workers_equal_and_resume(tmp_path):
    from v2.predictive_growth.runtime import Budget, schedule
    state = tmp_path/'state.bin'
    atomic(state, exact('((01)11)'*20))
    def tasks(root):
        root.mkdir()
        return [dict(run=str(root), identity='fixture', seconds=60, rss=2**30,
                     model='G', budget=b, state=str(state), state_sha256=sha(state),
                     supports=[(j, j, j+8) for j in range(32)]) for b in adapter.BUDGETS]
    one, two = tmp_path/'one', tmp_path/'two'
    first_tasks, second_tasks = tasks(one), tasks(two)
    a = schedule(adapter.query_worker, first_tasks, 1, Budget(one, seconds=60), 'test-1')
    b = schedule(adapter.query_worker, second_tasks, 2, Budget(two, seconds=60), 'test-2')
    key = lambda result: result['budget_bytes']
    assert sorted(a, key=key) == sorted(b, key=key)
    # Interrupt one batch by removing its synthetic checkpoint; only it repeats.
    path = two/'queries/G_65536_00000.json'
    previous = sha(path)
    path.unlink()
    c = schedule(adapter.query_worker, second_tasks, 2, Budget(two, seconds=60), 'resume')
    assert sorted(a, key=key) == sorted(c, key=key)
    assert sha(path) == previous


def test_interrupted_preparation_reuses_encodings(tmp_path, monkeypatch):
    setup_fake_inputs(tmp_path, monkeypatch)
    original = adapter.query_worker
    seen = []
    def interrupted(task):
        result = original(task)
        seen.append(task['budget'])
        if len(seen) == 2:
            raise RuntimeError('synthetic interruption')
        return result
    monkeypatch.setattr(adapter, 'query_worker', interrupted)
    run = tmp_path/'prepare'
    with pytest.raises(RuntimeError, match='synthetic interruption'):
        cli.run_stage(args('prepare', run))
    before = sha(run/'states/G_65536.bin')
    import hsi_v2_b_organisation_prediction as prediction
    def forbidden():
        raise AssertionError('Completed encoder repeated')
    monkeypatch.setattr(prediction, 'source_b23', forbidden)
    monkeypatch.setattr(adapter, 'query_worker', original)
    assert cli.run_stage(args('prepare', run)) == 'source-operation-predictions-frozen'
    assert sha(run/'states/G_65536.bin') == before
    check_manifest(run)


def test_changed_code_rejects_resume(tmp_path, monkeypatch):
    setup_fake_inputs(tmp_path, monkeypatch)
    run = tmp_path/'prepare'
    cli.run_stage(args('prepare', run))
    frozen = read(run/'identity.json')
    frozen['code']['synthetic-change'] = 'bad'
    atomic(run/'identity.json', frozen)
    with pytest.raises(ValueError, match='Code/configuration changed'):
        cli.run_stage(args('prepare', run))


def test_reference_unavailability_is_not_scientific_negative(tmp_path, monkeypatch):
    setup_fake_inputs(tmp_path, monkeypatch)
    prepared, evaluated = tmp_path/'prepare', tmp_path/'evaluate'
    cli.run_stage(args('prepare', prepared))
    def unavailable(task):
        raise RuntimeError('synthetic reference unavailable')
    monkeypatch.setattr(adapter, 'reference_worker', unavailable)
    with pytest.raises(RuntimeError, match='synthetic reference unavailable'):
        cli.run_stage(args('evaluate', evaluated, prepared))
    assert read(evaluated/'reference_incomplete.json')['status'] == 'reference-incomplete'
    assert not (evaluated/'manifest.json').exists()


def test_source_imports_forbidden_in_pure_decoder(monkeypatch):
    import builtins
    payload = exact('((11))')
    old = builtins.__import__
    def guarded(name, *args, **kwargs):
        if any(token in name for token in ('historical', 'organisation_prediction', 'operation_state_adapter')):
            raise AssertionError('Source dependency imported by decoder')
        return old(name, *args, **kwargs)
    monkeypatch.setattr(builtins, '__import__', guarded)
    g = gmod.decode(payload, 4096)
    assert g.count([(0, 2, 1)]) == (2, 2)
    for _ in range(3):
        payload, _ = gmod.advance(payload, 4096, 'P', adapter.GEOMETRY)
        assert payload is not None


def test_metadata_check_accepts_windows_manifest_paths(tmp_path, monkeypatch):
    old = tmp_path/'old'
    old.mkdir()
    monkeypatch.setattr(cli, 'OLD', old)
    profile, history = tmp_path/'profile.json', tmp_path/'history.json'
    monkeypatch.setattr(cli, 'PROFILE', profile)
    monkeypatch.setattr(cli, 'HISTORY', history)
    monkeypatch.setattr(cli, 'SOURCE_COUNTS', (8, 3))
    atomic(profile, dict(profiles=dict(full=dict(start=0, stop=8, counts=[3]))))
    atomic(history, [dict(depth=23, observable=8, ones=3)])
    atomic(old/'summary.json', dict(source_depth=23, source_observable_bits=8, source_ones=3))
    source_names = ('hsi_v2_b_organisation_prediction.py', 'v2/predictive_growth/historical_rope.py',
                    'v2/predictive_growth/historical_first_pass.py',
                    'v2/predictive_growth/historical_hybrid.py', 'v2/predictive_growth/block_probe.py')
    record = dict(stage='prepare', artifacts={'summary.json': sha(old/'summary.json')},
                  code={name.replace('/', '\\'): sha(cli.REPO/name) for name in source_names},
                  inputs=dict(source_profile=sha(profile), source_history=sha(history)))
    atomic(old/'manifest.json', record)
    monkeypatch.setattr(cli, 'OLD_SHA', sha(old/'manifest.json'))
    assert cli.input_metadata()[1]['source_ones'] == 3


def test_active_clock_excludes_hibernation_from_limit_and_eta(tmp_path, monkeypatch):
    wall, active = [100.0], [10.0]
    monkeypatch.setattr(adapter.time, 'monotonic', lambda: wall[0])
    clock = adapter.ActiveBudget(tmp_path, previous=5, seconds=20,
                                 rss_limit=2**30, clock=lambda: active[0])
    clock.show('queries', 0, 4, 1, wall[0], True)
    wall[0] += 3*86400
    clock.sample()
    assert clock.elapsed == 5
    active[0] += 2
    wall[0] += 2
    clock.show('queries', 1, 4, 1, 100.0, True)
    event = read(tmp_path/'progress.json')
    assert event['elapsed_seconds'] == 7
    assert event['phase_seconds'] == 2
    assert event['eta_seconds'] == 6
    active[0] += 14
    with pytest.raises(RuntimeError, match='Active-time ceiling reached'):
        clock.sample()


def test_active_memory_error_names_the_limit(tmp_path):
    with pytest.raises(RuntimeError, match='RAM ceiling reached'):
        adapter.ActiveBudget(tmp_path, rss_limit=1).sample()


def test_windows_active_clock_is_available():
    assert 0 <= adapter.active_seconds() <= adapter.active_seconds()


def legacy_identity(expected):
    original = dict(expected, code=dict(expected['code']))
    for name, old_hash in cli.LEGACY_CLOCK_CODE.items():
        key = next(key for key in original['code'] if key.replace('\\', '/') == name)
        original['code'][key] = old_hash
    return original


def test_clock_only_migration_preserves_identity_checkpoints_and_old_runtime(tmp_path):
    expected = dict(stage='prepare', code={**{p: 'patched' for p in cli.LEGACY_CLOCK_CODE},
                                          'scientific_core.py': 'unchanged'}, setting=3)
    original = legacy_identity(expected)
    atomic(tmp_path/'identity.json', original)
    old_identity_bytes = (tmp_path/'identity.json').read_bytes()
    adapter.checkpoint(tmp_path/'query.json', digest(original), dict(lower=2, upper=4))
    checkpoint_bytes = (tmp_path/'query.json').read_bytes()
    atomic(tmp_path/'runtime.json', dict(elapsed_seconds=242555, peak_rss_bytes=200000000))
    atomic(tmp_path/'events.jsonl', b'{"elapsed_seconds":44}\n{"elapsed_seconds":54.4}\n')
    assert cli.resume_identity(tmp_path, expected) == original
    record = read(tmp_path/'clock_patch1_resume.json')
    assert record['original_runtime']['elapsed_seconds'] == 242555
    assert record['unmeasured_legacy_tail']
    assert cli.previous_active_time(tmp_path) == (54.4, 200000000)
    assert (tmp_path/'identity.json').read_bytes() == old_identity_bytes
    assert (tmp_path/'query.json').read_bytes() == checkpoint_bytes
    assert adapter.checkpoint(tmp_path/'query.json', digest(original)) == dict(lower=2, upper=4)
    atomic(tmp_path/'runtime.json', dict(elapsed_seconds=60, clock_model='system-active-time-excluding-suspend'))
    assert cli.previous_active_time(tmp_path) == (60, 0)
    atomic(tmp_path/'manifest.json', {})
    assert cli.resume_identity(tmp_path, expected) == original
    altered = dict(expected, code=dict(expected['code'], **{'scientific_core.py': 'altered'}))
    with pytest.raises(ValueError, match='Code/configuration changed'):
        cli.resume_identity(tmp_path, altered)


def test_clock_patch_preserves_completed_runs_and_rejects_later_patch_changes(tmp_path):
    expected = dict(code={p: 'patched' for p in cli.LEGACY_CLOCK_CODE}, stage='prepare')
    original = legacy_identity(expected)
    atomic(tmp_path/'identity.json', original)
    atomic(tmp_path/'manifest.json', {})
    with pytest.raises(ValueError, match='Code/configuration changed'):
        cli.resume_identity(tmp_path, expected)
    (tmp_path/'manifest.json').unlink()
    cli.resume_identity(tmp_path, expected)
    changed_again = dict(expected, code={p: 'patched-again' for p in cli.LEGACY_CLOCK_CODE})
    with pytest.raises(ValueError, match='Clock-patch resume identity differs'):
        cli.resume_identity(tmp_path, changed_again)


def test_repaired_legacy_run_finishes_and_evaluates_with_existing_states(tmp_path, monkeypatch):
    setup_fake_inputs(tmp_path, monkeypatch)
    original_query = adapter.query_worker
    def interrupted(task):
        original_query(task)
        raise RuntimeError('synthetic interruption')
    monkeypatch.setattr(adapter, 'query_worker', interrupted)
    prepared, evaluated = tmp_path/'prepare', tmp_path/'evaluate'
    with pytest.raises(RuntimeError):
        cli.run_stage(args('prepare', prepared))
    identity = legacy_identity(read(prepared/'identity.json'))
    atomic(prepared/'identity.json', identity)
    # Convert only this synthetic setup's checkpoint envelopes to legacy identity.
    for path in [*prepared.glob('encode_*.json'), *prepared.glob('queries/*.json')]:
        saved = read(path)
        saved['identity'] = digest(identity)
        atomic(path, saved)
    before = sha(prepared/'states/G_65536.bin')
    atomic(prepared/'runtime.json', dict(elapsed_seconds=242555))
    atomic(prepared/'events.jsonl', b'{"elapsed_seconds":54.4}\n')
    import hsi_v2_b_organisation_prediction as prediction
    def forbidden():
        raise AssertionError('Source encoding repeated')
    monkeypatch.setattr(prediction, 'source_b23', forbidden)
    monkeypatch.setattr(adapter, 'query_worker', original_query)
    assert cli.run_stage(args('prepare', prepared)) == 'source-operation-predictions-frozen'
    assert sha(prepared/'states/G_65536.bin') == before
    assert cli.run_stage(args('prepare', prepared)) == 'source-operation-predictions-frozen'
    # Exact reference construction is permitted only now, in the evaluation stage.
    source_text = '((01)11)'*8
    source = Rope()
    source_root = source.text(source_text)
    monkeypatch.setattr(prediction, 'source_b23', lambda: (source, source_root))
    assert cli.run_stage(args('evaluate', evaluated, prepared)) == 'source-operation-state-feasibility-completed'
