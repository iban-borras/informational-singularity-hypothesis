import argparse
from dataclasses import asdict
import itertools
from pathlib import Path
import re
import subprocess
import sys

import pytest

import hsi_v2_b_operation_state_quotient as cli
from v2.predictive_growth import operation_state as op
from v2.predictive_growth import operation_state_quotient as q
from v2.predictive_growth.organisation_oracle import hybrid, labelled_source
from v2.predictive_growth.runtime import atomic, check_manifest, digest, read, schedule, sha


CEILING = 65536


def exact(text):
    g = q.graph.Graph()
    tokens = {'(': g.add(q.graph.OPEN), ')': g.add(q.graph.CLOSE),
              '0': g.add(q.graph.RUN, (1, 0)), '1': g.add(q.graph.RUN, (1, 1))}
    g.root = g.join([tokens[c] for c in text])
    return g


def expand(g):
    words = {}
    for i in g.order():
        tag, data = g.nodes[i]
        if tag == q.graph.RUN:
            assert data[1] in (0, data[0])
        words[i] = ('' if tag == q.graph.EMPTY else '(' if tag == q.graph.OPEN else
                    ')' if tag == q.graph.CLOSE else str(int(data[1] > 0))*data[0]
                    if tag == q.graph.RUN else words[data[0]]+words[data[1]])
    return words[g.root]


def prune(text):
    return re.sub(r'\([01]+\)', lambda m: '1' if '0' not in m[0] else '0', text)


def direct_h(text, geometry):
    return ''.join(r[0] for r in hybrid(labelled_source(text, 'B4-independent'), *geometry))


def saved_state(run, text, model='QG'):
    payload = q.normalize(exact(text), model).encode(CEILING)
    name = f'states/{model}_0.bin'
    atomic(run/name, payload)
    return dict(q.measure(payload, model, CEILING), model=model,
                state_file=name, state_sha256=sha(run/name))


def task(run, state, model='QG', operator='P', geometry=(31, 13, 2)):
    return dict(run=str(run), initial=state, model=model, operator=operator,
                geometry=geometry, identity='synthetic-test', ceiling=CEILING,
                seconds=300, rss=2*2**30)


def test_exhaustive_words_and_four_prune_passes():
    for n in range(7):
        for letters in itertools.product('01()', repeat=n):
            text = ''.join(letters)
            g = exact(text)
            e, reduced = [q.normalize(g, m).encode(CEILING) for m in q.MODELS]
            assert expand(q.graph.decode(e, CEILING)) == text
            for _ in range(4):
                text = prune(text)
                e, reason, _ = q.advance(e, 'E', 'P', CEILING, (31, 13, 2))
                assert e is not None and not reason
                reduced, reason, _ = q.advance(reduced, 'QG', 'P', CEILING, (31, 13, 2))
                assert reduced is not None and not reason
                assert expand(q.graph.decode(e, CEILING)) == text
                assert q.measure(reduced, 'QG', CEILING)['summary'] == asdict(op.summarize_text(text))


def test_distinct_mixed_words_are_not_aliased():
    g = exact('01')
    first = g.root
    a, b = g.nodes[first][1]
    second = g.cat(b, a)
    g.root = g.join([first, g.add(q.graph.OPEN), second, g.add(q.graph.CLOSE)])
    assert expand(g) == '01(10)'
    g = q.normalize(g, 'QG')
    selected = [(0, 1, 1), (3, 4, 1)]
    assert q.count(g, selected) == g.count(selected) == (0, 2)
    mixed = [i for i in g.order() if g.nodes[i] == (q.graph.RUN, (2, 1))]
    assert len(mixed) == 2
    # The false alias would exclude the real word's selected count of zero.
    bad = q.graph.Graph()
    run = bad.add(q.graph.RUN, (2, 1))
    bad.root = bad.join([run, bad.add(q.graph.OPEN), run, bad.add(q.graph.CLOSE)])
    assert q.count(bad, selected) == (1, 1)


def test_certified_copy_alias_is_preserved():
    g = exact('01')
    g.root = g.cat(g.root, g.root)
    reduced = q.normalize(g, 'QG')
    # Collapsing the whole binary parent can forget its internal copy relation.
    assert q.count(reduced, [(0, 1, 1), (3, 4, 1)]) == (0, 2)
    assert q.count(reduced, [(0, 1, 2), (2, 3, 1)]) == (0, 3)
    assert len([i for i in reduced.order() if reduced.nodes[i] == (q.graph.RUN, (4, 2))]) == 1
    # A structural delimiter retains the two occurrences of the same variable.
    g = exact('01')
    a = g.root
    g.root = g.join([a, g.add(q.graph.OPEN), a, g.add(q.graph.CLOSE)])
    reduced = q.normalize(g, 'QG')
    assert q.count(reduced, [(0, 1, 1), (3, 4, 1)]) == (1, 1)


def test_dropped_cross_variable_relations_are_only_relaxations():
    g = exact('01')
    a = g.root
    b = g.cat(a, g.cat(g.add(q.graph.RUN, (1, 1)), g.add(q.graph.RUN, (1, 0))))
    g.root = g.join([g.add(q.graph.OPEN), b, g.add(q.graph.CLOSE),
                     g.add(q.graph.OPEN), a, g.add(q.graph.CLOSE)])
    truth = ''.join(c for c in expand(g) if c in '01')
    reduced = q.normalize(g, 'QG')
    again = q.normalize(reduced, 'QG')
    assert again.encode(CEILING) == reduced.encode(CEILING)
    for start in range(len(truth)+1):
        for stop in range(start, len(truth)+1):
            lo, hi = q.count(reduced, [(start, stop, 1)])
            assert lo <= truth[start:stop].count('1') <= hi


def test_sparse_counter_matches_existing_kernel_and_literal_class():
    for n in range(9):
        for u in range(n+1):
            if not n:
                g = exact('')
            else:
                g = q.graph.Graph()
                a = g.add(q.graph.RUN, (n, u))
                g.root = g.cat(a, a)
            words = [''.join(map(str, b))*2 for b in itertools.product((0, 1), repeat=n)
                     if sum(b) == u] if n else ['']
            selectors = [[(0, n, 1)], [(0, min(1, n), 2), (n, min(n+1, 2*n), 1)],
                         [(0, n//2, 1), (n//3, 2*n, 2)], [(0, 2*n, 1)]]
            for selected in selectors:
                values = [sum(word[a:b].count('1')*w for a, b, w in selected) for word in words]
                expected = min(values), max(values)
                assert q.count(g, selected) == g.count(selected) == expected
                assert q.count(g, iter(selected)) == expected


@pytest.mark.parametrize('word', ['0011', '0101', '((01)11)'*8, ')(000)(111)((10))('*8, ''])
def test_all_source_query_intervals_cover_literal_truth(word):
    g = q.normalize(exact(word), 'QG')
    bits = ''.join(c for c in word if c in '01')
    for a in range(len(bits)+1):
        for b in range(a, len(bits)+1):
            selected = [(a, b, 1)]
            lo, hi = q.count(g, selected)
            assert (lo, hi) == g.count(selected)
            assert lo <= bits[a:b].count('1') <= hi


def test_ambiguity_is_not_a_full_word_claim():
    for text in ('0011', '0101'):
        payload = q.normalize(exact(text), 'QG').encode(CEILING)
        info = q.measure(payload, 'QG', CEILING)
        assert info['information_loss_certified']
        assert info['ambiguity_witness']['assignments'] == [[[0, 2], [1, 2]], [[1, 2], [0, 2]]]
        assert q.count(q.graph.decode(payload, CEILING), [(0, 2, 1)]) == (0, 2)
    assert q.normalize(exact('0011'), 'QG').encode(CEILING) == q.normalize(exact('0101'), 'QG').encode(CEILING)
    assert not q.measure(q.normalize(exact('(111)000'), 'QG').encode(CEILING), 'QG', CEILING)['information_loss_certified']


@pytest.mark.parametrize('model', ['E', 'QG'])
def test_no_opaque_skeleton_and_no_lossless_rescue(model):
    g = q.graph.Graph()
    g.root = g.add(q.graph.OPAQUE, op.summarize_text('((01))'))
    with pytest.raises(ValueError, match='skeleton'):
        q.normalize(g, model)
    mixed = q.normalize(exact('01'), 'QG')
    with pytest.raises(ValueError, match='recover'):
        q.normalize(mixed, 'E')


@pytest.mark.parametrize('geometry', [(20, 8, 4), (41, 13, 5), (63, 21, 3)])
def test_H_obstruction_is_honest(geometry):
    outer, m, k = geometry
    make = lambda r: '0'*(m-k)+'('+'0'*(k-2)+')'+r
    words = [make('0'*(k-1)+'1'), make('0'*(k-2)+'10')]
    qstates = [q.normalize(exact(w), 'QG').encode(CEILING) for w in words]
    assert qstates[0] == qstates[1]
    for word, state in zip(words, qstates):
        out, reason, detail = q.advance(state, 'QG', 'H', CEILING, geometry)
        assert out is None and reason == q.UNRESOLVED
        assert detail['method'] == 'sub' and detail['coordinates'] == 'local-structural-characters'
        assert detail['missing_information'] == 'ordered structural slice'
        e = q.normalize(exact(word), 'E').encode(CEILING)
        out, reason, _ = q.advance(e, 'E', 'H', CEILING, geometry)
        assert out is not None and not reason
        assert expand(q.graph.decode(out, CEILING)) == direct_h(word, geometry)
    assert direct_h(words[0], geometry).count('1') == 1
    assert direct_h(words[1], geometry).count('1') == 0


def test_fixed_historical_geometry_counterexample_without_expansion():
    m, k = 500_000_000, 10_000
    states = []
    for last in (1, 0):
        g = q.graph.Graph()
        bits = [g.add(q.graph.RUN, (k-1, 0)), g.add(q.graph.RUN, (1, 1))] if last else [
            g.add(q.graph.RUN, (k-2, 0)), g.add(q.graph.RUN, (1, 1)), g.add(q.graph.RUN, (1, 0))]
        g.root = g.join([g.add(q.graph.RUN, (m-k, 0)), g.add(q.graph.OPEN),
            g.add(q.graph.RUN, (k-2, 0)), g.add(q.graph.CLOSE), g.join(bits)])
        states.append(q.normalize(g, 'QG').encode(CEILING))
        exact_state = q.normalize(g, 'E').encode(CEILING)
        result, reason, _ = q.advance(exact_state, 'E', 'H', CEILING, cli.b3.adapter.GEOMETRY)
        assert result is not None and not reason
        assert q.measure(result, 'E', CEILING)['summary']['ones'] == last
    assert states[0] == states[1]
    result, reason, _ = q.advance(states[0], 'QG', 'H', CEILING, cli.b3.adapter.GEOMETRY)
    assert result is None and reason == q.UNRESOLVED


def test_large_counts_codec_and_sparse_queries():
    g = q.graph.Graph()
    n = 2**34+7
    g.root = g.add(q.graph.RUN, (n, n-3))
    payload = q.normalize(g, 'QG').encode(CEILING)
    parsed = q.graph.decode(payload, CEILING)
    assert parsed.summaries[parsed.root].bits == n
    assert q.count(parsed, [(n-5, n, 1)]) == (2, 5)
    assert q.count(parsed, [(0, n, 1)]) == (n-3, n-3)


def test_normalization_occurs_before_retained_codec_limit(monkeypatch):
    payload = q.normalize(exact('(01)'), 'QG').encode(CEILING)
    real_size = q.cost.code_size
    monkeypatch.setattr(q.cost, 'code_size', lambda g: CEILING+1)
    result, reason, detail = q.advance(payload, 'QG', 'P', CEILING, (31, 13, 2))
    assert result is None and reason == q.LIMITED and detail['required_bytes'] == CEILING+1
    monkeypatch.setattr(q.cost, 'code_size', real_size)
    result, reason, _ = q.advance(payload, 'QG', 'P', CEILING, (31, 13, 2))
    assert result is not None and not reason


def test_recursive_path_resume_and_corruption(tmp_path):
    state = saved_state(tmp_path, '((01)11)'*8)
    config = task(tmp_path, state)
    rows = q.path_worker(config)
    assert all(r['status'] == q.AVAILABLE for r in rows)
    assert q.path_worker(config) == rows
    altered = tmp_path/rows[1]['state_file']
    altered.write_bytes(altered.read_bytes()+b'bad')
    with pytest.raises(ValueError, match='identity'):
        q.path_worker(config)


def test_H_stop_and_skipped_horizons(tmp_path):
    state = saved_state(tmp_path, '0000(00)0011')
    rows = q.path_worker(task(tmp_path, state, operator='H', geometry=(20, 8, 4)))
    assert rows[0]['status'] == q.UNRESOLVED
    assert all(r['status'] == q.SKIPPED and r['actual_bytes'] is None for r in rows[1:])
    assert q.path_worker(task(tmp_path, state, operator='H', geometry=(20, 8, 4))) == rows


def test_partial_interruption_resumes_completed_steps(tmp_path, monkeypatch):
    state = saved_state(tmp_path, '((01)11)'*8)
    config = task(tmp_path, state)
    advance, calls = q.advance, []
    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError('synthetic interruption')
        return advance(*args, **kwargs)
    monkeypatch.setattr(q, 'advance', interrupt)
    with pytest.raises(RuntimeError, match='interruption'):
        q.path_worker(config)
    first = tmp_path/'paths/QG_P/state_1.bin'
    stamp = first.stat().st_mtime_ns
    monkeypatch.setattr(q, 'advance', advance)
    rows = q.path_worker(config)
    assert first.stat().st_mtime_ns == stamp and len(rows) == 4


def test_state_update_is_source_disconnected(tmp_path, monkeypatch):
    state = saved_state(tmp_path, '((01)11)'*8)
    monkeypatch.setattr(cli, 'source_input', lambda: pytest.fail('source opened by update'))
    monkeypatch.setattr(cli, 'references', lambda *_: pytest.fail('answers opened by update'))
    import hsi_v2_b_organisation_prediction as historical
    monkeypatch.setattr(historical, 'source_b23', lambda: pytest.fail('source reconstructed'))
    assert len(q.path_worker(task(tmp_path, state))) == 4


def synthetic_inputs(tmp_path, monkeypatch):
    word = '0000(00)0011'
    g = exact(word)
    source, panel, truth, refs = [tmp_path/name for name in ('source', 'panel', 'truth', 'b3')]
    def manifest(root, artifacts, **values):
        atomic(root/'manifest.json', dict(artifacts={name: sha(root/name) for name in artifacts}, **values))
        return sha(root/'manifest.json')
    payload = g.encode(CEILING)
    atomic(source/'states/G_exact.bin', payload)
    source_sha = manifest(source, ['states/G_exact.bin'], stage='prepare',
        outcome='source-cost-resolution-predictions-frozen', specification_sha256=cli.b3.parent.SPEC_SHA,
        execution_code=cli.b3.code_identity(cli.b3.parent.CODE))
    bits = ''.join(c for c in word if c in '01')
    supports = [[0, 0, len(bits)]]
    atomic(panel/'supports.json', supports)
    panel_sha = manifest(panel, ['supports.json'])
    records = [dict(cell=0, start=0, stop=len(bits), ones=bits.count('1'))]
    values = dict(records=records)
    atomic(truth/'source_means.json', dict(payload=values, payload_sha256=digest(values)))
    truth_sha = manifest(truth, ['source_means.json'])
    rows, costs = [], []
    for operator in ('P', 'H'):
        current = word
        costs.append(dict(operator=operator, step=0, description_bytes=len(payload)))
        for h in range(1, 5):
            current = prune(current) if operator == 'P' else direct_h(current, (20, 8, 4))
            rows.append(dict(operator=operator, step=h, summary=asdict(op.summarize_text(current))))
            costs.append(dict(operator=operator, step=h, description_bytes=len(exact(current).encode(CEILING))))
    atomic(refs/'operator_reference.json', dict(reference=dict(rows=rows)))
    cli.b3.parent.b2.write_csv(refs/'cost_trajectory.csv', costs)
    refs_sha = manifest(refs, ['operator_reference.json', 'cost_trajectory.csv'], stage='evaluate',
        outcome='descriptive-sequential-description-cost-completed')
    for name, value in dict(SOURCE=source, SOURCE_SHA=source_sha, INITIAL_SHA=sha(source/'states/G_exact.bin'),
        PANEL=panel, PANEL_SHA=panel_sha, TRUTH=truth, TRUTH_SHA=truth_sha, B3_RESULTS=refs,
        B3_SHA=refs_sha, SUPPORT_COUNT=1, SOURCE_COUNTS=(len(bits), bits.count('1'))).items():
        monkeypatch.setattr(cli, name, value)
    monkeypatch.setattr(cli.b3.adapter, 'GEOMETRY', (20, 8, 4))
    return word


def args(stage, run, workers=1, prepared=None, manifest=None):
    return argparse.Namespace(stage=stage, run_dir=run, workers=workers, execute=True,
                              prepared_run=prepared, prepared_manifest_sha256=manifest)


def test_cli_separate_prepare_evaluate_and_no_answers_in_prepare(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    prepared = tmp_path/'prepared'
    refs = cli.references
    monkeypatch.setattr(cli, 'references', lambda *_: pytest.fail('answers read before freeze'))
    assert cli.run_stage(args('prepare', prepared)) == cli.FROZEN
    assert cli.run_stage(args('prepare', prepared, workers=4)) == cli.FROZEN
    check_manifest(prepared)
    monkeypatch.setattr(cli, 'references', refs)
    outcome = cli.run_stage(args('evaluate', tmp_path/'evaluated', prepared=prepared,
        manifest=sha(prepared/'manifest.json')))
    assert outcome == 'descriptive-prune-quotient-capabilities-completed'
    result = read(tmp_path/'evaluated/summary.json')
    assert result['valid'] and result['unresolved_H_steps'] == 1
    assert result['no_superstructure_claim'] and result['h0_local_panel_only']
    assert check_manifest(tmp_path/'evaluated')['outcome'] == outcome
    with pytest.raises(ValueError, match='separate'):
        cli.run_stage(args('evaluate', prepared, prepared=prepared, manifest=sha(prepared/'manifest.json')))


def test_references_and_code_change_are_not_silently_accepted(tmp_path, monkeypatch):
    synthetic_inputs(tmp_path, monkeypatch)
    run = tmp_path/'prepared'
    cli.run_stage(args('prepare', run))
    manifest = sha(run/'manifest.json')
    atomic(run/'source_queries.json', [])
    with pytest.raises(ValueError, match='integrity'):
        cli.run_stage(args('evaluate', tmp_path/'evaluate', prepared=run, manifest=manifest))
    monkeypatch.setattr(cli, 'CODE', [])
    with pytest.raises(ValueError, match='Code/configuration'):
        cli.run_stage(args('prepare', run))


def test_process_count_equivalence(tmp_path):
    outputs = []
    for workers in (1, 4):
        run = tmp_path/str(workers)
        state = saved_state(run, '((01)11)'*4)
        configs = [task(run, state, operator=p) for p in ('P', 'H')]
        clock = cli.b3.RunBudget(run, seconds=300, rss_limit=2*2**30)
        result = schedule(q.path_worker, configs, workers, clock, 'synthetic process equivalence')
        outputs.append(sorted((r['operator'], r['step'], r['status'], r['state_sha256'],
                                r['summary']) for path in result for r in path))
    assert outputs[0] == outputs[1]


def test_fixture_command_outside_project(tmp_path):
    result = subprocess.run([sys.executable, str(Path(cli.__file__).resolve()), '--stage', 'fixtures',
        '--run-dir', str(tmp_path/'outside'), '--workers', '4', '--execute'],
        cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout+result.stderr
    assert check_manifest(tmp_path/'outside')['outcome'] == 'synthetic-prune-quotient-checks-passed'
