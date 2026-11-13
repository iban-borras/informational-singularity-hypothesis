import itertools
import json
import random
import re

import pytest

from v2.predictive_growth import operation_state as op
from v2.predictive_growth.organisation_oracle import hybrid, labelled_source
from v2.predictive_growth import operation_state_bench as bench
import hsi_v2_b_operation_state_bench as cli
from v2.predictive_growth.runtime import check_manifest, sha


def direct(text):
    return re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', text)


def independent_summary(text):
    depths, depth = [0], 0
    for ch in text:
        depth += (ch == '(') - (ch == ')')
        depths.append(depth)
    parens = [c for c in text if c in '()']
    head = re.match('[01]*', text)[0]
    tail = re.search('[01]*$', text)[0]
    return op.Summary(len(text), sum(c in '01' for c in text), text.count('1'),
                      depth, min(depths), max(depths), len(head), head.count('1'),
                      len(tail), tail.count('1'), parens[0] if parens else '',
                      parens[-1] if parens else '')


def words(n):
    for length in range(n + 1):
        yield from map(''.join, itertools.product('01()', repeat=length))


def test_exhaustive_summaries_joins_and_three_simultaneous_passes():
    for text in words(5):
        truth = independent_summary(text)
        assert op.summarize_text(text) == truth
        for cut in range(len(text) + 1):
            assert op.join(independent_summary(text[:cut]), independent_summary(text[cut:])) == truth
        state = op.from_text(text, depth=8)
        assert op.decode(op.encode(state), 256 * 1024) == state
        for _ in range(3):
            advanced = op.prune(state)
            assert advanced.state is not None
            text = direct(text)
            state = advanced.state
            assert op.summary(state) == independent_summary(text)


@pytest.mark.parametrize('text', ('((00)11)', '((01)01)', '(01)', '(()())', ')(0011)(',
                                  '(((11)(00))1)', '', '0', '111'))
def test_each_exact_partial_result_matches_oracle(text):
    original = text
    for kind, depth in (('D', -1), ('J', -1), *(('L', x) for x in range(5))):
        text = original
        state = op.from_text(text, kind, depth)
        assert op.counts(state) == (sum(x in '01' for x in text), text.count('1'))
        for _ in range(4):
            result = op.prune(state)
            if result.state is None:
                assert result.reason
                break
            state, text_next = result.state, direct(text)
            assert op.summary(state) == independent_summary(text_next)
            text = text_next


def test_registered_nonclosure_witnesses_and_mixed_slice():
    for kind, left, right, passes in (
            ('D', '(00)1', '0(01)', 1),
            ('J', '((00)11)', '((01)01)', 1),
            ('J', '((00)(11))', '(00)((11))', 2)):
        assert op.encode(op.from_text(left, kind)) == op.encode(op.from_text(right, kind))
        a, b = left, right
        for _ in range(passes):
            a, b = direct(a), direct(b)
        assert independent_summary(a) != independent_summary(b)
    for depth in (0, 1, 2, 4, 8):
        a, b = op.from_text('01', depth=depth), op.from_text('10', depth=depth)
        assert op.encode(a) == op.encode(b)
        assert op.slice_chars(a, 0, 1).status == 'unresolved'
    assert op.prune(op.from_text('((00)11)', 'J')).status == 'unresolved'


def test_cut_depth_distinguishes_J_witness_without_same_pass_recursion():
    a, b = (op.from_text(x, depth=1) for x in ('((00)11)', '((01)01)'))
    assert op.encode(a) != op.encode(b)
    for text in ('((00)11)', '((01)01)', '((111))'):
        state = op.from_text(text, depth=1)
        result = op.prune(state)
        if result.state is not None:
            assert op.summary(result.state) == independent_summary(direct(text))
    state = op.from_text('((11))', depth=1)
    assert op.summary(op.prune(state).state) == independent_summary('(1)')


def test_serialized_decoder_has_no_encoder_or_oracle_dependency(monkeypatch):
    payload = op.encode(op.from_text('((01)11)', depth=8))
    def forbidden(*args, **kwargs):
        raise AssertionError('Decoder accessed source encoder')
    monkeypatch.setattr(op, 'from_text', forbidden)
    monkeypatch.setattr(op, 'summarize_text', forbidden)
    state = op.decode(payload, len(payload))
    state = op.prune(state).state
    assert op.counts(state) == (3, 2)
    assert op.counts(op.prune(state).state) == (1, 0)


def test_all_exact_slices_and_last_zero_on_short_words():
    for text in words(4):
        state = op.from_text(text, depth=8)
        depths, level = [0], 0
        for ch in text:
            level += (ch == '(') - (ch == ')')
            depths.append(level)
        assert op.last_zero(state) == (True, max(i for i, d in enumerate(depths) if d == 0))
        for a in range(len(text) + 1):
            for b in range(a, len(text) + 1):
                result = op.slice_chars(state, a, b)
                if result.state is not None:
                    assert op.summary(result.state) == independent_summary(text[a:b])


def test_historical_dispatch_exact_results_and_honest_unresolved():
    resolved = unresolved = 0
    for text in words(4):
        for settings in ((3, 2, 1), (4, 3, 1), (100, 100, 1)):
            state = op.from_text(text, depth=8)
            result = op.hybrid(state, *settings)
            if result.state is None:
                unresolved += 1
            else:
                resolved += 1
                expected = ''.join(x[0] for x in hybrid(labelled_source(text, 'fixture'), *settings))
                assert op.summary(result.state) == independent_summary(expected)
    assert resolved and unresolved
    assert op.hybrid(op.from_text('010101'), 100, 4, 1).status == 'unresolved'


def test_byte_budget_and_malformed_records():
    payload = op.encode(op.from_text('((01)11)', depth=4))
    with pytest.raises(ValueError, match='budget'):
        op.decode(payload, len(payload) - 1)
    assert op.decode(payload, len(payload)) == op.from_text('((01)11)', depth=4)
    for bad in (payload[:-1], payload + b'x', b'', b'wrongmagic' + payload[10:],
                op.HEADER.pack(op.MAGIC, 2, 0, 1) + b'\xff'):
        with pytest.raises(ValueError):
            op.decode(bad, 1024)
    for bad in (lambda: op.Run(0, 0), lambda: op.Run(2, 3),
                lambda: op.Summary(chars=2, bits=3), lambda: op.from_text('(x)'),
                lambda: op.from_text('0', depth=-1),
                lambda: op.State('L', 0, (op.Run(1, 0), op.Run(1, 1)))):
        with pytest.raises(ValueError):
            bad()
    big = op.State('L', 0, (op.Run(2**40, 2**39),))
    assert op.decode(op.encode(big), 1024) == big


def test_concat_counts_and_summary_and_mismatched_family():
    for kind, depth in (('D', -1), ('J', -1), ('L', 1)):
        a, b = op.from_text('(001', kind, depth), op.from_text('1)0', kind, depth)
        result = op.concat(a, b)
        assert op.counts(result) == (5, 2)
        if kind != 'D':
            assert op.summary(result) == independent_summary('(0011)0')
    with pytest.raises(ValueError):
        op.concat(op.from_text('0', 'D'), op.from_text('0', 'J'))


def test_random_partial_frontiers_never_claim_a_false_exact_answer():
    rng = random.Random(20260929)
    for _ in range(300):
        text = ''.join(rng.choice('01()') for _ in range(rng.randrange(1, 80)))
        state = op.from_text(text, depth=rng.randrange(5))
        result = op.prune(op.decode(op.encode(state), 262144))
        if result.state is not None:
            assert op.summary(result.state) == independent_summary(direct(text))
        a, b = sorted(rng.choices(range(len(text) + 1), k=2))
        result = op.slice_chars(state, a, b)
        if result.state is not None:
            assert op.summary(result.state) == independent_summary(text[a:b])
        result = op.hybrid(state, 23, 11, 3)
        if result.state is not None:
            expected = ''.join(x[0] for x in hybrid(labelled_source(text, 'random-fixture'), 23, 11, 3))
            assert op.summary(result.state) == independent_summary(expected)


def test_fixed_bench_witnesses_and_budget_matrix():
    witnesses = bench.collision_witnesses()
    assert witnesses['count'] == 8
    assert witnesses['L1_resolves_named_J_witness']
    assert not witnesses['general_B_orbit_closure_proved']
    assert len(bench.cases()) == 36
    result, blobs = bench.run_case(dict(name='test', template='((00)11)', repeats=1))
    assert len(blobs) == 7 and len(result['rows']) == 21
    report = bench.summarize([result], witnesses)
    assert report['HSI_reads'] == 0 and not report['HSI_prediction_claim']
    assert len(report['capability_matrix']) == 21
    # An oversized state must never be decoded as though it fit the lower ceiling.
    result, blobs = bench.run_case(dict(name='budget', template='((01)11)', repeats=2048))
    assert any(not r['fits'] and r['status'] == 'budget-exceeded' for r in result['rows'])


def test_cli_checkpoint_interruption_resume_immutability_and_tamper(tmp_path, monkeypatch, capsys):
    run = tmp_path / 'bench'
    work = [dict(name='case1', template='(01)', repeats=1),
            dict(name='case2', template='((11))', repeats=1)]
    monkeypatch.setattr(cli, 'cases', lambda: work)
    original = cli.run_case

    def interrupt(case):
        if case['name'] == 'case2':
            raise KeyboardInterrupt('fixture interruption')
        return original(case)

    monkeypatch.setattr(cli, 'run_case', interrupt)
    with pytest.raises(KeyboardInterrupt):
        cli.execute(run)
    assert json.loads((run / 'progress.json').read_text())['status'] == 'stopped'
    assert (run / 'checkpoints/case1.json').exists()
    assert not (run / 'manifest.json').exists()

    def resume(case):
        assert case['name'] == 'case2', 'Completed case repeated'
        return original(case)

    monkeypatch.setattr(cli, 'run_case', resume)
    cli.execute(run)
    manifest = check_manifest(run)
    assert manifest['resumed_cases'] == 1
    assert json.loads((run / 'progress.json').read_text())['status'] == 'completed'
    checksum = sha(run / 'manifest.json')
    cli.execute(run)
    assert sha(run / 'manifest.json') == checksum
    (run / 'summary.json').write_text('{}')
    with pytest.raises(ValueError, match='integrity'):
        cli.execute(run)
    console = capsys.readouterr().out
    assert 'synthetic ONLY' in console and 'Resume:' in console and 'ETA' in console
    assert '[stopped] Preserve' in console and '[completed]' in console


def test_cli_dry_run_and_no_HSI_source_argument(tmp_path, monkeypatch, capsys):
    run = tmp_path / 'not-created'
    monkeypatch.setattr(cli.sys, 'argv', ['bench', '--run-dir', str(run)])
    assert cli.main() == 0 and not run.exists()
    assert 'No HSI inputs' in capsys.readouterr().out
    monkeypatch.setattr(cli.sys, 'argv', ['bench', '--run-dir', str(run), '--source', 'B24'])
    with pytest.raises(SystemExit):
        cli.main()
