import ast
from collections import Counter
import inspect
from itertools import product

import pytest

import hsi_v2_b_ordered_composition as cli
from v2.predictive_growth import ordered_composition as core
from v2.predictive_growth import ordered_composition_bench as bench
from v2.predictive_growth import ordered_composition_oracle as oracle
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.runtime import atomic, digest, read, schedule


@pytest.mark.parametrize('length', range(5))
def test_exhaustive_short_ancestry_and_all_barriers(length):
    row = bench.exhaustive(length)
    assert row['words'] == 4**length
    assert row['comparisons'] == 4**length * 2**max(0, length-1) * 4


@pytest.mark.parametrize('text', ['()', '(())', '((01)(11))', ')(((1))', '(01)(01)', '0'*4096])
def test_targeted_unbalanced_empty_and_shared(text):
    cuts = list(range(1, min(8, len(text))))
    bench.verify_word(text, cuts, (1, 2, 4, 8))


def test_deep_rank_and_low_rank_large_span():
    bench.verify_word('('*40+'1'+')'*40, [20, 40, 60], (1, 2, 4, 8, 16, 32))
    t = core.Trace()
    root = t.from_text('('+'1'*10000+')')
    event, = t.events(t.advance(root, 32), [5000])
    assert (event.rank, event.bit_stop-event.bit_start) == (1, 10000)


def test_closed_piece_commuting_zero_and_shift_alignment():
    for text, cut in [('(01)(11)', 4), ('(01)1111', 5)]:
        t = core.Trace()
        root = t.from_text(text)
        out = t.advance(root, 4)
        assert not t.events(out, [cut])
        assert not oracle.disagreement(t.units(out), oracle.run(text, 4, [cut]))


def test_ownership_structural_not_bit_coordinates():
    text = '(0)()(1)'
    t = core.Trace()
    root = t.from_text(text)
    assert t.bit_cut(root, 1, 'left') == 2
    assert t.bit_cut(root, 1, 'right') == 6
    for i in range(len(text)+1):
        assert t.prefix(root, i) == (i, sum(c in '01' for c in text[:i]))
    with pytest.raises(ValueError):
        t.bit_cut(t.prune(root, 1), 1, 'right')


def test_graph_adapter_rejects_mixed_and_preserves_occurrence_origins():
    g = graph.Graph()
    a, b = g.add(graph.RUN, (2, 0)), g.add(graph.RUN, (1, 1))
    g.root = g.cat(g.cat(a, b), g.cat(a, b))
    t = core.Trace()
    root = t.from_graph(g)
    assert t.units(root) == oracle.labelled('001001')
    g.root = g.add(graph.RUN, (2, 1))
    with pytest.raises(ValueError):
        core.Trace().from_graph(g)


def test_budget_and_explicit_expansion_fail_closed():
    with pytest.raises(RuntimeError, match='node ceiling'):
        core.Trace(node_limit=2).from_text('(01)')
    t = core.Trace()
    with pytest.raises(ValueError, match='Explicit trace'):
        t.units(t.literal('1', 2**36))
    with pytest.raises(ValueError):
        oracle.labelled('1'*200001)


def test_rank_span_bins_exact_boundaries():
    for rank in (1, 2, 3, 4, 5, 8, 9, 16, 17, 32):
        for span, bin_index in ((7, 0), (8, 1), (15, 1), (16, 2), (31, 2),
                                (32, 3), (63, 3), (64, 4), (127, 4), (128, 5)):
            assert core.token(core.Event(0, span+2, 0, span, rank, 0), 32)[1] == bin_index


def test_pair_means_against_all_instance_permutations():
    for labels, strata in [([0, 0, 1, 2], None), ([0, 0, 1, 1], [0, 1, 0, 1]),
                           ([0, 1, 2, 2, 0], [0, 0, 1, 1, 2])]:
        exact, _ = oracle.enumerated_pair_mean(labels, strata)
        expected = core.PairMean(labels, strata)
        for a, b in product(set(labels), repeat=2):
            assert expected.at(a, b) == pytest.approx(float(exact.get((a, b), 0)), abs=1e-12)


def test_micro_edges_are_not_macro_boundary_edges():
    tokens = [0]*256+[1]*256
    package = core.packages(tokens, 64)
    labels = package['labels']
    rearranged = [0, 1]*4
    assert Counter(labels) == Counter(rearranged)
    assert Counter(zip(labels, labels[1:])) != Counter(zip(rearranged, rearranged[1:]))
    assert sum(63 for _ in labels) == 504  # These invariant internal edges do not vote.


def test_rare_dictionary_and_reference_degeneracy():
    package = core.packages([0]*4+[1]*4+[2, 3], 1)
    other = core.packages(list(reversed([0]*4+[1]*4+[2, 3])), 1)
    assert package['dictionary'] == other['dictionary']
    assert package['rare_words'] == 2
    unique = core.packages(list(range(70)), 1)
    report = core.reference_report(unique, 'all-unique')
    assert 'low-recurrence' in report['flags']
    assert 'reference-immobile' in report['flags']
    assert report['score'] == 0
    empty = core.reference_report(core.packages([], 64), 'empty')
    assert empty['score'] is None
    singleton_strata = core.reference_report(package, 'singleton', list(range(10)))
    assert 'reference-immobile' in singleton_strata['flags']


def test_reference_shuffle_inventory_and_seed_domain():
    labels, strata = [0, 1, 2, 3, 4], [0, 0, 1, 1, 2]
    for seed in (1, 7, 31):
        actual = core.arrange(labels, 'test', seed, strata)
        assert Counter(actual[:2]) == Counter(labels[:2])
        assert Counter(actual[2:4]) == Counter(labels[2:4])
        assert actual[-1] == labels[-1]
    with pytest.raises(ValueError):
        core.arrange(labels, 'test', 32)
    with pytest.raises(ValueError):
        core.arrange(labels, 'test', 1, [0])


def test_planted_inventory_and_order():
    rows = [bench.planted(1, a) for a in ('grouped', 'cyclic', 'debruijn')]
    assert len({digest(r['event_inventory']) for r in rows}) == 1
    assert len({digest(r['pairs']) for r in rows}) == 3
    assert rows[2]['references']['Rq']['score'] < 0.02
    assert rows[0]['references']['Rq']['score'] > 0.7
    assert rows[1]['references']['Rq']['score'] > 0.8
    db = bench.macro_arrangement('debruijn')
    assert Counter(zip(db, db[1:]+db[:1])) == Counter(product(range(8), repeat=2))


def test_historical_phase_trim_and_overlap():
    row = bench.historical()
    assert row['cases'] == 96
    assert row['trim_support_differences'] > 0
    assert row['phase_reset_artifact_cases'] > 0
    assert row['duplicated_occurrence_cases'] > 0


def test_compressed_68_billion_bit_word_stays_compressed():
    row = bench.resources(36, 'repeated-nested')
    assert row['expanded_bits'] == 2**36
    assert row['trace_nodes'] < 1000
    assert row['explicit_expansion_stopped']


def test_oracle_has_no_executor_or_filesystem_imports():
    tree = ast.parse(inspect.getsource(oracle))
    imports = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert all(module in ('collections', 'fractions', 'itertools', 'typing') for module in imports)
    assert not any(isinstance(n, ast.Name) and n.id == 'open' for n in ast.walk(tree))


def test_resume_checkpoint_and_tamper(tmp_path):
    task = dict(path=str(tmp_path/'job.json'), identity='test-synthetic',
                case=dict(kind='exhaustive', length=1), seconds=30)
    first = cli.worker(task)
    assert cli.worker(task) == first
    assert not list(tmp_path.glob('*.partial'))
    first['payload']['comparisons'] += 1
    atomic(tmp_path/'job.json', first)
    with pytest.raises(ValueError, match='corrupt checkpoint'):
        cli.worker(task)


def test_one_and_four_workers_scientific_payloads_identical(tmp_path):
    result = []
    for workers in (1, 4):
        run = tmp_path/str(workers)
        run.mkdir()
        tasks = [dict(path=str(run/f'{n}.json'), identity='worker-equivalence',
                      case=dict(kind='exhaustive', length=n), seconds=30) for n in range(4)]
        rows = schedule(cli.worker, tasks, workers, cli.SyntheticBudget(run, seconds=60), 'equivalence')
        result.append(sorted((r['case']['length'], r['payload_sha256']) for r in rows))
    assert result[0] == result[1]


def test_cli_has_no_hsi_stage_and_requires_execute(tmp_path):
    for extra in (['--stage', 'source'], ['--stage', 'synthetic']):
        with pytest.raises(SystemExit) as exc:
            cli.main([*extra, '--run-dir', str(tmp_path/'not-created')])
        assert exc.value.code == 2
    assert not (tmp_path/'not-created').exists()


def test_sampled_resource_failures_are_explicit(tmp_path):
    budget = cli.SyntheticBudget(tmp_path, rss_limit=1)
    with pytest.raises(RuntimeError, match='Resource ceiling'):
        budget.sample()


def test_heterogeneous_bench_does_not_predict_eta_from_case_count(tmp_path, capsys):
    budget = cli.SyntheticBudget(tmp_path)
    budget.show('heterogeneous', 28, 29, 1, 0, True)
    assert read(tmp_path/'progress.json')['eta_seconds'] is None
    assert 'unequal fixture costs' in capsys.readouterr().out
    budget.show('heterogeneous', 29, 29, 0, 0, True)
    assert read(tmp_path/'progress.json')['eta_seconds'] == 0
