"""Synthetic-only contract, fault injection, and resumption tests."""
import ast
import copy
import csv
from fractions import Fraction
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from v2.predictive_growth import bench, fixtures, oracle, r0
from v2.predictive_growth.runtime import Budget, atomic, digest, read, schedule, sha


class R0Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.cases = {c['case_id']: c for c in fixtures.cases()}

    def tearDown(self):
        self.temp.cleanup()

    def job(self, name, directory='a'):
        task = bench.tasks(self.root/directory, [self.cases[name]], {'test': 1})[0]
        result = bench.execute_job(task)
        return task, result

    def mutate_row(self, folder, field, value):
        path = Path(folder)/'predictions.csv'
        with path.open(newline='', encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        rows[0][field] = value
        out = io.StringIO(newline='')
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
        atomic(path, out.getvalue().encode())

    def test_inventory(self):
        self.assertEqual(len(self.cases), 43)
        self.assertEqual(sum(256*len(fixtures.queries(c)) for c in self.cases.values()
                             if c['kind'] == 'exhaustive'), 661504)

    def test_known_nonidentifiability(self):
        for name, expected in [('F4-left', 0), ('F4-right', 4)]:
            case = self.cases[name]
            p = r0.Recipe(case['recipe'], 8).plan([0, 8], 0, 4)
            self.assertEqual(p.predict([4]), (Fraction(2), 0, 4))
            origins, _ = oracle.expand(case['recipe'], case['bits'])
            self.assertEqual(oracle.evaluate(case['bits'], [0, 8], origins, 0, 4)[0], expected)

    def test_all_small_queries_separate_algorithms(self):
        for ri in range(4):
            graph, size = fixtures.recipe(8, ri)
            engine = r0.Recipe(graph, 8)
            for bits in ('00000000', '11111111', '00110101', '10110000'):
                origins, _ = oracle.expand(graph, bits)
                for boundaries in fixtures.PARTITIONS:
                    counts = oracle.partition(bits, boundaries)
                    for a in range(size):
                        for b in range(a+1, size+1):
                            self.assertEqual(engine.plan(boundaries, a, b).predict(counts),
                                             oracle.evaluate(bits, boundaries, origins, a, b)[1:])

    def test_repeat_without_expansion(self):
        graph = fixtures.double(8, 'repeat')
        graph['nodes']['root']['count'] = 10**15
        engine = r0.Recipe(graph, 8)
        plan = engine.plan([0, 8], 0, engine.length)
        value = 4*10**15
        self.assertEqual(plan.predict([4]), (Fraction(value), value, value))

    def test_literal_storage_not_expanded_length(self):
        graph = {'root': 'r', 'nodes': {'x': {'op': 'literal', 'bits': '1'},
                 'r': {'op': 'repeat', 'child': 'x', 'count': 1000000}}}
        self.assertEqual(r0.Recipe(graph, 8).plan([0, 8], 0, 1000000).predict([0]),
                         (Fraction(1000000), 1000000, 1000000))

    def test_domain_rejections(self):
        for name in ('partition', 'range', 'cycle', 'literal', 'collapse'):
            task, result = self.job('F9-'+name)
            self.assertEqual(result['domain_status'], 'recipe-domain-not-derivable')
            self.assertEqual(oracle.verify_job(task['folder'])['rows'], 0)

    def test_counts_and_query_rejections(self):
        engine = r0.Recipe(fixtures.double(8), 8)
        for a, b in ((-1, 4), (2, 2), (0, 17), (False, 2)):
            with self.assertRaises(r0.DomainError):
                engine.plan([0, 8], a, b)
        plan = engine.plan([0, 8], 0, 4)
        for counts in ([9], [-1], [True], [], [4, 4]):
            with self.assertRaises(r0.DomainError):
                plan.predict(counts)

    def test_profiles_and_short_support(self):
        for name in ('F1-zero', 'F1-one', 'F2-periodic', 'F3-ramp', 'F6-phase',
                     'F7-hierarchy-0', 'F7-hierarchy-1', 'F7-hierarchy-2',
                     'F7-hierarchy-3', 'F7-hierarchy-4', 'F10-short', 'F10-duplicate'):
            task, result = self.job(name)
            self.assertEqual(oracle.verify_job(task['folder'])['status'], 'verified')
            if result['domain_status'] == 'target-support-not-derivable':
                self.assertEqual(result['prediction_status'], 'not-evaluated')
        self.assertEqual(read(self.root/'a/F10-duplicate/summary.json')['evaluation_role'], 'declared-duplicate')

    def test_point_success_does_not_imply_identification(self):
        result = r0.score([(4, 2, Fraction(2), 0, 4)], Fraction(1, 2))
        self.assertEqual(result['prediction_status'], 'within-budget')
        self.assertEqual(result['identification_status'], 'insufficient-at-budget')

    def test_tampered_weight_is_detected(self):
        task, _ = self.job('F4-left')
        self.mutate_row(task['folder'], 'pred_num', '3')
        with self.assertRaises(AssertionError):
            oracle.verify_job(task['folder'])

    def test_tampered_phase_is_detected(self):
        task, _ = self.job('F6-phase')
        self.mutate_row(task['folder'], 'start', '0')
        with self.assertRaises(AssertionError):
            oracle.verify_job(task['folder'])

    def test_omitted_repeat_is_detected(self):
        task, _ = self.job('F8-repeat')
        path = Path(task['folder'])/'case.json'
        case = read(path)
        case['recipe']['nodes']['root']['count'] = 1
        atomic(path, case)
        with self.assertRaises(AssertionError):
            oracle.verify_job(task['folder'])

    def test_out_of_range_operand_is_detected(self):
        task, _ = self.job('F8-concat')
        path = Path(task['folder'])/'case.json'
        case = read(path)
        case['recipe']['nodes']['x']['stop'] += 1
        atomic(path, case)
        with self.assertRaises(AssertionError):
            oracle.verify_job(task['folder'])

    def test_classification_mutation_is_detected(self):
        task, _ = self.job('F3-ramp')
        path = Path(task['folder'])/'summary.json'
        summary = read(path)
        summary['profile']['target_status'] = 'constant'
        atomic(path, summary)
        with self.assertRaises(AssertionError):
            oracle.verify_job(task['folder'])

    def test_interruption_and_resume(self):
        task = bench.tasks(self.root, [self.cases['F3-ramp']], {'test': 1})[0]
        with patch.object(bench, 'replace', side_effect=OSError('simulated interruption')):
            with self.assertRaises(OSError):
                bench.execute_job(task)
        self.assertFalse((Path(task['folder'])/'complete.json').exists())
        bench.execute_job(task)
        marker = Path(task['folder'])/'complete.json'
        before = (sha(marker), marker.stat().st_mtime_ns)
        bench.execute_job(task)
        self.assertEqual(before, (sha(marker), marker.stat().st_mtime_ns))
        self.assertEqual(oracle.verify_job(task['folder'])['status'], 'verified')

    def test_checkpoint_identity_and_integrity(self):
        task, _ = self.job('F4-left')
        with self.assertRaises(ValueError):
            bench.checkpoint(task['folder'], 'wrong identity')
        self.mutate_row(task['folder'], 'upper_ones', '3')
        with self.assertRaises(ValueError):
            bench.execute_job(task)

    def test_workers_do_not_change_science(self):
        cases = [self.cases[n] for n in ('F4-left', 'F6-phase', 'F8-repeat')]
        for workers in (1, 2):
            directory = self.root/f'w{workers}'
            directory.mkdir()
            tasks = bench.tasks(directory, list(reversed(cases)) if workers == 2 else cases, {'test': 1})
            schedule(bench.execute_job, tasks, workers, Budget(directory), 'worker-fixture')
        for case in cases:
            name = case['case_id']
            self.assertEqual(sha(self.root/'w1'/name/'predictions.csv'), sha(self.root/'w2'/name/'predictions.csv'))

    def test_budget_stops(self):
        with self.assertRaises(RuntimeError):
            Budget(self.root, seconds=-1).sample()
        with self.assertRaises(RuntimeError):
            Budget(self.root, rss_limit=1).sample()

    def test_oracle_has_no_executor_imports(self):
        tree = ast.parse(Path(oracle.__file__).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                self.assertNotIn(node.module, ('r0', 'bench', 'fixtures'))
        tree = ast.parse(Path(r0.__file__).read_text())
        self.assertFalse(any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                             and n.func.id == 'open' for n in ast.walk(tree)))


if __name__ == '__main__':
    unittest.main()
