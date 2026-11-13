"""B23 size/resolution diagnostic: unchanged B2 codec and BFS allocation."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
from statistics import mean, median
import sys
import time

import hsi_v2_b_operation_state_adapter as b2
from v2.predictive_growth import operation_state_adapter as adapter
from v2.predictive_growth import operation_state_cost as cost
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.runtime import atomic, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B_Operation_State_Information_Cost_Diagnostic_v0.1.md'
SPEC_SHA = '14B1C7C4707A4606881D3667E9FDF416984A65CB9909EEE86519769ED631D4A6'
B2 = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\organisation_closure\B2_prepare_20260930')
B2_SHA = '0A9D48F112632A267570DFB470019AE3153F78B8D7322B018DFDE90598ECDA28'
CODE = [Path(__file__), REPO/'v2/predictive_growth/operation_state_cost.py', *b2.CODE]
SOURCE_COUNTS = b2.SOURCE_COUNTS
SUPPORT_COUNT = b2.SUPPORT_COUNT
SECONDS, RSS_LIMIT = b2.SECONDS, b2.RSS_LIMIT


def code_identity(paths=CODE):
    return {p.relative_to(REPO).as_posix(): sha(p) for p in paths}


def inherited_inputs():
    if sha(B2/'manifest.json') != B2_SHA:
        raise ValueError('B2 preparation identity differs')
    manifest = check_manifest(B2)
    recorded = {k.replace('\\', '/'): v for k, v in manifest['execution_code'].items()}
    if (manifest['stage'], manifest['outcome']) != ('prepare', 'source-operation-predictions-frozen'):
        raise ValueError('Expected completed B2 preparation')
    if recorded != code_identity(b2.CODE):
        raise ValueError('Unchanged B2 implementation no longer matches its preparation')
    b2.input_metadata()
    return manifest


def task_base(run, identity, clock):
    return dict(run=str(run), identity=digest(identity), source_counts=list(SOURCE_COUNTS),
                geometry=list(adapter.GEOMETRY), seconds=max(1, SECONDS-clock.elapsed), rss=RSS_LIMIT)


def prepare(run, identity, clock, workers):
    inherited = inherited_inputs()
    base = task_base(run, identity, clock)
    old_inventory = read(b2.artifact(B2, inherited, 'state_inventory.json'))
    inventory = []
    for budget in adapter.BUDGETS:
        entry = next(r for r in old_inventory if r['model'] == 'G' and r['budget_bytes'] == budget)
        key = f'G_{budget}'
        original = b2.artifact(B2, inherited, f'states/{key}.bin')
        if sha(original) != entry['sha256']:
            raise ValueError('Inherited G state digest differs')
        destination = run/f'states/{key}.bin'
        if destination.exists() and sha(destination) != entry['sha256']:
            raise ValueError('Inherited state copy changed')
        if not destination.exists():
            atomic(destination, original.read_bytes())
        inventory.append(dict(entry, model=key, available=True, inherited=True, file=f'states/{key}.bin'))
    # Query supports and reference answers are not loaded by the encoder worker.
    schedule(cost.encode_worker, [base], 1, clock, 'source-only exact cost and fixed ladder')
    for key in ['G_exact', *(f'G_{b}' for b in cost.LADDER)]:
        entry = adapter.checkpoint(run/f'encoding/{key}.json', digest(identity))
        if entry is None:
            raise ValueError('Incomplete source encoding')
        inventory.append(entry)
    available = [r for r in inventory if r['available']]
    for entry in available:
        path = run/entry['file']
        if sha(path) != entry['sha256']:
            raise ValueError('Encoding checkpoint bytes changed')
        decoded = graph.decode(path.read_bytes(), entry['budget_bytes'])
        measured = graph.inventory(decoded, entry['budget_bytes'])
        if digest(measured) != digest({k: entry[k] for k in measured}):
            raise ValueError('Encoding checkpoint accounting differs')
        if (decoded.summaries[decoded.root].bits, decoded.summaries[decoded.root].ones) != SOURCE_COUNTS:
            raise ValueError('Encoding source counts differ')
        if entry.get('trace_file') and sha(run/entry['trace_file']) != entry['trace_sha256']:
            raise ValueError('Allocation trace changed')
    atomic(run/'state_inventory.json', inventory)
    # Source-only encodings are now fixed, and the encoder process has terminated.
    supports = read(b2.artifact(B2, inherited, 'supports.json'))
    if (len(supports) != SUPPORT_COUNT or len({r[0] for r in supports}) != SUPPORT_COUNT or
            supports != sorted(supports) or any(
                type(i) is not int or (a, b) != (i*adapter.CELL_BITS,
                    min((i+1)*adapter.CELL_BITS, SOURCE_COUNTS[0])) or not 0 <= a < b <= SOURCE_COUNTS[0]
                for i, a, b in supports)):
        raise ValueError('Inherited source query panel differs')
    atomic(run/'supports.json', supports)
    old_rows = b2.csv_rows(b2.artifact(B2, inherited, 'source_queries.csv'))
    panels = {}
    for budget in adapter.BUDGETS:
        key = f'G_{budget}'
        panel = [dict(model=key, budget_bytes=budget, **{
            k: int(r[k]) for k in ('source_cell', 'start_bit', 'stop_bit', 'lower_ones', 'upper_ones')})
            for r in old_rows if r['model'] == 'G' and int(r['budget_bytes']) == budget]
        validate_panel(panel, supports)
        panels[key] = panel
    by_sha, reuse, tasks = {}, {}, []
    for entry in available:
        key, state_sha = entry['model'], entry['sha256']
        if state_sha in by_sha:
            reuse[key] = by_sha[state_sha]
            continue
        by_sha[state_sha] = key
        if key not in panels:
            tasks.append(dict(task_base(run, identity, clock), model=key,
                budget=entry['budget_bytes'], state=str(run/entry['file']), state_sha256=state_sha,
                lossless=entry['representation'] == 'lossless-by-construction', supports=supports))
    if tasks:
        for answer in schedule(cost.query_worker, tasks, workers, clock, 'source query panels'):
            validate_panel(answer['rows'], supports)
            panels[answer['model']] = answer['rows']
    rows = []
    for entry in available:
        key = entry['model']
        original = panels[reuse.get(key, key)]
        rows.extend(dict(r, model=key, budget_bytes=entry['budget_bytes']) for r in original)
    b2.write_csv(run/'source_queries.csv', rows)
    atomic(run/'query_reuse.json', dict(aliases=reuse, inherited_panels=list(adapter.BUDGETS),
                                      duplicate_payloads_are_not_independent_evidence=True))
    tasks = [dict(task_base(run, identity, clock), model=r['model'], budget=r['budget_bytes'],
                  state=str(run/r['file']), state_sha256=r['sha256'], operator=operator)
             for r in available for operator in ('P', 'H')]
    paths = sorted(schedule(cost.operator_worker, tasks, workers, clock, 'first P/H operations'),
                   key=lambda r: (r['model'], r['operator']))
    atomic(run/'operator_paths.json', paths)
    atomic(run/'summary.json', dict(outcome='source-cost-resolution-predictions-frozen',
        source_depth=23, models=len(available), query_rows=len(rows), operator_slots=len(paths),
        exact_source_available_to_decoders=False, reference_answers_read=False,
        allocation='unchanged-source-only-BFS-left-first', retrospective=True))
    return 'source-cost-resolution-predictions-frozen'


def validate_panel(rows, supports):
    if len(rows) != len(supports):
        raise ValueError('Incomplete query panel')
    seen = set()
    expected = {i: (a, b) for i, a, b in supports}
    for row in rows:
        i = row['source_cell']
        a, b = row['start_bit'], row['stop_bit']
        lo, hi = row['lower_ones'], row['upper_ones']
        if i in seen or expected.get(i) != (a, b) or not 0 <= lo <= hi <= b-a:
            raise ValueError('Query support or enclosure changed')
        seen.add(i)


def evaluate(run, identity, clock, workers, prepared):
    frozen = check_manifest(prepared)
    if (frozen['stage'], frozen['outcome']) != ('prepare', 'source-cost-resolution-predictions-frozen'):
        raise ValueError('Expected completed size/resolution preparation')
    if frozen['execution_code'] != identity['code']:
        raise ValueError('Code changed since prediction freeze')
    if frozen['specification_sha256'] != SPEC_SHA:
        raise ValueError('Specification changed since prediction freeze')
    old = b2.pinned_manifest(b2.TRUTH, b2.TRUTH_SHA)
    saved = read(b2.artifact(b2.TRUTH, old, 'source_means.json'))
    if saved['payload_sha256'] != digest(saved['payload']):
        raise ValueError('Source-mean reference content differs')
    records = saved['payload']['records']
    truth = {r['cell']: r for r in records}
    supports = read(prepared/'supports.json')
    if len(truth) != len(records) or sorted(truth) != [r[0] for r in supports]:
        raise ValueError('Reference support domain differs')
    for i, a, b in supports:
        t = truth[i]
        if (t['start'], t['stop']) != (a, b) or not 0 <= t['ones'] <= b-a:
            raise ValueError('Invalid reference support/count')
    inventory = read(prepared/'state_inventory.json')
    available = {r['model']: r for r in inventory if r['available']}
    panels = {key: [] for key in available}
    predictions = b2.csv_rows(prepared/'source_queries.csv')
    evaluated, grouped = [], {key: [] for key in available}
    for index, r in enumerate(predictions):
        if index % 256 == 0:
            clock.sample()
        key = r['model']
        if key not in available or int(r['budget_bytes']) != available[key]['budget_bytes']:
            raise ValueError('Unknown model/budget in frozen predictions')
        row = {k: int(r[k]) for k in ('source_cell', 'start_bit', 'stop_bit', 'lower_ones', 'upper_ones')}
        panels[key].append(row)
        t = truth[row['source_cell']]
        lo, hi, n = row['lower_ones'], row['upper_ones'], t['stop']-t['start']
        out = dict(model=key, budget_bytes=int(r['budget_bytes']), source_cell=row['source_cell'],
                   true_ones=t['ones'], lower_ones=lo, upper_ones=hi,
                   covered=lo <= t['ones'] <= hi, normalized_width=(hi-lo)/n,
                   absolute_count_error=abs((lo+hi)/2-t['ones']), support_bits=n)
        evaluated.append(out)
        grouped[key].append(out)
    for rows in panels.values():
        validate_panel(rows, supports)
    b2.write_csv(run/'source_query_evaluation.csv', evaluated)
    stats = []
    for key, entry in available.items():
        rows = grouped[key]
        widths = [r['normalized_width'] for r in rows]
        stats.append(dict(model=key, budget_bytes=entry['budget_bytes'], queries=len(rows),
            covered=sum(r['covered'] for r in rows), identified=sum(r['lower_ones'] == r['upper_ones'] for r in rows),
            full_intervals=sum(w == 1 for w in widths), mean_width=mean(widths), median_width=median(widths),
            min_width=min(widths), max_width=max(widths),
            midpoint_mae=sum(r['absolute_count_error'] for r in rows)/sum(r['support_bits'] for r in rows)))
    paths = read(prepared/'operator_paths.json')
    if {(r['model'], r['operator']) for r in paths} != {(m, op) for m in available for op in ('P', 'H')} or len(paths) != len(available)*2:
        raise ValueError('Incomplete first-operation domain')
    task = dict(task_base(run, identity, clock), rows=paths)
    reference = adapter.checkpoint(run/'reference_checkpoint.json', digest(identity))
    if reference is None:
        reference = schedule(adapter.reference_worker, [task], 1, clock, 'source-only operation reference')[0]
        adapter.checkpoint(run/'reference_checkpoint.json', digest(identity), reference)
    oracle = {(r['operator'], r['step']): r['summary'] for r in reference['rows']}
    comparisons = [dict(model=r['model'], operator=r['operator'],
        match=r['summary'] == oracle[(r['operator'], r['step'])]) for r in paths if r['status'] == 'exact-state-update']
    atomic(run/'operator_reference.json', dict(reference=reference, comparisons=comparisons,
        verification_kind='historical-source-summary-comparison-not-full-word-equality',
        empty_comparison_is_not_positive_validation=not bool(comparisons)))
    valid = all(r['covered'] for r in evaluated) and all(r['match'] for r in comparisons)
    valid &= all(r['identified'] == r['queries'] for r in stats
                 if available[r['model']]['representation'] == 'lossless-by-construction')
    exact = next(r for r in inventory if r['model'] == 'G_exact')
    measured = exact.get('actual_bytes', exact.get('measured_bytes'))
    feasibility = [dict(budget_bytes=r['budget_bytes'], exact_fits=measured <= r['budget_bytes'],
                        bfs_representation=r['representation'], bfs_actual_bytes=r['actual_bytes'])
                   for r in inventory if r['available'] and r['model'] != 'G_exact']
    outcome = 'descriptive-size-resolution-diagnostic-completed' if valid else 'implementation-invalid'
    summary = dict(outcome=outcome, valid=valid, query_statistics=stats, state_inventory=inventory,
        exact_cost_vs_bfs=feasibility, operator_paths=paths, reference_comparisons=len(comparisons),
        retrospective=True, no_p_values=True, no_B24_prediction=True,
        unchanged_allocation=True, exact_reference_is_not_reduced_closure=True)
    atomic(run/'summary.json', summary)
    lines = ['# B23 size and resolution diagnostic', '', f'Outcome: {outcome}', '',
        f'Measured reachable exact G code: {measured:,} bytes (not a minimum-code claim).',
        'Same codec, BFS rule and P/H semantics; exposed source-domain data; no new B24 score.', '',
        '| Model | Allowance | Actual bytes | Mean width | Identified | Midpoint MAE |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in stats:
        lines.append(f'| {r["model"]} | {r["budget_bytes"]:,} | {available[r["model"]]["actual_bytes"]:,} | '
                     f'{r["mean_width"]:.6f} | {r["identified"]}/{r["queries"]} | {r["midpoint_mae"]:.6f} |')
    lines += ['', '| Model | Operator | Status | Reason |', '| --- | --- | --- | --- |']
    lines += [f'| {r["model"]} | {r["operator"]} | {r["status"]} | {r["reason"]} |' for r in paths]
    lines += ['', f'Historical oracle summary comparisons: {len(comparisons)}.',
        'An empty comparison list is not a successful independent operation check.',
        'Exact-state computation is not an autonomous reduced law. Larger-budget G rows have no new matched density controls.',
        'Duplicate payloads are computational reuse, not independent evidence. Stops and local record diagnostics are in summary.json.']
    atomic(run/'report.md', ('\n'.join(lines)+'\n').encode())
    return outcome


def synthetic_checks():
    from v2.predictive_growth.historical_rope import Rope
    source = Rope()
    root = source.text('(0)')
    g = cost.exact_graph(source, root)
    payload, trace = adapter.allocate(source, root, 107)
    if not (cost.code_size(g) < len(payload) == 107 and trace[0]['proposed_bytes'] > 107 and not trace[0]['accepted']):
        raise AssertionError('Non-monotone frontier cost witness failed')
    exact = cost.ExactCounts(g)
    if exact.count(0, 1) != g.count([(0, 1, 1)]) or exact.count(0, 1) != (0, 0):
        raise AssertionError('Lossless count shortcut failed')
    encoded = g.encode(4096)
    for op in ('P', 'H'):
        a, reason, _ = cost.advance_probe(encoded, 4096, op, (11, 5, 2))
        b, old_reason = graph.advance(encoded, 4096, op, (11, 5, 2))
        if (a, reason) != (b, old_reason):
            raise AssertionError('Operation instrumentation changed output')
    return dict(passed=True, frontier_cost_witness=True, exact_counts=True, operation_equivalence=True)


def run_stage(args):
    if not args.execute:
        raise ValueError('Execution requires --execute')
    if not 1 <= args.workers <= 4:
        raise ValueError('Choose 1..4 workers')
    if sha(SPEC) != SPEC_SHA:
        raise ValueError('Selected diagnostic specification changed')
    run = args.run_dir.resolve()
    identity = dict(schema=1, stage=args.stage, code=code_identity(), specification_sha256=SPEC_SHA,
        ladder_bytes=list(cost.LADDER), baseline_bytes=list(adapter.BUDGETS), b2_manifest_sha256=B2_SHA,
        geometry=list(adapter.GEOMETRY), source_counts=list(SOURCE_COUNTS), support_count=SUPPORT_COUNT,
        rss_limit_bytes=RSS_LIMIT, active_seconds_limit=SECONDS, allocation='unchanged-B2-BFS-left-first')
    prepared = None
    if args.stage == 'evaluate':
        if args.prepared_run is None or args.prepared_manifest_sha256 is None:
            raise ValueError('Evaluate requires --prepared-run and --prepared-manifest-sha256')
        prepared = args.prepared_run.resolve()
        if run == prepared or run in prepared.parents or prepared in run.parents:
            raise ValueError('Evaluate requires a separate, non-nested directory')
        if sha(prepared/'manifest.json') != args.prepared_manifest_sha256.upper():
            raise ValueError('Frozen preparation identity differs')
        identity.update(prepared_manifest_sha256=args.prepared_manifest_sha256.upper(), truth_sha256=b2.TRUTH_SHA)
    with lock(run):
        if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
            raise ValueError('Nonempty run directory without identity')
        run.mkdir(parents=True, exist_ok=True)
        if (run/'identity.json').exists():
            if read(run/'identity.json') != identity:
                raise ValueError('Code/configuration changed; do not reuse checkpoints')
        else:
            atomic(run/'identity.json', identity)
        if (run/'manifest.json').exists():
            result = check_manifest(run)
            print(f'[completed/reused] {result["outcome"]}; immutable inventory verified', flush=True)
            return result['outcome']
        prior = read(run/'runtime.json') if (run/'runtime.json').exists() else {}
        class RunBudget(adapter.ActiveBudget):
            def persist(self):
                atomic(run/'runtime.json', dict(elapsed_seconds=self.elapsed, peak_rss_bytes=self.peak,
                    clock_model='system-active-time-excluding-suspend'))

            def sample(self):
                rss = super().sample()
                now = adapter.active_seconds()
                if now-getattr(self, 'persisted', 0) >= 10:
                    self.persist()
                    self.persisted = now
                return rss
        clock = RunBudget(run, prior.get('elapsed_seconds', 0), SECONDS, RSS_LIMIT)
        clock.peak = prior.get('peak_rss_bytes', 0)
        print(f'[start] B23 cost diagnostic / {args.stage}; unchanged B2 model; {args.workers} workers', flush=True)
        print('Limits: 20 GiB sampled aggregate RSS, 24 active hours; suspend/hibernation excluded.', flush=True)
        print('Output:', run, flush=True)
        print('No snapshot reads or B24 construction. Completed checkpoints resume.', flush=True)
        print('Resume: & '+' '.join("'"+str(x).replace("'", "''")+"'" for x in [sys.executable, *sys.argv]), flush=True)
        try:
            atomic(run/'fixtures.json', synthetic_checks())
            if args.stage == 'fixtures':
                outcome = 'synthetic-size-resolution-checks-passed'
            elif args.stage == 'prepare':
                outcome = prepare(run, identity, clock, args.workers)
            else:
                outcome = evaluate(run, identity, clock, args.workers, prepared)
            clock.show('completed', 1, 1, 0, time.monotonic(), True)
        except BaseException as exc:
            clock.persist()
            atomic(run/'progress.json', dict(status='stopped', error=repr(exc), elapsed_seconds=clock.elapsed))
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the same command.', flush=True)
            raise
        clock.persist()
        atomic(run/'progress.json', dict(status='completed', outcome=outcome, elapsed_seconds=clock.elapsed,
                                         peak_rss_bytes=clock.peak))
        artifacts = {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*'))
                     if p.is_file() and p.name != 'manifest.json'}
        atomic(run/'manifest.json', dict(stage=args.stage, outcome=outcome, artifacts=artifacts,
            execution_code=identity['code'], specification_sha256=identity['specification_sha256'],
            created_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
            elapsed_seconds=clock.elapsed, peak_rss_bytes=clock.peak, argv=sys.argv))
        print('Outcome:', outcome, flush=True)
        print('Manifest SHA-256:', sha(run/'manifest.json'), flush=True)
        if args.stage == 'prepare':
            print('STOP: run evaluate separately; no reallocation after reading reference answers.', flush=True)
        return outcome


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('fixtures', 'prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--prepared-run', type=Path)
    parser.add_argument('--prepared-manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    return 2 if run_stage(parser.parse_args(argv)) == 'implementation-invalid' else 0


if __name__ == '__main__':
    raise SystemExit(main())
