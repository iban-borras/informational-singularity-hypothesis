"""Package B2: source-state feasibility, with prepare/evaluate isolation."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import io
import itertools
import json
from pathlib import Path
import platform
import re
from statistics import mean, median
import sys
import time

from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import operation_state_adapter as adapter
from v2.predictive_growth.organisation_prediction import decode_state
from v2.predictive_growth.runtime import (
    Budget, atomic, check_manifest, digest, lock, read, schedule, sha,
)


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B_Operation_State_Package_B2_Spec_v0.1.md'
SPEC_SHA = '22B49CFB174E1D67D237D88AAB08F55D760C261B31F3BB1F19D3617034CB8474'
OLD = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\organisation_prediction\B23_B24_prepare_20260927')
OLD_SHA = '3A9F39FCF1C43FAD62F6F88D186D4EEB72F4427CC4B12E82C918820AA202F19B'
TRUTH = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\organisation_closure\B23_B24_accounting_20260929')
TRUTH_SHA = '828EC97FBC341C75EB058EF4381B28EFF3CF52B78FA99ECA40B6528EDD7AA9F5'
PROFILE = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\b_growth_forecast\production_20260919\B23\result.json')
HISTORY = REPO/'results/hsi_v2/growth_blocks/historical_reconstruction_20260921_v2/predictions_before_log.json'
SOURCE_COUNTS = (246_162_834_941, 103_458_746_359)
SUPPORT_COUNT = 7406
RSS_LIMIT = 20*2**30
SECONDS = 24*3600
LEGACY_CLOCK_CODE = {
    'hsi_v2_b_operation_state_adapter.py':
        '1CB2EF8FFACA6C19209AD6148451E3233EE042BB7908AFF5B5FD3AB007DB64BE',
    'v2/predictive_growth/operation_state_adapter.py':
        '8800EB2D4EFF32D17038E927ADED808C9CED6D2B19D54EB3456E77DCD9D52424',
}
CODE = [Path(__file__), *(REPO/'v2/predictive_growth'/name for name in (
    'operation_state.py', 'operation_state_graph.py', 'operation_state_adapter.py',
    'organisation_prediction.py', 'runtime.py', 'historical_rope.py',
    'historical_first_pass.py', 'historical_hybrid.py', 'block_probe.py',
    'organisation_panel.py')), REPO/'hsi_v2_b_organisation_prediction.py']


def artifact(root, manifest, name):
    root = Path(root).resolve()
    path = (root/name).resolve()
    if root not in path.parents or sha(path) != manifest['artifacts'].get(name):
        raise ValueError(f'Input artifact identity differs: {name}')
    return path


def pinned_manifest(root, expected):
    path = Path(root)/'manifest.json'
    if sha(path) != expected:
        raise ValueError(f'Input manifest identity differs: {path}')
    return read(path)


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty fixed panel')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, stream.getvalue().encode('utf-8'))


def csv_rows(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def compatible_clock_patch(original, current):
    old = {name.replace('\\', '/'): value for name, value in original.items()}
    new = {name.replace('\\', '/'): value for name, value in current.items()}
    if old == new:
        return True
    changed = {name for name in old if old[name] != new.get(name)}
    return (set(old) == set(new) and changed == set(LEGACY_CLOCK_CODE)
            and all(old[name] == LEGACY_CLOCK_CODE[name] for name in changed))


def resume_identity(run, expected):
    path = run/'identity.json'
    if not path.exists():
        atomic(path, expected)
        return expected
    original = read(path)
    if original == expected:
        return original
    same_config = {k: v for k, v in original.items() if k != 'code'} == {
        k: v for k, v in expected.items() if k != 'code'}
    record_path = run/'clock_patch1_resume.json'
    if (not same_config or not compatible_clock_patch(original['code'], expected['code'])
            or ((run/'manifest.json').exists() and not record_path.exists())):
        raise ValueError('Code/configuration changed; do not reuse these checkpoints')
    if record_path.exists():
        record = read(record_path)
        if (record['original_identity_sha256'] != sha(path)
                or record['execution_code'] != expected['code']):
            raise ValueError('Clock-patch resume identity differs')
    else:
        elapsed_file = run/'runtime.json'
        prior = read(elapsed_file) if elapsed_file.exists() else dict(elapsed_seconds=0)
        events = run/'events.jsonl'
        reported = []
        if events.exists():
            for line in events.read_text(encoding='utf-8').splitlines():
                event = json.loads(line)
                elapsed = event.get('elapsed_seconds', 0)
                if 0 <= elapsed <= SECONDS:
                    reported.append(elapsed)
        prior_elapsed = prior['elapsed_seconds']
        charge = prior_elapsed if prior_elapsed <= SECONDS else max(reported, default=0)
        record = dict(original_identity_sha256=sha(path), execution_code=expected['code'],
                      original_runtime=prior, charged_previous_seconds=charge,
                      legacy_time_is_active_estimate=True,
                      unmeasured_legacy_tail=prior_elapsed > SECONDS,
                      reason='Legacy Windows monotonic includes suspended time; exact legacy active duration unavailable',
                      new_clock='system-active-time-excluding-suspend',
                      checkpoint_identity_sha256=digest(original))
        atomic(record_path, record)
    print('[resume] Clock-only patch accepted; original state/query checkpoint identities retained.', flush=True)
    return original


def previous_active_time(run):
    path = run/'runtime.json'
    prior = read(path) if path.exists() else dict(elapsed_seconds=0)
    migration = run/'clock_patch1_resume.json'
    if migration.exists() and prior.get('clock_model') != 'system-active-time-excluding-suspend':
        return read(migration)['charged_previous_seconds'], prior.get('peak_rss_bytes', 0)
    return prior['elapsed_seconds'], prior.get('peak_rss_bytes', 0)


def synthetic_checks():
    """Fast CLI preflight; the more extensive pytest suite remains separate."""
    counts, operations = 0, 0
    for n in range(9):
        by_ones = {}
        for bits in itertools.product((0, 1), repeat=n):
            by_ones.setdefault(sum(bits), []).append(bits)
        for u, words in by_ones.items():
            for a in range(n+1):
                for b in range(a, n+1):
                    selectors = [(a, b, 1), (0, min(n, 1), 2)]
                    values = [sum(sum(w[x:y])*z for x, y, z in selectors) for w in words]
                    if graph.weighted_bounds(n, u, u, selectors) != (min(values), max(values)):
                        raise AssertionError('Weighted-count fixture failed')
                    counts += 1
    for n in range(5):
        for letters in itertools.product('01()', repeat=n):
            text = ''.join(letters)
            g = graph.Graph()
            parts = [g.add(graph.RUN, (1, int(c))) if c in '01' else
                     g.add(graph.OPEN if c == '(' else graph.CLOSE) for c in text]
            g.root = g.join(parts)
            payload = g.encode(262144)
            for _ in range(3):
                payload, reason = graph.advance(payload, 262144, 'P', adapter.GEOMETRY)
                text = re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', text)
                if payload is None:
                    raise AssertionError(f'Literal fixture unexpectedly unresolved: {reason}')
                out = graph.decode(payload, 262144)
                s = out.summaries[out.root]
                if (s.chars, s.bits, s.ones) != (len(text), sum(c in '01' for c in text), text.count('1')):
                    raise AssertionError('Simultaneous pruning fixture failed')
                operations += 1
    return dict(weighted_count_checks=counts, simultaneous_pass_checks=operations, passed=True)


def input_metadata():
    old = pinned_manifest(OLD, OLD_SHA)
    if old.get('stage') != 'prepare':
        raise ValueError('Wrong old preparation stage')
    info = read(artifact(OLD, old, 'summary.json'))
    if (info['source_depth'], info['source_observable_bits'], info['source_ones']) != (23, *SOURCE_COUNTS):
        raise ValueError('Unexpected source domain')
    # Validate the historical source implementation, not B24 scores or target files.
    historical_code = {name.replace('\\', '/'): value for name, value in old['code'].items()}
    for name in ('hsi_v2_b_organisation_prediction.py', 'v2/predictive_growth/historical_rope.py',
                 'v2/predictive_growth/historical_first_pass.py',
                 'v2/predictive_growth/historical_hybrid.py', 'v2/predictive_growth/block_probe.py'):
        if sha(REPO/name) != historical_code.get(name):
            raise ValueError(f'Certified source implementation changed: {name}')
    for path, key in ((PROFILE, 'source_profile'), (HISTORY, 'source_history')):
        if sha(path) != old['inputs'][key]:
            raise ValueError('Source provenance metadata changed')
    profile = read(PROFILE)['profiles']['full']
    historical = next(row for row in read(HISTORY) if row['depth'] == 23)
    if ((profile['start'], profile['stop'], sum(profile['counts'])) != (0, *SOURCE_COUNTS)
            or (historical['observable'], historical['ones']) != SOURCE_COUNTS):
        raise ValueError('Source profile/history mismatch')
    return old, info


def task_base(run, identity, clock):
    return dict(run=str(run), identity=digest(identity), source_counts=list(SOURCE_COUNTS),
                seconds=max(1, SECONDS-clock.elapsed), rss=RSS_LIMIT)


def prepare(run, identity, clock, workers):
    old, info = input_metadata()
    base = task_base(run, identity, clock)
    # A separate, terminated encoder process owns the exact source. Decoders do not.
    schedule(adapter.encode_worker, [base], 1, clock, 'source-only encoding')
    models, inventory = [], []
    for budget in adapter.BUDGETS:
        entry = adapter.checkpoint(run/f'encode_{budget}.json', digest(identity))
        state = run/f'states/G_{budget}.bin'
        if (entry is None or sha(state) != entry['sha256']
                or sha(run/f'allocation_{budget}.json') != entry['trace_sha256']):
            raise ValueError('Source-state checkpoint differs')
        graph.decode(state.read_bytes(), budget)
        inventory.append(entry)
        models.append(dict(model='G', budget=budget, state=str(state), state_sha256=entry['sha256']))
    seen = set()
    for entry in info['state_info']:
        key = entry['model'], entry['budget_bytes']
        if key in seen:
            raise ValueError('Duplicate baseline state')
        seen.add(key)
        source = artifact(OLD, old, entry['file'])
        payload = source.read_bytes()
        length, segments = decode_state(payload)
        if (length != SOURCE_COUNTS[0] or sum(row[2] for row in segments) != SOURCE_COUNTS[1]
                or len(payload) > key[1] or sha(source) != entry['sha256']):
            raise ValueError('Baseline source counts/budget differ')
        target = run/'states'/source.name
        if target.exists() and sha(target) != sha(source):
            raise ValueError('Copied baseline changed')
        if not target.exists():
            atomic(target, payload)
        inventory.append(dict(model=key[0], budget_bytes=key[1], actual_bytes=len(payload),
                              sha256=sha(target), representation='count-partition'))
        models.append(dict(model=key[0], budget=key[1], state=str(target), state_sha256=sha(target)))
    if seen != {(m, b) for m in ('M_D', 'M_A') for b in adapter.BUDGETS}:
        raise ValueError('Expected exactly six inherited baselines')
    atomic(run/'state_inventory.json', inventory)
    # Query coordinates enter only AFTER all source-only encodings are fixed.
    plan = read(artifact(OLD, old, 'plan.json'))
    if len(plan) != 1536 or any(set(row) != {'window', 'cell', 'target_start', 'source_cells', 'mass'} for row in plan):
        raise ValueError('Unexpected sanitized plan schema')
    indices = sorted({i for row in plan for i, _ in row['source_cells']})
    if len(indices) != SUPPORT_COUNT or any(type(i) is not int or i < 0 for i in indices):
        raise ValueError('Registered query panel changed')
    supports = [(i, i*adapter.CELL_BITS, min((i+1)*adapter.CELL_BITS, SOURCE_COUNTS[0])) for i in indices]
    if any(a >= b for _, a, b in supports):
        raise ValueError('Source-cell support outside domain')
    atomic(run/'supports.json', supports)
    tasks = [dict(task_base(run, identity, clock), **model, supports=supports) for model in models]
    answers = schedule(adapter.query_worker, tasks, workers, clock, 'source query panels')
    rows = [row for answer in sorted(answers, key=lambda x: (x['model'], x['budget_bytes'])) for row in answer['rows']]
    if len(rows) != SUPPORT_COUNT*9:
        raise ValueError('Incomplete query rows')
    write_csv(run/'source_queries.csv', rows)
    tasks = [dict(task_base(run, identity, clock), **model, operator=operator, control=control)
             for model in models if model['model'] == 'G'
             for operator in ('P', 'H') for control in (False, True)]
    paths = schedule(adapter.operator_worker, tasks, workers, clock, 'operator trajectories')
    paths = sorted([row for path in paths for row in path],
                   key=lambda r: (r['model'], r['budget_bytes'], r['operator'], r['step']))
    if len(paths) != 48:
        raise ValueError('Incomplete operator slots')
    atomic(run/'operator_paths.json', paths)
    atomic(run/'transport_readiness.json', dict(status='selection-support-unavailable',
        plan_sha256=old['artifacts']['plan.json'], source_cell_mass=True,
        within_cell_selectors=False, transformed_operation_support=False,
        no_new_transport_queries=True, target_scoring_permitted=False))
    atomic(run/'summary.json', dict(outcome='source-operation-predictions-frozen',
        query_rows=len(rows), operator_slots=len(paths), source_depth=23,
        exact_source_available_to_decoders=False, target_answers_read=False,
        scope='retrospective source-query and constituent-operation feasibility'))
    return 'source-operation-predictions-frozen'


def evaluate(run, identity, clock, workers, prepared):
    manifest = check_manifest(prepared)
    if manifest['stage'] != 'prepare' or manifest['outcome'] != 'source-operation-predictions-frozen':
        raise ValueError('Expected completed B2 preparation')
    prepared_code = manifest.get('execution_code', read(prepared/'identity.json')['code'])
    if not compatible_clock_patch(prepared_code, identity['code']):
        raise ValueError('Code changed since prediction freeze')
    old = pinned_manifest(TRUTH, TRUTH_SHA)
    saved = read(artifact(TRUTH, old, 'source_means.json'))
    if saved['payload_sha256'] != digest(saved['payload']):
        raise ValueError('Package A source-mean payload digest differs')
    truth = {row['cell']: row for row in saved['payload']['records']}
    supports = read(prepared/'supports.json')
    if len(truth) != SUPPORT_COUNT or sorted(truth) != [s[0] for s in supports]:
        raise ValueError('Package A query support changed')
    for i, a, b in supports:
        if (truth[i]['start'], truth[i]['stop']) != (a, b) or not 0 <= truth[i]['ones'] <= b-a:
            raise ValueError('Truth support or count invalid')
    predictions = csv_rows(prepared/'source_queries.csv')
    rows, grouped, seen = [], {}, set()
    for index, row in enumerate(predictions):
        if index % 256 == 0:
            clock.sample()
        key = row['model'], int(row['budget_bytes']), int(row['source_cell'])
        if key in seen:
            raise ValueError('Duplicate prediction')
        seen.add(key)
        t = truth[key[2]]
        lo, hi = int(row['lower_ones']), int(row['upper_ones'])
        n = t['stop']-t['start']
        if (int(row['start_bit']), int(row['stop_bit'])) != (t['start'], t['stop']) or not 0 <= lo <= hi <= n:
            raise ValueError('Invalid prediction support or bounds')
        output = dict(model=key[0], budget_bytes=key[1], source_cell=key[2], true_ones=t['ones'],
                      lower_ones=lo, upper_ones=hi, covered=lo <= t['ones'] <= hi,
                      normalized_width=(hi-lo)/n, midpoint_error=abs((lo+hi)/2-t['ones'])/n,
                      absolute_count_error=abs((lo+hi)/2-t['ones']), support_bits=n)
        rows.append(output)
        grouped.setdefault(key[:2], []).append(output)
    expected = {(m, b, i) for m in ('G', 'M_D', 'M_A') for b in adapter.BUDGETS for i in truth}
    if seen != expected:
        raise ValueError('Incomplete prediction domain')
    write_csv(run/'source_query_evaluation.csv', rows)
    stats = []
    for (model, budget), group in sorted(grouped.items()):
        widths = [r['normalized_width'] for r in group]
        stats.append(dict(model=model, budget_bytes=budget, queries=len(group),
            coverage=sum(r['covered'] for r in group)/len(group),
            point_identified_fraction=sum(r['lower_ones'] == r['upper_ones'] for r in group)/len(group),
            mean_width=mean(widths), median_width=median(widths), max_width=max(widths),
            weighted_midpoint_absolute_error=sum(r['absolute_count_error'] for r in group)/sum(r['support_bits'] for r in group)))
    paths = read(prepared/'operator_paths.json')
    task = dict(task_base(run, identity, clock), rows=paths)
    reference_path = run/'operator_reference_checkpoint.json'
    reference = adapter.checkpoint(reference_path, digest(identity))
    if reference is None:
        try:
            reference = schedule(adapter.reference_worker, [task], 1, clock, 'source-only reference')[0]
        except RuntimeError as exc:
            atomic(run/'reference_incomplete.json', dict(status='reference-incomplete', reason=str(exc)))
            raise
        adapter.checkpoint(reference_path, digest(identity), reference)
    reference_rows = {(r['operator'], r['step']): r['summary'] for r in reference['rows']}
    comparisons = []
    for row in paths:
        if row['status'] == 'exact-state-update':
            comparisons.append(dict(model=row['model'], budget_bytes=row['budget_bytes'],
                operator=row['operator'], step=row['step'],
                match=row['summary'] == reference_rows[(row['operator'], row['step'])]))
    atomic(run/'operator_reference.json', dict(reference=reference, comparisons=comparisons))
    valid = all(r['covered'] for r in rows) and all(r['match'] for r in comparisons)
    outcome = 'source-operation-state-feasibility-completed' if valid else 'implementation-invalid'
    summary = dict(outcome=outcome, query_statistics=stats, operator_paths=paths,
                   operator_checks=len(comparisons), valid=valid,
                   representation=read(prepared/'state_inventory.json'),
                   transport_readiness=read(prepared/'transport_readiness.json'),
                   retrospective=True, no_p_values=True, no_B24_prediction=True)
    atomic(run/'summary.json', summary)
    lines = ['# B2 source-state feasibility', '', f'Outcome: {outcome}', '',
             'Retrospective source-cell queries; constituent pruning passes are not HSI iterations.',
             'No new snapshot, transport grid, B24 score, significance claim or winner selection.', '',
             '| Model | Budget | Coverage | Mean width | Identified | Midpoint error |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in stats:
        lines.append(f'| {r["model"]} | {r["budget_bytes"]} | {r["coverage"]:.6f} | '
                     f'{r["mean_width"]:.6f} | {r["point_identified_fraction"]:.6f} | '
                     f'{r["weighted_midpoint_absolute_error"]:.6f} |')
    lines += ['', 'All widths are deterministic outer enclosures, not confidence intervals.',
              'The midpoint is a secondary fixed point rule. Shared opaque assignments are preserved.',
              'Operator stops, controls and byte costs are fully retained in summary.json.',
              'The inherited aggregate transport lacks within-cell selectors; finer target scoring is unavailable.']
    atomic(run/'report.md', ('\n'.join(lines)+'\n').encode())
    return outcome


def run_stage(args):
    run = args.run_dir.resolve()
    if not args.execute:
        raise ValueError('Execution requires --execute')
    if not 1 <= args.workers <= 4:
        raise ValueError('Choose 1..4 workers')
    if sha(SPEC) != SPEC_SHA:
        raise ValueError('B2 specification identity differs')
    code = {str(path.relative_to(REPO)): sha(path) for path in CODE}
    identity = dict(schema=1, stage=args.stage, code=code, specification_sha256=SPEC_SHA,
                    budgets=list(adapter.BUDGETS), geometry=list(adapter.GEOMETRY),
                    allocation='source-only-BFS-left-first', rss_limit_bytes=RSS_LIMIT,
                    cumulative_seconds_limit=SECONDS, source_depth=23)
    prepared = None
    if args.stage == 'evaluate':
        if args.prepared_run is None or args.prepared_manifest_sha256 is None:
            raise ValueError('Evaluate requires --prepared-run and --prepared-manifest-sha256')
        prepared = args.prepared_run.resolve()
        if run == prepared or run in prepared.parents or prepared in run.parents:
            raise ValueError('Evaluate must use a separate, non-nested directory')
        if sha(prepared/'manifest.json') != args.prepared_manifest_sha256.upper():
            raise ValueError('Frozen preparation manifest identity differs')
        identity['prepared_manifest_sha256'] = args.prepared_manifest_sha256.upper()
        identity['truth_manifest_sha256'] = TRUTH_SHA
    elif args.stage == 'prepare':
        identity['old_prepare_manifest_sha256'] = OLD_SHA
    with lock(run):
        if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
            raise ValueError('Nonempty directory without B2 identity; use a new run directory')
        run.mkdir(parents=True, exist_ok=True)
        identity = resume_identity(run, identity)
        if (run/'manifest.json').exists():
            completed = check_manifest(run)
            print(f'[completed/reused] {completed["outcome"]}; immutable inventory verified')
            return completed['outcome']
        elapsed_file = run/'runtime.json'
        previous, previous_peak = previous_active_time(run)
        class RunBudget(adapter.ActiveBudget):
            def persist(self):
                atomic(elapsed_file, dict(elapsed_seconds=self.elapsed, peak_rss_bytes=self.peak,
                                         clock_model='system-active-time-excluding-suspend'))

            def sample(self):
                rss = super().sample()
                now = adapter.active_seconds()
                if now-getattr(self, 'persisted', 0) >= 10:
                    self.persist()
                    self.persisted = now
                return rss
        clock = RunBudget(run, previous, SECONDS, RSS_LIMIT)
        clock.peak = previous_peak
        print(f'[start] B2 / {args.stage}; 20 GiB sampled aggregate RSS; {args.workers} workers', flush=True)
        print('Time limit and ETA exclude suspend/hibernation.', flush=True)
        print('Output:', run, flush=True)
        print('No snapshot payload reads. Completed checkpoints resume; interrupted work restarts.', flush=True)
        resume = '& '+ ' '.join("'"+str(x).replace("'", "''")+"'" for x in [sys.executable, *sys.argv])
        print('Resume:', resume, flush=True)
        try:
            clock.show('synthetic preflight', 0, 1, 1, time.monotonic(), True)
            atomic(run/'fixtures.json', synthetic_checks())
            if args.stage == 'fixtures':
                outcome = 'synthetic-operation-adapter-checks-passed'
            elif args.stage == 'prepare':
                outcome = prepare(run, identity, clock, args.workers)
            else:
                outcome = evaluate(run, identity, clock, args.workers, prepared)
            clock.show('completed', 1, 1, 0, time.monotonic(), True)
        except BaseException as exc:
            clock.persist()
            atomic(run/'progress.json', dict(status='stopped', error=repr(exc),
                                            elapsed_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the same command.', flush=True)
            raise
        clock.persist()
        atomic(run/'progress.json', dict(status='completed', outcome=outcome,
                                        elapsed_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        artifacts = {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*'))
                     if p.is_file() and p.name != 'manifest.json'}
        atomic(run/'manifest.json', dict(stage=args.stage, outcome=outcome, artifacts=artifacts,
            created_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
            argv=sys.argv, elapsed_seconds=clock.elapsed, peak_rss_bytes=clock.peak,
            execution_code=code, clock_model='system-active-time-excluding-suspend'))
        print('Outcome:', outcome)
        print('Manifest SHA-256:', sha(run/'manifest.json'))
        if args.stage == 'prepare':
            print('STOP: run evaluate separately; no reallocation after opening reference answers.')
        return outcome


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('fixtures', 'prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--prepared-run', type=Path)
    parser.add_argument('--prepared-manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    outcome = run_stage(args)
    return 2 if outcome == 'implementation-invalid' else 0


if __name__ == '__main__':
    raise SystemExit(main())
