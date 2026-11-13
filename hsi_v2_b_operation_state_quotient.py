"""B4: source-only shared quotient, paired lossless control and separate evaluation."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import platform
import re
from statistics import mean, median
import sys
import time

import hsi_v2_b_operation_state_sequential_cost as b3
from v2.predictive_growth import operation_state as op
from v2.predictive_growth import operation_state_quotient as quotient
from v2.predictive_growth.runtime import atomic, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B_Operation_State_Prune_Quotient_Design_v0.1.md'
SPEC_SHA = 'CB4FD8A6B5A98E593C93EECC82F51643B8C73A469ACDE98246B9B2286F9687FE'
AUTH = REPO.parent/'msgs/20261006T1646_iban_to-ariadna-grace-sofia_b4-prune-quotient-implementation-authorized.md'
AUTH_SHA = '60B468DBFC40C0B05A723285D775ED99232185B90779C9C8E6E138E661ABFD3D'
SOURCE = b3.INHERITED
SOURCE_SHA = b3.INHERITED_SHA
INITIAL_SHA = b3.INITIAL_SHA
PANEL = b3.parent.B2
PANEL_SHA = b3.parent.B2_SHA
TRUTH, TRUTH_SHA = b3.parent.b2.TRUTH, b3.parent.b2.TRUTH_SHA
B3_RESULTS = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\organisation_closure\B3_evaluate_20261005')
B3_SHA = '51480738AF655DD85C03F52F01A25973D3E38BF7F87053879F1395916FB22CE3'
SOURCE_COUNTS, SUPPORT_COUNT = b3.SOURCE_COUNTS, b3.parent.SUPPORT_COUNT
CEILING, SECONDS, RSS_LIMIT = b3.CEILING, b3.SECONDS, b3.RSS_LIMIT
CODE = [Path(__file__), REPO/'v2/predictive_growth/operation_state_quotient.py', *b3.CODE]
FROZEN = 'source-prune-quotient-predictions-frozen'


def source_input():
    manifest = b3.parent.b2.pinned_manifest(SOURCE, SOURCE_SHA)
    if (manifest['stage'], manifest['outcome'], manifest['specification_sha256']) != (
            'prepare', 'source-cost-resolution-predictions-frozen', b3.parent.SPEC_SHA):
        raise ValueError('Expected certified exact source preparation')
    if manifest['execution_code'] != b3.code_identity(b3.parent.CODE):
        raise ValueError('Inherited source implementation differs')
    path = b3.parent.b2.artifact(SOURCE, manifest, 'states/G_exact.bin')
    if manifest['artifacts']['states/G_exact.bin'] != INITIAL_SHA:
        raise ValueError('Unexpected exact source state')
    return path


def panel_input():
    manifest = b3.parent.b2.pinned_manifest(PANEL, PANEL_SHA)
    supports = read(b3.parent.b2.artifact(PANEL, manifest, 'supports.json'))
    validate_supports(supports)
    return supports


def validate_supports(supports):
    if len(supports) != SUPPORT_COUNT or supports != sorted(supports):
        raise ValueError('Fixed source panel size/order differs')
    if len({i for i, _, _ in supports}) != SUPPORT_COUNT:
        raise ValueError('Duplicate source support')
    for i, a, b in supports:
        if (any(type(x) is not int for x in (i, a, b)) or
                (a, b) != (i*b3.adapter.CELL_BITS, min((i+1)*b3.adapter.CELL_BITS, SOURCE_COUNTS[0]))
                or not 0 <= a < b <= SOURCE_COUNTS[0]):
            raise ValueError('Source panel coordinates changed')


def validate_queries(rows, supports):
    expected = {(m, i): (a, b) for m in quotient.MODELS for i, a, b in supports}
    if len(rows) != len(expected) or {(r['model'], r['query_id']) for r in rows} != set(expected):
        raise ValueError('Incomplete or duplicate query panel')
    for r in rows:
        a, b = expected[r['model'], r['query_id']]
        lo, hi = r['lower_ones'], r['upper_ones']
        if ((r['start'], r['stop'], r['support_bits']) != (a, b, b-a)
                or any(type(x) is not int for x in (lo, hi)) or not 0 <= lo <= hi <= b-a
                or r['normalized_width'] != (hi-lo)/(b-a) or r['point_identified'] != (lo == hi)):
            raise ValueError('Query bound/support accounting changed')


def initial_states(run, identity, clock):
    checkpoint = run/'encoding.json'
    saved = b3.adapter.checkpoint(checkpoint, digest(identity))
    if saved is not None:
        for model, row in saved.items():
            measured = quotient.measure(quotient.state_path(run, row).read_bytes(), model, CEILING)
            if digest(measured) != digest({k: row[k] for k in measured}):
                raise ValueError('Initial state checkpoint accounting differs')
        if set(saved) != set(quotient.MODELS):
            raise ValueError('Initial state domain differs')
        return saved
    print('[encode] Existing exact B23 state only; queries and reference answers not loaded', flush=True)
    g = quotient.graph.decode(source_input().read_bytes(), CEILING)
    if (g.summaries[g.root].bits, g.summaries[g.root].ones) != tuple(SOURCE_COUNTS):
        raise ValueError('Certified source counts differ')
    if quotient.measure(g.encode(CEILING), 'E', CEILING)['information_loss_certified']:
        raise ValueError('Expected lossless initial description')
    result = {}
    for model in quotient.MODELS:
        out = quotient.normalize(g, model, clock.sample)
        payload = out.encode(CEILING)
        name = f'states/{model}_0.bin'
        atomic(run/name, payload)
        result[model] = dict(quotient.measure(payload, model, CEILING), model=model,
            state_file=name, state_sha256=sha(run/name), input_sha256=INITIAL_SHA)
        print(f'[encode {model}] {len(payload):,} bytes | '
              f'{result[model]["mixed_run_count"]:,} ambiguous records | '
              f'loss certified={result[model]["information_loss_certified"]}', flush=True)
    b3.adapter.checkpoint(checkpoint, digest(identity), result)
    return result


def task_base(run, identity, clock):
    return dict(run=str(run), identity=digest(identity), ceiling=CEILING,
        geometry=list(b3.adapter.GEOMETRY), seconds=max(1, SECONDS-clock.elapsed), rss=RSS_LIMIT)


def prepare(run, identity, clock, workers):
    initial = initial_states(run, identity, clock)
    # Encoding is complete before the old transport-conditioned query panel is read.
    supports = panel_input()
    atomic(run/'supports.json', supports)
    atomic(run/'initial_states.json', initial)
    tasks = [dict(task_base(run, identity, clock), model=m, initial=initial[m], supports=supports)
             for m in quotient.MODELS]
    answers = schedule(quotient.query_worker, tasks, min(workers, 2), clock, 'E/QG source query panels')
    queries = sorted((r for answer in answers for r in answer['rows']), key=lambda r: (r['model'], r['query_id']))
    validate_queries(queries, supports)
    atomic(run/'source_queries.json', queries)
    b3.parent.b2.write_csv(run/'source_queries.csv', queries)
    tasks = [dict(task_base(run, identity, clock), model=m, operator=operator, initial=initial[m])
             for m in quotient.MODELS for operator in ('P', 'H')]
    paths = sorted((r for result in schedule(quotient.path_worker, tasks, workers, clock,
                   'four E/QG operator paths') for r in result),
                   key=lambda r: (r['model'], r['operator'], r['step']))
    quotient.validate_paths(run, paths, initial, CEILING)
    atomic(run/'operator_paths.json', paths)
    atomic(run/'summary.json', dict(outcome=FROZEN, retrospective=True, reference_answers_read=False,
        source_refresh=False, source_depth=23, source_query_rows=len(queries),
        operator_slots=len(paths), no_B24_prediction=True, no_superstructure_claim=True,
        initial_information_loss=initial['QG']['information_loss_certified']))
    return FROZEN


def references(supports):
    old = b3.parent.b2.pinned_manifest(TRUTH, TRUTH_SHA)
    saved = read(b3.parent.b2.artifact(TRUTH, old, 'source_means.json'))
    if saved['payload_sha256'] != digest(saved['payload']):
        raise ValueError('Source query reference payload differs')
    records = saved['payload']['records']
    counts = {r['cell']: r for r in records}
    if len(counts) != len(records) or sorted(counts) != [i for i, _, _ in supports]:
        raise ValueError('Source truth domain differs')
    for i, a, b in supports:
        if (counts[i]['start'], counts[i]['stop']) != (a, b) or not 0 <= counts[i]['ones'] <= b-a:
            raise ValueError('Source truth support/count differs')
    old = b3.parent.b2.pinned_manifest(B3_RESULTS, B3_SHA)
    if (old['stage'], old['outcome']) != ('evaluate', 'descriptive-sequential-description-cost-completed'):
        raise ValueError('Expected completed B3 reference evaluation')
    saved = read(b3.parent.b2.artifact(B3_RESULTS, old, 'operator_reference.json'))
    records = saved['reference']['rows']
    roots = {(r['operator'], r['step']): r['summary'] for r in records}
    if len(records) != 8 or set(roots) != {(p, h) for p in ('P', 'H') for h in range(1, 5)}:
        raise ValueError('Archived B3 root reference domain differs')
    raw_cost = b3.parent.b2.csv_rows(b3.parent.b2.artifact(B3_RESULTS, old, 'cost_trajectory.csv'))
    costs = {(r['operator'], int(r['step'])): int(r['description_bytes']) for r in raw_cost}
    if len(raw_cost) != 10 or set(costs) != {(p, h) for p in ('P', 'H') for h in range(5)}:
        raise ValueError('Archived B3 raw cost domain differs')
    return counts, roots, costs


def evaluate(run, identity, clock, prepared):
    frozen = check_manifest(prepared)
    if (frozen['stage'], frozen['outcome'], frozen['execution_code'], frozen['specification_sha256']) != (
            'prepare', FROZEN, identity['code'], SPEC_SHA):
        raise ValueError('Frozen preparation identity differs')
    comparable = lambda x: {k: v for k, v in x.items() if k not in ('stage', 'prepared_manifest_sha256')}
    if comparable(read(prepared/'identity.json')) != comparable(identity):
        raise ValueError('Preparation configuration differs')
    initial = read(prepared/'initial_states.json')
    for m, row in initial.items():
        measured = quotient.measure(quotient.state_path(prepared, row).read_bytes(), m, CEILING)
        if digest(measured) != digest({k: row[k] for k in measured}):
            raise ValueError('Initial prediction accounting differs')
    if set(initial) != set(quotient.MODELS):
        raise ValueError('Initial model domain differs')
    supports, queries, paths = (read(prepared/name) for name in (
        'supports.json', 'source_queries.json', 'operator_paths.json'))
    validate_supports(supports)
    validate_queries(queries, supports)
    quotient.validate_paths(prepared, paths, initial, CEILING)
    truth, roots, raw_costs = references(supports)
    comparisons = [dict(model=r['model'], operator=r['operator'], step=r['step'],
        match=r['summary'] == roots[r['operator'], r['step']]) for r in paths if r['status'] == quotient.AVAILABLE]
    evaluated = [dict(r, reference_ones=truth[r['query_id']]['ones'],
        covered=r['lower_ones'] <= truth[r['query_id']]['ones'] <= r['upper_ones']) for r in queries]
    valid = all(r['covered'] for r in evaluated) and all(r['match'] for r in comparisons)
    valid &= all(r['point_identified'] for r in queries if r['model'] == 'E')
    statistics = []
    for m in quotient.MODELS:
        rows = [r for r in evaluated if r['model'] == m]
        widths = [r['normalized_width'] for r in rows]
        statistics.append(dict(model=m, queries=len(rows), covered=sum(r['covered'] for r in rows),
            identified=sum(r['point_identified'] for r in rows), mean_width=mean(widths),
            median_width=median(widths), max_width=max(widths)))
    indexed = {(r['model'], r['operator'], r['step']): r for r in paths}
    table = []
    for operator in ('P', 'H'):
        for h in range(5):
            control = initial['E'] if h == 0 else indexed['E', operator, h]
            e_size = control['actual_bytes']
            for m in quotient.MODELS:
                row = initial[m] if h == 0 else indexed[m, operator, h]
                size = row['actual_bytes']
                table.append(dict(model=m, operator=operator, horizon=h,
                    status=row.get('status', quotient.AVAILABLE), serialized_bytes=size,
                    raw_G_bytes=raw_costs[operator, h], paired_E_bytes=e_size,
                    delta_bytes_vs_E=size-e_size if size is not None and e_size is not None else None,
                    reachable_nodes=row['inventory']['reachable_nodes'] if row['inventory'] else None,
                    mixed_run_count=row['mixed_run_count'],
                    information_loss_certified=row['information_loss_certified']))
    outcome = 'descriptive-prune-quotient-capabilities-completed' if valid else 'implementation-invalid'
    b3.parent.b2.write_csv(run/'cost_trajectory.csv', table)
    b3.parent.b2.write_csv(run/'source_query_evaluation.csv', evaluated)
    atomic(run/'operator_comparisons.json', dict(comparisons=comparisons,
        verification_kind='archived-root-summaries-not-whole-word-equality',
        stops=[r for r in paths if r['status'] not in (quotient.AVAILABLE, quotient.SKIPPED)]))
    atomic(run/'summary.json', dict(outcome=outcome, valid=valid, costs=table,
        source_query_statistics=statistics, operator_comparisons=comparisons,
        codec_limited=any(r['status'] == quotient.LIMITED for r in paths),
        unresolved_H_steps=sum(r['status'] == quotient.UNRESOLVED for r in paths),
        retrospective=True, no_p_values=True, no_B24_prediction=True,
        no_superstructure_claim=True, h0_local_panel_only=True,
        operation_specific_not_complete_B_iteration=True))
    lines = ['# B4 operation-specific quotient', '', f'Outcome: {outcome}', '',
        'B23 exposed source; shared parenthesis skeleton retained. No B24 forecast or superstructure claim.',
        'Local precision is measured at h0 only; subsequent checks concern root summaries.', '',
        '| Model | Operator | Pass | Status | Bytes | E bytes | Delta vs E | Ambiguous |',
        '| --- | --- | ---: | --- | ---: | ---: | ---: | --- |']
    for row in table:
        lines.append('| '+' | '.join('-' if row[k] is None else str(row[k]) for k in (
            'model', 'operator', 'horizon', 'status', 'serialized_bytes', 'paired_E_bytes',
            'delta_bytes_vs_E', 'information_loss_certified'))+' |')
    lines += ['', 'Source-query statistics:']
    for row in statistics:
        lines.append(f'- {row["model"]}: coverage {row["covered"]}/{row["queries"]}; '
                     f'identified {row["identified"]}; mean normalized width {row["mean_width"]:.6g}.')
    lines += ['', 'Compression relative to E separates coding from erasure; smaller bytes alone are not organization.',
        'QG H stops expose missing ordering at cuts; no exact-state refresh or density rescue is used.',
        'An algebraic P capability is not empirical evidence of large-scale superstructure.']
    atomic(run/'report.md', ('\n'.join(lines)+'\n').encode())
    clock.sample()
    return outcome


def synthetic_checks():
    from v2.predictive_growth.organisation_oracle import hybrid, labelled_source
    checks = 0
    for text in ('', ')(01)(', '((00)(11))', '0000(00)0011', '((01)11)'*8):
        g = quotient.graph.Graph()
        literals = {'(': g.add(quotient.graph.OPEN), ')': g.add(quotient.graph.CLOSE),
                    '0': g.add(quotient.graph.RUN, (1, 0)), '1': g.add(quotient.graph.RUN, (1, 1))}
        g.root = g.join([literals[c] for c in text])
        for m in quotient.MODELS:
            for operator in ('P', 'H'):
                payload = quotient.normalize(g, m).encode(65536)
                expected = text
                for _ in range(quotient.HORIZON):
                    payload, reason, _ = quotient.advance(payload, m, operator, 65536, (31, 13, 2))
                    if payload is None:
                        if (m, operator, reason) != ('QG', 'H', quotient.UNRESOLVED):
                            raise AssertionError('Unexpected synthetic information stop')
                        break
                    expected = (re.sub(r'\([01]+\)', lambda match: '1' if '0' not in match[0] else '0', expected)
                        if operator == 'P' else ''.join(r[0] for r in hybrid(
                            labelled_source(expected, 'B4-preflight'), 31, 13, 2)))
                    actual = quotient.measure(payload, m, 65536)['summary']
                    if actual != asdict(op.summarize_text(expected)):
                        raise AssertionError('Synthetic quotient summary mismatch')
                    checks += 1
    return dict(passed=True, checks=checks, source='synthetic-only',
                no_production_or_universal_H_claim=True)


def run_stage(args):
    if not args.execute or not 1 <= args.workers <= 4:
        raise ValueError('Requires --execute and 1..4 workers')
    if sha(SPEC) != SPEC_SHA or sha(AUTH) != AUTH_SHA:
        raise ValueError('B4 design/authorization identity differs')
    run = args.run_dir.resolve()
    for old in (SOURCE, PANEL, TRUTH, B3_RESULTS):
        old = old.resolve()
        if run == old or run in old.parents or old in run.parents:
            raise ValueError('Output overlaps an inherited run')
    identity = dict(schema=1, stage=args.stage, code=b3.code_identity(CODE),
        specification_sha256=SPEC_SHA, authorization_sha256=AUTH_SHA,
        source_manifest_sha256=SOURCE_SHA, source_state_sha256=INITIAL_SHA,
        panel_manifest_sha256=PANEL_SHA, truth_manifest_sha256=TRUTH_SHA,
        b3_reference_manifest_sha256=B3_SHA, horizon=quotient.HORIZON,
        models=list(quotient.MODELS), geometry=list(b3.adapter.GEOMETRY),
        source_counts=list(SOURCE_COUNTS), codec_ceiling_bytes=CEILING,
        active_seconds_limit=SECONDS, rss_limit_bytes=RSS_LIMIT)
    prepared = None
    if args.stage == 'evaluate':
        if args.prepared_run is None or args.prepared_manifest_sha256 is None:
            raise ValueError('Evaluate requires frozen preparation identity')
        prepared = args.prepared_run.resolve()
        if run == prepared or run in prepared.parents or prepared in run.parents:
            raise ValueError('Evaluate requires a separate non-nested directory')
        if sha(prepared/'manifest.json') != args.prepared_manifest_sha256.upper():
            raise ValueError('Frozen preparation changed')
        identity['prepared_manifest_sha256'] = args.prepared_manifest_sha256.upper()
    with lock(run):
        if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
            raise ValueError('Nonempty run without identity')
        run.mkdir(parents=True, exist_ok=True)
        if (run/'identity.json').exists():
            if read(run/'identity.json') != identity:
                raise ValueError('Code/configuration changed; do not reuse checkpoints')
        else:
            atomic(run/'identity.json', identity)
        if (run/'manifest.json').exists():
            result = check_manifest(run)
            print(f'[completed/reused] {result["outcome"]}; inventory verified', flush=True)
            return result['outcome']
        prior = read(run/'runtime.json') if (run/'runtime.json').exists() else {}
        clock = b3.RunBudget(run, prior.get('elapsed_seconds', 0), SECONDS, RSS_LIMIT)
        clock.peak = prior.get('peak_rss_bytes', 0)
        print(f'[start] B4 / {args.stage}; E lossless vs QG run-count quotient; four P/H passes', flush=True)
        print('Output:', run, flush=True)
        print('Limits: 20 GiB sampled aggregate RSS; 16 MiB retained codec; 24 active hours.', flush=True)
        print('No snapshot scan, source reconstruction, B24 forecast or automatic geometry claim.', flush=True)
        print('Resume: & '+' '.join("'"+str(x).replace("'", "''")+"'" for x in [sys.executable, *sys.argv]), flush=True)
        try:
            atomic(run/'fixtures.json', synthetic_checks())
            outcome = ('synthetic-prune-quotient-checks-passed' if args.stage == 'fixtures' else
                       prepare(run, identity, clock, args.workers) if args.stage == 'prepare' else
                       evaluate(run, identity, clock, prepared))
            clock.show('completed', 1, 1, 0, time.monotonic(), True)
        except BaseException as exc:
            clock.persist()
            atomic(run/'progress.json', dict(status='stopped', error=repr(exc), elapsed_seconds=clock.elapsed))
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then rerun the same command.', flush=True)
            raise
        clock.persist()
        atomic(run/'progress.json', dict(status='completed', outcome=outcome,
            elapsed_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        artifacts = {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*'))
                     if p.is_file() and p.name != 'manifest.json'}
        atomic(run/'manifest.json', dict(stage=args.stage, outcome=outcome, artifacts=artifacts,
            execution_code=identity['code'], specification_sha256=SPEC_SHA,
            authorization_sha256=AUTH_SHA, elapsed_seconds=clock.elapsed,
            peak_rss_bytes=clock.peak, python=platform.python_version(), argv=sys.argv,
            created_utc=datetime.now(timezone.utc).isoformat()))
        print('Outcome:', outcome, flush=True)
        print('Manifest SHA-256:', sha(run/'manifest.json'), flush=True)
        if args.stage == 'prepare':
            print('STOP: evaluate separately; no tuning after reference answers are opened.', flush=True)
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
