"""B3: four exact P/H passes, retained description cost and separate evaluation."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys
import time

import hsi_v2_b_operation_state_cost_diagnostic as parent
from v2.predictive_growth import operation_state_adapter as adapter
from v2.predictive_growth import operation_state_cost as cost
from v2.predictive_growth import operation_state_sequential as sequential
from v2.predictive_growth.runtime import atomic, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B_Operation_State_Sequential_Cost_Baseline_v0.1.md'
SPEC_SHA = 'F2CF9C7778B86A62F6801937B9C8634FF5935291EC59C06AAD5DCCC1F1DA70FA'
INHERITED = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\organisation_closure\B2_cost_prepare_20261003')
INHERITED_SHA = 'F85946A3794BD8AD031A46168954D057B4D2B30996FB20F25E906A648FF2F0FD'
INITIAL_SHA = '4F5FBC4C1B954C0BC2B7E377E60C367A2D608A71BBF00156AB31CA83A1E67A79'
FIRST_SHA = dict(P='662878816C472D491481662DA02FE6E3727D2E898F79D60A48D72A6482D5476A',
                H='FDF102CDF8D7AA9D70CCE920D3FDF503B381E2F2295A4333A8E8ECA6FB1F85C7')
SOURCE_COUNTS = parent.SOURCE_COUNTS
CODE = [Path(__file__), REPO/'v2/predictive_growth/operation_state_sequential.py', *parent.CODE]
CEILING, SECONDS, RSS_LIMIT = cost.CODEC_LIMIT, parent.SECONDS, parent.RSS_LIMIT


def code_identity(paths=CODE):
    return {p.relative_to(REPO).as_posix(): sha(p) for p in paths}


def inherited_inputs():
    if sha(INHERITED/'manifest.json') != INHERITED_SHA:
        raise ValueError('Inherited preparation manifest changed')
    manifest = check_manifest(INHERITED)
    if (manifest['stage'], manifest['outcome'], manifest['specification_sha256']) != (
            'prepare', 'source-cost-resolution-predictions-frozen', parent.SPEC_SHA):
        raise ValueError('Expected completed information-cost preparation')
    if manifest['execution_code'] != code_identity(parent.CODE):
        raise ValueError('Audited kernels changed since inherited preparation')
    initial = 'states/G_exact.bin'
    if manifest['artifacts'].get(initial) != INITIAL_SHA:
        raise ValueError('Exact source state identity differs')
    seeds = dict(initial=dict(path=str(INHERITED/initial), sha256=INITIAL_SHA), first={})
    rows = read(INHERITED/'operator_paths.json')
    for operator in ('P', 'H'):
        matches = [r for r in rows if (r['model'], r['operator']) == ('G_2097152', operator)]
        if len(matches) != 1:
            raise ValueError('Inherited first-operation domain differs')
        row = matches[0]
        name = f'operators/G_2097152_{operator}.bin'
        if (row['status'], row['step'], row['input_sha256'], row['output_file'],
                row['output_sha256'], manifest['artifacts'].get(name)) != (
                'exact-state-update', 1, INITIAL_SHA, name, FIRST_SHA[operator], FIRST_SHA[operator]):
            raise ValueError('Inherited first-operation identity differs')
        seeds['first'][operator] = dict(path=str(INHERITED/name), sha256=FIRST_SHA[operator],
                                        summary=row['summary'])
    return seeds


def task_base(run, identity, clock):
    return dict(run=str(run), identity=digest(identity), ceiling=CEILING,
        geometry=list(adapter.GEOMETRY), source_counts=list(SOURCE_COUNTS),
        seconds=max(1, SECONDS-clock.elapsed), rss=RSS_LIMIT)


def prepare(run, identity, clock, workers, seeds):
    atomic(run/'inputs.json', seeds)
    tasks = [dict(task_base(run, identity, clock), operator=op,
                  initial=seeds['initial'], first=seeds['first'][op]) for op in ('P', 'H')]
    results = schedule(sequential.path_worker, tasks, min(workers, 2), clock,
                       'P/H sequential paths; step progress below')
    rows = sorted((r for path in results for r in path), key=lambda r: (r['operator'], r['step']))
    sequential.validate_paths(run, rows, seeds, CEILING)
    atomic(run/'operator_paths.json', rows)
    parent.b2.write_csv(run/'cost_trajectory.csv', sequential.cost_rows(rows))
    atomic(run/'summary.json', dict(outcome='sequential-description-cost-states-frozen',
        horizon=sequential.HORIZON, planned_slots=len(rows),
        completed_states=sum(r['status'] == 'exact-state-update' for r in rows),
        codec_limited=any(r['status'] == 'codec-limit-exceeded' for r in rows),
        reference_answers_read=False, source_refresh=False, retrospective=True,
        whole_word_exact_baseline_not_reduced_law=True))
    return 'sequential-description-cost-states-frozen'


def evaluate(run, identity, clock, prepared):
    frozen = check_manifest(prepared)
    if (frozen['stage'], frozen['outcome'], frozen['execution_code'],
            frozen['specification_sha256']) != ('prepare',
            'sequential-description-cost-states-frozen', identity['code'], SPEC_SHA):
        raise ValueError('Frozen preparation code/specification differs')
    prepared_identity = read(prepared/'identity.json')
    comparable = lambda value: {k: v for k, v in value.items()
                               if k not in ('stage', 'prepared_manifest_sha256')}
    if comparable(prepared_identity) != comparable(identity):
        raise ValueError('Frozen preparation configuration differs')
    rows, seeds = read(prepared/'operator_paths.json'), read(prepared/'inputs.json')
    sequential.validate_paths(prepared, rows, seeds, CEILING)
    table = sequential.cost_rows(rows)
    parent.b2.write_csv(run/'cost_trajectory.csv', table)
    task = dict(task_base(run, identity, clock), rows=rows)
    reference = adapter.checkpoint(run/'reference_checkpoint.json', digest(identity))
    if reference is None:
        reference = schedule(adapter.reference_worker, [task], 1, clock,
                             'separate historical operation reference')[0]
        adapter.checkpoint(run/'reference_checkpoint.json', digest(identity), reference)
    expected = {(r['operator'], r['step']) for r in rows
                if r['status'] == 'exact-state-update' and r['step'] > 0}
    oracle = {(r['operator'], r['step']): r for r in reference['rows']}
    if (reference['status'] != 'complete' or set(oracle) != expected or
            len(oracle) != len(reference['rows'])):
        raise ValueError('Incomplete or duplicate historical reference')
    for key, row in oracle.items():
        saved = adapter.checkpoint(run/f'reference/{key[0]}_{key[1]}.json', digest(identity))
        if saved != row:
            raise ValueError('Historical reference checkpoint differs')
    comparisons = [dict(operator=r['operator'], step=r['step'],
        match=r['summary'] == oracle[r['operator'], r['step']]['summary'])
        for r in rows if (r['operator'], r['step']) in expected]
    valid = bool(comparisons) and all(r['match'] for r in comparisons)
    limited = any(r['status'] == 'codec-limit-exceeded' for r in rows)
    outcome = ('implementation-invalid' if not valid else
               'sequential-description-cost-codec-limited' if limited else
               'descriptive-sequential-description-cost-completed')
    atomic(run/'operator_reference.json', dict(reference=reference, comparisons=comparisons,
        verification_kind='historical-root-summary-comparison-not-full-word-equality'))
    atomic(run/'summary.json', dict(outcome=outcome, valid=valid, codec_limited=limited,
        trajectory=table, horizon=sequential.HORIZON, comparisons=len(comparisons),
        retrospective=True, reduced_law_demonstrated=False, no_B24_forecast=True,
        no_p_values=True, codec_ceiling_bytes=CEILING))
    lines = ['# B3 sequential description-cost baseline', '', f'Outcome: {outcome}', '',
        'P and H are separate constituent paths, not complete HSI iterations.',
        'States retain the whole word; cost is fixed-codec serialized bytes, not entropy or RAM.', '',
        '| Operator | Pass | Status | Bytes | Delta | Observable bits | Reachable records |',
        '| --- | ---: | --- | ---: | ---: | ---: | ---: |']
    for r in table:
        values = [r[k] for k in ('operator', 'step', 'status', 'description_bytes',
                                 'delta_bytes', 'observable_bits', 'reachable_records')]
        lines.append('| '+' | '.join('-' if v is None else str(v) for v in values)+' |')
    lines += ['', f'Historical root-summary comparisons: {len(comparisons)}.',
        'These are not independent bit-by-bit equality certificates.',
        'A codec stop leaves a finite trajectory incomplete; no automatic budget or horizon expansion.',
        'No minimal grammar, asymptotic exponent, reduced closure, physical claim or future-iteration forecast.']
    atomic(run/'report.md', ('\n'.join(lines)+'\n').encode())
    return outcome


def synthetic_checks():
    from v2.predictive_growth.organisation_oracle import hybrid, labelled_source
    g = sequential.graph.Graph()
    tokens = {'(': g.add(sequential.graph.OPEN), ')': g.add(sequential.graph.CLOSE),
              '0': g.add(sequential.graph.RUN, (1, 0)), '1': g.add(sequential.graph.RUN, (1, 1))}
    text = '((01)11)'*8
    g.root = g.join([tokens[c] for c in text])
    import re
    for operator in ('P', 'H'):
        payload, expected = g.encode(65536), text
        for _ in range(sequential.HORIZON):
            payload, reason, _ = cost.advance_probe(payload, 65536, operator, (31, 13, 2))
            if payload is None:
                raise AssertionError(f'Synthetic sequential stop: {reason}')
            expected = (re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', expected)
                        if operator == 'P' else ''.join(
                            r[0] for r in hybrid(labelled_source(expected, 'synthetic'), 31, 13, 2)))
            parsed = sequential.graph.decode(payload, 65536)
            words = {}
            for i in parsed.order():
                tag, data = parsed.nodes[i]
                words[i] = ('' if tag == sequential.graph.EMPTY else '(' if tag == sequential.graph.OPEN
                    else ')' if tag == sequential.graph.CLOSE else
                    str(int(data[1] > 0))*data[0] if tag == sequential.graph.RUN else
                    words[data[0]]+words[data[1]])
            if words[parsed.root] != expected:
                raise AssertionError('Synthetic sequential word comparison failed')
    return dict(passed=True, source='synthetic-only', paths=2, passes_per_path=sequential.HORIZON)


class RunBudget(adapter.ActiveBudget):
    def persist(self):
        atomic(self.run/'runtime.json', dict(elapsed_seconds=self.elapsed,
            peak_rss_bytes=self.peak, clock_model='system-active-time-excluding-suspend'))

    def sample(self):
        rss = super().sample()
        now = adapter.active_seconds()
        if now-getattr(self, 'persisted', 0) >= 10:
            self.persist()
            self.persisted = now
        return rss


def run_stage(args):
    if not args.execute:
        raise ValueError('Execution requires --execute')
    if not 1 <= args.workers <= 4:
        raise ValueError('Choose 1..4 workers')
    if sha(SPEC) != SPEC_SHA:
        raise ValueError('Sequential baseline specification changed')
    run = args.run_dir.resolve()
    inherited = INHERITED.resolve()
    if run == inherited or run in inherited.parents or inherited in run.parents:
        raise ValueError('Output must not overlap the inherited run')
    identity = dict(schema=1, stage=args.stage, code=code_identity(), specification_sha256=SPEC_SHA,
        inherited_manifest_sha256=INHERITED_SHA, horizon=sequential.HORIZON,
        codec_ceiling_bytes=CEILING, geometry=list(adapter.GEOMETRY), source_counts=list(SOURCE_COUNTS),
        rss_limit_bytes=RSS_LIMIT, active_seconds_limit=SECONDS)
    prepared = None
    if args.stage == 'evaluate':
        if args.prepared_run is None or args.prepared_manifest_sha256 is None:
            raise ValueError('Evaluate requires --prepared-run and --prepared-manifest-sha256')
        prepared = args.prepared_run.resolve()
        if run == prepared or run in prepared.parents or prepared in run.parents:
            raise ValueError('Evaluate requires a separate, non-nested directory')
        if sha(prepared/'manifest.json') != args.prepared_manifest_sha256.upper():
            raise ValueError('Frozen preparation manifest changed')
        identity['prepared_manifest_sha256'] = args.prepared_manifest_sha256.upper()
    if args.stage == 'prepare':
        print('[inputs] Checking the audited cost manifest and saved states; no snapshot scan', flush=True)
    seeds = inherited_inputs() if args.stage == 'prepare' else None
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
            print(f'[completed/reused] {result["outcome"]}; immutable inventory verified', flush=True)
            return result['outcome']
        prior = read(run/'runtime.json') if (run/'runtime.json').exists() else {}
        clock = RunBudget(run, prior.get('elapsed_seconds', 0), SECONDS, RSS_LIMIT)
        clock.peak = prior.get('peak_rss_bytes', 0)
        print(f'[start] B3 / {args.stage}; separate P/H paths, four passes; whole-word baseline', flush=True)
        print('Output:', run, flush=True)
        print('Limits: 20 GiB sampled aggregate RSS; 16 MiB codec; 24 active hours; no snapshots.', flush=True)
        print('Resume: & '+' '.join("'"+str(x).replace("'", "''")+"'" for x in [sys.executable, *sys.argv]), flush=True)
        print('Verified steps resume; an interrupted step restarts. First-pass states are reused.', flush=True)
        try:
            atomic(run/'fixtures.json', synthetic_checks())
            if args.stage == 'fixtures':
                outcome = 'synthetic-sequential-cost-checks-passed'
            elif args.stage == 'prepare':
                outcome = prepare(run, identity, clock, args.workers, seeds)
            else:
                outcome = evaluate(run, identity, clock, prepared)
            clock.show('completed', 1, 1, 0, time.monotonic(), True)
        except BaseException as exc:
            clock.persist()
            atomic(run/'progress.json', dict(status='stopped', error=repr(exc), elapsed_seconds=clock.elapsed))
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the same command.', flush=True)
            raise
        clock.persist()
        atomic(run/'progress.json', dict(status='completed', outcome=outcome,
            elapsed_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        artifacts = {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*'))
                     if p.is_file() and p.name != 'manifest.json'}
        atomic(run/'manifest.json', dict(stage=args.stage, outcome=outcome, artifacts=artifacts,
            execution_code=identity['code'], specification_sha256=SPEC_SHA,
            created_utc=datetime.now(timezone.utc).isoformat(), python=platform.python_version(),
            elapsed_seconds=clock.elapsed, peak_rss_bytes=clock.peak, argv=sys.argv))
        print('Outcome:', outcome, flush=True)
        print('Manifest SHA-256:', sha(run/'manifest.json'), flush=True)
        if args.stage == 'prepare':
            print('STOP: evaluate separately; no tuning after opening reference answers.', flush=True)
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
