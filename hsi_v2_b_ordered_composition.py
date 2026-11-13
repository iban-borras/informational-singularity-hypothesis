"""B5 synthetic instrument ONLY. There is deliberately no HSI/source stage."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import os
import platform
import sys
import time

from v2.predictive_growth import ordered_composition_bench as bench
from v2.predictive_growth.runtime import Budget, atomic, canonical, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B_Ordered_Composition_Experiment_Design_v0.1.md'
SPEC_SHA = 'DC5FA93A6E87AE4CC777789D41523ECD6E95D894BA80B0F8097E7A81D5F57514'
AUTH = REPO.parent/'msgs/20261006T2244_iban_to-ariadna-grace-sofia_b5-synthetic-implementation-authorized.md'
AUTH_SHA = 'CDEADC7BB601CF971866F36C9F6D5B9EE40E7504554543AE5AE3B733ACF96A58'
CODE = [Path(__file__), *[REPO/'v2/predictive_growth'/name for name in (
    'ordered_composition.py', 'ordered_composition_oracle.py', 'ordered_composition_bench.py',
    'operation_state.py', 'operation_state_graph.py', 'runtime.py')], REPO/'tests/test_ordered_composition.py']
SECONDS, RSS_LIMIT = 24*3600, 20*2**30
OUTCOME = 'synthetic-ordered-composition-instrument-verified'


def active_seconds():
    if os.name != 'nt':
        return time.monotonic()
    import ctypes
    ticks = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value/10_000_000


class SyntheticBudget(Budget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.started = active_seconds()
        self.phases = {}

    @property
    def elapsed(self):
        return self.previous+active_seconds()-self.started

    def show(self, phase, done, total, active, phase_start, force=False):
        rss = self.sample()
        now = time.monotonic()
        if not force and now-self.last < 10:
            return
        self.last = now
        start = self.phases.setdefault((phase, phase_start), active_seconds())
        seconds = active_seconds()-start
        rate = done/seconds if seconds else 0
        eta = 0 if done == total else None
        reason = None if eta == 0 else 'unequal fixture costs; completed-job rate cannot predict remaining work'
        event = dict(phase=phase, completed=done, total=total, workers=active,
                     phase_seconds=seconds, elapsed_seconds=self.elapsed, eta_seconds=eta,
                     eta_reason=reason, jobs_per_second=rate, rss_bytes=rss, peak_rss_bytes=self.peak)
        print(f'[{phase}] {done}/{total} cases | {self.elapsed:.1f}s active | '
              f'{rate:.3f} cases/s | ETA {"0.0s" if eta == 0 else "unavailable: "+reason} | '
              f'RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        with (self.run/'events.jsonl').open('ab') as stream:
            stream.write(canonical(event))
        atomic(self.run/'progress.json', event)


def checkpoint(path, identity, case):
    if not path.exists():
        return None
    data = read(path)
    if (data.get('identity_sha256') != identity or data.get('case') != case or
            data.get('payload_sha256') != digest(data.get('payload'))):
        raise ValueError(f'Changed/corrupt checkpoint: {path}; keep it and inspect')
    return data


def worker(task):
    path, case = Path(task['path']), task['case']
    existing = checkpoint(path, task['identity'], case)
    if existing is not None:
        return existing
    clock = SyntheticBudget(path.parent, seconds=task['seconds'], rss_limit=RSS_LIMIT)
    payload = bench.execute_case(case, clock.sample)
    clock.sample()
    result = dict(identity_sha256=task['identity'], case=case, payload=payload,
                  payload_sha256=digest(payload), active_seconds=clock.elapsed,
                  sampled_peak_rss_bytes=clock.peak)
    atomic(path, result)
    return result


def validate_results(results):
    if len(results) != len(bench.registry()) or [r['case'] for r in results] != bench.registry():
        raise ValueError('Incomplete or reordered synthetic case domain')
    exhaustive = [r['payload'] for r in results if r['case']['kind'] == 'exhaustive']
    totals = {k: sum(r[k] for r in exhaustive) for k in ('words', 'partitions', 'comparisons')}
    if totals != dict(words=5461, partitions=149797, comparisons=599188):
        raise AssertionError('Exhaustive coverage differs, including four empty-word comparisons')
    planted = {(r['case']['q'], r['case']['arrangement']): r['payload'] for r in results
               if r['case']['kind'] == 'planted'}
    order_rows = []
    for q in (1, 4, 16, 64):
        rows = [planted[q, a] for a in ('grouped', 'cyclic', 'debruijn')]
        for field in ('original_bits', 'original_ones', 'event_inventory'):
            if any(r[field] != rows[0][field] for r in rows):
                raise AssertionError('Planted order comparison changed its ingredients')
        scores = [r['references']['Rq']['score'] for r in rows]
        if len({digest(r['pairs']) for r in rows}) != 3 or len(set(scores)) != 3:
            raise AssertionError('Instrument failed to distinguish planted order')
        order_rows.append(dict(q=q, grouped=scores[0], cyclic=scores[1], debruijn=scores[2],
            envelope_flags={r['arrangement']: r['references']['Rq-env']['flags'] for r in rows}))
    return dict(outcome=OUTCOME, synthetic_only=True, hsi_payload_reads=0,
                exhaustive=totals, nonempty_comparisons=599184, order_rows=order_rows,
                cases=len(results), no_linear_complexity_claim=True,
                no_statistical_inference=True, hsi_execution_authorized=False)


def identity():
    if sha(SPEC) != SPEC_SHA or sha(AUTH) != AUTH_SHA:
        raise ValueError('Design or synthetic authority changed')
    return dict(schema_version=1, stage='synthetic', specification_sha256=SPEC_SHA,
                authorization_sha256=AUTH_SHA,
                code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
                cases=bench.registry(), python=sys.version,
                prng='CPython Random / MT19937 / randrange getrandbits rejection / Fisher-Yates',
                active_seconds_ceiling=SECONDS, aggregate_rss_ceiling_bytes=RSS_LIMIT,
                trace_file_ceiling_bytes=100*2**30)


def execute(run, workers):
    frozen = identity()
    token = digest(frozen)
    if (run/'manifest.json').exists():
        manifest = check_manifest(run)
        if read(run/'identity.json') != frozen or manifest['outcome'] != OUTCOME:
            raise ValueError('Completed run identity/outcome differs')
        print(f'[verified complete] {len(bench.registry())} synthetic cases; no work repeated')
        print(f'Manifest SHA-256: {sha(run/"manifest.json")}')
        return
    if (run/'identity.json').exists() and read(run/'identity.json') != frozen:
        raise ValueError('Run identity changed; use a new directory, do not replace checkpoints')
    atomic(run/'identity.json', frozen)
    progress = read(run/'progress.json') if (run/'progress.json').exists() else {}
    previous = progress.get('active_elapsed_seconds', progress.get('elapsed_seconds', 0))
    if not isinstance(previous, (int, float)) or not 0 <= previous <= SECONDS:
        raise ValueError('Invalid cumulative active-time record')
    clock = SyntheticBudget(run, previous=previous, seconds=SECONDS, rss_limit=RSS_LIMIT)
    tasks, completed = [], {}
    for i, case in enumerate(bench.registry()):
        path = run/'jobs'/f'{i:03}.json'
        saved = checkpoint(path, token, case)
        if saved is not None:
            completed[i] = saved
        else:
            tasks.append(dict(path=str(path), case=case, identity=token,
                              seconds=max(1, SECONDS-clock.elapsed)))
    print(f'[start] B5 synthetic ONLY; {len(bench.registry())} fixed cases; workers {workers}', flush=True)
    print(f'Output: {run}', flush=True)
    print(f'[resume] {len(completed)}/{len(bench.registry())} verified checkpoints; interrupted case restarts', flush=True)
    try:
        schedule(worker, tasks, workers, clock, 'synthetic ancestry / order / H / resources')
        results = [checkpoint(run/'jobs'/f'{i:03}.json', token, case)
                   for i, case in enumerate(bench.registry())]
        summary = validate_results(results)
        atomic(run/'summary.json', summary)
        atomic(run/'environment.json', dict(platform=platform.platform(), logical_cpus=os.cpu_count(),
                                            requested_workers=workers, python=sys.version))
        atomic(run/'data.json', [dict(case=r['case'], payload=r['payload'], payload_sha256=r['payload_sha256'])
                                for r in results])
        atomic(run/'progress.json', dict(status='completed', completed=len(results), total=len(results),
            active_elapsed_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
        artifacts = {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*'))
                     if p.is_file() and p.name != 'manifest.json'}
        if sum((run/p).stat().st_size for p in artifacts) > 100*2**30:
            raise RuntimeError('Trace file ceiling exceeded')
        atomic(run/'manifest.json', dict(schema_version=1, stage='synthetic', outcome=OUTCOME,
            identity_sha256=token, artifacts=artifacts, completed_utc=datetime.now(timezone.utc).isoformat()))
        check_manifest(run)
        print(f'[completed] {len(results)}/{len(results)} synthetic cases | {clock.elapsed:.1f}s active | '
              f'peak sampled RAM {clock.peak/2**20:.0f} MiB', flush=True)
        print(f'Outcome: {OUTCOME}')
        print(f'Manifest SHA-256: {sha(run/"manifest.json")}')
        print('STOP: no HSI read or source adaptation follows automatically.')
    except BaseException as exc:
        atomic(run/'progress.json', dict(status='stopped', reason=repr(exc),
              active_elapsed_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
        print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the same command.', flush=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('synthetic',), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Execution requires --execute; this CLI has no HSI stage')
    run = args.run_dir.resolve()
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        execute(run, args.workers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
