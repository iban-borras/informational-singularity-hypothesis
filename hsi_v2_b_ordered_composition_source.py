"""B5 whole B23/B24 descriptive analysis. Reuse exact states; never regenerate snapshots."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import io
from pathlib import Path
import sys
import time

import numpy as np
from numba import __version__ as numba_version

from hsi_v2_b_ordered_composition import SyntheticBudget, active_seconds
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import ordered_composition as core
from v2.predictive_growth import ordered_composition_oracle as oracle
from v2.predictive_growth import ordered_composition_source as source
from v2.predictive_growth import ordered_composition_production as production
from v2.predictive_growth.runtime import atomic, canonical, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
SPEC = REPO.parent/'docs/HSI_v2_B_Ordered_Composition_Experiment_Design_v0.1.md'
SPEC_SHA = 'DC5FA93A6E87AE4CC777789D41523ECD6E95D894BA80B0F8097E7A81D5F57514'
AUTH = REPO.parent/'msgs/20261007T0930_iban_to-ariadna-grace-sofia_b5-real-data-direct-implementation.md'
ROOT = Path('D:/Iban/Projectes/HSI/results/hsi_v2')
BINDING = dict(
    b23_manifest=str(ROOT/'organisation_closure/B2_cost_prepare_20261003/manifest.json'),
    b23_manifest_sha256='F85946A3794BD8AD031A46168954D057B4D2B30996FB20F25E906A648FF2F0FD',
    b23_state=str(ROOT/'organisation_closure/B2_cost_prepare_20261003/states/G_exact.bin'),
    b23_state_sha256='4F5FBC4C1B954C0BC2B7E377E60C367A2D608A71BBF00156AB31CA83A1E67A79',
    history=str(REPO/'results/hsi_v2/growth_blocks/historical_reconstruction_20260921_v2/predictions_before_log.json'),
    history_sha256='9011AEA58F13815D5E013729BBC842D987DFA5FDA21EBAF4304E4BBB8205C291')
CODE = [Path(__file__), REPO/'hsi_v2_b_ordered_composition.py', *[
    REPO/'v2/predictive_growth'/name for name in ('ordered_composition.py',
        'ordered_composition_source.py', 'ordered_composition_production.py',
        'ordered_composition_oracle.py', 'operation_state.py', 'operation_state_graph.py', 'runtime.py')]]
SECONDS, RSS_LIMIT, DISK_LIMIT = 24*3600, 20*2**30, 100*2**30
OUTCOME = 'descriptive-whole-source-ordered-composition-completed'
_CACHE = None
MEMORY_PATCH = REPO.parent/'docs/patches/b5_memory_20261007/patch.json'
MEMORY_PATCH_FROM = {
    'hsi_v2_b_ordered_composition_source.py': '7E32C8AC9BD3A07CF76EEF95C41105B0EE0FBF97CD002A2F75C2EC27C80D3798',
    'v2/predictive_growth/ordered_composition_production.py': '1E2E4314C6923BB4FAFA703905B50FAF22A53F980AF8AE00948D7EB0860DC2F8'}


class RunBudget(SyntheticBudget):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.last_disk = 0
        self.last_save = 0
        self.current_phase = None

    def sample(self):
        rss = super().sample()
        now = time.monotonic()
        if now-self.last_save > 10:
            self.last_save = now
            atomic(self.run/'budget.json', dict(active_elapsed_seconds=self.elapsed,
                   sampled_peak_rss_bytes=self.peak))
            if self.current_phase:
                print(f'[{self.current_phase}] {self.elapsed/60:.1f} active min | '
                      f'RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | '
                      'ETA unavailable: symbolic pass in progress', flush=True)
        if now-self.last_disk > 60:
            self.last_disk = now
            size = 0
            for p in self.run.rglob('*'):
                if p.name.endswith('.partial'):
                    continue
                try:
                    if p.is_file():
                        size += p.stat().st_size
                except FileNotFoundError:
                    continue  # A worker atomically replaced a transient file.
            if size > DISK_LIMIT:
                raise RuntimeError('100 GiB trace-file ceiling reached; preserve checkpoints')
        return rss

    def show(self, phase, done, total, active, phase_start, force=False):
        rss = self.sample()
        now = time.monotonic()
        if not force and now-self.last < 10:
            return
        self.last = now
        start = self.phases.setdefault((phase, phase_start), active_seconds())
        elapsed = active_seconds()-start
        eta = '0.0 min' if done == total else 'unavailable: scale/phase job costs differ'
        print(f'[{phase}] {done}/{total} jobs | {self.elapsed/60:.1f} active min | '
              f'{done/elapsed if elapsed else 0:.3f} jobs/s | ETA {eta} | '
              f'RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(status='running', phase=phase, completed=done, total=total,
                     active_elapsed_seconds=self.elapsed, sampled_peak_rss_bytes=self.peak,
                     workers_active=active, eta_seconds=0 if done == total else None)
        atomic(self.run/'progress.json', event)
        with (self.run/'events.jsonl').open('ab') as stream:
            stream.write(canonical(event))


def save_array(path, value):
    stream = io.BytesIO()
    np.save(stream, value, allow_pickle=False)
    atomic(path, stream.getvalue())


def save_arrays(path, values):
    stream = io.BytesIO()
    np.savez(stream, **values)
    atomic(path, stream.getvalue())


def checkpoint(folder, identity):
    folder = Path(folder)
    path = folder/'receipt.json'
    if not path.exists():
        return None
    data = read(path)
    if data['identity'] != identity or data['payload_sha256'] != digest(data['payload']):
        raise ValueError(f'Job identity/receipt changed: {folder}')
    for name, expected in data['artifacts'].items():
        p = (folder/name).resolve()
        if folder.resolve() not in p.parents or sha(p) != expected:
            raise ValueError(f'Changed job artifact: {p}')
    return data


def finish_job(folder, identity, payload):
    folder = Path(folder)
    data = dict(identity=identity, payload=payload, payload_sha256=digest(payload),
                artifacts={p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob('*'))
                           if p.is_file() and p.name != 'receipt.json' and not p.name.endswith('.partial')})
    atomic(folder/'receipt.json', data)
    return data


def preflight():
    checks = 0
    for text in ('((01)(111))0(11)', '()(()))((0)1', '1'*99, '('*40+'1'+')'*40):
        t = core.Trace()
        root = t.from_text(text)
        index = None
        for h in source.HORIZONS:
            out = t.advance(root, h)
            index = production.arrays(t)
            for ownership in production.OWNERSHIP:
                cuts, events = production.query(index, root, out, t.nodes[root].summary.bits, 4, 0, ownership)
                expected = oracle.events(text, h, list(map(int, cuts[:, 1])))
                if [tuple(map(int, row[:6])) for row in events] != expected:
                    raise AssertionError('Compiled original-coordinate queries differ from literal oracle')
                checks += 1
    labels, strata = [0, 0, 1, 2, 1, 2, 0, 0], [0, 0, 1, 1, 0, 1, 2, 2]
    a, b = core.PairMean(labels, strata), production.IndexedMean(labels, strata)
    for x in range(3):
        for y in range(3):
            if abs(a.at(x, y)-b.at(x, y)) > 1e-12:
                raise AssertionError('Indexed envelope mean differs from reference')
    return dict(compiled_fixture_match=True, ancestry_comparisons=checks, mean_comparisons=9,
                compiled_signatures=list(map(str, production._select.signatures)))


def identity():
    if sha(SPEC) != SPEC_SHA:
        raise ValueError('Scientific design identity changed')
    return dict(schema_version=1, stage='whole-source-B5', specification_sha256=SPEC_SHA,
                authorization_sha256=sha(AUTH), source_binding=BINDING,
                code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
                python=sys.version, numpy=np.__version__, numba=numba_version,
                ell=list(production.ELL), phase_quarters=list(production.PHASES),
                ownership=list(production.OWNERSHIP), horizons=list(source.HORIZONS),
                q=[1, 4, 16, 64], reference_seeds=list(range(1, 32)),
                geometry=list(source.GEOMETRY), aggregate_rss_bytes=RSS_LIMIT,
                active_seconds=SECONDS, trace_file_bytes=DISK_LIMIT, trace_nodes=source.NODE_LIMIT,
                descriptive_only=True, independent_B24_payload_equality_claim=False,
                genealogy_maps='B24 retained B23 prefix and first appended uncollapsed frame only')


def bind_execution(run, frozen, resume_memory_patch=False):
    path, patch = run/'identity.json', run/'memory_patch_20261007.json'
    if not path.exists():
        if resume_memory_patch:
            raise ValueError('Memory-patch resume requires an existing predecessor run')
        atomic(path, frozen)
        return frozen
    stored = read(path)
    if stored == frozen:
        return stored
    if not patch.exists() and not resume_memory_patch:
        raise ValueError('Run code/configuration changed; use the explicit recorded memory-patch resume only')
    old, new = stored['code'], frozen['code']
    changed = {k for k in old.keys() | new.keys() if old.get(k) != new.get(k)}
    if (changed != MEMORY_PATCH_FROM.keys() or
            any(old.get(k) != v for k, v in MEMORY_PATCH_FROM.items()) or
            stored | {'code': new} != frozen):
        raise ValueError('Resume differs beyond the two approved memory-patch code files')
    specification = read(MEMORY_PATCH)
    if (specification['from_code'] != MEMORY_PATCH_FROM or
            specification['to_code'] != {k: new[k] for k in MEMORY_PATCH_FROM}):
        raise ValueError('Memory-patch release code differs from its recorded tested identity')
    record = dict(schema_version=1, patch='B5-H-memory-20261007',
                  predecessor_identity_sha256=digest(stored), execution_identity=frozen,
                  patch_specification_sha256=sha(MEMORY_PATCH))
    if patch.exists():
        previous = read(patch)
        previous.pop('previous_progress', None)
        if previous != record:
            raise ValueError('Recorded memory-patch execution identity changed')
    else:
        if (run/'manifest.json').exists():
            raise ValueError('Do not apply a memory patch to an already completed run')
        progress = run/'progress.json'
        atomic(patch, record | {'previous_progress': read(progress) if progress.exists() else None})
        print('[memory patch] Recorded new execution code; original identity and completed checkpoints preserved', flush=True)
    return stored


def job_key(depth, ell, phase, ownership, h):
    return f'B{depth}-e{ell.bit_length()-1:02}-p{phase}-{ownership}-h{h:02}'


def worker(task):
    global _CACHE
    folder = Path(task['folder'])
    existing = checkpoint(folder, task['identity'])
    if existing is not None:
        return existing
    folder.mkdir(parents=True, exist_ok=True)
    clock = RunBudget(folder, seconds=task['seconds'], rss_limit=RSS_LIMIT)
    path = Path(task['trace'])
    source.checked_file(path, task['trace_sha256'], 1 << 30)
    if task['kind'] == 'order':
        cache_key = str(path), task['trace_sha256']
        if _CACHE is None or _CACHE[0] != cache_key:
            _CACHE = None
            t, (original, out) = source.decode_trace(path.read_bytes(), clock.sample)
            _CACHE = cache_key, t, original, out, production.arrays(t)
        _, t, original, out, index = _CACHE
        t.guard = clock.sample
        ell, phase, ownership = task['ell'], task['phase'], task['ownership']
        cuts, events = production.query(index, original, out, t.nodes[original].summary.bits,
                                        ell, phase, ownership, clock.sample)
        save_array(folder/'cuts.npy', cuts)
        save_array(folder/'events.npy', events)
        lineage = production.event_lineage(events, task['depth'], task.get('predecessor'))
        save_array(folder/'event_lineage.npy', lineage)
        rows, tables, instance_arrays = [], {}, {}
        for q in (1, 4, 16, 64):
            clock.sample()
            p = production.package_events(events, ell, q)
            m = len(p['labels'])
            instances = np.empty((m, 6), dtype=np.int64)
            strata = []
            for j in range(m):
                start, stop = j*q, (j+1)*q
                bs, be = int(events[start, 2]), int(events[stop-1, 3])
                g = bs//(16*ell)
                strata.append(g)
                instances[j] = (start, stop, bs, be, g, p['labels'][j])
            instance_arrays[f'q{q:02}'] = instances
            refs = {name: production.references(p, f'{task["key"]}/q{q}/{name}', group, clock.sample)
                    for name, group in (('Rq', None), ('Rq-env', strata))}
            tables[f'q{q:02}'] = dict(dictionary=p['dictionary'], pairs=production.pair_table(p['labels']), references=refs)
            spans = instances[:, 3]-instances[:, 2]
            rows.append(dict(q=q, packages=m, tail_events=p['tail_events'],
                tail_event_ids=list(range(q*m, len(events))), retained_types=p['retained_types'],
                rare_words=p['rare_words'], rare_fraction=p['rare_words']/m if m else None,
                actual_word_span_bits_min=int(spans.min()) if m else None,
                actual_word_span_bits_max=int(spans.max()) if m else None, references=refs))
        save_arrays(folder/'instances.npz', instance_arrays)
        atomic(folder/'word_tables.json', tables)
        known = int(np.count_nonzero(lineage[:, 0]))
        payload = dict(key=task['key'], depth=task['depth'], ell=ell, phase_quarters=phase,
            ownership=ownership, horizon=task['horizon'], cuts=len(cuts), events=len(events),
            event_fields=list(production.EVENT_FIELDS),
            cut_fields=['original_bit_cut', 'original_structural_cut'],
            instance_fields=['first_event_id', 'stop_event_id', 'original_bit_start', 'original_bit_stop', 'slot_stratum', 'label'],
            lineage_fields=['copy_kind', 'B23_start', 'B23_stop', 'B23_bit_start', 'B23_bit_stop'],
            copy_kinds={'0': 'unknown', '1': 'retained-B23-prefix', '2': 'first-uncollapsed-frame-B23-copy'},
            footprint_chars=sum(int(e[1]-e[0]) for e in events),
            footprint_bits=sum(int(e[3]-e[2]) for e in events),
            rank_counts={str(k): v for k, v in sorted(Counter(int(e[4]) for e in events).items())},
            source_chars=t.nodes[original].summary.chars, source_bits=t.nodes[original].summary.bits,
            ell_over_N=ell/t.nodes[original].summary.bits,
            genealogy='only retained prefix and first uncollapsed B23 copy certified; all other support unknown',
            certified_genealogy_events=known, unknown_genealogy_events=len(events)-known,
            q_rows=rows, no_statistical_inference=True)
    else:
        _CACHE = None
        t, (original, _) = source.decode_trace(path.read_bytes(), clock.sample)
        parent = checkpoint(task['cut_folder'], task['identity'])
        if parent is None:
            raise ValueError('Missing checked P^1 cut checkpoint for H')
        cuts = np.load(Path(task['cut_folder'])/'cuts.npy', allow_pickle=False)
        payload = production.hybrid_rows(t, original, cuts[:, 1], source.GEOMETRY, clock.sample)
        payload.update(key=task['key'], depth=task['depth'], ell=task['ell'],
                       phase_quarters=task['phase'], ownership=task['ownership'])
        atomic(folder/'ledger.json', payload)
        payload = {k: v for k, v in payload.items() if k != 'chunks'} | dict(chunks=len(payload['chunks']))
    clock.sample()
    atomic(folder/'budget.json', dict(status='completed', active_elapsed_seconds=clock.elapsed,
                                    sampled_peak_rss_bytes=clock.peak))
    print(f'[checkpoint] {"H ledger" if task["kind"] == "hybrid" else "order"} {task["key"]} complete', flush=True)
    return finish_job(folder, task['identity'], payload)


def tasks_for(run, token, traces, clock, hybrid=False):
    tasks = []
    for depth in (23, 24):
        for h in ((1,) if hybrid else source.HORIZONS):
            meta = traces[str(depth)][str(h)]
            for ell in production.ELL:
                for phase in production.PHASES:
                    for ownership in production.OWNERSHIP:
                        key = job_key(depth, ell, phase, ownership, h)
                        folder = run/('hybrid' if hybrid else 'rows')/key
                        if checkpoint(folder, token) is not None:
                            continue
                        tasks.append(dict(folder=str(folder), key=key, identity=token,
                            trace=str(run/f'traces/B{depth}/h{h:02}.bin'), trace_sha256=meta['sha256'],
                            kind='hybrid' if hybrid else 'order', depth=depth, horizon=h,
                            ell=ell, phase=phase, ownership=ownership,
                            predecessor=traces['23']['1']['input_summary'],
                            cut_folder=str(run/'rows'/key), seconds=max(1, SECONDS-clock.elapsed)))
    return tasks


def summarize(run, token):
    rows, hrows = [], []
    for depth in (23, 24):
        for h in source.HORIZONS:
            for ell in production.ELL:
                for phase in production.PHASES:
                    for ownership in production.OWNERSHIP:
                        key = job_key(depth, ell, phase, ownership, h)
                        result = checkpoint(run/'rows'/key, token)
                        if result is None:
                            raise ValueError(f'Incomplete fixed row domain: {key}')
                        p = result['payload']
                        for q in p['q_rows']:
                            rows.append({k: p[k] for k in ('key', 'depth', 'ell', 'phase_quarters',
                                'ownership', 'horizon', 'cuts', 'events', 'footprint_bits', 'ell_over_N')} | q)
                        if h == 1:
                            receipt = checkpoint(run/'hybrid'/key, token)
                            if receipt is None:
                                raise ValueError(f'Incomplete historical-H domain: {key}')
                            hp = receipt['payload']
                            hrows.append({k: hp[k] for k in ('key', 'depth', 'ell', 'phase_quarters',
                                'ownership', 'pretrim_footprint_union_chars', 'common_partition_union_chars')})
            print(f'[readout] B@{depth} horizon {h}: fixed rows verified', flush=True)
    return dict(outcome=OUTCOME, descriptive_only=True, complete_source_depths=[23, 24],
                ordered_rows=rows, hybrid_rows=hrows, comparisons_are_not_independent=True,
                reference_ranges_are_not_confidence_intervals=True,
                no_physical_geometry_or_infinite_fractality_claim=True,
                no_independent_snapshot_payload_equality_claim=True)


def execute(run, workers, stage, resume_memory_patch=False):
    frozen = identity()
    if (run/'manifest.json').exists():
        check_manifest(run)
        bind_execution(run, frozen, resume_memory_patch)
        print(f'[verified complete] Whole B23/B24 B5; manifest {sha(run/"manifest.json")}')
        return
    token = digest(bind_execution(run, frozen, resume_memory_patch))
    previous = max((read(run/name).get('active_elapsed_seconds', 0)
                    for name in ('progress.json', 'budget.json') if (run/name).exists()), default=0)
    if not isinstance(previous, (int, float)) or not 0 <= previous <= SECONDS:
        raise ValueError('Invalid cumulative active-time record')
    clock = RunBudget(run, previous=previous, seconds=SECONDS, rss_limit=RSS_LIMIT)
    print('[start] B5 complete B@23/B@24; exact compressed operation dependencies; descriptive ONLY', flush=True)
    print(f'Output: {run}\nLimits: 20 GiB sampled aggregate RSS; {workers} workers; 24 active h; 100 GiB trace files', flush=True)
    print('No raw snapshot reads/regeneration. Verified checkpoints resume; an interrupted job restarts.', flush=True)
    try:
        fixtures = preflight()
        atomic(run/'compiled_fixtures.json', fixtures)
        prepared = run/'preparation.json'
        if not prepared.exists():
            if stage == 'analyse':
                raise ValueError('Run prepare or run first; no automatic unbound source substitute')
            clock.current_phase = 'complete source binding'
            sources = source.source_states(BINDING, run/'sources', clock.sample)
            traces = {}
            for depth in (23, 24):
                clock.current_phase = f'B@{depth} original-ancestry trace'
                trace_identity = digest(dict(identity=token, source_sha256=sources[depth-23]['state_sha256']))
                records = source.prepare_trace(run/f'sources/B{depth}.bin', run/f'traces/B{depth}',
                                               trace_identity, clock.sample)
                traces[str(depth)] = {str(r['horizon']): r for r in records}
            payload = dict(identity=token, sources=sources, traces=traces)
            atomic(prepared, dict(payload=payload, payload_sha256=digest(payload)))
        p = read(prepared)
        if p['payload_sha256'] != digest(p['payload']) or p['payload']['identity'] != token:
            raise ValueError('Preparation identity changed')
        for s in p['payload']['sources']:
            source.checked_file(run/f'sources/B{s["depth"]}.bin', s['state_sha256'], source.CODEC_LIMIT)
        traces = p['payload']['traces']
        clock.current_phase = None
        for depth in (23, 24):
            for h in source.HORIZONS:
                source.checked_file(run/f'traces/B{depth}/h{h:02}.bin', traces[str(depth)][str(h)]['sha256'], 1 << 30)
        if stage == 'prepare':
            atomic(run/'progress.json', dict(status='prepared', active_elapsed_seconds=clock.elapsed,
                                            sampled_peak_rss_bytes=clock.peak, workers_active=0))
            print('[prepared] Complete sources and all six horizons saved; analyse reuses them.', flush=True)
            return
        h_total = 2*len(production.ELL)*len(production.PHASES)*len(production.OWNERSHIP)
        order_total = h_total*len(source.HORIZONS)
        for hybrid, phase, total in ((False, 'ordered event words / references', order_total),
                                      (True, 'phase-locked historical H', h_total)):
            tasks = tasks_for(run, token, traces, clock, hybrid)
            print(f'[resume] {total-len(tasks)}/{total} verified {phase} checkpoints', flush=True)
            schedule(worker, tasks, workers, clock, phase)
        summary = summarize(run, token)
        atomic(run/'summary.json', summary)
        files = [p for p in sorted(run.rglob('*')) if p.is_file() and p != run/'manifest.json']
        artifacts = {}
        for j, p in enumerate(files, 1):
            artifacts[p.relative_to(run).as_posix()] = sha(p)
            if j % 256 == 0 or j == len(files):
                clock.show('final inventory', j, len(files), 0, clock.started)
        atomic(run/'progress.json', dict(status='completed', active_elapsed_seconds=clock.elapsed,
              sampled_peak_rss_bytes=clock.peak, workers_active=0, ordered_jobs=order_total, hybrid_jobs=h_total))
        atomic(run/'budget.json', dict(status='completed', active_elapsed_seconds=clock.elapsed,
                                     sampled_peak_rss_bytes=clock.peak))
        # Freeze telemetry AFTER its last update, not halfway through inventory hashing.
        for name in ('progress.json', 'budget.json', 'events.jsonl'):
            artifacts[name] = sha(run/name)
        if sum((run/name).stat().st_size for name in artifacts) > DISK_LIMIT:
            raise RuntimeError('100 GiB final trace-file ceiling reached')
        atomic(run/'manifest.json', dict(schema_version=1, outcome=OUTCOME, identity_sha256=token,
              execution_identity_sha256=digest(frozen),
              artifacts=artifacts, completed_utc=datetime.now(timezone.utc).isoformat()))
        check_manifest(run)
        print(f'[completed] {order_total} ordered rows + {h_total} H ledgers; {clock.elapsed/3600:.2f} active h', flush=True)
        print(f'Outcome: {OUTCOME}\nManifest SHA-256: {sha(run/"manifest.json")}')
    except BaseException as exc:
        atomic(run/'progress.json', dict(status='stopped', reason=repr(exc),
              active_elapsed_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
        print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the SAME command.', flush=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'analyse', 'run'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--resume-memory-patch', action='store_true',
                        help='Resume the recorded 2026-10-07 predecessor with the bounded-H memory patch')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Explicit --execute required')
    run = args.run_dir.resolve()
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        execute(run, args.workers, args.stage, args.resume_memory_patch)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
