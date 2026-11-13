"""Staged ordered provenance on the two retained B5 symbolic source states."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

from v2.predictive_growth import interval_provenance as interval
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import source_provenance as core
from v2.predictive_growth.ordered_provenance import CapabilityLimit, rank
from v2.predictive_growth.runtime import Budget, atomic, canonical, lock, read, schedule, sha


ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
B5_SHA = '4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254'
AUTH = WORKSPACE/'msgs/20261017T1659_iban_to-ariadna_source-provenance-package-go.md'
PARTITION = ROOT/'results/hsi_v2/lineage_feasibility/metadata_20261017/frame_partition.csv'
PARTITION_SHA = 'F509A09AD7C73E5CD2627625748D4320DEC14325769ABE36D3E895A00B4EE32A'
RECIPE = PARTITION.with_name('recipe.ps1')
RECIPE_SHA = '5DA1E57EC0B26F35831E1AD4293385527191D2B2B52980B01D3EB7C6B3058474'
FILES = ('hsi_v2_source_provenance.py', 'hsi_v2_source_provenance_verify.py',
         'v2/predictive_growth/source_provenance.py', 'v2/predictive_growth/source_provenance_verify.py',
         'v2/predictive_growth/interval_provenance.py', 'v2/predictive_growth/ordered_provenance.py',
         'v2/predictive_growth/operation_state_graph.py', 'v2/predictive_growth/operation_state.py',
         'v2/predictive_growth/runtime.py')
LIMITS = dict(nodes=core.MAX_NODES, file_bytes=core.MAX_BYTES, proof_records=core.MAX_RECORDS,
              aggregate_rss_bytes=20 << 30, sequential_rss_bytes=4 << 30,
              active_seconds=86400, rss_sample_seconds=.25, max_workers=4)


def bounded(path, ceiling):
    if path.stat().st_size > ceiling:
        raise CapabilityLimit('input-file-byte-ceiling: '+str(path))
    return path.read_bytes()


def checked(path, expected, ceiling):
    payload = bounded(path, ceiling)
    import hashlib
    if hashlib.sha256(payload).hexdigest().upper() != expected:
        raise ValueError('Input identity differs: '+str(path))
    return payload


def source_inputs(b5):
    manifest = json.loads(checked(b5/'manifest.json', B5_SHA, 8 << 20))
    payloads, hashes = {}, {}
    for name in ('B23.bin', 'B23.json', 'B24.bin', 'B24.json'):
        key = 'sources/'+name
        expected = manifest['artifacts'][key]
        expected = expected['sha256'] if isinstance(expected, dict) else expected
        payloads[name] = checked(b5/key, expected, 16 << 20 if name.endswith('.bin') else 8 << 20)
        hashes[key] = expected
    return payloads, hashes


def partition():
    checked(PARTITION, PARTITION_SHA, 1 << 20)
    with PARTITION.open(newline='', encoding='utf-8') as stream:
        rows = [{k: int(v) if k != 'claim' else v for k, v in row.items()} for row in csv.DictReader(stream)]
    if [r['frame'] for r in rows] != list(range(1, 37)):
        raise ValueError('All 36 historical frames are required')
    return rows


def identity(b5, hashes, prepared=None):
    return dict(schema='hsi-source-provenance-execution-v1', b5_run=str(b5), b5_manifest_sha256=B5_SHA,
                sources=hashes, authorization_sha256=sha(AUTH), partition_sha256=PARTITION_SHA,
                recipe_sha256=RECIPE_SHA,
                code={name: sha(ROOT/name) for name in FILES}, limits=LIMITS, geometry=core.GEOMETRY,
                prepared=prepared, raw_snapshot_payload_reads=0,
                claim_scope='retained-symbolic-state-binding-not-independent-whole-gzip-equality')


def open_identity(run, value):
    path = run/'identity.json'
    if path.exists():
        if read(path) != json.loads(canonical(value)):
            raise ValueError('Run identity changed; preserve this directory and use a fresh run')
    else:
        atomic(path, value)


def timer(run, previous=0):
    path = run/'runtime/clock.json'
    old = read(path)['active_seconds'] if path.exists() else previous
    return Budget(run, previous=old, seconds=LIMITS['active_seconds'], rss_limit=LIMITS['aggregate_rss_bytes'])


def save_clock(run, clock):
    atomic(run/'runtime/clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))


class RunGuard(core.PeriodicGuard):
    def __init__(self, clock):
        super().__init__(clock)
        self.phase, self.done, self.next_log = 'input decoding', 0, 0.

    def __call__(self):
        super().__call__()
        now = time.monotonic()
        if now >= self.next_log:
            rss = self.budget.sample()
            event = dict(phase=self.phase, completed_frames=self.done, total_frames=36,
                         active_seconds=self.budget.elapsed, rss_bytes=rss, peak_rss_bytes=self.budget.peak,
                         workers_active=1, eta_reason='frame compression costs differ')
            print(f'[{self.phase}] {self.done}/36 frames | {self.budget.elapsed/60:.1f} active min | '
                  f'RAM {rss/2**20:.0f} MiB (peak {self.budget.peak/2**20:.0f}) | workers 1 | '
                  'ETA unavailable: frame compression costs differ', flush=True)
            atomic(self.budget.run/'runtime/progress.json', event)
            with (self.budget.run/'runtime/events.jsonl').open('ab') as stream:
                stream.write(canonical(event))
            save_clock(self.budget.run, self.budget)
            self.next_log = now+10


class ParentBudget(Budget):
    def sample(self):
        rss = super().sample()
        import psutil
        for child in psutil.Process().children(recursive=True):
            try:
                if child.memory_info().rss > LIMITS['sequential_rss_bytes']:
                    raise CapabilityLimit('parent-sampled-worker-rss-ceiling; keep completed checkpoints')
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return rss


def finish(run, outcome, names, clock, extra=None):
    value = dict(schema='hsi-source-provenance-manifest-v1', outcome=outcome,
                 identity_sha256=sha(run/'identity.json'), active_seconds=clock.elapsed,
                 completed_utc=datetime.now(timezone.utc).isoformat(), command_argv=[sys.executable, *sys.argv],
                 inventory_scope='canonical-deliverables; intermediate checkpoints and runtime telemetry excluded',
                 artifacts={name: sha(run/name) for name in names}, **(extra or {}))
    atomic(run/'manifest.json', value)
    print(f'Outcome: {outcome}\nManifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    return value


def prepare(run, b5):
    input_start = time.monotonic()
    print('[inputs] Checking four retained-state files and their parent manifest; no gzip reads', flush=True)
    payloads, hashes = source_inputs(b5)
    rows = partition()
    checked(RECIPE, RECIPE_SHA, 1 << 20)
    value = identity(b5, hashes)
    open_identity(run, value)
    if (run/'manifest.json').exists():
        print('Already complete; use the separate analyse command.'); return
    clock = timer(run)
    clock.previous += time.monotonic()-input_start
    guard = RunGuard(clock)
    try:
        atomic(run/'query_inventory.json', dict(schema=1, queries=core.query_inventory(rows),
               coverage='all 36 frames; eight fixed interface queries per frame',
               b6f_domain_status='not-mapped: event/token indices are not certified source coordinates',
               source_partition=rows))
        atomic(run/'inputs.json', dict(b5_run=str(b5), b5_manifest_sha256=B5_SHA, sources=hashes,
               receipts={n: json.loads(payloads[n]) for n in ('B23.json', 'B24.json')},
               partition_sha256=PARTITION_SHA))
        receipt = json.loads(payloads['B24.json'])
        if len(receipt['passes']) != 36 or receipt['passes'][-1]['had_changes']:
            raise ValueError('Historical unchanged final witness missing')
        target = graph.decode(payloads.pop('B24.bin'), 16 << 20)
        previous = None
        for number in range(1, 37):
            path = run/f'checkpoint-{number:02d}/commit.json'
            if not path.exists():
                break
            cp = read(path)
            if cp['number'] != number or cp['previous_commit_sha256'] != previous:
                raise ValueError('Checkpoint chain differs')
            for name, expected in cp['artifacts'].items():
                checked(path.parent/name, expected, core.MAX_BYTES)
            previous = sha(path)
        else:
            number = 37
        completed = number-1
        if completed:
            folder = run/f'checkpoint-{completed:02d}'
            p, roots = interval.decode(bounded(folder/'arena.json', core.MAX_BYTES), core.MAX_BYTES, core.MAX_NODES)
            p.guard = guard
            state = read(folder/'state.json')
            frames, ledger, proofs = state['frames'], state['ledger'], read(folder/'proofs.json')
            s, base, current = state['source'], state['base'], state['following']
            print(f'[resume] {completed}/36 frame checkpoints verified; no completed operation repeats', flush=True)
        else:
            source = graph.decode(payloads.pop('B23.bin'), 16 << 20)
            p, s, base, current = core.start(source, 'B23/'+hashes['sources/B23.bin'], guard)
            frames, ledger, proofs = [], [], []
        equality = core.Equality(p.g, target, guard, proofs)
        for j in range(completed, 36):
            guard.phase, guard.done = 'exact ordered frame binding', j
            guard()
            row = rows[j]
            n = p.size(current)
            if n != row['chars'] or p.g.summaries[p.views[current].content].bits != row['bits']:
                raise ValueError('Historical frame partition does not match the derived view')
            print(f'[frame {j+1:02d}/36] {n:,} structural chars; binding exact order, then H', flush=True)
            proof = equality.prove((0, p.views[current].content, 0, n),
                                   (1, target.root, row['start_char'], row['stop_char']))
            guard.phase = 'historical H construction'
            following = p.hybrid(current, core.GEOMETRY, f'B24/H-pass-{j+1:02d}')
            out = p.g.summaries[p.views[following].content]
            before = p.g.summaries[p.views[current].content]
            witness = receipt['passes'][j]
            expected = dict(pass_number=j+1, input_chars=before.chars, output_chars=out.chars,
                            output_bits=out.bits, output_ones=out.ones,
                            had_changes=out.chars != before.chars)
            # Receipt labels are fixed by the historical producer, not inferred from the new run.
            actual = dict(pass_number=witness['pass_number'], input_chars=witness['input_chars'],
                          output_chars=witness['output_chars'], output_bits=witness.get('output_bits', witness.get('bits')),
                          output_ones=witness.get('output_ones', witness.get('ones')), had_changes=witness['had_changes'])
            if expected != actual or (j < 35 and not expected['had_changes']):
                raise ValueError('Historical H witness differs: '+str((expected, actual)))
            frames.append(current)
            ledger.append(dict(frame=j+1, view=current, binding_proof=proof, following=following,
                               chars=n, bits=before.bits, ones=before.ones, start_char=row['start_char'],
                               stop_char=row['stop_char'], start_bit=row['start_bit'], stop_bit=row['stop_bit'],
                               pass_witness=expected))
            folder = run/f'checkpoint-{j+1:02d}'
            guard.phase = 'atomic frame checkpoint'
            atomic(folder/'arena.json', p.encode([s, base, *frames, following], core.MAX_BYTES))
            atomic(folder/'proofs.json', canonical(equality.records))
            atomic(folder/'state.json', dict(source=s, base=base, frames=frames, following=following, ledger=ledger))
            names = ('arena.json', 'proofs.json', 'state.json')
            if any((folder/name).stat().st_size > core.MAX_BYTES for name in names):
                raise CapabilityLimit('checkpoint-file-byte-ceiling')
            atomic(folder/'commit.json', dict(number=j+1, previous_commit_sha256=previous,
                                              artifacts={name: sha(folder/name) for name in names}))
            previous = sha(folder/'commit.json')
            current = following
            save_clock(run, clock)
            guard.done, guard.next_log = j+1, 0.
            guard()
        guard.phase, guard.done = 'complete B24 binding', 36
        total = p.join([base, *frames])
        whole = equality.prove((0, p.views[total].content, 0, p.size(total)),
                               (1, target.root, 0, target.summaries[target.root].chars))
        atomic(run/'arena.json', p.encode([s, base, *frames, current, total], core.MAX_BYTES))
        atomic(run/'proofs.json', canonical(equality.records))
        atomic(run/'bindings.json', dict(source=s, base=base, frames=ledger, total=total, stopping_view=current,
                                        whole_proof=whole, target_root=target.root))
        atomic(run/'capability.json', dict(content_nodes=len(p.g.nodes), views=len(p.views), templates=len(p.templates),
               proof_records=len(equality.records), guard_calls=guard.calls, rss_samples=guard.samples,
               peak_rss_bytes=clock.peak, domain_coverage='36/36 frames; B6f physical mapping unresolved',
               source_scope=value['claim_scope']))
        finish(run, 'retained-source-provenance-bound',
               ('identity.json', 'inputs.json', 'query_inventory.json', 'arena.json', 'proofs.json',
                'bindings.json', 'capability.json'), clock)
        print('STOP: analyse with a separate command; no automatic stage chaining.', flush=True)
    finally:
        save_clock(run, clock)


def bound_run(path):
    m = read(path/'manifest.json')
    if m.get('schema') != 'hsi-source-provenance-manifest-v1':
        raise ValueError('Unknown prepared manifest')
    for name, expected in m['artifacts'].items():
        target = (path/name).resolve()
        if path.resolve() not in target.parents:
            raise ValueError('Manifest path escapes run')
        checked(target, expected, core.MAX_BYTES)
    return m


def analyse(run, prepared):
    input_start = time.monotonic()
    m = bound_run(prepared)
    if m['outcome'] != 'retained-source-provenance-bound':
        raise ValueError('Prepare did not bind the source')
    previous = read(prepared/'identity.json')
    value = identity(Path(previous['b5_run']), previous['sources'],
                     dict(run=str(prepared), manifest_sha256=sha(prepared/'manifest.json')))
    if value['code'] != previous['code']:
        raise ValueError('Prepared code identity changed; do not overwrite it')
    open_identity(run, value)
    if (run/'manifest.json').exists():
        print('Already complete; verify separately.'); return
    clock = timer(run, m['active_seconds'])
    clock.previous += time.monotonic()-input_start
    try:
        p, _ = interval.decode(bounded(prepared/'arena.json', core.MAX_BYTES), core.MAX_BYTES, core.MAX_NODES)
        p.guard = core.PeriodicGuard(clock)
        bindings, plan = read(prepared/'bindings.json'), read(prepared/'query_inventory.json')
        views = {r['frame']: r for r in bindings['frames']}
        answers = []
        records = read(prepared/'capability.json')['proof_records']
        for request in plan['queries']:
            row = views[request['frame']]
            lo, hi = request['query_chars']
            cert = core.closure(p, row['view'], lo, hi)
            interfaces = core.frontier(p, row['view'], lo, hi)
            records += len(interfaces)
            if records > core.MAX_RECORDS:
                raise CapabilityLimit('combined-proof-and-interface-record-ceiling')
            answers.append(dict(**request, certificate=cert,
                ordered_interfaces=interfaces,
                target_chars=[row['start_char']+lo, row['start_char']+hi],
                target_bits=[row['start_bit']+x for x in cert['query_bits']],
                operation_support='inherited/literal/operation-derived as typed by the closed DAG; no leaf-count estimate'))
            p.guard()
        atomic(run/'queries.json', dict(schema='hsi-source-query-readout-v1', queries=answers,
               coverage=plan['coverage'], b6f_domain_status=plan['b6f_domain_status'],
               unresolved_support='B6f physical address mapping not supplied; no substitute intervals',
               provenance_boundary='retained B23; no earlier history is inferred',
               interpretation='instrument certification only; no new organisation/statistical claim'))
        finish(run, 'descriptive-closed-source-provenance-measured', ('identity.json', 'queries.json'), clock,
               dict(prepared=value['prepared'], query_count=len(answers)))
        print('STOP: independent compressed verification is a separate command.', flush=True)
    finally:
        save_clock(run, clock)


def execute_task(task):
    stage, run, source = task
    if stage == 'prepare':
        prepare(run, source)
    else:
        analyse(run, source)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'analyse'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--b5-run', type=Path, default=Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\ordered_composition\B23_B24_20261007'))
    parser.add_argument('--prepared-run', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute or not 1 <= args.workers <= 4:
        parser.error('--execute and 1..4 workers are required')
    if args.stage == 'analyse' and not args.prepared_run:
        parser.error('analyse needs --prepared-run')
    run = args.run_dir.resolve()
    for source in (args.b5_run.resolve(), args.prepared_run.resolve() if args.prepared_run else None):
        if source is not None and (run == source or run in source.parents or source in run.parents):
            parser.error('Outputs must be separate from retained/prepared inputs, not a parent or child directory')
    run.mkdir(parents=True, exist_ok=True)
    def command(script, *arguments):
        return '& '+' '.join('"'+str(x).replace('"', '`"')+'"' for x in
                            (sys.executable, ROOT/script, *arguments))
    resume = ['--stage', args.stage, '--run-dir', run, '--workers', args.workers]
    if args.stage == 'prepare':
        resume += ['--b5-run', args.b5_run.resolve()]
    else:
        resume += ['--prepared-run', args.prepared_run.resolve()]
    resume += ['--execute']
    print(f'[start] {args.stage}; retained symbolic states ONLY; no raw gzip scan\nOutput: {run}\n'
          'Sequential historical dependencies: 1 active worker; max 4 requested. '
          '4 GiB process / 20 GiB aggregate RSS, 24 active hours; node ceiling 8M.\n'
          'ETA unavailable: frame compression costs differ. Completed frame checkpoints resume.\n'
          'An interrupted current frame restarts; completed frames do not repeat.\n'
          'Resume: '+command('hsi_v2_source_provenance.py', *resume), flush=True)
    with lock(run):
        try:
            clock_file = run/'runtime/clock.json'
            previous = read(clock_file)['active_seconds'] if clock_file.exists() else 0
            if args.stage == 'analyse' and not clock_file.exists():
                previous = read(args.prepared_run/'manifest.json')['active_seconds']
            parent = ParentBudget(run, previous=previous, seconds=LIMITS['active_seconds'],
                                  rss_limit=LIMITS['aggregate_rss_bytes'])
            source = args.b5_run.resolve() if args.stage == 'prepare' else args.prepared_run.resolve()
            schedule(execute_task, [(args.stage, run, source)], 1, parent, 'supervised source worker')
        except (Exception, KeyboardInterrupt) as exc:
            atomic(run/'runtime/stopped.json', dict(status='stopped-not-certified', reason=repr(exc)))
            print(f'[stopped] {exc}\nKeep {run}; no source or completed checkpoint was deleted.', flush=True)
            raise
    if args.stage == 'prepare':
        print('Next PowerShell command: '+command('hsi_v2_source_provenance.py', '--stage', 'analyse',
              '--run-dir', run.with_name(run.name+'_analyse'), '--prepared-run', run, '--execute'), flush=True)
    else:
        print('Next PowerShell command: '+command('hsi_v2_source_provenance_verify.py', '--run-dir', run,
              '--manifest-sha256', sha(run/'manifest.json'), '--execute'), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
