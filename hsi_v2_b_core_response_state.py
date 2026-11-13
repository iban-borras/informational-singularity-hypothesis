"""B6n bounded synthetic response bank: prepare predictions, then evaluate literally."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from v2.predictive_growth.runtime import Budget, atomic, check_manifest, digest, lock, read, sha

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/minimal_predictive_state'
PLAN = ROOT.parent/'docs/HSI_v2_B6n_Minimal_Predictive_State_Proposal_v0.1.md'
AUTH = ROOT.parent/'msgs/20261026T1305_iban_to-ariadna_b6n-execution-go.md'
CODE = ('hsi_v2_b_core_response_state.py',
        'v2/predictive_growth/core_response_state.py',
        'v2/predictive_growth/core_response_bank.py',
        'v2/predictive_growth/core_response_oracle.py',
        'v2/predictive_growth/fixed_policy_bank.py',
        'v2/predictive_growth/ordered_provenance_oracle.py',
        'v2/predictive_growth/interval_provenance_oracle.py',
        'v2/predictive_growth/runtime.py')
LIMITS = dict(active_seconds=600, sampled_rss_bytes=512 << 20, workers=1, horizons=8)


def active_time():
    if sys.platform != 'win32':
        return time.monotonic()
    import ctypes
    ticks = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value/10_000_000


class Clock(Budget):
    def __init__(self, folder, previous=0):
        super().__init__(folder, previous, LIMITS['active_seconds'], LIMITS['sampled_rss_bytes'])
        self.active_started = active_time()

    @property
    def elapsed(self):
        return self.previous+active_time()-self.active_started

    def sample(self):
        try:
            return super().sample()
        except RuntimeError:
            stopped = dict(status='resource-unresolved', active_seconds=self.elapsed,
                sampled_peak_rss_bytes=self.peak, limits=LIMITS,
                scientific_verdict=None, stop='Preserve outputs; no automatic retry or budget expansion')
            atomic(self.run/'stop.json', stopped)
            atomic(self.run/'progress.json', stopped)
            raise


def require(ok, message):
    if not ok:
        raise ValueError('B6n: '+message)


def identity():
    require(sha(PLAN) == 'D9860B3CFCB61CB85A5C7F0B65BCF9768C6262CE3B5C81F5BBEB7C51BBCBE48A'
            and sha(AUTH) == 'D9D5BC913BD336555955D9DE8FD8F438C7E2FAD2CC98ABA48B6F254AE9E8C17E',
            'approved proposal or execution authority changed')
    return dict(schema='b6n-response-v1', code={p: sha(ROOT/p) for p in CODE},
                plan_sha256=sha(PLAN), authorization_sha256=sha(AUTH),
                limits=LIMITS, python=sys.version, synthetic_only=True,
                HSI_source_reads=0, snapshot_reads=0, sqlite_reads=0)


def fresh(folder):
    require(not folder.exists() or not any(folder.iterdir()),
            'output already contains files; preserve it and choose a fresh directory')
    folder.mkdir(parents=True, exist_ok=True)


def manifest(folder, value, outcome, extra=None):
    require(identity() == value, 'code/plan/authorization changed during the stage')
    paths = sorted(p for p in folder.rglob('*') if p.is_file())
    atomic(folder/'manifest.json', dict(schema='b6n-response-manifest-v1',
        identity_sha256=digest(value), artifacts={p.relative_to(folder).as_posix(): sha(p) for p in paths},
        outcome=outcome, command=sys.argv, created_utc=datetime.now(timezone.utc).isoformat(),
        **(extra or {})))


def worker():
    # Import the pure decoder/updater before closing filesystem access. Neither the
    # case builder nor the literal oracle is imported into this process.
    from v2.predictive_growth import core_response_state as core

    def deny_reads(event, args):
        if event in ('open', 'os.listdir', 'os.scandir', 'subprocess.Popen', 'socket.connect'):
            raise PermissionError('B6n worker has no filesystem/source access')

    sys.addaudithook(deny_reads)
    denied = False
    try:
        open(__file__, 'rb')
    except PermissionError:
        denied = True
    payload = sys.stdin.buffer.read((4 << 20)+1)
    require(len(payload) <= 4 << 20, 'worker input ceiling')
    inputs = json.loads(payload)
    require(set(inputs) == {'states', 'horizons'} and inputs['horizons'] == 8, 'worker contract')
    require(type(inputs['states']) is list and 0 < len(inputs['states']) <= 2200, 'worker state count')
    records = []
    for index, encoded in enumerate(inputs['states']):
        state = core.decode(bytes.fromhex(encoded))
        require(core.encode(state).hex() == encoded, 'noncanonical input state')
        rows, costs, states = [], [], []
        events = []
        for h in range(9):
            rows.append(dict(h=h, alive=core.alive(state), events=events))
            packed = core.encode(state)
            states.append(packed.hex())
            costs.append(dict(h=h, logical_bits=core.logical_bits(state),
                              bytes=len(packed), nodes=core.node_count(state)))
            if h < 8:
                # Every successor is re-decoded from bytes; no hidden live source.
                state, events = core.advance(core.decode(packed))
        records.append(dict(index=index, trace=rows, costs=costs, states=states))
    result = dict(records=records, filesystem_open_probe_denied=denied,
        bank_imported='v2.predictive_growth.core_response_bank' in sys.modules,
        oracle_imported='v2.predictive_growth.core_response_oracle' in sys.modules)
    sys.stdout.write(json.dumps(result, separators=(',', ':'), allow_nan=False))
    return 0


def predict_separately(encoded, run, clock):
    payload = json.dumps(dict(states=encoded, horizons=8), separators=(',', ':')).encode()
    start = time.monotonic()
    with (run/'predictions.json').open('xb') as out, (run/'worker_stderr.txt').open('xb') as err:
        process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker'],
                                   cwd=str(ROOT), stdin=subprocess.PIPE, stdout=out, stderr=err)
        try:
            process.stdin.write(payload)
            process.stdin.close()
            while process.poll() is None:
                clock.show('isolated state update', 0, len(encoded), 1, start)
                time.sleep(.05)
            require(process.returncode == 0, 'isolated worker failed; inspect worker_stderr.txt')
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
    predictions = read(run/'predictions.json')
    require(predictions['filesystem_open_probe_denied'] and not predictions['bank_imported']
            and not predictions['oracle_imported'], 'worker isolation did not hold')
    require(len(predictions['records']) == len(encoded), 'worker output count')
    clock.show('isolated state update', len(encoded), len(encoded), 0, start, True)


def prepare(run):
    from v2.predictive_growth import core_response_bank as bank, core_response_state as core
    fresh(run)
    with lock(run):
        value = identity()
        atomic(run/'identity.json', value)
        clock = Clock(run)
        start = time.monotonic()
        cases = bank.build_cases()
        require(len(cases) == 2055 and len({c['name'] for c in cases}) == 2055, 'fixed main bank')
        directed = bank.directed_cases()
        all_cases = cases+directed
        require(len({c['name'] for c in all_cases}) == len(all_cases), 'duplicate directed case')
        print(f'[start] B6n synthetic prepare: 2055 main + {len(directed)} directed cases; '
              f'one update worker, 512 MiB, 600 active seconds.\nOutput: {run}\n'
              'This small bank restarts in a fresh directory after interruption; existing outputs are preserved.', flush=True)
        encoded, initial = [], []
        for i, case in enumerate(all_cases):
            state = core.parse_context(case['template'], case['heights'])
            data = core.encode(state)
            require(core.decode(data) == state, 'initial roundtrip differs')
            encoded.append(data.hex())
            initial.append(dict(index=i, name=case['name'], kind='main' if i < 2055 else 'directed',
                logical_bits=core.logical_bits(state), bytes=len(data), nodes=core.node_count(state)))
            if i % 64 == 0:
                clock.show('encode initial states', i, len(all_cases), 1, start)
        atomic(run/'cases.json', all_cases)
        atomic(run/'initial_costs.json', initial)
        atomic(run/'initial_states.json', dict(states=encoded, horizons=8))
        clock.show('encode initial states', len(all_cases), len(all_cases), 0, start, True)
        predict_separately(encoded, run, clock)
        clock.sample()
        atomic(run/'summary.json', dict(status='prepared-predictions-not-yet-evaluated',
            main_cases=2055, directed_cases=len(directed), horizons=9,
            active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
            decoder_update_source_bytes=(ROOT/'v2/predictive_growth/core_response_state.py').stat().st_size,
            source_queries=0, synthetic_only=True))
        manifest(run, value, 'prepared-predictions-not-yet-evaluated')
    print(f'[prepared] {len(all_cases)} states advanced; literal evaluation pending.\n'
          f'Manifest: {run/"manifest.json"}\nSHA-256: {sha(run/"manifest.json")}', flush=True)
    return 0


def evaluate(run, expected):
    from v2.predictive_growth import core_response_bank as bank, core_response_oracle as oracle
    require(expected and sha(run/'manifest.json') == expected, 'explicit prepare manifest differs')
    prepared = check_manifest(run)
    value = read(run/'identity.json')
    require(value == identity() and prepared['identity_sha256'] == digest(value), 'evaluation identity differs')
    require(prepared['outcome'] == 'prepared-predictions-not-yet-evaluated', 'not a prepare manifest')
    destination = run.with_name(run.name+'_evaluation')
    fresh(destination)
    with lock(destination):
        old = read(run/'summary.json')
        clock = Clock(destination, old['active_seconds'])
        atomic(destination/'identity.json', value)
        cases = bank.build_cases()+bank.directed_cases()
        require(read(run/'cases.json') == cases, 'frozen case bank differs')
        predictions = read(run/'predictions.json')
        rows = predictions['records']
        require(len(rows) == len(cases), 'prediction count differs')
        initial = read(run/'initial_costs.json')
        require(len(initial) == len(cases), 'initial-cost count differs')
        print(f'[start] B6n literal evaluation: {len(cases)} cases x 9 horizons; '
              f'prepare bound to {expected}.\nOutput: {destination}', flush=True)
        results, failures = [], []
        start = time.monotonic()
        for i, (case, prediction) in enumerate(zip(cases, rows)):
            require(prediction['index'] == i, 'prediction order differs')
            truth = oracle.trace(case['template'], case['cores'], horizons=8)
            if prediction['trace'] != truth:
                failures.append(dict(index=i, name=case['name'], predicted=prediction['trace'], actual=truth))
                atomic(destination/'failures.json', failures)
                raise ValueError('B6n scientific mismatch; preserve witness and stop')
            baseline = oracle.literal_cost(case['template'], case['cores'])
            results.append(dict(index=i, name=case['name'], kind=initial[i]['kind'],
                matched_horizons=len(truth), context_groups=len(truth[0]['alive']),
                initial_reduced_bits=initial[i]['logical_bits'], initial_reduced_bytes=initial[i]['bytes'],
                literal_bits=baseline['logical_bits'], literal_bytes=baseline['bytes'],
                final_alive=truth[-1]['alive'], collapses=sum(len(t['events']) for t in truth)))
            if i % 64 == 0:
                clock.show('literal context response', i+1, len(cases), 1, start)
        directed_checks = bank.directed_checks()
        require(directed_checks['passed'], 'directed literal checks failed')
        atomic(destination/'directed_checks.json', directed_checks)
        atomic(destination/'case_results.json', results)
        informative = [r for r in results[:2055] if r['context_groups']]
        clock.show('literal context response', len(cases), len(cases), 0, start, True)
        clock.sample()
        summary = dict(status='verified-finite-synthetic-context-response', main_cases=2055,
            directed_cases=len(cases)-2055, case_horizons=len(cases)*9,
            informative_main_cases=len(informative), empty_context_controls=2055-len(informative),
            mismatches=0, main_context_collapse_events=sum(r['collapses'] for r in results[:2055]),
            final_context_survivors=sum(len(r['final_alive']) for r in results),
            prepare_manifest_sha256=expected, synthetic_only=True, HSI_source_reads=0,
            H_closure_claim=False, independent_oracle='literal simultaneous pruning; no clock or tau formula',
            isolation={k: predictions[k] for k in ('filesystem_open_probe_denied', 'bank_imported', 'oracle_imported')},
            initial_main_logical_bits=dict(reduced=sum(r['initial_reduced_bits'] for r in results[:2055]),
                literal=sum(r['literal_bits'] for r in results[:2055])),
            reduced_smaller_main_cases=sum(r['initial_reduced_bits'] < r['literal_bits'] for r in results[:2055]),
            decoder_update_source_bytes=old['decoder_update_source_bytes'],
            cost_scope='declared representation codecs; source-code overhead reported separately, not universal minimality',
            cumulative_active_seconds=clock.elapsed,
            sampled_peak_rss_bytes=max(clock.peak, old['sampled_peak_rss_bytes']))
        atomic(destination/'summary.json', summary)
        manifest(destination, value, summary['status'], dict(prepare_manifest_sha256=expected))
    print(f'[completed] B6n: {len(cases)} cases, {len(cases)*9} case-horizons, zero response mismatches.\n'
          f'Report: {destination/"summary.json"}\nSTOP: no HSI prediction or additional generation follows.', flush=True)
    return 0


def main(argv=None):
    if argv is None and sys.argv[1:] == ['--worker']:
        return worker()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run: synthetic-only; add --execute for the explicitly selected stage.')
        return 0
    run = args.run_dir.resolve()
    require(OUTPUTS.resolve() in run.parents, 'output must be under results/hsi_v2/minimal_predictive_state')
    try:
        return prepare(run) if args.stage == 'prepare' else evaluate(run, args.manifest_sha256)
    except BaseException as error:
        print(f'[stopped] {error}\nPreserve outputs. Fix the stated cause; never silently expand scope/budget.',
              file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
