"""B6o A: bounded, source-disconnected H predictions and separate literal evaluation."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from v2.predictive_growth.runtime import Budget, atomic, check_manifest, digest, lock, read, sha

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/cut_response_state'
PROTOCOL = {
    'docs/prereg/HSI_v2_B6o_Autonomous_Interval_State_v0.1.md':
        '28A472886FEE1C10C62B82FD983855A3ACFCAE7893E709075E9EC1D0E33F9672',
    'msgs/20261026T1438_iban_to-ariadna_b6o-option-a.md':
        '4925EC256E12E7CB4CDBBF5737F2B0098C297421A9FC693C558B46E76139B326',
}
CODE = ('hsi_v2_b_cut_response_state.py', 'v2/predictive_growth/cut_response_state.py',
        'v2/predictive_growth/cut_response_bank.py', 'v2/predictive_growth/cut_response_oracle.py',
        'v2/predictive_growth/cut_response_evaluation.py', 'v2/predictive_growth/runtime.py')
LIMITS = dict(active_seconds=600, sampled_rss_bytes=512 << 20, workers=1, horizons=4,
              cases=8192, worker_input_bytes=16 << 20, predictions_bytes=64 << 20,
              stage_output_bytes=128 << 20)


class ResourceStop(RuntimeError):
    pass


def require(ok, message):
    if not ok:
        raise ValueError('B6o: '+message)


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
        self.last_guard = 0

    @property
    def elapsed(self):
        return self.previous+active_time()-self.active_started

    def sample(self):
        try:
            return super().sample()
        except RuntimeError as error:
            raise ResourceStop(str(error)) from error

    def guard(self):
        now = time.monotonic()
        if now-self.last_guard >= .1:
            self.last_guard = now
            self.sample()


def identity():
    actual = {name: sha(ROOT.parent/name) for name in PROTOCOL}
    require(actual == PROTOCOL, 'approved method or direct authorization changed')
    return dict(schema='b6o-autonomous-interval-state-v1', protocol=actual,
        code={name: sha(ROOT/name) for name in CODE}, limits=LIMITS, python=sys.version,
        HSI_source_reads=0, sqlite_reads=0, future_planning=False)


def fresh(folder):
    require(not folder.exists(), 'output already exists; preserve it and choose a new directory')
    folder.mkdir(parents=True, exist_ok=False)


def stopped(folder, clock, error):
    resource = isinstance(error, ResourceStop) or type(error).__name__ == 'ResourceLimit'
    status = dict(status='resource-unresolved' if resource else 'validation-failed',
        error=type(error).__name__+': '+str(error), scientific_verdict=None,
        cumulative_active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
        limits=LIMITS, stop='Preserve output; no automatic retry or scope expansion')
    atomic(folder/'stop.json', status)
    atomic(folder/'progress.json', status)


def manifest(folder, value, outcome, extra=None):
    require(identity() == value, 'code or protocol changed during stage')
    files = sorted(p for p in folder.rglob('*') if p.is_file())
    if sum(p.stat().st_size for p in files) > LIMITS['stage_output_bytes']:
        raise ResourceStop('Stage output ceiling reached')
    atomic(folder/'manifest.json', dict(schema='b6o-manifest-v1', outcome=outcome,
        identity_sha256=digest(value), artifacts={p.relative_to(folder).as_posix(): sha(p) for p in files},
        created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, **(extra or {})))


def worker():
    from v2.predictive_growth import cut_response_state as core
    # Warm the active-time platform dependency before closing filesystem reads.
    began = active_time()

    def deny(event, args):
        if event in ('open', 'os.listdir', 'os.scandir', 'subprocess.Popen', 'socket.connect'):
            raise PermissionError('B6o updater has no source or filesystem access')
    sys.addaudithook(deny)
    denied = False
    try:
        open(__file__, 'rb')
    except PermissionError:
        denied = True
    raw = sys.stdin.buffer.read(LIMITS['worker_input_bytes']+1)
    if len(raw) > LIMITS['worker_input_bytes']:
        raise ResourceStop('Worker input ceiling')
    inputs = json.loads(raw)
    require(set(inputs) == {'states', 'horizons'} and type(inputs['horizons']) is int
            and inputs['horizons'] == 4, 'worker contract')
    require(type(inputs['states']) is list and 0 < len(inputs['states']) <= LIMITS['cases'], 'worker case count')
    records = []

    def guard():
        if active_time()-began > LIMITS['active_seconds']:
            raise ResourceStop('Worker time ceiling')

    for index, entry in enumerate(inputs['states']):
        require(set(entry) == {'encoded', 'geometry'}, 'worker state fields')
        packed = bytes.fromhex(entry['encoded'])
        state = core.decode(packed)
        require(core.encode(state) == packed, 'noncanonical input bytes')
        rows, states = [], []
        events, schedule = [], []
        for h in range(5):
            guard()
            packed = core.encode(state)
            states.append(packed.hex())
            rows.append(dict(h=h, length_chars=core.size(state), brackets=core.bracket_trace(state),
                events=events, schedule=schedule, zeros=list(core.zero_bounds(state)),
                bytes=len(packed), tokens=len(state)))
            if h < 4:
                state, events, schedule = core.hybrid(core.decode(packed), entry['geometry'], guard=guard)
        records.append(dict(index=index, states=states, rows=rows))
    result = dict(records=records, filesystem_open_probe_denied=denied,
        bank_imported='v2.predictive_growth.cut_response_bank' in sys.modules,
        oracle_imported='v2.predictive_growth.cut_response_oracle' in sys.modules,
        evaluation_imported='v2.predictive_growth.cut_response_evaluation' in sys.modules)
    encoded = json.dumps(result, separators=(',', ':'), allow_nan=False).encode()
    if len(encoded) > LIMITS['predictions_bytes']:
        raise ResourceStop('Worker prediction file ceiling')
    sys.stdout.buffer.write(encoded)
    return 0


def predict(entries, run, clock):
    payload = json.dumps(dict(states=entries, horizons=4), separators=(',', ':')).encode()
    if len(payload) > LIMITS['worker_input_bytes']:
        raise ResourceStop('Worker input ceiling')
    start = time.monotonic()
    with (run/'predictions.json').open('xb') as out, (run/'worker_stderr.txt').open('xb') as err:
        process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker'],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=out, stderr=err)
        try:
            process.stdin.write(payload)
            process.stdin.close()
            while process.poll() is None:
                clock.show('autonomous H update', 0, len(entries), 1, start)
                time.sleep(.05)
            if process.returncode == 3:
                raise ResourceStop('Worker resource stop; inspect worker_stderr.txt')
            require(process.returncode == 0, 'worker failed; inspect worker_stderr.txt')
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
    if (run/'predictions.json').stat().st_size > LIMITS['predictions_bytes']:
        raise ResourceStop('Worker prediction file ceiling')
    result = read(run/'predictions.json')
    require(result['filesystem_open_probe_denied'] and not any(result[k] for k in
        ('bank_imported', 'oracle_imported', 'evaluation_imported')), 'worker isolation failed')
    require(len(result['records']) == len(entries), 'worker output count')
    clock.show('autonomous H update', len(entries), len(entries), 0, start, True)


def prepare(run):
    from v2.predictive_growth import cut_response_bank as bank, cut_response_state as core
    value = identity()
    fresh(run)
    clock = Clock(run)
    with lock(run):
        try:
            atomic(run/'identity.json', value)
            cases = bank.build_cases()
            require(len(cases) == len({c['name'] for c in cases}) == 6996, 'fixed bank differs')
            print(f'[start] B6o A prepare: 6996 cases, horizons 0..4; one update worker.\n'
                  f'Limits: 600 active seconds cumulative; 512 MiB aggregate RSS.\nOutput: {run}\n'
                  'No resume: preserve interruptions and restart only in a fresh directory.', flush=True)
            entries = []
            start = time.monotonic()
            for i, case in enumerate(cases):
                packed = core.encode(core.from_text(case['text'], halo=case['halo']))
                require(core.encode(core.decode(packed)) == packed, 'initial codec roundtrip')
                entries.append(dict(encoded=packed.hex(), geometry=case['geometry']))
                if i % 64 == 0:
                    clock.show('encode initial states', i, len(cases), 1, start)
            atomic(run/'cases.json', cases)
            atomic(run/'initial_states.json', dict(states=entries, horizons=4))
            clock.show('encode initial states', len(cases), len(cases), 0, start, True)
            predict(entries, run, clock)
            clock.sample()
            summary = dict(status='prepared-not-yet-evaluated', cases=len(cases),
                panels=dict(Counter(c['panel'] for c in cases)), active_seconds=clock.elapsed,
                sampled_peak_rss_bytes=clock.peak,
                decoder_update_source_bytes=(ROOT/'v2/predictive_growth/cut_response_state.py').stat().st_size)
            atomic(run/'summary.json', summary)
            manifest(run, value, summary['status'])
        except BaseException as error:
            stopped(run, clock, error)
            raise
    print(f'[prepared] Predictions saved; literal validation pending.\nManifest: {run/"manifest.json"}\n'
          f'SHA-256: {sha(run/"manifest.json")}', flush=True)
    return 0


def evaluate(run, expected):
    require(expected and sha(run/'manifest.json') == expected, 'explicit prepare manifest differs')
    from v2.predictive_growth import cut_response_bank as bank, cut_response_oracle as oracle
    from v2.predictive_growth import cut_response_evaluation as evaluation
    frozen = check_manifest(run)
    value = read(run/'identity.json')
    require(value == identity() and frozen['identity_sha256'] == digest(value), 'evaluation identity differs')
    require(frozen['outcome'] == 'prepared-not-yet-evaluated', 'not an unevaluated prepare')
    destination = run.with_name(run.name+'_evaluation')
    fresh(destination)
    previous = read(run/'summary.json')
    clock = Clock(destination, previous['active_seconds'])
    with lock(destination):
        try:
            atomic(destination/'identity.json', value)
            cases = bank.build_cases()
            require(read(run/'cases.json') == json.loads(json.dumps(cases)), 'fixed literal bank differs')
            predictions = read(run/'predictions.json')
            records = predictions['records']
            require(len(cases) == len(records), 'prediction count differs')
            print(f'[start] B6o literal evaluation: {len(cases)} cases x 5 horizons; '
                  f'prepare {expected}.\nOutput: {destination}', flush=True)
            results, response, cache = [], [], {}
            start = time.monotonic()
            for index, (case, prediction) in enumerate(zip(cases, records)):
                require(prediction['index'] == index, 'prediction order differs')
                key = case['text'], tuple(case['geometry'])
                if key not in cache:
                    cache[key] = oracle.trace(case['text'], case['geometry'], guard=clock.guard)
                truth = cache[key]
                try:
                    result = evaluation.evaluate_case(case, prediction, truth)
                except ValueError as error:
                    atomic(destination/'failure_witness.json', dict(index=index, case=case,
                        prediction=prediction, truth=truth, error=str(error)))
                    raise
                results.append(result)
                if case['panel'] == 'response':
                    response.append(dict(case=case, prediction=prediction, truth=truth))
                if index % 64 == 0:
                    clock.show('literal coverage and precision', index+1, len(cases), 1, start)
            classes = evaluation.response_classes(response)
            atomic(destination/'case_results.json', results)
            atomic(destination/'response_classes.json', classes)
            clock.show('literal coverage and precision', len(cases), len(cases), 0, start, True)
            clock.sample()
            summary = dict(status='verified-finite-conservative-H-response', cases=len(cases),
                case_horizons=len(cases)*5, panels=dict(Counter(c['panel'] for c in cases)),
                structural_mismatches=0, value_coverage_failures=0, lossless_control_failures=0,
                prepare_manifest_sha256=expected, HSI_source_reads=0, sqlite_reads=0,
                independent_oracle='literal regex, character slices and initial delimiter coordinates',
                isolation={k: predictions[k] for k in ('filesystem_open_probe_denied',
                    'bank_imported', 'oracle_imported', 'evaluation_imported')},
                decoder_update_source_bytes=previous['decoder_update_source_bytes'],
                cumulative_active_seconds=clock.elapsed,
                sampled_peak_rss_bytes=max(clock.peak, previous['sampled_peak_rss_bytes']),
                cost_scope='same codec for all halos and lossless control; not universal minimum',
                precision_report='case_results.json and response_classes.json; empty targets not counted as informative')
            atomic(destination/'summary.json', summary)
            manifest(destination, value, summary['status'], dict(prepare_manifest_sha256=expected))
        except BaseException as error:
            stopped(destination, clock, error)
            raise
    print(f'[completed] {len(cases)} cases / {len(cases)*5} case-horizons; structure and coverage verified.\n'
          f'Precision report: {destination/"response_classes.json"}\n'
          'STOP: no historical source, SQLite or further generation follows.', flush=True)
    return 0


def main(argv=None):
    if argv is None and sys.argv[1:] == ['--worker']:
        try:
            return worker()
        except Exception as error:
            if isinstance(error, ResourceStop) or type(error).__name__ == 'ResourceLimit':
                print('resource-unresolved: '+str(error), file=sys.stderr, flush=True)
                return 3
            raise
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run: synthetic-only. Add --execute for the explicit stage.')
        return 0
    run = args.run_dir.resolve()
    require(OUTPUTS.resolve() in run.parents, 'output must be under results/hsi_v2/cut_response_state')
    try:
        return prepare(run) if args.stage == 'prepare' else evaluate(run, args.manifest_sha256)
    except Exception as error:
        print(f'[stopped] {error}\nPreserve outputs; inspect stop.json or worker_stderr.txt if created.',
              file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
