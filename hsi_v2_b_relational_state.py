"""B6v fixed synthetic relational predictions and separate literal evaluation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

from hsi_v2_b_cut_response_state import Clock, ResourceStop, active_time
from v2.predictive_growth.runtime import atomic, check_manifest, read, sha

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/relational_state'
PLAN = ROOT.parent/'docs/prereg/HSI_v2_B6v_Relational_State_v0.1.md'
AUTH = ROOT.parent/'msgs/20261027T0939_iban_to-ariadna_b6v-correlations-go.md'
AUTH_SHA = '9B31865ADD6A594DEBC9AE4FC03935FADAE48917DBD5DD130E8F0B034D41C72F'
VALIDATION = OUTPUTS/'b6v_validation_20261027.json'
CODE = ('hsi_v2_b_relational_state.py', 'hsi_v2_b_cut_response_state.py',
        'v2/predictive_growth/runtime.py', 'v2/predictive_growth/cut_response_state.py',
        'v2/predictive_growth/cut_response_oracle.py', 'v2/predictive_growth/boundary_memory.py',
        'v2/predictive_growth/ordered_provenance_oracle.py',
        'v2/predictive_growth/boundary_support_oracle.py', 'v2/predictive_growth/relational_state.py',
        'v2/predictive_growth/relational_bank.py', 'v2/predictive_growth/relational_evaluation.py',
        'tests/test_relational_state.py', 'tests/test_relational_runner.py',
        'tests/test_cut_response_state.py', 'tests/test_cut_response_oracle.py',
        'tests/test_boundary_support_oracle.py')
LIMITS = dict(active_seconds=600, sampled_rss_bytes=512 << 20, workers=1,
              cases=2048, horizons=16, characters=4096, states_bytes=4 << 20,
              worker_input_bytes=16 << 20, predictions_bytes=64 << 20, stage_output_bytes=128 << 20)


def require(ok, message):
    if not ok:
        raise ValueError('B6v: '+message)


def worker():
    from v2.predictive_growth import cut_response_state as old, relational_state as rel
    began = active_time()

    def deny(event, args):
        if event in ('open', 'os.listdir', 'os.scandir', 'subprocess.Popen', 'socket.connect'):
            raise PermissionError('B6v worker has no filesystem/source access')

    sys.addaudithook(deny)
    denied = False
    try:
        open(__file__, 'rb')
    except PermissionError:
        denied = True
    raw = sys.stdin.buffer.read(LIMITS['worker_input_bytes']+1)
    if len(raw) > LIMITS['worker_input_bytes']:
        raise ResourceStop('Worker input ceiling')
    payload = json.loads(raw)
    require(type(payload) is dict and set(payload) == {'states'}, 'worker input fields')
    entries = payload['states']
    require(type(entries) is list and 0 < len(entries) <= 3*LIMITS['cases'], 'worker entry count')

    def guard():
        if active_time()-began > LIMITS['active_seconds']:
            raise ResourceStop('Worker time ceiling')

    records = []
    for index, entry in enumerate(entries):
        require(type(entry) is dict and set(entry) == {'model', 'encoded', 'geometry', 'horizons'}, 'entry fields')
        require(entry['model'] in ('interval', 'relational', 'lossless'), 'model')
        steps = entry['horizons']
        require(type(steps) is int and 0 <= steps <= LIMITS['horizons'], 'horizons')
        core = old if entry['model'] == 'interval' else rel
        state = core.decode(bytes.fromhex(entry['encoded']))
        rows, events, schedule, elapsed = [], [], [], 0
        for h in range(steps+1):
            guard()
            if core.size(state) > LIMITS['characters']:
                raise ResourceStop('Worker character ceiling')
            packed = core.encode(state)
            tokens = state if core == old else state['word']
            ranges = 0 if core == old else sum(1 if t[0] == 's' else len(t[1]) if t[0] == 'a' else 0 for t in tokens)
            rows.append(dict(h=h, state=packed.hex(), bytes=len(packed), tokens=len(tokens), ranges=ranges,
                brackets=old.bracket_trace(state) if core == old else rel.brackets(state),
                events=events, schedule=schedule, update_seconds=elapsed))
            if h < steps:
                started = time.perf_counter()
                state, events, schedule = core.hybrid(core.decode(packed), entry['geometry'], guard=guard)
                # Include successor serialization in update cost, identically for all models.
                state = core.decode(core.encode(state))
                elapsed = time.perf_counter()-started
        records.append(dict(index=index, model=entry['model'], rows=rows))
    prohibited = ('relational_bank', 'relational_evaluation', 'boundary_memory',
                  'boundary_support_oracle', 'cut_response_oracle')
    result = dict(records=records, filesystem_open_probe_denied=denied,
                  forbidden_imports=[m for m in prohibited if 'v2.predictive_growth.'+m in sys.modules])
    data = json.dumps(result, separators=(',', ':'), allow_nan=False).encode()
    if len(data) > LIMITS['predictions_bytes']:
        raise ResourceStop('Worker prediction ceiling')
    sys.stdout.buffer.write(data)
    return 0


def identity(args):
    require(sha(PLAN) == args.plan_sha256, 'protocol identity')
    require(sha(AUTH) == AUTH_SHA, 'authorization identity')
    require(sha(VALIDATION) == args.validation_sha256, 'validation identity')
    code = {p: sha(ROOT/p) for p in CODE}
    validation = read(VALIDATION)
    require(validation['status'] == 'passed' and validation['code'] == code, 'unvalidated code')
    require(sha(ROOT/validation['junit']) == validation['junit_sha256'], 'test evidence identity')
    return dict(schema='b6v-identity-v1', protocol_sha256=sha(PLAN), authorization_sha256=AUTH_SHA,
                validation_sha256=sha(VALIDATION), code=code, limits=LIMITS,
                python=sys.version, HSI_source_reads=0, sqlite_reads=0)


def manifest(folder, value, status, args, extra=None):
    require(identity(args) == value, 'identity changed during stage')
    files = sorted(p for p in folder.rglob('*') if p.is_file())
    if sum(p.stat().st_size for p in files) > LIMITS['stage_output_bytes']:
        raise ResourceStop('Stage output ceiling')
    atomic(folder/'manifest.json', dict(schema='b6v-manifest-v1', status=status,
        identity=value, artifacts={p.relative_to(folder).as_posix(): sha(p) for p in files},
        created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, **(extra or {})))


def predict(entries, folder, clock):
    payload = json.dumps(dict(states=entries), separators=(',', ':')).encode()
    if len(payload) > LIMITS['worker_input_bytes']:
        raise ResourceStop('Worker input ceiling')
    started = time.monotonic()
    with (folder/'predictions.json').open('xb') as out, (folder/'worker_stderr.txt').open('xb') as err:
        process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker'],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=out, stderr=err)
        try:
            process.stdin.write(payload)
            process.stdin.close()
            while process.poll() is None:
                clock.show('autonomous updates (batch)', 0, len(entries), 1, started)
                time.sleep(.05)
            if process.returncode == 3:
                raise ResourceStop('Worker resource stop; inspect worker_stderr.txt')
            require(process.returncode == 0, 'worker failed; inspect worker_stderr.txt')
        except BaseException:
            if process.poll() is None:
                process.kill()
            process.wait()
            raise
    clock.show('autonomous updates', len(entries), len(entries), 0, started, True)
    require((folder/'predictions.json').stat().st_size <= LIMITS['predictions_bytes'], 'prediction size')
    predictions = read(folder/'predictions.json')
    require(predictions['filesystem_open_probe_denied'] and not predictions['forbidden_imports'], 'worker isolation')
    require(len(predictions['records']) == len(entries), 'prediction count')


def execute(args):
    from v2.predictive_growth import relational_bank as bank, relational_evaluation as evaluation
    value = identity(args)
    run = args.run_dir.resolve()
    folder = run if args.stage == 'prepare' else run.with_name(run.name+'_evaluation')
    require(OUTPUTS.resolve() in folder.parents, 'output outside relational_state')
    require(not folder.exists(), 'preserve existing output; use a fresh directory')
    previous = 0
    if args.stage == 'evaluate':
        require(args.manifest_sha256 and sha(run/'manifest.json') == args.manifest_sha256, 'prepare manifest identity')
        prior = check_manifest(run)
        require(prior['identity'] == value and prior['status'] == 'prepared', 'prepare identity/status')
        previous = read(run/'summary.json')['active_seconds']
    folder.mkdir(parents=True, exist_ok=False)
    clock = Clock(folder, previous)
    print(f'[start] B6v {args.stage}: 685 synthetic cases / 3 models; one worker.\n'
          f'Limits: 600 cumulative active seconds; 512 MiB aggregate sampled RSS.\n'
          f'Output: {folder}\nNo resume: preserve incomplete output; use a new directory.', flush=True)
    try:
        cases = bank.cases()
        if args.stage == 'prepare':
            entries = evaluation.inputs(cases)
            atomic(folder/'cases.json', cases)
            atomic(folder/'initial_states.json', dict(states=entries))
            predict(entries, folder, clock)
            clock.sample()
            summary = dict(status='prepared', cases=len(cases), model_jobs=len(entries),
                           active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak)
        else:
            require(read(run/'cases.json') == cases, 'fixed bank changed')
            require(read(run/'initial_states.json') == dict(states=evaluation.inputs(cases)), 'initial encoding changed')
            predictions = read(run/'predictions.json')
            records = predictions['records']
            require(len(records) == 3*len(cases) and all(r['index'] == i for i,r in enumerate(records)), 'record order')
            results, truths, cache, started = [], [], {}, time.monotonic()
            for i, case in enumerate(cases):
                key = case['text'], tuple(case['geometry']), case['horizons']
                if key not in cache:
                    cache[key] = evaluation.oracle.trace(case['text'], case['geometry'], case['horizons'], guard=clock.guard)
                truth = cache[key]
                truths.append(truth)
                try:
                    results.append(evaluation.evaluate_case(case, records[3*i:3*i+3], truth))
                except ValueError as error:
                    atomic(folder/'failure_witness.json', dict(case=case, error=str(error)))
                    raise
                if i % 32 == 0:
                    clock.show('literal structure and marginal checks', i+1, len(cases), 1, started)
            classes = evaluation.complete_classes(cases, records, truths)
            atomic(folder/'case_results.json', results)
            atomic(folder/'class_results.json', classes)
            clock.show('literal structure and marginal checks', len(cases), len(cases), 0, started, True)
            clock.sample()
            summary = dict(status='verified-finite-relational-state', cases=len(cases), model_jobs=len(records),
                case_horizons=sum(c['horizons']+1 for c in cases),
                complete_classes=len(classes), exhaustive_bit_checks=sum(c['bit_checks'] for c in classes),
                exhaustive_event_checks=sum(c['event_checks'] for c in classes),
                panels=evaluation.summarize(cases, results), mismatches=0,
                isolation={k:predictions[k] for k in ('filesystem_open_probe_denied','forbidden_imports')},
                HSI_source_reads=0, sqlite_reads=0, active_seconds=clock.elapsed,
                sampled_peak_rss_bytes=max(clock.peak,read(run/'summary.json')['sampled_peak_rss_bytes']),
                scope='synthetic; exact marginals; no general joint solver or historical forecast')
        atomic(folder/'summary.json', summary)
        manifest(folder, value, summary['status'], args,
                 dict(prepare_manifest_sha256=args.manifest_sha256) if args.stage == 'evaluate' else None)
    except BaseException as error:
        resource = isinstance(error, ResourceStop) or type(error).__name__ == 'ResourceLimit'
        atomic(folder/'stop.json', dict(status='resource-unresolved' if resource else 'validation-failed',
            error=type(error).__name__+': '+str(error), scientific_verdict=None,
            active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, stop='No automatic retry or expansion'))
        raise
    next_step = ('Next: separate evaluation.' if args.stage == 'prepare' else
                 'STOP: fixed bank complete; combined scientific review next.')
    print(f'[completed] {summary["status"]}; {len(cases)} configurations.\n'
          f'Summary: {folder/"summary.json"}\nManifest: {folder/"manifest.json"}\n'
          f'SHA-256: {sha(folder/"manifest.json")}\n{next_step}', flush=True)
    return 0


def main(argv=None):
    if argv is None and sys.argv[1:] == ['--worker']:
        try:
            return worker()
        except Exception as error:
            if isinstance(error, ResourceStop) or type(error).__name__ == 'ResourceLimit':
                print('resource-unresolved: '+str(error), file=sys.stderr)
                return 3
            raise
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('prepare', 'evaluate'))
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--validation-sha256', required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run: fixed B6v synthetic bank; --execute required.')
        return 0
    try:
        return execute(args)
    except Exception as error:
        print(f'[stopped] {error}\nPreserve outputs; inspect stop.json / worker_stderr.txt.', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
