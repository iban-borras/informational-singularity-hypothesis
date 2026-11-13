"""B6p: fixed synthetic information obstructions and exact marginal diagnostics."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from math import comb, prod
import json
from pathlib import Path
import subprocess
import sys
import time

from hsi_v2_b_cut_response_state import Clock, ResourceStop, active_time
from v2.predictive_growth.runtime import atomic, check_manifest, digest, lock, read, sha

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/boundary_information'
PROTOCOL = {
    'docs/prereg/HSI_v2_B6p_Boundary_Information_v0.1.md':
        '80959F6F5B0E938A2A70F1AB6B8AEB59101C857756E4E498082425FEF5B40286',
    'msgs/20261026T1846_iban_to-ariadna_b6p-boundary-information-go.md':
        '7ACC83A5993EFF93BCB53332C1EA7B8864BD3FE34B2912B155B66C1CE24E5C29',
}
CODE = ('hsi_v2_b_boundary_information.py', 'hsi_v2_b_cut_response_state.py',
        'v2/predictive_growth/runtime.py', 'v2/predictive_growth/cut_response_state.py',
        'v2/predictive_growth/cut_response_evaluation.py',
        'v2/predictive_growth/boundary_memory.py',
        'v2/predictive_growth/boundary_support_oracle.py',
        'v2/predictive_growth/boundary_memory_evaluation.py')
LIMITS = dict(active_seconds=600, sampled_rss_bytes=512 << 20, workers=1,
              cases=4096, horizons=16, characters=4096, events=32768,
              worker_input_bytes=16 << 20, predictions_bytes=64 << 20,
              stage_output_bytes=128 << 20)


def require(ok, message):
    if not ok:
        raise ValueError('B6p: '+message)


def identity():
    actual = {p: sha(ROOT.parent/p) for p in PROTOCOL}
    require(actual == PROTOCOL, 'method or authorization changed')
    return dict(schema='b6p-boundary-information-v1', protocol=actual,
        code={p: sha(ROOT/p) for p in CODE}, limits=LIMITS, python=sys.version,
        HSI_source_reads=0, sqlite_reads=0, predictor_future_planning=False,
        support_oracle_scope='diagnostic only; never sent to autonomous worker')


def fresh(folder):
    require(not folder.exists(), 'output exists; preserve it and use a fresh directory')
    folder.mkdir(parents=True, exist_ok=False)


def stopped(folder, clock, error):
    resource = isinstance(error, ResourceStop) or type(error).__name__ == 'ResourceLimit'
    value = dict(status='resource-unresolved' if resource else 'validation-failed',
        error=type(error).__name__+': '+str(error), scientific_verdict=None,
        cumulative_active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
        limits=LIMITS, stop='Preserve outputs; no automatic retry or expansion')
    atomic(folder/'stop.json', value)
    atomic(folder/'progress.json', value)


def manifest(folder, value, outcome, extra=None):
    require(identity() == value, 'code or protocol changed during stage')
    files = sorted(p for p in folder.rglob('*') if p.is_file())
    if sum(p.stat().st_size for p in files) > LIMITS['stage_output_bytes']:
        raise ResourceStop('Stage output ceiling')
    atomic(folder/'manifest.json', dict(schema='b6p-manifest-v1', outcome=outcome,
        identity_sha256=digest(value), artifacts={p.relative_to(folder).as_posix(): sha(p) for p in files},
        created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, **(extra or {})))


def worker():
    from v2.predictive_growth import cut_response_state as core
    began = active_time()

    def deny(event, args):
        if event in ('open', 'os.listdir', 'os.scandir', 'subprocess.Popen', 'socket.connect'):
            raise PermissionError('B6p updater has no filesystem/source access')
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
    require(type(inputs) is dict and set(inputs) == {'states'}, 'worker fields')
    entries = inputs['states']
    require(type(entries) is list and 0 < len(entries) <= LIMITS['cases'], 'worker count')

    def guard():
        if active_time()-began > LIMITS['active_seconds']:
            raise ResourceStop('Worker active-time ceiling')

    records = []
    for index, entry in enumerate(entries):
        require(type(entry) is dict and set(entry) == {'encoded', 'geometry', 'horizons'}, 'state fields')
        steps = entry['horizons']
        require(type(steps) is int and 0 <= steps <= LIMITS['horizons'], 'horizon limit')
        packed = bytes.fromhex(entry['encoded'])
        state = core.decode(packed)
        require(core.encode(state) == packed, 'noncanonical input')
        rows, states, events, schedule = [], [], [], []
        for h in range(steps+1):
            guard()
            if core.size(state) > LIMITS['characters'] or len(events) > LIMITS['events']:
                raise ResourceStop('Worker state/event ceiling')
            packed = core.encode(state)
            states.append(packed.hex())
            rows.append(dict(h=h, length_chars=core.size(state), brackets=core.bracket_trace(state),
                events=events, schedule=schedule, zeros=list(core.zero_bounds(state)),
                bytes=len(packed), tokens=len(state)))
            if h < steps:
                state, events, schedule = core.hybrid(core.decode(packed), entry['geometry'], guard=guard)
        records.append(dict(index=index, states=states, rows=rows))
    result = dict(records=records, filesystem_open_probe_denied=denied,
        bank_imported='v2.predictive_growth.boundary_memory' in sys.modules,
        oracle_imported='v2.predictive_growth.boundary_support_oracle' in sys.modules,
        evaluation_imported='v2.predictive_growth.boundary_memory_evaluation' in sys.modules)
    encoded = json.dumps(result, separators=(',', ':'), allow_nan=False).encode()
    if len(encoded) > LIMITS['predictions_bytes']:
        raise ResourceStop('Worker prediction ceiling')
    sys.stdout.buffer.write(encoded)
    return 0


def predict(entries, run, clock):
    payload = json.dumps(dict(states=entries), separators=(',', ':')).encode()
    if len(payload) > LIMITS['worker_input_bytes']:
        raise ResourceStop('Worker input ceiling')
    started = time.monotonic()
    with (run/'predictions.json').open('xb') as out, (run/'worker_stderr.txt').open('xb') as err:
        process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker'],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=out, stderr=err)
        try:
            process.stdin.write(payload)
            process.stdin.close()
            while process.poll() is None:
                clock.show('autonomous interval update', 0, len(entries), 1, started)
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
        raise ResourceStop('Prediction output ceiling')
    result = read(run/'predictions.json')
    require(result['filesystem_open_probe_denied'] and not any(result[k] for k in
        ('bank_imported', 'oracle_imported', 'evaluation_imported')), 'worker isolation')
    require(len(result['records']) == len(entries), 'worker output count')
    clock.show('autonomous interval update', len(entries), len(entries), 0, started, True)


def prepare(run):
    from v2.predictive_growth import boundary_memory as bank, cut_response_state as core
    value = identity()
    fresh(run)
    clock = Clock(run)
    with lock(run):
        try:
            atomic(run/'identity.json', value)
            cases = bank.cases()
            require(len(cases) == len({c['name'] for c in cases}) == 2264, 'fixed case bank')
            print(f'[start] B6p prepare: {len(cases)} cases; up to h=14; one worker.\n'
                  f'Limits: 600 active seconds cumulative; 512 MiB aggregate RSS.\nOutput: {run}\n'
                  'No resume: preserve interrupted outputs and restart in a fresh directory.', flush=True)
            entries, started = [], time.monotonic()
            for i, case in enumerate(cases):
                if len(case['text']) > LIMITS['characters']:
                    raise ResourceStop('Initial character ceiling')
                packed = core.encode(bank.initial_state(case['text'], case['halo']))
                entries.append(dict(encoded=packed.hex(), geometry=case['geometry'], horizons=case['horizons']))
                if i % 64 == 0:
                    clock.show('encode initial states', i, len(cases), 1, started)
            atomic(run/'cases.json', cases)
            atomic(run/'initial_states.json', dict(states=entries))
            clock.show('encode initial states', len(cases), len(cases), 0, started, True)
            predict(entries, run, clock)
            clock.sample()
            summary = dict(status='prepared-not-yet-evaluated', cases=len(cases),
                panels=dict(Counter(c['panel'] for c in cases)), active_seconds=clock.elapsed,
                sampled_peak_rss_bytes=clock.peak, source_bytes={p: (ROOT/p).stat().st_size for p in CODE})
            atomic(run/'summary.json', summary)
            manifest(run, value, summary['status'])
        except BaseException as error:
            stopped(run, clock, error)
            raise
    print(f'[prepared] Separate evaluation pending.\nManifest: {run/"manifest.json"}\n'
          f'SHA-256: {sha(run/"manifest.json")}', flush=True)
    return 0


def model(case):
    if case['halo'] == -1:
        return 'lossless'
    if case['panel'] == 'D':
        return 'halo-'+str(case['halo'])
    return 'base' if case['halo'] == case['family_r'] else 'refined'


def analytical_target(case, result):
    events = result['per_h'][-1]['events']
    if case['panel'] == 'D':
        matches = [e for e in events if all(e[k] == v for k, v in
            dict(block=0, chunk=3, start=3, stop=9, open=3, close=13, kept=True).items())]
        expected = [1-case['assignment']]
    else:
        matches = [e for e in events if e['open'] == 0 and e['close'] == len(case['text'])-1 and e['kept']]
        expected = [int(case['assignment'] != case['depth']+2)] if case['panel'] == 'U' else [0]
    require(len(matches) == 1, 'unique declared terminal event')
    event = matches[0]
    require(event['literal_values'] == expected, 'analytical terminal value')
    role = model(case)
    if case['panel'] == 'U' and role == 'base':
        require(event['exact_class_values'] == event['predicted_values'] == [0, 1], 'U class ambiguity')
    elif case['panel'] == 'E' and role == 'base':
        require(event['exact_class_values'] == [0] and event['predicted_values'] == [0, 1], 'E abstraction excess')
    elif case['panel'] == 'D' and case['halo'] in (0, 1):
        require(event['exact_class_values'] == event['predicted_values'] == [0, 1], 'D class ambiguity')
    else:
        require(event['exact_class_values'] == event['predicted_values'] == expected, 'refined/control target')
    return event


def summarize(cases, records, results, oracle):
    groups, totals, paired = {}, {}, {}
    for index, (case, prediction, result) in enumerate(zip(cases, records, results)):
        role = model(case)
        pair_key = case['panel'], case['family_r'], case['depth'], case['assignment']
        if role == 'lossless':
            paired[pair_key] = result['initial_bytes']
        key = case['panel'], role
        if key not in totals:
            totals[key] = dict(panel=key[0], model=role, cases=0, informative_cases=0,
                initial_semantic_loss_cases=0, initial_bytes=0, delta_initial_bytes_vs_lossless=0,
                counts={kind: dict(events=0, point_identified=0, irreducibly_ambiguous=0,
                                  excess_abstract_ambiguity=0) for kind in ('all', 'kept')},
                terminal=dict(events=0, point_identified=0, irreducibly_ambiguous=0, excess_abstract_ambiguity=0))
        total = totals[key]
        total['cases'] += 1
        total['informative_cases'] += bool(result['informative_kept_events'])
        total['initial_semantic_loss_cases'] += result['initial_semantic_loss']
        total['initial_bytes'] += result['initial_bytes']
        total['delta_initial_bytes_vs_lossless'] += result['initial_bytes']-paired[pair_key]
        for kind in ('all', 'kept'):
            for k, count in result['counts'][kind].items():
                total['counts'][kind][k] += count
        target = analytical_target(case, result)
        total['terminal']['events'] += 1
        total['terminal'][target['classification']] += 1
        group_key = case['panel'], role, prediction['states'][0], tuple(case['geometry']), case['horizons']
        signature = digest(dict(states=prediction['states'], rows=prediction['rows']))
        if group_key not in groups:
            initial = oracle.initial_class(case['text'], case['halo'])
            groups[group_key] = dict(panel=case['panel'], model=role, geometry=case['geometry'],
                horizons=case['horizons'], initial_state_sha256=digest(prediction['states'][0]),
                compatible_inputs=prod(comb(mask.bit_count(), z) for mask, z in initial['blocks']),
                prediction_sha256=signature, members=[], literal_inputs=set(),
                counts=result['counts'], terminal=target['classification'], unions={}, exact={})
        group = groups[group_key]
        require(group['prediction_sha256'] == signature, 'same-state predictions differ')
        group['members'].append(index)
        group['literal_inputs'].add(case['text'])
        for row in result['per_h']:
            for event in row['events']:
                slot = row['h'], event['event_index']
                group['unions'].setdefault(slot, set()).update(event['literal_values'])
                if slot in group['exact']:
                    require(group['exact'][slot] == event['exact_class_values'], 'same-class marginal differs')
                group['exact'][slot] = event['exact_class_values']
    classes = []
    for group in groups.values():
        observed = len(group.pop('literal_inputs'))
        complete = observed == group['compatible_inputs']
        require(observed <= group['compatible_inputs'], 'class enumeration larger than exact class')
        unions, exact = group.pop('unions'), group.pop('exact')
        if complete:
            require(all(sorted(v) == exact[k] for k, v in unions.items()), 'exhaustive-class oracle discrepancy')
        group.update(observed_distinct_inputs=observed, complete_enumeration=complete)
        classes.append(group)
    return list(totals.values()), classes


def evaluate(run, expected):
    require(expected and sha(run/'manifest.json') == expected, 'explicit prepare manifest differs')
    from v2.predictive_growth import boundary_memory as bank, boundary_support_oracle as oracle
    from v2.predictive_growth import boundary_memory_evaluation as evaluation
    frozen = check_manifest(run)
    value = read(run/'identity.json')
    require(value == identity() and frozen['identity_sha256'] == digest(value), 'execution identity differs')
    require(frozen['outcome'] == 'prepared-not-yet-evaluated', 'not an unevaluated prepare')
    destination = run.with_name(run.name+'_evaluation')
    fresh(destination)
    previous = read(run/'summary.json')
    clock = Clock(destination, previous['active_seconds'])
    with lock(destination):
        try:
            atomic(destination/'identity.json', value)
            cases = bank.cases()
            require(read(run/'cases.json') == cases, 'fixed bank differs')
            predictions = read(run/'predictions.json')
            records = predictions['records']
            require(len(records) == len(cases), 'record count')
            print(f'[start] B6p evaluate: {len(cases)} cases; literal support oracle; '
                  f'prepare {expected}.\nOutput: {destination}', flush=True)
            results, cache, started = [], {}, time.monotonic()
            for index, (case, prediction) in enumerate(zip(cases, records)):
                require(prediction['index'] == index, 'record order')
                key = case['text'], tuple(case['geometry']), case['horizons']
                if key not in cache:
                    cache[key] = oracle.trace(case['text'], case['geometry'], case['horizons'], guard=clock.guard)
                try:
                    result = evaluation.evaluate_case(case, prediction, cache[key])
                    analytical_target(case, result)
                except ValueError as error:
                    if type(error).__name__ != 'ResourceLimit':
                        atomic(destination/'failure_witness.json', dict(index=index, case=case,
                            prediction=prediction, truth=cache[key], error=str(error)))
                    raise
                results.append(result)
                if index % 64 == 0:
                    clock.show('literal coverage and exact marginal values', index+1, len(cases), 1, started)
            panels, classes = summarize(cases, records, results, oracle)
            atomic(destination/'case_results.json', results)
            atomic(destination/'class_results.json', classes)
            clock.show('literal coverage and exact marginal values', len(cases), len(cases), 0, started, True)
            clock.sample()
            summary = dict(status='verified-finite-boundary-information', cases=len(cases),
                case_horizons=sum(c['horizons']+1 for c in cases), panel_models=panels,
                initial_classes=len(classes), complete_classes=sum(g['complete_enumeration'] for g in classes),
                structural_mismatches=0, coverage_failures=0, analytical_target_failures=0,
                prepare_manifest_sha256=expected, HSI_source_reads=0, sqlite_reads=0,
                isolation={k: predictions[k] for k in ('filesystem_open_probe_denied', 'bank_imported',
                    'oracle_imported', 'evaluation_imported')}, source_bytes=previous['source_bytes'],
                cumulative_active_seconds=clock.elapsed,
                sampled_peak_rss_bytes=max(clock.peak, previous['sampled_peak_rss_bytes']),
                scope='constructed synthetic families; geometry varies; exact marginals not joint feasibility')
            atomic(destination/'summary.json', summary)
            manifest(destination, value, summary['status'], dict(prepare_manifest_sha256=expected))
        except BaseException as error:
            stopped(destination, clock, error)
            raise
    print(f'[completed] {len(cases)} cases / {summary["case_horizons"]} case-horizons verified.\n'
          f'Readout inputs: {destination/"summary.json"}\nSTOP: historical bridge is design only.', flush=True)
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
        print('Dry run: fixed synthetic bank only; add --execute for the explicit stage.')
        return 0
    run = args.run_dir.resolve()
    require(OUTPUTS.resolve() in run.parents, 'output outside boundary_information workspace')
    try:
        return prepare(run) if args.stage == 'prepare' else evaluate(run, args.manifest_sha256)
    except Exception as error:
        print(f'[stopped] {error}\nPreserve outputs; inspect stop.json / worker_stderr.txt.', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
