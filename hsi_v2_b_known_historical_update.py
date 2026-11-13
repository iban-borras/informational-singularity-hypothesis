"""B6ac one known historical H horizon, isolated predictor and same-horizon reference."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

from v2.predictive_growth import symbolic_context as sym
from v2.predictive_growth.known_historical_update import (
    BUDGET, WIRE_BYTES, configured, resource_error, compare_known,
)

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/known_historical_update'
INPUT = ROOT/'results/hsi_v2/exact_context_compaction/B23_local_20261028'
INPUT_MANIFEST = '2467597D39200B0040F79A1CD42583A7FCC1D54701E9E30DE76E5CFA5B1A011A'
INPUT_SHA = 'FFA9BEF7206F0E3EF57502A1C0D85E280291473EDE9F01CF5BC9266AA76DE877'
PLAN = ROOT.parent/'docs/prereg/HSI_v2_B6ac_Known_Historical_Update_v0.1.md'
AUTH = ROOT.parent/'msgs/20261028T0848_iban_to-ariadna_b6ac-known-h-go.md'
VALIDATION = OUTPUTS/'b6ac_validation_20261028.json'
CODE = ('hsi_v2_b_known_historical_update.py', 'v2/predictive_growth/known_historical_update.py',
        'tests/test_known_historical_update.py', 'v2/predictive_growth/symbolic_context.py',
        'v2/predictive_growth/relational_state.py', 'v2/predictive_growth/cut_response_state.py',
        'v2/predictive_growth/__init__.py', 'v2/predictive_growth/compressed_context.py',
        'v2/predictive_growth/operation_state_graph.py', 'v2/predictive_growth/operation_state.py',
        'v2/predictive_growth/historical_symbolic_preflight.py')
GEOMETRY = [30_000_000_000, 500_000_000, 10_000]


def sha(path):
    return sym.digest(path.read_bytes())


def read(path):
    sym.require(path.stat().st_size <= WIRE_BYTES, 'B6ac saved input ceiling')
    return json.loads(path.read_bytes())


def save(path, value):
    data = sym.wire(value)+b'\n'
    sym.require(len(data) <= WIRE_BYTES, 'B6ac saved JSON ceiling')
    with path.open('xb') as stream:
        stream.write(data)


def worker(mode):
    started, peak = time.monotonic(), 0
    if mode == 'reference':
        from v2.predictive_growth import compressed_context as engine
    else:
        engine = sym
    def guard():
        nonlocal peak
        peak = max(peak, psutil.Process().memory_info().rss)
        sym.require(time.monotonic()-started <= BUDGET['worker_seconds'], 'B6ac worker time ceiling')
        sym.require(peak <= BUDGET['aggregate_rss_bytes'], 'B6ac worker RSS ceiling')
    def deny(event, args):
        if event in ('open','os.listdir','os.scandir','subprocess.Popen','socket.connect'):
            raise PermissionError('B6ac worker source access denied')
    sys.addaudithook(deny)
    denied = False
    try:
        open(__file__, 'rb')
    except PermissionError:
        denied = True
    prohibited = ('symbolic_context_cases','symbolic_context_evaluation','historical_symbolic_preflight',
                  'historical_rope','operation_state_adapter','ordered_provenance_oracle',
                  'exact_context_compaction','compressed_context_cases','compressed_context_evaluation')
    if mode == 'symbolic':
        prohibited += ('operation_state_graph','compressed_context')
    forbidden = [name for name in prohibited if 'v2.predictive_growth.'+name in sys.modules]
    record = dict(status='resource-stop', mode=mode, filesystem_open_probe_denied=denied,
                  forbidden_imports=forbidden, budget=BUDGET)
    try:
        raw = sys.stdin.buffer.read(WIRE_BYTES+1)
        sym.require(len(raw) <= WIRE_BYTES, 'B6ac request transport ceiling')
        context = json.loads(raw)
        record['input_sha256'] = sym.digest(sym.wire(context))
        with configured(engine):
            result = engine.update(context, guard)
        guard()
        record.update(status='completed', result=result)
        sym.require(len(sym.wire(record)) <= WIRE_BYTES-1024, 'B6ac response transport ceiling')
    except Exception as exc:
        if not resource_error(exc):
            raise
        record.pop('result',None)
        record.update(status='resource-stop', reason=str(exc))
    record.update(elapsed_seconds=time.monotonic()-started, sampled_peak_rss_bytes=peak,
                  engine_defaults_restored=(engine.MAX_BYTES,engine.MAX_NODES)==(262144,100000))
    sys.stdout.buffer.write(sym.wire(record))


class Monitor:
    def __init__(self, folder):
        self.folder, self.started, self.peak, self.last, self.phase = folder, time.monotonic(), 0, 0, ''
    def guard(self):
        p = psutil.Process()
        rss = p.memory_info().rss
        for child in p.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess,psutil.AccessDenied):
                pass
        self.peak = max(self.peak,rss)
        sym.require(time.monotonic()-self.started <= BUDGET['stage_seconds'], 'B6ac stage time ceiling')
        sym.require(rss <= BUDGET['aggregate_rss_bytes'], 'B6ac aggregate RSS ceiling')
    def show(self, phase, force=False):
        self.guard()
        now = time.monotonic()
        if phase != self.phase:
            self.phase, force = phase, True
        if not force and now-self.last < 5:
            return
        self.last = now
        elapsed = now-self.started
        print(f'[{phase}] one fixed H horizon | {elapsed:.2f}s total | '
              f'ETA unavailable: compressed traversal | peak sampled RAM {self.peak/2**20:.1f} MiB | '
              'at most one active worker', flush=True)
        with (self.folder/'events.jsonl').open('ab') as stream:
            stream.write(sym.wire(dict(phase=phase, elapsed_seconds=elapsed,
                                       sampled_peak_aggregate_rss_bytes=self.peak))+b'\n')


def invoke(mode, context, monitor):
    raw = sym.wire(context)
    sym.require(len(raw) <= WIRE_BYTES, 'B6ac request transport ceiling')
    p = subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'--worker',mode],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    started, first = time.monotonic(), True
    try:
        while True:
            monitor.show(mode+' same-horizon H worker')
            sym.require(time.monotonic()-started <= BUDGET['worker_seconds'], 'B6ac parent worker time ceiling')
            try:
                out, err = p.communicate(input=raw if first else None, timeout=.1)
                break
            except subprocess.TimeoutExpired:
                first = False
        sym.require(p.returncode == 0, 'B6ac worker error: '+err.decode(errors='replace')[-1800:])
        sym.require(len(out) <= WIRE_BYTES, 'B6ac response transport ceiling')
        record = json.loads(out)
        sym.require(record['filesystem_open_probe_denied'] and not record['forbidden_imports'] and
                    record['engine_defaults_restored'] and record['budget'] == BUDGET,
                    'B6ac isolation/configuration evidence')
        if 'input_sha256' in record:
            sym.require(record['input_sha256'] == sym.digest(raw), 'B6ac worker input binding')
        if record['status'] == 'completed':
            r = record['result']
            sym.require(r['input_sha256'] == sym.digest(raw) and
                        r['output_sha256'] == sym.digest(sym.wire(r['context'])), 'B6ac result identities')
        monitor.peak = max(monitor.peak,psutil.Process().memory_info().rss+record['sampled_peak_rss_bytes'])
        sym.require(monitor.peak <= BUDGET['aggregate_rss_bytes'], 'B6ac conservative aggregate RSS ceiling')
        return record
    except Exception as exc:
        if not resource_error(exc):
            raise
        return dict(status='resource-stop', mode=mode, reason=str(exc), elapsed_seconds=time.monotonic()-started,
                    evidence='parent watchdog; no complete worker result')
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def identity(args):
    sym.require(sha(PLAN)==args.plan_sha256 and sha(VALIDATION)==args.validation_sha256, 'B6ac plan/validation binding')
    v = read(VALIDATION)
    code = {p:sha(ROOT/p) for p in CODE}
    sym.require(v['status']=='passed' and v['code']==code and v['budget']==BUDGET and
                v['protocol_sha256']==sha(PLAN) and v['authorization_sha256']==sha(AUTH) and
                sha(ROOT/v['junit'])==v['junit_sha256'], 'B6ac validated identity')
    return dict(code=code,budget=BUDGET,protocol_sha256=sha(PLAN),authorization_sha256=sha(AUTH),
                validation_sha256=sha(VALIDATION),python=sys.version,psutil_version=psutil.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker',choices=('symbolic','reference'))
    parser.add_argument('--run-dir',type=Path)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--validation-sha256')
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    sym.require(args.execute and args.run_dir, 'B6ac explicit execution required')
    folder = args.run_dir.resolve()
    sym.require(folder.is_relative_to(OUTPUTS.resolve()) and folder!=OUTPUTS.resolve() and not folder.exists(),
                'B6ac output location; preserve existing directories')
    ident = identity(args)
    sym.require(sha(INPUT/'manifest.json') == INPUT_MANIFEST, 'B6ac B6ab manifest identity')
    previous = read(INPUT/'manifest.json')
    folder.mkdir(parents=True,exist_ok=False)
    monitor, status, payload_reads = Monitor(folder),'failed',0
    outcome = dict(outcome='resource-stop',completed_predictor_horizons=0,completed_reference_horizons=0)
    print(f'B6ac: one known H horizon, followed by same-horizon reference/equality if admitted.\n'
          f'Output: {folder}\n4 MiB state / 500,000 nodes / 16 MiB transport / 30s per worker / '
          '180s stage / 512 MiB aggregate sampled RSS.\nNo resume or automatic budget increase; no H2 or new target.',flush=True)
    try:
        from v2.predictive_growth.historical_symbolic_preflight import preflight
        monitor.show('bound input and known-state admission')
        for name in ['local_context.bin','local_verification.json','costs.json','input_schedule.json']:
            path = INPUT/name
            sym.require(path.stat().st_size <= WIRE_BYTES, 'B6ac input artifact ceiling')
            if name == 'local_context.bin':
                payload_reads += 1
                source = path.read_bytes()
                digest = sym.digest(source)
            else:
                digest = sha(path)
            sym.require(digest==previous['artifacts'][name]['sha256'], 'B6ac input artifact identity')
        sym.require(sym.digest(source)==INPUT_SHA, 'B6ac selected source identity')
        info = read(INPUT/'local_verification.json')
        receipt = dict(state_bytes=len(source),state_sha256=INPUT_SHA,summary=info['exact_root_summary'])
        with configured():
            admission, initial = preflight(source,receipt,monitor.guard,
                                          lambda n,total: monitor.show('known-state admission'))
        save(folder/'admission.json',admission)
        save(folder/'input_binding.json',dict(b6ab_manifest_sha256=INPUT_MANIFEST,source_sha256=INPUT_SHA,
             input_files={n:previous['artifacts'][n] for n in ['local_context.bin','local_verification.json','costs.json','input_schedule.json']}))
        if initial is not None:
            expected = read(INPUT/'costs.json')['local']
            sym.require(sym.digest(initial)==expected['hypothetical_symbolic_sha256'] and
                        len(initial)==expected['hypothetical_symbolic_bytes'], 'B6ac complete input-codec prediction')
            with (folder/'initial_symbolic.bin').open('xb') as stream:
                stream.write(initial)
            predicted = invoke('symbolic',dict(state=initial.hex(),geometry=GEOMETRY),monitor)
            save(folder/'prediction.json',predicted)
            outcome.update(phase='symbolic',reason=predicted.get('reason'))
            if predicted['status']=='completed':
                outcome['completed_predictor_horizons']=1
                reference = invoke('reference',dict(state=source.hex(),geometry=GEOMETRY),monitor)
                save(folder/'reference.json',reference)
                outcome.update(phase='reference',reason=reference.get('reason'))
                if reference['status']=='completed':
                    outcome['completed_reference_horizons']=1
                    monitor.show('full output-word and schedule certificate')
                    p,r=predicted['result'],reference['result']
                    sym.require(p['blocks']==r['blocks'] and p['schedule']==r['schedule'], 'B6ac full schedule mismatch')
                    saved=read(INPUT/'input_schedule.json')['local']
                    sym.require([[b['input_start'],b['read_stop'],b['process_stop'],b['last_local_zero']] for b in p['blocks']]==saved['outer']
                        and [[row[3],row[4]] for row in p['schedule']]==saved['inner'], 'B6ac prior input cuts differ')
                    proof=compare_known(bytes.fromhex(p['context']['state']),bytes.fromhex(r['context']['state']),monitor.guard)
                    save(folder/'equality.json',proof)
                    outcome.update(outcome='known-h-update-verified' if proof['entire_word_equal'] else 'comparison-unresolved',
                        phase='complete verification',reason=None,outer_blocks=len(p['blocks']),inner_chunks=len(p['schedule']),
                        input_chars=receipt['summary']['chars'],output_counts=proof['symbolic_counts'],
                        full_schedules_equal=True,whole_word_equal=proof['entire_word_equal'])
                    if proof['entire_word_equal']:
                        sym.require(proof['symbolic_counts']==[r['summary']['chars'],r['summary']['bits'],r['summary']['ones']]
                            and proof['symbolic_counts'][:2]==[p['summary']['chars'],p['summary']['bits']], 'B6ac output counts mismatch')
        else:
            outcome.update(phase='input admission',reason=admission['obstruction'])
        sym.require(identity(args)==ident, 'B6ac code/configuration changed during run')
        monitor.guard()
        status='completed'
    except Exception as exc:
        if resource_error(exc):
            outcome.update(outcome='resource-stop',phase=monitor.phase,reason=str(exc))
            status='completed'
        else:
            save(folder/'failure.json',dict(error=repr(exc),phase=monitor.phase,action='Stop; preserve evidence and diagnose.'))
            raise
    finally:
        save(folder/'summary.json',outcome)
        artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file()}
        sym.require(sum(v['bytes'] for v in artifacts.values())<=64<<20,'B6ac output total ceiling')
        save(folder/'manifest.json',dict(schema='b6ac-manifest-v1',status=status,identity=ident,artifacts=artifacts,
             command=sys.argv,created_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-monitor.started,
             sampled_peak_aggregate_rss_bytes=monitor.peak,peak_method='aggregate samples plus conservative parent RSS / child sampled peak',
             historical_context_payload_reads=payload_reads,max_active_workers=1))
    print(f'[{outcome["outcome"]}] {outcome.get("reason") or "one known horizon checked"}.\n'
          f'Manifest: {folder / "manifest.json"}\nSTOP: no H2, budget tuning, new source or automatic compression loop.',flush=True)


if __name__=='__main__':
    main()
