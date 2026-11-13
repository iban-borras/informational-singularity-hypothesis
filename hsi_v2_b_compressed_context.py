"""B6x: prepare autonomous compressed contexts, then evaluate separately."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

from v2.predictive_growth.compressed_context import update, require, wire, digest

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/compressed_context'
PLAN = ROOT.parent/'docs/prereg/HSI_v2_B6x_Compressed_Global_Context_v0.1.md'
AUTH = ROOT.parent/'msgs/20261027T1815_iban_to-ariadna_b6x-compressed-global-context-a.md'
VALIDATION = OUTPUTS/'b6x_validation_20261027.json'
CODE = ('hsi_v2_b_compressed_context.py', 'v2/predictive_growth/compressed_context.py',
        'v2/predictive_growth/compressed_context_cases.py', 'v2/predictive_growth/compressed_context_evaluation.py',
        'v2/predictive_growth/operation_state_graph.py', 'v2/predictive_growth/operation_state.py',
        'v2/predictive_growth/historical_rope.py', 'tests/test_compressed_context.py',
        'tests/test_operation_state_adapter.py', 'v2/predictive_growth/organisation_oracle.py',
        'v2/predictive_growth/operation_state_bench.py')


def sha(path):
    return digest(path.read_bytes())


def read(path):
    require(path.stat().st_size <= 64 << 20, 'file size ceiling')
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, value):
    raw = json.dumps(value, indent=2, allow_nan=False).encode()+b'\n'
    require(len(raw) <= 64 << 20, 'output size ceiling')
    with path.open('xb') as stream:
        stream.write(raw)


def worker():
    started = time.monotonic()
    process, peak = psutil.Process(), 0
    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        require(time.monotonic()-started <= 30, 'worker time ceiling')
        require(peak <= 512 << 20, 'worker RSS ceiling')
    def deny(event, args):
        if event in ('open', 'os.listdir', 'os.scandir', 'subprocess.Popen', 'socket.connect'):
            raise PermissionError('B6x worker has no file/source access')
    sys.addaudithook(deny)
    denied = False
    try:
        open(__file__, 'rb')
    except PermissionError:
        denied = True
    raw = sys.stdin.buffer.read((1 << 20)+1)
    require(len(raw) <= 1 << 20, 'worker input ceiling')
    result = update(json.loads(raw), guard)
    prohibited = ('compressed_context_cases', 'compressed_context_evaluation', 'historical_rope',
                  'operation_state_adapter', 'ordered_provenance_oracle')
    result.update(filesystem_open_probe_denied=denied,
                  forbidden_imports=[m for m in prohibited if 'v2.predictive_growth.'+m in sys.modules],
                  elapsed_seconds=time.monotonic()-started, sampled_peak_rss_bytes=peak)
    data = wire(result)
    require(len(data) <= 8 << 20, 'worker output ceiling')
    sys.stdout.buffer.write(data)


class Monitor:
    def __init__(self, folder):
        self.folder, self.started, self.peak, self.last_show = folder, time.monotonic(), 0, 0

    def guard(self):
        process = psutil.Process()
        rss = process.memory_info().rss
        for child in process.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self.peak = max(self.peak, rss)
        require(rss <= 512 << 20, 'aggregate RSS ceiling')
        require(time.monotonic()-self.started <= 120, '120-second stage ceiling')

    def show(self, phase, done, total, force=False):
        self.guard()
        elapsed = time.monotonic()-self.started
        if not force and elapsed-self.last_show < 10:
            return
        self.last_show = elapsed
        eta = f'{elapsed*(total-done)/done:.1f}s' if done else 'unavailable before first completed transition'
        print(f'[{phase}] {done}/{total} transitions | {elapsed:.2f}s | ETA {eta} | '
              f'peak sampled RAM {self.peak/(1<<20):.1f} MiB | workers 1', flush=True)
        with (self.folder/'events.jsonl').open('ab') as stream:
            stream.write(wire(dict(phase=phase, done=done, total=total, elapsed_seconds=elapsed,
                                   sampled_peak_rss_bytes=self.peak))+b'\n')


def predict(envelope, monitor, done, total):
    raw = wire(envelope)
    require(len(raw) <= 1 << 20, 'worker input ceiling')
    process = subprocess.Popen([sys.executable, '-B', str(Path(__file__).resolve()), '--worker'],
                               cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    first, started = True, time.monotonic()
    try:
        while True:
            monitor.guard()
            require(time.monotonic()-started <= 30, 'transition time ceiling')
            try:
                out, err = process.communicate(input=raw if first else None, timeout=.1)
                break
            except subprocess.TimeoutExpired:
                first = False
                monitor.show('autonomous update', done, total)
        require(process.returncode == 0, 'worker failed: '+err.decode(errors='replace')[-2000:])
        require(len(out) <= 8 << 20, 'worker response ceiling')
        result = json.loads(out)
        require(result['filesystem_open_probe_denied'] and not result['forbidden_imports'], 'worker isolation')
        require(result['input_sha256'] == digest(raw), 'worker input identity')
        require(result['output_sha256'] == digest(wire(result['context'])), 'worker output identity')
        # Conservative observation if the child exits between parent samples.
        monitor.peak = max(monitor.peak, psutil.Process().memory_info().rss+result['sampled_peak_rss_bytes'])
        require(monitor.peak <= 512 << 20, 'parent plus child sampled peak ceiling')
        return result
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def identity(args):
    require(sha(PLAN) == args.plan_sha256, 'contract identity')
    require(sha(VALIDATION) == args.validation_sha256, 'validation identity')
    v = read(VALIDATION)
    code = {p:sha(ROOT/p) for p in CODE}
    require(v['status'] == 'passed' and v['code'] == code, 'code was not validated')
    require(v['protocol_sha256'] == sha(PLAN) and v['authorization_sha256'] == sha(AUTH), 'authority/contract binding')
    require(sha(ROOT/v['junit']) == v['junit_sha256'], 'test evidence identity')
    return dict(code=code, code_bytes={p:(ROOT/p).stat().st_size for p in CODE},
                protocol_sha256=sha(PLAN), authorization_sha256=sha(AUTH), validation_sha256=sha(VALIDATION),
                python=sys.version, psutil_version=psutil.__version__)


def verify_manifest(folder, expected):
    require(sha(folder/'manifest.json') == expected, 'prepare manifest identity')
    manifest = read(folder/'manifest.json')
    require(manifest['status'] == 'completed' and manifest['stage'] == 'prepare', 'prepare did not complete')
    for p, v in manifest['artifacts'].items():
        path = (folder/p).resolve()
        require(path.is_relative_to(folder.resolve()), 'manifest artifact path')
        require(sha(path) == v['sha256'] and path.stat().st_size == v['bytes'], 'artifact identity: '+p)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--stage', choices=('prepare', 'evaluate'))
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--plan-sha256')
    parser.add_argument('--validation-sha256')
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    require(args.execute and args.stage and args.run_dir, 'explicit stage, directory and --execute required')
    run = args.run_dir.resolve()
    require(run.is_relative_to(OUTPUTS.resolve()) and run != OUTPUTS.resolve(), 'run location')
    folder = run if args.stage == 'prepare' else run.with_name(run.name+'_evaluation')
    require(not folder.exists(), 'output exists; choose a new run directory')
    ident = identity(args)
    if args.stage == 'evaluate':
        previous = verify_manifest(run, args.manifest_sha256)
        require(previous['identity'] == ident, 'prepare/evaluate identity differs')
    folder.mkdir(parents=True, exist_ok=False)
    monitor = Monitor(folder)
    print(f'B6x {args.stage}: 1 constructed case + 4 literal controls; 2 passes; no historical source\n'
          f'Output: {folder}\nLimits: 120s/stage, 512 MiB aggregate sampled RAM, one active worker.\n'
          'No resume; partial files are preserved. Retry only in a new directory.', flush=True)
    status = 'failed'
    try:
        from v2.predictive_growth.compressed_context_cases import CASES, initial
        if args.stage == 'prepare':
            predictions = []
            seeds = [dict(name=name, initial=initial(geometry)) for name, geometry in CASES]
            save(folder/'initial_states.json', seeds)
            for index, seed in enumerate(seeds):
                current, rows = seed['initial'], []
                for h in range(1, 3):
                    result = predict(current, monitor, 2*index+h-1, 10)
                    save(folder/f'case-{index:02d}-h{h}.json', result)
                    rows.append(result)
                    current = result['context']
                    monitor.show('autonomous update', 2*index+h, 10, True)
                predictions.append(dict(**seed, rows=rows))
            save(folder/'predictions.json', predictions)
        else:
            from v2.predictive_growth.compressed_context_evaluation import evaluate
            predictions = read(run/'predictions.json')
            require([(p['name'], tuple(p['initial']['geometry'])) for p in predictions] == list(CASES), 'fixed case selection')
            require(all(len(p['rows']) == 2 for p in predictions), 'fixed two-pass horizon')
            monitor.show('separate evaluation', 0, 10, True)
            report = evaluate(predictions, monitor.guard)
            save(folder/'evaluation.json', report)
            monitor.show('separate evaluation', 10, 10, True)
            verify_manifest(run, args.manifest_sha256)
        require(identity(args) == ident, 'execution identity changed')
        status = 'completed'
    except Exception as exc:
        save(folder/'failure.json', dict(error=repr(exc), instruction='Preserve attempt; inspect the defect or ceiling. Do not expand the contract.'))
        raise
    finally:
        artifacts = {p.name:dict(sha256=sha(p), bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file()}
        require(sum(v['bytes'] for v in artifacts.values()) <= 64 << 20, 'stage output ceiling')
        save(folder/'manifest.json', dict(schema='b6x-manifest-v1', stage=args.stage, status=status, identity=ident,
            artifacts=artifacts, created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
            elapsed_seconds=time.monotonic()-monitor.started, sampled_peak_rss_bytes=monitor.peak,
            peak_method='aggregate samples, also bounded below by parent RSS plus child sampled peak',
            workers=1, historical_payload_reads=0, prepare_manifest_sha256=args.manifest_sha256))
    print(f'[completed] B6x {args.stage}; {time.monotonic()-monitor.started:.2f}s. Manifest: {folder / "manifest.json"}\n'
          'STOP: fixed two-pass context check only; no historical search or automatic expansion.', flush=True)


if __name__ == '__main__':
    main()
