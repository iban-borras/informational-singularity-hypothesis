"""B6y: bounded symbolic-context preparation, then separate evaluation."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import psutil

from v2.predictive_growth.symbolic_context import update, require, wire, digest

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/symbolic_context'
PLAN = ROOT.parent/'docs/prereg/HSI_v2_B6y_Symbolic_Global_Context_v0.1.md'
AUTH = ROOT.parent/'msgs/20261027T1930_iban_to-ariadna_b6y-symbolic-context-a.md'
VALIDATION = OUTPUTS/'b6y_validation_20261027.json'
CODE = ('hsi_v2_b_symbolic_context.py', 'v2/predictive_growth/symbolic_context.py',
        'v2/predictive_growth/symbolic_context_cases.py', 'v2/predictive_growth/symbolic_context_evaluation.py',
        'tests/test_symbolic_context.py', 'hsi_v2_b_compressed_context.py',
        'v2/predictive_growth/compressed_context.py', 'v2/predictive_growth/compressed_context_evaluation.py',
        'v2/predictive_growth/operation_state_graph.py', 'v2/predictive_growth/operation_state.py',
        'v2/predictive_growth/historical_rope.py', 'v2/predictive_growth/relational_state.py',
        'v2/predictive_growth/cut_response_state.py', 'v2/predictive_growth/__init__.py',
        'v2/predictive_growth/compressed_context_cases.py', 'v2/predictive_growth/boundary_memory.py',
        'v2/predictive_growth/cut_response_oracle.py', 'tests/test_compressed_context.py', 'tests/test_relational_state.py')


def worker():
    started, process, peak = time.monotonic(), psutil.Process(), 0
    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        require(time.monotonic()-started <= 30, 'worker time ceiling')
        require(peak <= 512 << 20, 'worker RSS ceiling')
    def deny(event, args):
        if event in ('open', 'os.listdir', 'os.scandir', 'subprocess.Popen', 'socket.connect'):
            raise PermissionError('B6y worker has no file/source access')
    sys.addaudithook(deny)
    denied = False
    try:
        open(__file__, 'rb')
    except PermissionError:
        denied = True
    raw = sys.stdin.buffer.read((1 << 20)+1)
    require(len(raw) <= 1 << 20, 'worker input ceiling')
    result = update(json.loads(raw), guard)
    prohibited = ('symbolic_context_cases', 'symbolic_context_evaluation', 'operation_state_graph',
                  'compressed_context', 'compressed_context_cases', 'compressed_context_evaluation',
                  'historical_rope', 'operation_state_adapter', 'ordered_provenance_oracle')
    result.update(filesystem_open_probe_denied=denied,
                  forbidden_imports=[m for m in prohibited if 'v2.predictive_growth.'+m in sys.modules],
                  elapsed_seconds=time.monotonic()-started, sampled_peak_rss_bytes=peak)
    data = wire(result)
    require(len(data) <= 8 << 20, 'worker output ceiling')
    sys.stdout.buffer.write(data)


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
                monitor.show('symbolic autonomous update', done, total)
        require(process.returncode == 0, 'worker failed: '+err.decode(errors='replace')[-2000:])
        require(len(out) <= 8 << 20, 'worker response ceiling')
        result = json.loads(out)
        require(result['filesystem_open_probe_denied'] and not result['forbidden_imports'], 'worker isolation')
        require(result['input_sha256'] == digest(raw) and
                result['output_sha256'] == digest(wire(result['context'])), 'worker identities')
        monitor.peak = max(monitor.peak, psutil.Process().memory_info().rss+result['sampled_peak_rss_bytes'])
        require(monitor.peak <= 512 << 20, 'parent plus child sampled peak ceiling')
        return result
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


def identity(args):
    from hsi_v2_b_compressed_context import sha, read
    require(sha(PLAN) == args.plan_sha256 and sha(VALIDATION) == args.validation_sha256, 'contract/validation identity')
    validation = read(VALIDATION)
    code = {p:sha(ROOT/p) for p in CODE}
    require(validation['status'] == 'passed' and validation['code'] == code, 'validated code identity')
    require(validation['protocol_sha256'] == sha(PLAN) and validation['authorization_sha256'] == sha(AUTH), 'authority binding')
    require(sha(ROOT/validation['junit']) == validation['junit_sha256'], 'test evidence identity')
    return dict(code=code, code_bytes={p:(ROOT/p).stat().st_size for p in CODE},
                protocol_sha256=sha(PLAN), authorization_sha256=sha(AUTH), validation_sha256=sha(VALIDATION),
                python=sys.version, psutil_version=psutil.__version__)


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
    from hsi_v2_b_compressed_context import Monitor, sha, read, save, verify_manifest
    require(args.execute and args.stage and args.run_dir, 'explicit stage, directory and --execute required')
    run = args.run_dir.resolve()
    require(run.is_relative_to(OUTPUTS.resolve()) and run != OUTPUTS.resolve(), 'run location')
    folder = run if args.stage == 'prepare' else run.with_name(run.name+'_evaluation')
    require(not folder.exists(), 'output exists; use a new directory')
    ident = identity(args)
    if args.stage == 'evaluate':
        previous = verify_manifest(run, args.manifest_sha256)
        require(previous['identity'] == ident, 'prepare/evaluate identity differs')
    folder.mkdir(parents=True, exist_ok=False)
    monitor = Monitor(folder)
    print(f'B6y {args.stage}: three joint-information modes x three fixed geometries; two passes.\n'
          f'Output: {folder}\nLimits: 120s/stage, 512 MiB aggregate sampled RAM, one active worker.\n'
          'No historical source. No resume; partial evidence is preserved; new directory required to retry.', flush=True)
    status = 'failed'
    try:
        from v2.predictive_growth.symbolic_context_cases import CASES, initial
        if args.stage == 'prepare':
            predictions = []
            seeds = [dict(name=name, mode=mode, initial=initial(geometry, mode)) for name, geometry, mode in CASES]
            save(folder/'initial_states.json', seeds)
            monitor.show('symbolic autonomous update', 0, 18, True)
            for i, seed in enumerate(seeds):
                current, rows = seed['initial'], []
                for h in (1, 2):
                    result = predict(current, monitor, 2*i+h-1, 18)
                    save(folder/f'case-{i:02d}-h{h}.json', result)
                    rows.append(result)
                    current = result['context']
                    monitor.show('symbolic autonomous update', 2*i+h, 18, True)
                predictions.append(dict(**seed, rows=rows))
            save(folder/'predictions.json', predictions)
        else:
            from v2.predictive_growth.symbolic_context_evaluation import evaluate
            monitor.show('separate pointwise evaluation', 0, 18, True)
            report = evaluate(read(run/'predictions.json'), monitor.guard)
            save(folder/'evaluation.json', report)
            monitor.show('separate pointwise evaluation', 18, 18, True)
            verify_manifest(run, args.manifest_sha256)
        require(identity(args) == ident, 'execution identity changed')
        status = 'completed'
    except Exception as exc:
        save(folder/'failure.json', dict(error=repr(exc), instruction='Preserve attempt; inspect defect or ceiling. Do not expand the contract.'))
        raise
    finally:
        artifacts = {p.name:dict(sha256=sha(p), bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file()}
        require(sum(v['bytes'] for v in artifacts.values()) <= 64 << 20, 'stage output ceiling')
        save(folder/'manifest.json', dict(schema='b6y-manifest-v1', stage=args.stage, status=status, identity=ident,
             artifacts=artifacts, created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
             elapsed_seconds=time.monotonic()-monitor.started, sampled_peak_rss_bytes=monitor.peak,
             peak_method='aggregate samples, also bounded below by parent RSS plus child sampled peak',
             workers=1, historical_payload_reads=0, prepare_manifest_sha256=args.manifest_sha256))
    print(f'[completed] B6y {args.stage}; {time.monotonic()-monitor.started:.2f}s. Manifest: {folder / "manifest.json"}\n'
          'STOP: fixed uncertain two-pass integration only; no historical search or automatic expansion.', flush=True)


if __name__ == '__main__':
    main()
