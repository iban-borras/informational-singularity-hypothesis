"""B6z fixed cost bank using the unchanged B6y predictor in fresh workers."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import psutil

import hsi_v2_b_symbolic_context as predictor
from hsi_v2_b_compressed_context import sha, read, save, verify_manifest
from v2.predictive_growth.symbolic_context import require, wire
from v2.predictive_growth.symbolic_cost import CASES, initial, measure

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/symbolic_cost'
PLAN = ROOT.parent/'docs/prereg/HSI_v2_B6z_Symbolic_Cost_v0.1.md'
AUTH = ROOT.parent/'msgs/20261027T2233_iban_to-ariadna_b6z-symbolic-cost-go.md'
VALIDATION = OUTPUTS/'b6z_validation_20261027.json'
CODE = tuple(dict.fromkeys((*predictor.CODE, 'hsi_v2_b_symbolic_cost.py',
    'v2/predictive_growth/symbolic_cost.py', 'v2/predictive_growth/symbolic_cost_evaluation.py',
    'tests/test_symbolic_cost.py')))


class Monitor:
    def __init__(self, folder):
        self.folder, self.started, self.peak = folder, time.monotonic(), 0
        self.last_sample, self.last_show = 0, 0

    def guard(self):
        now = time.monotonic()
        require(now-self.started <= 180, 'B6z 180-second stage ceiling')
        if now-self.last_sample < .1:
            return
        self.last_sample = now
        p = psutil.Process()
        rss = p.memory_info().rss
        for child in p.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self.peak = max(self.peak, rss)
        require(rss <= 512 << 20, 'B6z aggregate RSS ceiling')

    def show(self, phase, done, total=144, force=False):
        self.guard()
        elapsed = time.monotonic()-self.started
        if not force and elapsed-self.last_show < 10:
            return
        self.last_show = elapsed
        if 'evaluation' in phase:
            eta = 'unavailable: symbolic checks and literal classes have different costs'
        else:
            eta = f'about {elapsed*(total-done)/done:.1f}s' if done else 'unavailable before first transition'
        throughput = done/max(elapsed, .001)
        print(f'[{phase}] {done}/{total} horizons | {elapsed:.2f}s | {throughput:.2f} horizons/s | '
              f'ETA {eta} | peak sampled RAM {self.peak/(1<<20):.1f} MiB | workers 1', flush=True)
        with (self.folder/'events.jsonl').open('ab') as stream:
            stream.write(wire(dict(phase=phase, done=done, total=total, elapsed_seconds=elapsed,
                                   sampled_peak_rss_bytes=self.peak))+b'\n')


def identity(args):
    require(sha(PLAN) == args.plan_sha256 and sha(VALIDATION) == args.validation_sha256, 'B6z plan/validation identity')
    validation = read(VALIDATION)
    code = {p:sha(ROOT/p) for p in CODE}
    require(validation['status'] == 'passed' and validation['code'] == code, 'B6z validated code identity')
    require(validation['protocol_sha256'] == sha(PLAN) and validation['authorization_sha256'] == sha(AUTH), 'B6z authority binding')
    require(sha(ROOT/validation['junit']) == validation['junit_sha256'], 'B6z tests identity')
    return dict(code=code, code_bytes={p:(ROOT/p).stat().st_size for p in CODE},
                protocol_sha256=sha(PLAN), authorization_sha256=sha(AUTH), validation_sha256=sha(VALIDATION),
                python=sys.version, psutil_version=psutil.__version__,
                worker_script='hsi_v2_b_symbolic_context.py', predictor_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--validation-sha256', required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    require(args.execute, 'explicit --execute required')
    run = args.run_dir.resolve()
    require(run.is_relative_to(OUTPUTS.resolve()) and run != OUTPUTS.resolve(), 'B6z run location')
    folder = run if args.stage == 'prepare' else run.with_name(run.name+'_evaluation')
    require(not folder.exists(), 'B6z output exists; choose a new directory')
    ident = identity(args)
    if args.stage == 'evaluate':
        previous = verify_manifest(run, args.manifest_sha256)
        require(previous['identity'] == ident, 'B6z stage bindings differ')
    folder.mkdir(parents=True, exist_ok=False)
    monitor = Monitor(folder)
    print(f'B6z {args.stage}: 58 principal cases + 14 literal controls; 144 horizons.\n'
          f'Output: {folder}\nUnchanged B6y predictor; 180s/stage, 30s/transition, 512 MiB sampled RSS, one worker.\n'
          'No historical reads. No resume; partial evidence is retained. Retry requires a new directory.', flush=True)
    status = 'failed'
    try:
        if args.stage == 'prepare':
            predictions = []
            monitor.show('symbolic cost update', 0, force=True)
            for i, case in enumerate(CASES):
                monitor.guard()
                seed = initial(case)
                context, rows = seed, []
                initial_metrics = measure(seed)
                for h in (1, 2):
                    result = predictor.predict(context, monitor, 2*i+h-1, 144)
                    metrics = measure(result['context'])
                    row = dict(result=result, metrics=metrics)
                    save(folder/f'case-{i:02d}-h{h}.json', row)
                    rows.append(row)
                    context = result['context']
                    monitor.show('symbolic cost update', 2*i+h)
                predictions.append(dict(case=case, initial=seed, initial_metrics=initial_metrics, rows=rows))
            save(folder/'predictions.json', predictions)
            monitor.show('symbolic cost update', 144, force=True)
        else:
            from v2.predictive_growth.symbolic_cost_evaluation import evaluate
            monitor.show('separate cost evaluation', 0, force=True)
            report = evaluate(read(run/'predictions.json'), monitor.guard,
                              lambda done: monitor.show('separate cost evaluation', done))
            save(folder/'evaluation.json', report)
            monitor.show('separate cost evaluation', 144, force=True)
            verify_manifest(run, args.manifest_sha256)
        require(identity(args) == ident, 'B6z execution identities changed')
        monitor.guard()
        status = 'completed'
    except Exception as exc:
        save(folder/'failure.json', dict(error=repr(exc), instruction='Preserve evidence. Stop; do not raise caps or add cases.'))
        raise
    finally:
        artifacts = {p.name:dict(sha256=sha(p), bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file()}
        require(sum(v['bytes'] for v in artifacts.values()) <= 64 << 20, 'B6z stage artifact ceiling')
        save(folder/'manifest.json', dict(schema='b6z-manifest-v1', stage=args.stage, status=status,
             identity=ident, artifacts=artifacts, command=sys.argv,
             created_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-monitor.started,
             sampled_peak_rss_bytes=monitor.peak, workers=1, historical_payload_reads=0,
             peak_method='aggregate samples at guarded intervals >=0.1s, also bounded below by parent RSS plus child sampled peak',
             prepare_manifest_sha256=args.manifest_sha256))
    print(f'[completed] B6z {args.stage}; {time.monotonic()-monitor.started:.2f}s. Manifest: {folder / "manifest.json"}\n'
          'STOP: declared cost bank only. No automatic historical execution or optimization.', flush=True)


if __name__ == '__main__':
    main()
