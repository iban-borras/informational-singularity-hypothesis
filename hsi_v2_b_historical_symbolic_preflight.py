"""B6aa: certify admission of one retained whole historical context, then stop."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import psutil

from hsi_v2_b_compressed_context import read, save, sha
from v2.predictive_growth import symbolic_context as sym
from v2.predictive_growth.historical_symbolic_preflight import preflight

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/historical_symbolic'
SOURCE = ROOT/'results/hsi_v2/grammar_modules/B23_census_20261019'
SOURCE_MANIFEST = '9D65CA536B3AE7CDD32BB994DC9DB5B1241445510C5DE767CAF5A08EB059FFE4'
SOURCE_SHA = '4F5FBC4C1B954C0BC2B7E377E60C367A2D608A71BBF00156AB31CA83A1E67A79'
PLAN = ROOT.parent/'docs/prereg/HSI_v2_B6aa_Historical_Symbolic_Preflight_v0.1.md'
AUTH = ROOT.parent/'msgs/20261027T2305_iban_to-ariadna_b6z-review-waiver-historical-preflight.md'
VALIDATION = OUTPUTS/'b6aa_validation_20261027.json'
CODE = ('hsi_v2_b_historical_symbolic_preflight.py',
        'v2/predictive_growth/historical_symbolic_preflight.py', 'tests/test_historical_symbolic_preflight.py',
        'hsi_v2_b_compressed_context.py', 'v2/predictive_growth/operation_state_graph.py',
        'v2/predictive_growth/operation_state.py', 'v2/predictive_growth/symbolic_context.py',
        'v2/predictive_growth/relational_state.py', 'v2/predictive_growth/__init__.py',
        'v2/predictive_growth/compressed_context.py', 'v2/predictive_growth/cut_response_state.py',
        'v2/predictive_growth/boundary_memory.py')


class Monitor:
    def __init__(self, folder):
        self.folder, self.started, self.peak, self.last = folder, time.monotonic(), 0, 0

    def guard(self):
        self.peak = max(self.peak, psutil.Process().memory_info().rss)
        sym.require(time.monotonic()-self.started <= 120, 'B6aa time ceiling')
        sym.require(self.peak <= 512 << 20, 'B6aa RSS ceiling')

    def show(self, done, total, force=False):
        self.guard()
        elapsed = time.monotonic()-self.started
        if not force and elapsed-self.last < 5:
            return
        self.last = elapsed
        print(f'[whole-context admission] {done}/{total} source nodes | {elapsed:.2f}s | '
              f'{done/max(elapsed,.001):.0f} nodes/s | ETA unavailable: decode and node costs differ | '
              f'peak sampled RAM {self.peak/(1<<20):.1f} MiB | workers 1', flush=True)
        with (self.folder/'events.jsonl').open('ab') as stream:
            stream.write(sym.wire(dict(nodes=done, total=total, elapsed_seconds=elapsed,
                                       sampled_peak_rss_bytes=self.peak))+b'\n')


def identity(args):
    sym.require(sha(PLAN) == args.plan_sha256 and sha(VALIDATION) == args.validation_sha256,
                'B6aa contract/validation identity')
    validation = read(VALIDATION)
    code = {p:sha(ROOT/p) for p in CODE}
    sym.require(validation['status'] == 'passed' and validation['code'] == code and
                validation['protocol_sha256'] == sha(PLAN) and
                validation['authorization_sha256'] == sha(AUTH) and
                sha(ROOT/validation['junit']) == validation['junit_sha256'], 'B6aa validated code/bindings')
    return dict(code=code, protocol_sha256=sha(PLAN), authorization_sha256=sha(AUTH),
                validation_sha256=sha(VALIDATION), python=sys.version, psutil_version=psutil.__version__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--validation-sha256', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    folder = args.run_dir.resolve()
    sym.require(args.execute and folder.is_relative_to(OUTPUTS.resolve()) and folder != OUTPUTS.resolve(),
                'B6aa explicit execution/output location')
    sym.require(not folder.exists(), 'B6aa output exists; preserve it and choose a new directory')
    ident = identity(args)
    sym.require(sha(SOURCE/'manifest.json') == SOURCE_MANIFEST, 'B6aa source manifest identity')
    manifest = read(SOURCE/'manifest.json')
    folder.mkdir(parents=True, exist_ok=False)
    monitor, status, payload_reads = Monitor(folder), 'failed', 0
    print(f'B6aa: one retained complete B23 context; current symbolic limits unchanged.\n'
          f'Output: {folder}\n120s, 512 MiB sampled RSS, one process. No resume; partial evidence retained.\n'
          'Admission only: no H, uncertain substitution, target search or B24.', flush=True)
    try:
        receipt_path, payload_path = SOURCE/'inputs/B23.json', SOURCE/'inputs/B23.bin'
        sym.require(sha(receipt_path) == manifest['artifacts']['inputs/B23.json'], 'B6aa receipt manifest binding')
        receipt = read(receipt_path)
        sym.require(payload_path.stat().st_size <= 16 << 20, 'B6aa input file size')
        payload_reads += 1
        payload = payload_path.read_bytes()
        sym.require(sym.digest(payload) == SOURCE_SHA == manifest['artifacts']['inputs/B23.bin'],
                    'B6aa source payload identity')
        ident['source'] = dict(manifest_sha256=SOURCE_MANIFEST, receipt_sha256=sha(receipt_path),
                               payload_sha256=SOURCE_SHA, relative_path=str(payload_path.relative_to(ROOT)))
        monitor.show(0, 1, True)
        report, state = preflight(payload, receipt, monitor.guard, monitor.show)
        save(folder/'admission.json', report)
        if state is not None:
            with (folder/'known_context.bin').open('xb') as stream:
                stream.write(state)
        monitor.show(report['converted_source_nodes'], report['source_reachable_nodes'], True)
        sym.require(identity(args) == {k:v for k,v in ident.items() if k != 'source'}, 'B6aa code changed during run')
        status = 'completed'
    except Exception as exc:
        save(folder/'failure.json', dict(error=repr(exc), action='Stop and preserve; do not raise caps or replace target.'))
        raise
    finally:
        artifacts = {p.name:dict(sha256=sha(p), bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file()}
        sym.require(sum(v['bytes'] for v in artifacts.values()) <= 32 << 20, 'B6aa output ceiling')
        save(folder/'manifest.json', dict(schema='b6aa-manifest-v1', status=status, identity=ident,
             artifacts=artifacts, command=sys.argv, created_utc=datetime.now(timezone.utc).isoformat(),
             elapsed_seconds=time.monotonic()-monitor.started, sampled_peak_rss_bytes=monitor.peak,
             workers=1, historical_payload_reads=payload_reads, h_updates=0, uncertain_variables=0))
    print(f'[completed] {report["status"]}; {report["obstruction"] or "known context admitted"}.\n'
          f'Manifest: {folder / "manifest.json"}\nSTOP: admission gate only; no automatic H or cap change.', flush=True)


if __name__ == '__main__':
    main()
