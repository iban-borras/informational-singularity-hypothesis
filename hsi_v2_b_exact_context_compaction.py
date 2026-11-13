"""B6ab: fixed E control and one certified local compaction pass on retained B23."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import psutil

import hsi_v2_b_historical_symbolic_preflight as base
from hsi_v2_b_compressed_context import read, sha
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import symbolic_context as sym
from v2.predictive_growth.operation_state_quotient import normalize
from v2.predictive_growth.historical_symbolic_preflight import preflight
from v2.predictive_growth.exact_context_compaction import (
    BYTE_LIMIT, compact, costs, exact, input_cuts, verify_e, verify_local,
)

ROOT = Path(__file__).resolve().parent
OUTPUTS = ROOT/'results/hsi_v2/exact_context_compaction'
PLAN = ROOT.parent/'docs/prereg/HSI_v2_B6ab_Local_Exact_Compaction_v0.1.md'
AUTH = ROOT.parent/'msgs/20261028T0805_iban_to-ariadna_b6ab-local-exact-compaction-a.md'
VALIDATION = OUTPUTS/'b6ab_validation_20261028.json'
GEOMETRY = (30_000_000_000, 500_000_000, 10_000)
CODE = tuple(dict.fromkeys((*base.CODE, 'hsi_v2_b_exact_context_compaction.py',
    'v2/predictive_growth/exact_context_compaction.py', 'tests/test_exact_context_compaction.py',
    'v2/predictive_growth/operation_state_quotient.py', 'v2/predictive_growth/operation_state_adapter.py',
    'v2/predictive_growth/operation_state_cost.py', 'v2/predictive_growth/organisation_prediction.py',
    'v2/predictive_growth/runtime.py')))


def save(path, value):
    data = sym.wire(value)+b'\n'
    sym.require(len(data) <= BYTE_LIMIT, 'B6ab saved JSON ceiling')
    with path.open('xb') as stream:
        stream.write(data)


class Monitor:
    def __init__(self, folder):
        self.folder, self.started, self.peak = folder, time.monotonic(), 0
        self.phase, self.phase_start, self.last = '', self.started, 0

    def guard(self):
        now = time.monotonic()
        self.peak = max(self.peak, psutil.Process().memory_info().rss)
        sym.require(now-self.started <= 180, 'B6ab stage time ceiling')
        sym.require(self.peak <= 512 << 20, 'B6ab sampled RSS ceiling')

    def show(self, phase, done=0, total=None, force=False):
        self.guard()
        now = time.monotonic()
        if phase != self.phase:
            self.phase, self.phase_start, force = phase, now, True
        if not force and now-self.last < 5:
            return
        self.last = now
        elapsed = now-self.phase_start
        progress = f'{done}/{total} nodes' if total is not None else 'bounded compressed traversal'
        print(f'[{phase}] {progress} | phase {elapsed:.2f}s / total {now-self.started:.2f}s | '
              f'{done/max(elapsed,.001):.0f} nodes/s | ETA unavailable: heterogeneous traversals | '
              f'peak sampled RAM {self.peak/2**20:.1f} MiB | workers 1', flush=True)
        with (self.folder/'events.jsonl').open('ab') as stream:
            stream.write(sym.wire(dict(phase=phase, done=done, total=total, phase_seconds=elapsed,
                                       elapsed_seconds=now-self.started, sampled_peak_rss_bytes=self.peak))+b'\n')


def identity(args):
    sym.require(sha(PLAN) == args.plan_sha256 and sha(VALIDATION) == args.validation_sha256,
                'B6ab contract/validation identity')
    v = read(VALIDATION)
    code = {p:sha(ROOT/p) for p in CODE}
    sym.require(v['status'] == 'passed' and v['code'] == code and v['protocol_sha256'] == sha(PLAN) and
                v['authorization_sha256'] == sha(AUTH) and sha(ROOT/v['junit']) == v['junit_sha256'],
                'B6ab validated execution identity')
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
                'B6ab explicit execution and output location')
    sym.require(not folder.exists(), 'B6ab output exists; preserve it and use a new directory')
    ident = identity(args)
    sym.require(sha(base.SOURCE/'manifest.json') == base.SOURCE_MANIFEST, 'B6ab source manifest identity')
    source_manifest = read(base.SOURCE/'manifest.json')
    folder.mkdir(parents=True, exist_ok=False)
    monitor, status, reads = Monitor(folder), 'failed', 0
    print(f'B6ab: original B23, exact E control, one local pass; proofs, costs, input cuts and admission.\n'
          f'Output: {folder}\n180s diagnostic stage / 512 MiB sampled RSS / one process. '
          'Symbolic limits unchanged.\nNo resume; partial evidence preserved. No historical H or target search.', flush=True)
    try:
        monitor.show('source integrity and exact decoding')
        receipt_path = base.SOURCE/'inputs/B23.json'
        sym.require(sha(receipt_path) == source_manifest['artifacts']['inputs/B23.json'], 'B6ab receipt identity')
        receipt = read(receipt_path)
        path = base.SOURCE/'inputs/B23.bin'
        sym.require(path.stat().st_size <= BYTE_LIMIT, 'B6ab source size')
        reads += 1
        payload = path.read_bytes()
        sym.require(sym.digest(payload) == base.SOURCE_SHA == receipt['state_sha256'] ==
                    source_manifest['artifacts']['inputs/B23.bin'] and
                    len(payload) == receipt['state_bytes'], 'B6ab payload identity')
        sym.require(graph.HEADER.unpack_from(payload)[2] <= 500000, 'B6ab source record ceiling')
        source = graph.decode(payload, BYTE_LIMIT)
        exact(source)
        sym.require(asdict(source.summaries[source.root]) == receipt['summary'], 'B6ab source summary')
        save(folder/'source_binding.json', dict(manifest_sha256=base.SOURCE_MANIFEST,
             receipt_sha256=sha(receipt_path), payload_sha256=base.SOURCE_SHA, receipt=receipt))

        monitor.show('exact E control')
        e = normalize(source, 'E', monitor.guard)
        e_payload = e.encode(BYTE_LIMIT)
        e = graph.decode(e_payload, BYTE_LIMIT)
        save(folder/'e_equivalence.json', verify_e(source, e, monitor.guard))
        with (folder/'e_context.bin').open('xb') as stream:
            stream.write(e_payload)

        monitor.show('one local compaction pass')
        local, proof = compact(e, monitor.guard,
                               lambda n,total: monitor.show('one local compaction pass', n, total))
        local_payload = local.encode(BYTE_LIMIT)
        with (folder/'local_context.bin').open('xb') as stream:
            stream.write(local_payload)
        save(folder/'local_proof.json', proof)
        del proof
        monitor.show('separate local proof verification')
        save(folder/'local_verification.json', verify_local(e, read(folder/'local_proof.json'),
                                                           local_payload, monitor.guard))

        monitor.show('complete encoding costs')
        metrics = {name:costs(g, monitor.guard) for name,g in [('original',source), ('E',e), ('local',local)]}
        save(folder/'costs.json', metrics)
        admission = {}
        for name, data, g in [('E',e_payload,e), ('local',local_payload,local)]:
            monitor.show(name+' unchanged symbolic admission')
            rec = dict(state_bytes=len(data), state_sha256=sym.digest(data), summary=asdict(g.summaries[g.root]))
            result, accepted = preflight(data, rec, monitor.guard,
                lambda n,total: monitor.show(name+' unchanged symbolic admission', n, total))
            if accepted is not None:
                sym.require(len(accepted) == metrics[name]['hypothetical_symbolic_bytes'] and
                            sym.digest(accepted) == metrics[name]['hypothetical_symbolic_sha256'],
                            'B6ab admitted codec-counter agreement')
                with (folder/(name+'_symbolic.bin')).open('xb') as stream:
                    stream.write(accepted)
            admission[name] = result
        save(folder/'admission.json', admission)

        monitor.show('full global input-cut comparison')
        before = input_cuts(source, GEOMETRY, monitor.guard)
        after = input_cuts(local, GEOMETRY, monitor.guard)
        sym.require(before == after, 'B6ab global input schedule mismatch')
        save(folder/'input_schedule.json', dict(original=before, local=after, equal=True))
        save(folder/'summary.json', dict(status='completed', local_admission=admission['local']['status'],
             e_payload_identical_to_source=e_payload == payload,
             local_payload_identical_to_e=local_payload == e_payload,
             whole_word_equivalence=True, global_input_schedules_equal=True,
             outer_blocks=len(before['outer']), inner_chunks=len(before['inner']),
             historical_h_updates=0, uncertain_variables=0, local_passes=1))
        sym.require(identity(args) == ident, 'B6ab identities changed during execution')
        monitor.guard()
        status = 'completed'
    except Exception as exc:
        save(folder/'failure.json', dict(error=repr(exc), action='Stop; preserve evidence; do not tune or raise caps.'))
        raise
    finally:
        artifacts = {p.name:dict(sha256=sha(p), bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file()}
        sym.require(sum(v['bytes'] for v in artifacts.values()) <= 64 << 20, 'B6ab output total ceiling')
        save(folder/'manifest.json', dict(schema='b6ab-manifest-v1', status=status, identity=ident,
             artifacts=artifacts, command=sys.argv, created_utc=datetime.now(timezone.utc).isoformat(),
             elapsed_seconds=time.monotonic()-monitor.started, sampled_peak_rss_bytes=monitor.peak,
             workers=1, historical_payload_reads=reads, historical_h_updates=0))
    print(f'[completed] Local candidate: {admission["local"]["status"]}. '
          f'Whole-word proof and {len(before["outer"])} outer / {len(before["inner"])} inner input cuts agree.\n'
          f'Manifest: {folder / "manifest.json"}\nSTOP: one pass; no automatic optimization, cap change or historical H.', flush=True)


if __name__ == '__main__':
    main()
