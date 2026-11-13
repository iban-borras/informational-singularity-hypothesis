"""B6r: directed global H certificates and separate range-cover replay."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil

from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import global_h_core as core
from v2.predictive_growth import global_h_core_oracle as oracle
from v2.predictive_growth.module_mobility_oracle import Source
from v2.predictive_growth.historical_bridge_certificate import require, Limit, differences


REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
BASE = REPO/'results/hsi_v2/historical_bridge'
Q = BASE/'feasibility_20261026'
SOURCE = REPO/'results/hsi_v2/grammar_modules/B23_census_20261019'
PLAN = ROOT/'docs/prereg/HSI_v2_B6r_Global_H_Directed_Certificate_v0.1.md'
AUTH = ROOT/'msgs/20261026T2125_iban_to-ariadna_b6r-global-h-directed-go.md'
LEMMA = ROOT/'docs/HSI_v2_B6r_Global_H_Erasure_Lemma_20261026.md'
GEOMETRY = (30_000_000_000, 500_000_000, 10_000)
CONTEXTS = [('direct', None), ('frame_0', 0), ('frame_1', 1)]
LIMITS = dict(seconds=120, rss_bytes=512 << 20, nodes=500000, input_bytes_per_file=16 << 20,
              outer_blocks=1024, inner_chunks_per_block=1000000, affected_chunks=64, core_chars=65536)
CODE = [Path(__file__), *(REPO/'v2/predictive_growth'/f'{n}.py' for n in (
    'global_h_core', 'global_h_core_oracle', 'operation_state_graph', 'operation_state',
    'historical_bridge_certificate', 'grammar_modules_oracle', 'module_mobility_oracle')),
    REPO/'tests/test_global_h_core.py']


def sha(data):
    return hashlib.sha256(data).hexdigest().upper()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True)+'\n', encoding='utf-8')


def code():
    return {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in CODE}


class Budget:
    def __init__(self):
        self.start, self.peak, self.inputs = time.monotonic(), 0, {}
        self.process = psutil.Process()
        self.graph = None

    def guard(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        if time.monotonic()-self.start > LIMITS['seconds'] or self.peak > LIMITS['rss_bytes']:
            raise Limit('time-or-memory-ceiling')
        if self.graph is not None and len(self.graph.nodes) > LIMITS['nodes']:
            raise Limit('graph-node-ceiling')

    def read(self, path, expected=None):
        self.guard()
        require(path.is_file() and path.stat().st_size <= LIMITS['input_bytes_per_file'], 'Input size/path')
        data = path.read_bytes()
        digest = sha(data)
        require(expected is None or digest == expected, 'Input identity differs: '+path.name)
        self.inputs[path.relative_to(ROOT).as_posix()] = dict(sha256=digest, bytes=len(data))
        return data


def inputs(budget):
    qm = json.loads(budget.read(Q/'manifest.json', '932FDA48F8BB3B85EB7AABB24B361BA4A906303DCDED9DF6745720A054858A29'))
    sm = json.loads(budget.read(SOURCE/'manifest.json', '9D65CA536B3AE7CDD32BB994DC9DB5B1241445510C5DE767CAF5A08EB059FFE4'))
    def qread(name):
        return budget.read(Q/name, qm['artifacts'][name])
    selected = json.loads(qread('selection.json'))
    cert = json.loads(qread('exception_certificate.json'))
    leaf, = cert['cores']
    actual = qread('exception_669_source.txt').decode('ascii')
    ideal = qread('exception_669_model.txt').decode('ascii')
    require(selected['case']['key'] == cert['class_key'] == 'b24-c0003'
            and selected['occurrence']['member'] == 'b24:m1419', 'Selection binding')
    require(leaf['score_id'] == 669 and leaf['type'] == [9,9], 'Core identity')
    require(differences(actual, ideal) == leaf['differences'], 'Complete D binding')
    require([d['offset_bit'] for d in leaf['differences']] == [60,66,80,84,102,104], 'Six-bit D')
    start = int(selected['occurrence']['start_char'])+leaf['start_char']
    bit = int(selected['occurrence']['start_bit'])+leaf['start_bit']
    require((start, bit, len(actual)) == (75187930564,73195833224,129), 'Core coordinates')
    payload = budget.read(SOURCE/'inputs/B23.bin', sm['artifacts']['inputs/B23.bin'])
    receipt = json.loads(budget.read(SOURCE/'inputs/B23.json', sm['artifacts']['inputs/B23.json']))
    require(receipt['state_sha256'] == sha(payload) and receipt['depth'] == 23, 'B23 receipt identity')
    return payload, receipt, actual, ideal, start, bit


def fresh(path):
    path = path.resolve()
    require(path.is_relative_to(BASE) and not path.exists(), 'Choose a fresh historical_bridge directory')
    path.mkdir(parents=True)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['run','verify'], required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--verify-dir', type=Path)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--validation-sha256', required=True)
    p.add_argument('--manifest-sha256')
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    require(a.execute, 'Explicit --execute required')
    if a.stage == 'verify':
        require(a.verify_dir is not None and a.manifest_sha256, 'Verification destination and run identity required')
    destination = fresh(a.run_dir if a.stage == 'run' else a.verify_dir)
    budget, results = Budget(), []
    print(f'B6r {a.stage}: 1 fixed core, 3 fixed contexts | workers 1 | no resume\n'
          f'Limits: 120 s, 512 MiB | complete H outputs are not constructed\nOutput: {destination}', flush=True)
    try:
        budget.read(PLAN, a.plan_sha256.upper())
        validation = json.loads(budget.read(BASE/'b6r_validation_20261026.json', a.validation_sha256.upper()))
        require(validation['status'] == 'validated' and validation['code'] == code(), 'Validated code differs')
        for path, identity in validation['inputs'].items():
            budget.read(ROOT/path, identity)
        if a.stage == 'verify':
            manifest = json.loads(budget.read(a.run_dir/'manifest.json', a.manifest_sha256.upper()))
            require(manifest['status'] == 'completed' and manifest['code'] == code(), 'Run/code status differs')
            for path, identity in manifest['inputs'].items():
                budget.read(ROOT/path, identity['sha256'])
            for name, identity in manifest['artifacts'].items():
                require(Path(name).name == name, 'Run artifact path')
                budget.read(a.run_dir/name, identity)
        print('Integrity and source: binding saved B6q words to the existing B23 DAG.', flush=True)
        payload, receipt, actual, ideal, start, bit = inputs(budget)
        if a.stage == 'run':
            g = graph.decode(payload, 16 << 20); budget.graph = g
            budget.guard()
            require(asdict(g.summaries[g.root]) == receipt['summary'], 'Decoded receipt summary')
            require(all(tag != graph.OPAQUE and (tag != graph.RUN or data[1] in (0,data[0]))
                        for tag,data in g.nodes), 'Source is not exact')
            require(g.summaries[g.sub(g.root, 0, start)].bits == bit, 'Global bit rank differs')
            for label, terminal in CONTEXTS:
                print(f'Cuts: {label} | global origin 0 | ETA unavailable: depth navigation', flush=True)
                root, shift = core.embedding(g, g.root, terminal)
                result = core.certify(g, root, start+shift, actual, ideal, GEOMETRY, budget.guard)
                result['context'] = label
                dump(destination/(label+'.json'), result)
                results.append(dict(context=label, outcome=result['outcome'],
                                    blocks=len(result['blocks']), affected_chunks=len(result['affected_chunks'])))
        else:
            source = Source(payload, budget.guard)
            require(source.sums[source.root] == tuple(receipt['summary'][k] for k in ('chars','bits','ones')), 'Replay receipt')
            require(source.bit_rank(start) == bit, 'Replay bit rank')
            for label, terminal in CONTEXTS:
                print(f'Replay: {label} | range-cover depths and arithmetic chunk enumeration', flush=True)
                certificate = json.loads((a.run_dir/(label+'.json')).read_text(encoding='utf-8'))
                require(certificate.pop('context') == label, 'Context identity')
                result = oracle.verify(oracle.embed(source, terminal), certificate, actual, ideal,
                                       start+(terminal is not None), GEOMETRY, budget.guard)
                results.append(dict(context=label, **result))
        budget.guard()
        status = 'completed'
        error = None
    except (ValueError, OSError, KeyError, Limit, graph.Unresolved) as exc:
        status = 'resource-unresolved' if isinstance(exc, Limit) else 'stopped-invalid'
        error = str(exc)
    summary = dict(stage=a.stage, status=status, results=results, error=error,
        active_seconds=time.monotonic()-budget.start, sampled_peak_rss_bytes=budget.peak,
        raw_snapshot_reads=0, sqlite_queries=0, B24_state_reads=0, full_H_outputs_computed=0,
        source_claim='retained B23 only; mathematical counterfactual, not two observed trajectories')
    dump(destination/'summary.json', summary)
    dump(destination/'manifest.json', dict(schema='b6r-global-h-v1', status=status, command=sys.argv,
        created_utc=datetime.now(timezone.utc).isoformat(), python=sys.version, limits=LIMITS,
        inputs=budget.inputs, code=code(), artifacts={f.name:sha(f.read_bytes()) for f in destination.iterdir() if f.is_file()}))
    print(f'{status} | {summary["active_seconds"]:.2f} s | peak {budget.peak/(1<<20):.1f} MiB\n'
          f'Report: {destination/"summary.json"}', flush=True)
    for r in results:
        print(f'{r["context"]}: {r["outcome"]} | {r["blocks"]} predecessor blocks | '
              f'{r["affected_chunks"]} affected chunks', flush=True)
    print(f'STOP: {error or "bounded certificate stage ended; no widening or snapshot generation"}', flush=True)
    return 0 if status == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
