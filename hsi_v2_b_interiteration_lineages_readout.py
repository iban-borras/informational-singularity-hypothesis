"""Reconcile the stopped B6ag run; no H evolution or counterfactual execution."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time

import psutil
from v2.predictive_growth import source_provenance_verify as oracle


ROOT = Path(__file__).resolve().parent.parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fraction(n, d):
    f = Fraction(n, d)
    return dict(numerator=f.numerator, denominator=f.denominator, decimal=float(f))


def reconcile(run, expected):
    start = time.monotonic(); process = psutil.Process(); peak = 0
    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        require(time.monotonic()-start <= 60 and peak <= 1 << 30, 'Readout resource ceiling')

    load = lambda p: json.loads(p.read_text(encoding='utf-8'))
    require(sha(run/'manifest.json') == expected.upper(), 'Run manifest changed')
    manifest = load(run/'manifest.json')
    for name, digest in manifest['artifacts'].items():
        require(Path(name).name == name and sha(run/name) == digest, 'Artifact: '+name)
    for name, digest in manifest['code'].items():
        require(sha(ROOT/name) == digest, 'Execution code: '+name)
    for name, record in manifest['inputs'].items():
        p = Path(name)
        require(p.stat().st_size == record['bytes'] and sha(p) == record['sha256'], 'Input: '+name)
    guard()
    summary = load(run/'summary.json'); binding = load(run/'B22_binding.json')
    require(summary['status'] == manifest['status'] == 'resource-unresolved', 'Different run outcome')
    require(summary['error'] == 'Unresolved: output-byte-budget-exceeded', 'Different stop')
    require(summary['cases'] == summary['verified_cases'] == 0, 'Unexpected completed cases')
    require(not list(run.glob('*_result.json')) and not (run/'baseline_B24.bin').exists(), 'Unexpected coverage')
    events = [json.loads(s) for s in (run/'events.jsonl').read_text().splitlines()]
    require(events[-1]['phase'] == 'baseline: producer B24' and events[-1]['completed_passes'] == 36,
            'Last durable progress differs')
    require(not any('replay' in e['phase'] for e in events), 'Replay unexpectedly reached')

    print('B6ag readout | integrity checked; compare saved B22/B23 words | workers 1', flush=True)
    retained = next(Path(p) for p in manifest['inputs'] if p.endswith('sources\\B23.bin') or p.endswith('sources/B23.bin'))
    arena = oracle.Arena(guard, limit=2_000_000); nodes = {}; payload_sizes = {}
    for name, path in [('recovered_B22', run/'B22_recovered.bin'), ('baseline_B22', run/'baseline_B22.bin'),
                       ('baseline_B23', run/'baseline_B23.bin'), ('retained_B23', retained)]:
        raw = path.read_bytes(); require(len(raw) <= 16 << 20, 'Saved binary ceiling')
        _, ids, root = oracle.binary(raw, arena); nodes[name] = ids[root]
        payload_sizes[name] = dict(bytes=len(raw), codec_nodes=len(ids), sha256=sha(path))
    n22 = binding['summary']['chars']; b22 = binding['summary']['bits']
    arena.equal(nodes['recovered_B22'], nodes['baseline_B22'])
    arena.equal(nodes['baseline_B23'], nodes['retained_B23'])
    arena.equal(nodes['recovered_B22'], arena.sub(nodes['retained_B23'], 0, n22))
    for lo in (0, n22+2):
        arena.equal(nodes['baseline_B22'], arena.sub(nodes['baseline_B23'], lo, lo+n22))
    require(dict(zip(oracle.FIELDS[:5], arena.sums[nodes['recovered_B22']][:5])) == binding['summary'], 'B22 totals')

    records = [json.loads(s) for s in (run/'baseline_producer.jsonl').read_text().splitlines()]
    require(len(records) == 1 and records[0]['depth'] == 23, 'Unexpected saved producer scope')
    obs = records[0]; rows = obs['pass_curve']
    histpath = next(Path(p) for p in manifest['inputs'] if p.endswith('predictions_before_log.json'))
    history = {r['depth']: r for r in load(histpath)}
    fields = ('pass_number','input_chars','output_chars','output_bits','output_ones','had_changes')
    require(rows == [{k: row[k] for k in fields} for row in history[23]['passes']], 'Historical B23 curve')
    sums = arena.sums[nodes['baseline_B23']]
    require([obs[k] for k in ('chars','bits','ones','delta','low')] == list(sums[:5]), 'B23 saved totals')
    transformed = sum(r['output_bits'] for r in rows[:-1])
    require(obs['predecessor_bits'] == b22 and obs['direct_inherited_bits'] == 2*b22 and
            obs['literal_bits'] == 3 and obs['transformed_bits'] == transformed and
            obs['bits'] == 2*b22+3+transformed, 'Mass decomposition')
    require(obs['transformed_gain'] == transformed/b22 and obs['passes'] == len(rows) and
            obs['terminal_bits'] == rows[-1]['output_bits'] and obs['terminal_ones'] == rows[-1]['output_ones'],
            'Derived B23 observables')

    windows = load(run/'selection_before_payload.json'); sampled = load(run/'sample_identity.json')
    require(len(windows) == len(sampled) == 16, 'Cohort size')
    width = 1 << 20; groups = defaultdict(list)
    for i, (w, s) in enumerate(zip(windows, sampled)):
        lo, hi = i*n22//16, (i+1)*n22//16
        h = int.from_bytes(hashlib.sha256(f'B6ag-v1:{n22}:{width}:16:{i}'.encode()).digest(), 'big')
        x = lo+h%(hi-lo-width+1)
        require(w == dict(id=i,start=x,stop=x+width,stratum=[lo,hi]), 'Cut-independent selection rule')
        require(all(w[k] == s[k] for k in w) and s['chars'] == width, 'Sample identity domain')
        groups[s['delta']].append(i)
    controls = load(run/'fixed_controls.json'); mobility = []
    require([c['name'] for c in controls] == ['baseline','rotate','reverse','hash0','hash1'], 'Case family')
    for case in controls:
        name = case['name']; expected_assignment = list(range(16))
        for ids in groups.values():
            order = ids if name == 'baseline' else ids[1:]+ids[:1] if name == 'rotate' else list(reversed(ids)) if name == 'reverse' else sorted(ids, key=lambda i: hashlib.sha256(f'B6ag-v1:{name}:{i}'.encode()).digest())
            for slot, origin in zip(ids, order): expected_assignment[slot] = origin
        a = case['assignment']; require(a == expected_assignment, 'Fixed assignment')
        mobility.append(dict(case=name, assigned_slots=sum(i != j for i,j in enumerate(a)),
            distinct_word_hash_slots=sum(sampled[i]['sha256'] != sampled[j]['sha256'] for i,j in enumerate(a)),
            distinct_mask_hash_slots=sum(sampled[i]['mask_sha256'] != sampled[j]['mask_sha256'] for i,j in enumerate(a)),
            admissibility='baseline passed' if name == 'baseline' else 'not executed', evolution_verified=False))
    direct = [dict(origin=w['id'], chars=[w['start']+lo,w['stop']+lo]) for lo in (0,n22+2) for w in windows]
    guard()
    return dict(schema='b6ag-stopped-readout-v1', status='saved-evidence-reconciled', scientific_status='unresolved',
        run_manifest_sha256=expected.upper(), integrity=dict(artifacts=len(manifest['artifacts']), code=len(manifest['code']), inputs=len(manifest['inputs'])),
        stop=summary, last_progress=events[-1], exact_saved_bindings=['B22 recovery = baseline B22 = retained B23 prefix',
            'baseline B23 = retained B23', 'two direct B22 aliases in baseline B23'],
        comparator=dict(arena_nodes=len(arena.nodes), split_pairs=len(arena.equal_pairs), separate_H_replay=False),
        payloads=payload_sizes, B23_encoding_ratio=fraction(payload_sizes['baseline_B23']['bytes'], payload_sizes['retained_B23']['bytes']),
        B23_accounting=dict(predecessor_bits=b22, bits=obs['bits'], direct_inherited_bits=2*b22, literal_bits=3,
            transformed_bits=transformed, transformed_gain=fraction(transformed,b22), growth=fraction(obs['bits'],b22),
            direct_fraction=fraction(2*b22,obs['bits']), passes=len(rows), historical_curve_equal=True),
        cohort=dict(windows=16, chars=16*width, fraction=fraction(16*width,n22), bits=sum(w['bits'] for w in sampled),
            delta_class_sizes=dict(Counter(w['delta'] for w in sampled))),
        control_mobility=mobility, baseline_B23_direct_lineages=direct, baseline_B24_direct_lineages=None,
        effect_estimates=None, new_H_trajectories=0, raw_snapshot_reads=0, scientific_gate_met=False,
        readout_seconds=time.monotonic()-start, sampled_peak_rss_bytes=peak, created_utc=datetime.now(timezone.utc).isoformat())


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True); p.add_argument('--output', type=Path, required=True)
    a=p.parse_args(); require(not a.output.exists(), 'Preserve existing readout')
    result=reconcile(a.run_dir.resolve(), a.manifest_sha256)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x', encoding='utf-8') as f: json.dump(result, f, indent=2); f.write('\n')
    print(f'Saved evidence reconciled | science unresolved | {result["readout_seconds"]:.2f} s | '
          f'peak {result["sampled_peak_rss_bytes"]/(1<<20):.1f} MiB | report: {a.output}', flush=True)


if __name__ == '__main__': main()
