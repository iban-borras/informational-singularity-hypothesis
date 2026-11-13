"""B6at A: certify complete-group swaps, then compare two global P passes."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_partition_crossover as prior
from v2.predictive_growth import matched_global_passes as study

ROOT, REPO = prior.ROOT, prior.REPO
BASE = REPO/'results/hsi_v2/matched_global_passes'
PLAN = ROOT/'docs/prereg/HSI_v2_B6at_Matched_Global_Passes_v0.1.md'
AUTH = ROOT/'msgs/20261031T1942_iban_to-ariadna_b6at-complete-groups-a.md'
VALIDATION = BASE/'validation_20261031.json'
PACKAGE = REPO/'results/hsi_v2/global_prune_residual/readout_20261031/package_index.json'
PACKAGE_SHA = 'DF1EF1E2C78CB62FB16659E872A634AA5ECF2E33511F2231A6FDDBBE9BBB9EF5'
CODE = list(dict.fromkeys([Path(__file__), Path(study.__file__), REPO/'tests/test_matched_global_passes.py', *prior.CODE]))
LIMITS = dict(seconds=3600, rss_bytes=4<<30, nodes_per_store=8000000, payload_bytes=128<<20,
              output_bytes=128<<20, workers=1, window_chars=65536, windows_per_policy=8,
              max_group_chars=8192, controls_per_policy=8, global_passes=2)
sha, require, trace = prior.sha, prior.require, prior.trace


def code():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in CODE}


def graph_engine(raw, guard):
    initial = trace.core.graph.decode(raw, LIMITS['payload_bytes'])
    g = trace.SourceGraph(guard)
    g.nodes, g.summaries = list(initial.nodes), list(initial.summaries)
    g.cats = {d: i for i, (tag, d) in enumerate(g.nodes) if tag == trace.core.graph.CONCAT}
    return trace.Engine(g), initial.root


def run(b):
    package = b.read(PACKAGE, PACKAGE_SHA)
    ids = {v['path']: v['sha256'] for v in package['entries']}
    for item in package['entries']:
        p = ROOT/item['path']
        require(p.stat().st_size == item['bytes'] and sha(p) == item['sha256'], 'Frozen package '+item['path'])
        b.guard()
    def read(path, binary=False):
        return b.read(path, ids[path.relative_to(ROOT).as_posix()], binary)
    cert = read(prior.SOURCE/'source_certificate.json')
    source = Path(cert['source']['path'])
    payload = read(source, True)
    require(cert['source']['terminal_state'] == 0, 'Historical state 0')
    profiles = {p: read(prior.SOURCE/f'baseline_{p}_profile.json') for p in prior.GEOMETRIES}
    references = {p: read(prior.BASE/f'B23_four_controls_20261031/baseline_{p}_Graph.json') for p in prior.GEOMETRIES}
    selected, certificates, states = {}, {}, {}
    # Freeze BOTH cohorts and all first-pass certificates before any historical P2.
    for policy in prior.GEOMETRIES:
        e, root = prior.prepare(b, payload, policy, 'Graph', 'admission_'+policy, profiles[policy])
        selected[policy] = study.select(e, root)
        b.save(policy+'_selection.json', selected[policy])
        if selected[policy]['status'] != 'feasible':
            return dict(status='stopped-infeasible', policy=policy, historical_P2_executed=False,
                        missing=selected[policy]['missing'])
        roots, certificates[policy] = study.certify(e, root, selected[policy], b.guard)
        require(certificates[policy]['baseline']['first'] == references[policy]['whole_prune'], 'Saved global P binding')
        b.save(policy+'_certificate.json', certificates[policy])
        name = policy+'_H1.bin'
        b.save(name, e.store.encode(LIMITS['payload_bytes'], root))
        states[policy] = dict(file=name, sha256=sha(b.folder/name))
        del roots, e
        gc.collect()
        b.event('First-pass admission policies / 2', len(states))
    b.save('admission.json', dict(status='certified', policies=list(states), states=states,
        controls=16, selection_before_historical_P2=True, all_first_counts_equal=True,
        historical_source=cert['source'], window_chars=65536))
    b.event('All 16 controls certified; starting historical P2', 16)
    reports = {}
    for policy in prior.GEOMETRIES:
        for engine in ('Graph', 'Rope'):
            b.event(policy+' '+engine+' global P1/P2 (9 states)', 0)
            if engine == 'Graph':
                raw = b.read(b.folder/states[policy]['file'], states[policy]['sha256'], True)
                e, root = graph_engine(raw, b.guard)
                del raw
            else:
                e, root = prior.prepare(b, payload, policy, engine, 'replay_'+policy, profiles[policy])
            require(study.select(e, root) == selected[policy], 'Exact selected windows and group replay')
            roots, admission = study.certify(e, root, selected[policy], b.guard)
            require(admission == certificates[policy], 'Complete first-pass certificate replay')
            result = study.second(e, roots, admission, b.guard)
            b.save(policy+'_'+engine+'_responses.json', result)
            if engine == 'Graph':
                reports[policy] = result
            else:
                require(result == reports[policy], 'Complete Graph/Rope observable replay')
            del roots, e
            gc.collect()
            b.event(policy+' '+engine+' global P1/P2 (9 states)', 9)
    generic = study.generic_bank()
    b.save('generic_controls.json', generic)
    scores = {}
    for policy, rows in reports.items():
        scores[policy] = {family: dict(cases=4,
            nonzero_bits=sum(r['delta_second']['bits'] != 0 for r in rows if r['label'].startswith(family)),
            nonzero_chars=sum(r['delta_second']['chars'] != 0 for r in rows if r['label'].startswith(family)),
            nonzero_ones=sum(r['delta_second']['ones'] != 0 for r in rows if r['label'].startswith(family)),
            deltas=[dict(label=r['label'], **r['delta_second']) for r in rows if r['label'].startswith(family)])
            for family in ('mixed', 'rank1')}
    b.save('scores.json', scores)
    return dict(status='completed', controls=16, policies=2, engines=2, all_first_counts_equal=True,
        all_Graph_Rope_observables_equal=True, scores=scores,
        generic_cases=len(generic), new_HSI_specificity_claim=False,
        elapsed_seconds=time.monotonic()-b.start, sampled_peak_rss_bytes=b.peak, workers=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--validation-sha256', required=True)
    p.add_argument('--execute', action='store_true', required=True)
    a = p.parse_args()
    folder = a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(), 'New bounded run folder')
    require(sha(PLAN) == a.plan_sha256.upper() and sha(VALIDATION) == a.validation_sha256.upper(), 'Plan/validation identity')
    v = json.loads(VALIDATION.read_text())
    require(v['status'] == 'passed' and v['code'] == code() and v['plan_sha256'] == sha(PLAN)
            and v['authority_sha256'] == sha(AUTH), 'Validation binding')
    for path, identity in v['evidence'].items():
        require(sha(ROOT/path) == identity, 'Validation evidence identity')
    folder.mkdir(parents=True)
    b = prior.Budget(folder)
    status = 'stopped-invalid'
    print(f'B6at A | 2 historical inputs, 4 mixed-rank + 4 rank-1 swaps each | Graph/Rope\nOutput: {folder}\n'
          'One worker | 3600 seconds | 4 GiB RAM | 128 MiB outputs | no resume or automatic retry.\n'
          'Both selections and first-pass certificates saved before historical P2.\n'
          'Interrupted output is incomplete. ETA unavailable: compressed costs vary.', flush=True)
    try:
        for path in (PLAN, AUTH, VALIDATION):
            b.inputs[str(path)] = dict(sha256=sha(path), bytes=path.stat().st_size)
        result = run(b)
        status = result['status']
        b.save('summary.json', result)
    except Exception as error:
        b.save('error.json', dict(error=type(error).__name__, reason=str(error), phase=b.phase))
        print(f'STOP in {b.phase}: {error}. Partial output is not a result; inspect error.json before any retry.', flush=True)
        raise
    finally:
        b.save('manifest.json', dict(schema='b6at-matched-global-passes-v1', status=status,
            created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, python=sys.version,
            code=code(), inputs=b.inputs, limits=LIMITS,
            artifacts={p.name: sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: readout only; no later study automatic.', flush=True)


if __name__ == '__main__':
    main()
