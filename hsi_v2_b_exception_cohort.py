"""B6ad: fixed exceptional-class census, directed H responses and matched controls."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import hsi_v2_b_historical_bridge_feasibility as recovery
from v2.predictive_growth import exception_cohort as core, copy_reactivation as response
from v2.predictive_growth import operation_state_graph as graph, global_h_core, global_h_core_oracle
from v2.predictive_growth.fixed_policy import model
from v2.predictive_growth.historical_bridge_certificate import Reader, Limit, require
from v2.predictive_growth.module_mobility_oracle import Source


ROOT, REPO = recovery.ROOT, recovery.REPO
BASE = REPO/'results/hsi_v2/exception_cohort'
PLAN = ROOT/'docs/prereg/HSI_v2_B6ad_Exception_Cohort_v0.1.md'
AUTH = ROOT/'msgs/20261028T0935_iban_to-ariadna_b6ad-exception-cohort-go.md'
VALIDATION = BASE/'b6ad_validation_20261028.json'
SOURCE = REPO/'results/hsi_v2/grammar_modules/B23_census_20261019'
Q = REPO/'results/hsi_v2/historical_bridge/feasibility_20261026'
GEOMETRY = (30_000_000_000, 500_000_000, 10_000)
CONTEXTS = [('direct', None), ('frame_0', 0), ('frame_1', 1)]
LIMITS = dict(seconds=900, rss_bytes=512 << 20, nodes=500000, hash_bytes=40 << 30,
              queries=32768, returned_row_bytes=4 << 20, vm_steps=10000000,
              core_chars=65536, output_bytes=64 << 20, workers=1)
CODE = [Path(__file__), Path(recovery.__file__), REPO/'tests/test_exception_cohort.py',
    *(REPO/'v2/predictive_growth'/f'{name}.py' for name in ('exception_cohort',
      'copy_reactivation','global_h_core','global_h_core_oracle','historical_bridge_certificate',
      'operation_state_graph','operation_state','module_mobility_oracle','grammar_modules_oracle',
      'fixed_policy','module_mobility','runtime'))]


def digest(data):
    return hashlib.sha256(data).hexdigest().upper()


def code():
    return {p.relative_to(ROOT).as_posix():digest(p.read_bytes()) for p in CODE}


class Budget(recovery.Budget):
    def __init__(self, run):
        super().__init__()
        self.run, self.graph, self.output_bytes = run, None, 0

    def guard(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        if time.monotonic()-self.start > LIMITS['seconds'] or self.peak > LIMITS['rss_bytes']:
            raise Limit('time-or-rss-ceiling')
        if self.graph is not None and len(self.graph.nodes) > LIMITS['nodes']:
            raise Limit('graph-node-ceiling')

    def save(self, name, data, append=False):
        raw = (json.dumps(data, sort_keys=True, separators=(',',':'))+'\n').encode('utf-8')
        if self.output_bytes+len(raw) > LIMITS['output_bytes']:
            raise Limit('result-byte-ceiling')
        with (self.run/name).open('ab' if append else 'xb') as f:
            f.write(raw)
        self.output_bytes += len(raw)

    def event(self, phase, completed, total, unit):
        self.guard()
        elapsed = time.monotonic()-self.start
        data = dict(phase=phase, completed=completed, total=total, unit=unit,
                    elapsed_seconds=elapsed, peak_rss_bytes=self.peak, workers=1,
                    eta_reason='compressed navigation costs differ by case')
        self.save('events.jsonl', data, True)
        print(f'{phase}: {completed}/{total} {unit} | {elapsed:.1f} s | '
              f'RAM peak {self.peak/(1<<20):.1f} MiB | workers 1 | '
              'ETA unavailable: compressed navigation costs differ by case', flush=True)


def run(b, state):
    import csv
    inv = b.read(recovery.INVENTORY/'manifest.json', '3FE386F5C31BF64B75980C59CBCE3EE8510DB56F65DBE36995F23A4C73A3BEED')
    prep = b.read(recovery.PREP/'manifest.json', 'B0A24F24B25EB7D85842B4034519EAF2EE2670CDA8A971DC5FEB785464712F34')
    ana = b.read(recovery.ANALYSE/'manifest.json', 'F952362A0101CA252BC3C52D76DBFB86B06628B2C9B454581CACEC5E46F4941C')
    classes = b.read(recovery.ANALYSE/'classes.json', ana['artifacts']['classes.json'])
    identity = b.read(recovery.PREP/'identity.json', prep['artifacts']['identity.json'])
    frozen = b.read(recovery.PREP/'model.json', prep['artifacts']['model.json'])
    rows = []
    for name in ('exception_classes.csv', 'exception_occurrences.csv'):
        path = recovery.INVENTORY/name
        b.hash(path, inv['output_hashes'][name])
        rows.append(list(csv.DictReader(path.read_text(encoding='utf-8').splitlines())))
    selected = state['selection'] = core.select(classes, *rows)
    require(len(selected['cases']) == 34 and len(rows[1]) == 61 and
            sum(c['descriptor']['mismatched_cores'] for c in selected['cases']) == 36 and
            sum(c['descriptor']['mismatched_cores']*len(c['members']) for c in selected['cases']) == 65,
            'Fixed cohort cardinalities')
    b.save('selection.json', selected)
    b.event('Selection saved before SQL',34,34,'classes')
    source, analysis = Path(identity['source_database']), recovery.ANALYSE/'analysis.sqlite'
    signatures = {}
    for path, expected in ((source,identity['source_database_sha256']), (analysis,ana['artifacts']['analysis.sqlite'])):
        require(not any(Path(str(path)+s).exists() for s in ('-wal','-journal')), 'Live SQLite sidecar')
        b.hash(path, expected)
        signatures[path] = (path.stat().st_size, path.stat().st_mtime_ns)
    mg, types, meta = model()
    require(meta == frozen['frozen'], 'Frozen ideal model changed')
    reader = Reader(source, analysis, b.guard, LIMITS['queries'])
    try:
        control = core.recover(reader, selected['control'], mg, types, False)
        require(all(c['recovery'] == 'complete' and c['actual'] == c['ideal'] for c in control['cores']), 'Exact recovery control')
        b.save('recovery_control.json',control)
        for i, c in enumerate(selected['cases'],1):
            result = core.recover(reader,c['descriptor'],mg,types)
            state['recovered'][c['descriptor']['key']] = result
            b.save('recovery.jsonl',result,True)
            b.event('Recovery',i,34,'classes')
    finally:
        b.save('queried_rows.json',reader.records)
        state['certificate_io'] = dict(queries=reader.queries, returned_row_bytes=reader.returned_bytes,
                                       vm_steps_lower_bound=reader.vm_steps)
        reader.close()
        for path, signature in signatures.items():
            require(signature == (path.stat().st_size,path.stat().st_mtime_ns), 'Database changed during recovery')
            require(not any(Path(str(path)+s).exists() for s in ('-wal','-journal')), 'Database sidecar appeared')
    replay = core.SavedReader(reader.records,b.guard)
    try:
        require(core.recover(replay,selected['control'],mg,types,False) == control,'Saved exact-control replay')
        for c in selected['cases']:
            require(core.recover(replay,c['descriptor'],mg,types) == state['recovered'][c['descriptor']['key']], 'Saved recovery replay differs')
    finally:
        replay.close()
    qm = b.read(Q/'manifest.json','932FDA48F8BB3B85EB7AABB24B361BA4A906303DCDED9DF6745720A054858A29')
    prior = b.read(Q/'exception_certificate.json',qm['artifacts']['exception_certificate.json'])['cores'][0]
    current = state['recovered']['b24-c0003']['cores'][0]
    require(all(current[k] == prior[k] for k in ('type','score_id','start_char','start_bit','differences')), 'B6q recovery reconciliation')
    b.save('recovery_replay.json',dict(status='verified-from-saved-rows',classes=34,exact_control=True,b6q_reconciled=True))
    catalogue = state['catalogue'] = core.catalogue(selected,state['recovered'])
    b.save('catalogue.json',catalogue)
    sm = b.read(SOURCE/'manifest.json','9D65CA536B3AE7CDD32BB994DC9DB5B1241445510C5DE767CAF5A08EB059FFE4')
    path = SOURCE/'inputs/B23.bin'
    b.hash(path,sm['artifacts']['inputs/B23.bin']); payload = path.read_bytes()
    receipt = b.read(SOURCE/'inputs/B23.json',sm['artifacts']['inputs/B23.json'])
    require(receipt['state_sha256'] == digest(payload) and receipt['depth'] == 23,'Source receipt identity')
    g = graph.decode(payload,16 << 20); b.graph = g
    require(asdict(g.summaries[g.root]) == receipt['summary'],'Source summary')
    require(all(t != graph.OPAQUE and (t != graph.RUN or d[1] in (0,d[0])) for t,d in g.nodes),'Nonexact source')
    oracle = Source(payload,b.guard)
    require(oracle.exact and oracle.sums[oracle.root] == tuple(receipt['summary'][k] for k in ('chars','bits','ones')), 'Independent source decoding')
    for i,p in enumerate(catalogue['physical'],1):
        b.guard()
        a,z = p['start_char'],p['stop_char']
        require(core.model_text(g,g.sub(g.root,a,z)) == p['actual'],'Producer global core binding')
        require(''.join(oracle.char(j) for j in range(a,z)) == p['actual'],'Independent global core binding')
        require(g.summaries[g.sub(g.root,0,a)].bits == oracle.bit_rank(a) == p['start_bit'],'Global bit rank')
        if i%8 == 0 or i == len(catalogue['physical']): b.event('Global source binding',i,len(catalogue['physical']),'supports')
    b.save('global_binding.json',dict(status='verified',supports=len(catalogue['physical']),source_sha256=digest(payload)))
    replacements = {p['id']:core.controls(p['actual']) for p in catalogue['physical'] if core.eligible(p['actual'],p['ideal'])}
    b.save('controls.json',replacements)
    total = 3*sum(1+len(replacements.get(p['id'],[])) for p in catalogue['physical'])
    for label,terminal in CONTEXTS:
        root, shift = global_h_core.embedding(g,g.root,terminal)
        framed = global_h_core_oracle.embed(oracle,terminal)
        for p in catalogue['physical']:
            comparisons = [dict(label='ideal',family='historical',replacement=p['ideal']),*replacements.get(p['id'],[])]
            for replacement in comparisons:
                b.guard()
                actual, ideal, start = p['actual'],replacement['replacement'],p['start_char']+shift
                row = dict(physical_id=p['id'],context=label,comparison=replacement['label'],family=replacement['family'])
                if not core.eligible(actual,ideal):
                    row.update(outcome='unresolved',reason='outside-existing-leaf-certificate-domain')
                elif actual == ideal:
                    row.update(outcome='identity-certified',output_difference_count=0,verification=dict(status='literal-identity'))
                else:
                    cert = response.certify(g,root,start,actual,ideal,GEOMETRY,b.guard)
                    checked = response.verify(framed,cert,actual,ideal,start,GEOMETRY,b.guard)
                    row.update(outcome=cert['outcome'],output_difference_count=cert['output_difference_count'],
                               certificate=cert,verification=checked)
                b.save('responses.jsonl',row,True)
                state['responses'].append({k:v for k,v in row.items() if k not in ('certificate','verification')})
                # Range-navigation memoizers form cycles; do not accumulate one per comparison.
                gc.collect()
                n = len(state['responses'])
                if n%18 == 0 or n == total:
                    b.event('Response and separate replay',n,total,'comparisons')
        del framed
        gc.collect()
    return 'completed'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--validation-sha256',required=True)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    folder = args.run_dir.resolve()
    require(args.execute and folder.is_relative_to(BASE) and not folder.exists(),'Explicit execution in a fresh cohort directory required')
    folder.mkdir(parents=True)
    b = Budget(folder)
    state = dict(recovered={},responses=[])
    print(f'B6ad | retained B23 | 34 classes / 61 labelled members | 3 fixed contexts\n'
          f'Limits: 900 s, 512 MiB, 32768 point queries; workers 1; no resume\n'
          f'Interrupted results remain partial; no automatic rerun.\nOutput and events: {folder}',flush=True)
    error = None
    try:
        b.hash(PLAN,args.plan_sha256.upper())
        validation = b.read(VALIDATION,args.validation_sha256.upper())
        require(validation['status'] == 'validated' and validation['code'] == code(),'Validated code differs')
        require(validation['plan_sha256'] == args.plan_sha256.upper(),'Validation protocol binding')
        b.hash(AUTH,validation['authority_sha256'])
        status = run(b,state)
    except (Limit,ValueError,KeyError,sqlite3.Error,OSError,RecursionError) as exc:
        status = 'resource-unresolved' if isinstance(exc,Limit) else 'stopped-invalid'
        error = f'{type(exc).__name__}: {exc}'
    if 'selection' in state and 'catalogue' not in state:
        state['catalogue'] = core.catalogue(state['selection'],state['recovered'])
        recovery.dump(folder/'partial_catalogue.json',state['catalogue'])
    cat = state.get('catalogue',dict(physical=[],slots=[],pending=[]))
    summary = dict(status=status,error=error,scientific_claims_valid=status != 'stopped-invalid',
        classes_recovered=len(state['recovered']),physical_supports=len(cat['physical']),
        recovered_labelled_core_slots=len(cat['slots']),pending_recovery_slots=sum(p['count'] for p in cat['pending']),
        distinct_word_pairs=len({(p['actual_sha256'],p['ideal_sha256']) for p in cat['physical']}),
        historical_response_counts=dict(Counter(r['outcome'] for r in state['responses'] if r['family']=='historical')),
        control_response_counts=dict(Counter(r['outcome'] for r in state['responses'] if r['family']!='historical')),
        comparisons_completed=len(state['responses']),certificate_io=state.get('certificate_io'),
        active_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,integrity_bytes_read=b.bytes,
        variant='B',depth=23,geometry=GEOMETRY,contexts=CONTEXTS,workers=1,
        raw_snapshot_reads=0,whole_H_materialized=False,b6ac_output_used=False,
        scope='retrospective dependent inventory; per-core interventions; framed contexts are specified embeddings',
        completed_utc=datetime.now(timezone.utc).isoformat())
    recovery.dump(folder/'summary.json',summary)
    recovery.dump(folder/'manifest.json',dict(schema='b6ad-exception-cohort-v1',status=status,
        command=sys.argv,limits=LIMITS,inputs=b.inputs,code=code(),
        artifacts={p.name:digest(p.read_bytes()) for p in sorted(folder.iterdir()) if p.is_file()}))
    print(f'{status} | {summary["comparisons_completed"]} comparisons | {summary["active_seconds"]:.1f} s | '
          f'peak {b.peak/(1<<20):.1f} MiB\nReport: {folder/"summary.json"}\n'
          f'{error or "STOP: readout only; no generation, new search or budget escalation."}',flush=True)
    return 0 if status == 'completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
