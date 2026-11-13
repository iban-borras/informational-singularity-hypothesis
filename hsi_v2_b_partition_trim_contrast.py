"""B6af: 2x2 partition/trim contrast on the unchanged 43 B6ae windows."""
import argparse
from dataclasses import asdict
from datetime import datetime,timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_cut_windows as old
from v2.predictive_growth import partition_trim_contrast as core
from v2.predictive_growth.historical_bridge_certificate import Limit,require,model_text


REPO,ROOT=old.REPO,old.ROOT
BASE=REPO/'results/hsi_v2/partition_trim_contrast'
PREVIOUS=old.BASE/'B23_fixed_20261028'
PREVIOUS_SHA='8C08A7C39E930E77FB1F4B6A17498FEA10744EE46A8E4E48FEBF2E89C00E9A65'
PLAN=ROOT/'docs/prereg/HSI_v2_B6af_Partition_Trim_Contrast_v0.1.md'
AUTH=ROOT/'msgs/20261028T1135_iban_to-ariadna_b6af-partition-trim-go.md'
VALIDATION=BASE/'b6af_validation_20261028.json'
LIMITS=old.LIMITS.copy()
CODE=[Path(__file__),REPO/'v2/predictive_growth/partition_trim_contrast.py',
      REPO/'tests/test_partition_trim_contrast.py',
      REPO/'v2/predictive_growth/ordered_provenance_oracle.py',
      REPO/'v2/predictive_growth/grammar_module_bank.py',*old.CODE]


def code():return {p.relative_to(ROOT).as_posix():old.sha(p) for p in CODE}


def checked_jsonl(b,path,expected):
    b.hash(path,expected)
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def run(b,state):
    previous=b.read(PREVIOUS/'manifest.json',PREVIOUS_SHA)
    require(previous['status']=='completed','Incomplete baseline')
    for name,digest in previous['code'].items():b.hash(ROOT/name,digest)
    def read(name):return b.read(PREVIOUS/name,previous['artifacts'][name])
    selection=read('selection.json');windows=read('windows.json')
    packs=checked_jsonl(b,PREVIOUS/'chunk_maps.jsonl',previous['artifacts']['chunk_maps.jsonl'])
    baseline=checked_jsonl(b,PREVIOUS/'comparisons.jsonl',previous['artifacts']['comparisons.jsonl'])
    saved=b.read(old.SCHEDULE,old.SCHEDULE_SHA)
    require(saved['equal'] and saved['original']==saved['local'],'Saved dispatch equality')
    schedule=saved['original']
    require(selection==old.core.select(schedule) and len(windows)==43,'Frozen cohort identity')
    require([{k:w[k] for k in selected} for w,selected in zip(windows,selection['windows'])]==selection['windows'],
            'Saved window coordinates differ')
    schedules={str(m):core.chunks(schedule['outer'],m,schedule['geometry'][2]) for _,m,_ in core.CASES}
    require(schedules['500000000']==selection['chunks'],'Baseline schedule differs')
    state['windows']=windows
    b.save('design.json',dict(cases=core.CASES,windows=selection['windows'],schedules=schedules,
        outer=schedule['outer'],input_overlap=10000,baseline_manifest_sha256=PREVIOUS_SHA))
    b.save('windows.json',windows)
    b.event('Fixed design, prior words and maps bound',43,43,'windows')
    manifest=b.read(old.SOURCE/'manifest.json','9D65CA536B3AE7CDD32BB994DC9DB5B1241445510C5DE767CAF5A08EB059FFE4')
    path=old.SOURCE/'inputs/B23.bin';b.hash(path,manifest['artifacts']['inputs/B23.bin']);payload=path.read_bytes()
    require(len(payload)<=LIMITS['payload_bytes'],'Payload ceiling')
    receipt=b.read(old.SOURCE/'inputs/B23.json',manifest['artifacts']['inputs/B23.json'])
    require(receipt['depth']==23 and receipt['state_sha256']==hashlib.sha256(payload).hexdigest().upper(),'Source receipt')
    g=old.graph.decode(payload,LIMITS['payload_bytes']);b.graphs=[g]
    require(asdict(g.summaries[g.root])==receipt['summary'],'Producer source summary')
    source=old.Source(payload,b.guard);require(source.exact,'Exact source required')
    require(source.sums[source.root]==tuple(receipt['summary'][k] for k in ('chars','bits','ones')),'Separate source summary')
    lengths=old.PrunedLengths(source,b.guard);old.dispatch(g,lengths,schedule,b.guard)
    for w in windows:
        b.guard();a,z=w['start'],w['stop']
        require(w['text']==model_text(g,g.sub(g.root,a,z))==''.join(source.char(p) for p in range(a,z)),
                'Fixed window source binding')
        require(w['sha256']==old.core.sha(w['text']) and w['start_bit']==source.bit_rank(a),'Fixed window identity')
    b.save('dispatch_verification.json',dict(status='verified',outer_blocks=len(schedule['outer']),
        source_sha256=receipt['state_sha256'],same_windows=True))
    for m in (500000000,500000512):
        needed=[c for c in schedules[str(m)] if any(core.intersects(w,c) for w in windows)]
        b.event(f'M={m}: maps and separate replay',0,len(needed),'chunks')
        for i,chunk in enumerate(needed,1):
            b.guard();hits=[w for w in windows if core.intersects(w,chunk)]
            if m==500000000:
                matches=[p for p in packs if p['chunk']==chunk];require(len(matches)==1,'Baseline pack coverage')
                pack=matches[0];n=pack['pruned_chars'];rows=pack['groups']
            else:
                sub=g.sub(g.root,chunk['start'],chunk['stop'])
                local=old.graph.decode(g.encode(LIMITS['payload_bytes'],sub),LIMITS['payload_bytes']);b.graphs=[g,local]
                pruned=local.prune(local.root);b.guard();n=local.summaries[pruned].chars
                rows=[r for w in hits for r in old.core.produce(g,local,w,chunk,pruned,0,b.guard)]
            for case,inner,trim in core.CASES:
                if inner!=m:continue
                mapped=core.retrim(rows,chunk,n,trim);drop=trim if chunk['ordinal'] and n>trim else 0
                checks=[dict(window=w['id'],**old.core.verify(source,lengths,w,chunk,
                    [r for r in mapped if r['window']==w['id']],n,drop,trim)) for w in hits]
                item=dict(case=case,chunk=chunk,pruned_chars=n,drop=drop,groups=mapped,verification=checks)
                b.save('chunk_maps.jsonl',item,True);state['packs'][case].append(item)
            b.graphs=[g]
            if m!=500000000:del local
            gc.collect()
            if i==len(needed) or i%12==0:b.event(f'M={m}: maps and separate replay',i,len(needed),'chunks')
    require(len(baseline)==len(windows) and len({r['window'] for r in baseline})==len(windows),'Baseline result coverage')
    for i,w in enumerate(windows,1):
        b.guard();comparisons={}
        for case,m,trim in core.CASES:
            selected=[p for p in state['packs'][case] if core.intersects(w,p['chunk'])]
            require({p['chunk']['id'] for p in selected}=={c['id'] for c in schedules[str(m)] if core.intersects(w,c)},
                    'Incomplete case/window coverage')
            rows=[r for p in selected for r in p['groups'] if r['window']==w['id']]
            result=core.compare(w,rows);prior=next(r for r in baseline if r['window']==w['id'])
            require([(c['label'],c['text'],c['sha256']) for c in result['controls']]==
                    [(c['label'],c['text'],c['sha256']) for c in prior['controls']],'Historical controls changed')
            if case=='baseline':require({k:result[k] for k in prior}==prior,'Baseline replay differs')
            result['contrast']=core.contrast(comparisons.get('baseline',result),result)
            comparisons[case]=result
            b.save('comparisons.jsonl',dict(case=case,**result),True);state['results'][case].append(result)
        core.trim_invariants(comparisons['baseline'],comparisons['no_trim'])
        core.trim_invariants(comparisons['m_plus_512'],comparisons['m_plus_512_no_trim'])
        if i%12==0 or i==len(windows):b.event('Paired controls and factorial checks',i,len(windows),'windows')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True)
    p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true')
    a=p.parse_args();folder=a.run_dir.resolve()
    require(a.execute and folder.is_relative_to(BASE) and not folder.exists(),'Explicit execution in a fresh directory')
    folder.mkdir(parents=True);b=old.Budget(folder)
    state=dict(packs={c:[] for c,_,_ in core.CASES},results={c:[] for c,_,_ in core.CASES});error=None
    print(f'B6af | retained B23 | same 43 windows, 4 operators, 8 fixed controls/window\n'
          f'900 s / 512 MiB / 500000 live graph nodes | workers 1 | no resume\n'
          f'Partial maps retained; no automatic retry. Output/events: {folder}',flush=True)
    try:
        b.hash(PLAN,a.plan_sha256.upper());v=b.read(VALIDATION,a.validation_sha256.upper())
        require(v['status']=='validated' and v['code']==code() and v['plan_sha256']==a.plan_sha256.upper(),'Validation binding')
        b.hash(AUTH,v['authority_sha256']);run(b,state);status='completed'
    except (Limit,old.graph.Unresolved,ValueError,KeyError,OSError,RecursionError) as exc:
        status='resource-unresolved' if isinstance(exc,(Limit,old.graph.Unresolved)) else 'stopped-invalid'
        error=f'{type(exc).__name__}: {exc}'
    summary=dict(status=status,error=error,cases={c:core.aggregate(rs) for c,rs in state['results'].items()},
        verified_chunks_by_case={c:len(ps) for c,ps in state['packs'].items()},
        active_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,integrity_bytes_read=b.bytes,
        workers=1,variant='B',depth=23,whole_H_constructed=False,sql_queries=0,raw_snapshot_reads=0,
        scientific_claims_valid=status=='completed',completed_utc=datetime.now(timezone.utc).isoformat())
    old.common.dump(folder/'summary.json',summary)
    old.common.dump(folder/'manifest.json',dict(schema='b6af-partition-trim-v1',status=status,limits=LIMITS,
        command=sys.argv,inputs=b.inputs,code=code(),artifacts={f.name:old.sha(f) for f in sorted(folder.iterdir()) if f.is_file()}))
    print(f'{status} | {sum(len(rs) for rs in state["results"].values())}/172 window/operator pairs | '
          f'{summary["active_seconds"]:.2f} s | peak {b.peak/(1<<20):.1f} MiB\nReport: {folder/"summary.json"}\n'
          f'{error or "STOP: descriptive readout; no new cohort or horizon."}',flush=True)
    return 0 if status=='completed' else 2


if __name__=='__main__':raise SystemExit(main())
