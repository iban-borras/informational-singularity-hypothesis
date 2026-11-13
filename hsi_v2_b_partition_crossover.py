"""B6ap A: four equal-count controls, exact schedule crossover, no refit."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_fixed_predictor_distance as previous
from v2.predictive_growth import partition_crossover as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/partition_crossover'
SOURCE=previous.BASE/'B23_two_distance_families_20261031'
PACKAGE=previous.BASE/'readout_20261031/package_index.json'
PACKAGE_SHA='BEE904FAD771037BF72CCE84BD836E641769D0FD265E6C8DDE23B99095525FE1'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ap_Partition_Crossover_v0.1.md'
AUTH=ROOT/'msgs/20261031T1311_iban_to-ariadna_b6ap-schedule-crossover-a.md'
VALIDATION=BASE/'validation_20261031.json'
CODE=[Path(__file__),Path(study.__file__),REPO/'tests/test_partition_crossover.py',*previous.CODE]
GEOMETRIES=previous.GEOMETRIES
LIMITS=dict(seconds=3600,rss_bytes=4<<30,nodes_per_store=8000000,payload_bytes=128<<20,output_bytes=128<<20,
    metadata_bytes=16<<20,rope_policy_seconds=900,workers=1,controls=4,policy_rows=8)
sha,require=previous.sha,previous.require
Budget=previous.Budget
trace=study.trace


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def prepare(b,payload,policy,engine,label,expected):
    b.event(label+': '+engine+' reconstruct and H1',0)
    initial=trace.core.graph.decode(payload,LIMITS['payload_bytes'])
    if engine=='Graph':e,root=trace.graph_engine(initial,b.guard)
    else:
        rope=trace.core.Rope(max_nodes=8000000,max_seconds=900,rss_limit=4<<30);original_guard=rope.guard
        def guard():b.guard();original_guard()
        rope.guard=guard;e,root=trace.rope_engine(initial,rope)
    del initial
    if e.rope:root,changed,_=trace.core.legacy_hybrid_pass(e.store,root,*GEOMETRIES[policy])
    else:
        e.store.changed=False;root=e.store.hybrid(root,*GEOMETRIES[policy],guard=b.guard);changed=e.store.changed
    counts=e.counts(root);require(counts==expected['first']['output'] and changed==expected['first']['had_changes'],'Saved H1 counts and changes')
    descriptor=e.descriptor(root,GEOMETRIES[policy],b.guard)
    require(descriptor==expected['descriptor'],'Complete saved H2-input descriptor')
    b.save(label+'_'+engine+'_H1_binding.json',dict(source_sha256=previous.study.prior.digest(payload),
        counts=counts,had_changes=changed,descriptor=descriptor))
    return e,root


def report(b,e,root,policy,label,forced=None):
    total=len((forced or e.descriptor(root,GEOMETRIES[policy],b.guard)['schedule'])['inner'])
    phase=label+f' H2 chunks / {total}';b.event(phase,0)
    def notify(n,total):
        if time.monotonic()-b.last>15 or n==total:b.event(phase,n)
    _,result=trace.pass_report(e,root,GEOMETRIES[policy],[],b.guard,notify,forced=forced)
    study.components(result)
    return result


def bind_factual(report,saved):
    require(report['output']==saved['target_counts']['output'] and report['had_changes']==saved['target_counts']['had_changes'],'B6ao factual H2 binding')


def run(b):
    package=b.read(PACKAGE,PACKAGE_SHA);ids={e['path']:e['sha256'] for e in package['entries']}
    for row in package['entries']:
        p=ROOT/row['path'];require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Frozen package: '+row['path']);b.guard()
    def read(p,binary=False):return b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)
    saved_admission=read(SOURCE/'admission.json');cert=read(SOURCE/'source_certificate.json')
    payload=read(Path(cert['source']['path']),True);require(cert['source']['terminal_state']==0,'State 0')
    old=read(previous.previous.SOURCE_AL/'admission.json')
    g=trace.core.graph.decode(payload,128<<20)
    a=previous.study.admit(g,GEOMETRIES,old['baseline_descriptors'],
        read(previous.OLD_BASE/'B23_four_families_20261031/admission.json'),read(SOURCE/'fixed_proposal.json'),b.guard,lambda p,n:b.event(p,n))
    require(a==saved_admission,'Full saved source admission replay')
    inputs={'baseline':payload}
    for item in a['accepted']:
        if item['label'] in study.CONTROLS:
            raw=g.encode(128<<20,item['root']);require(previous.study.prior.digest(raw)==cert['control_payload_sha256'][item['label']],'Exact reconstructed control payload')
            inputs[item['label']]=raw
    del g;gc.collect()
    profiles={(c,p):read(SOURCE/f'{c}_{p}_profile.json') for c in ('baseline',*[v['label'] for v in a['accepted']]) for p in GEOMETRIES}
    selected=[c['label'] for c in a['accepted'] if all(profiles[c['label'],p]['first']['output']==profiles['baseline',p]['first']['output'] for p in GEOMETRIES)]
    require(tuple(selected)==study.CONTROLS,'All and only equal-count controls')
    refs={p:read(previous.previous.SOURCE_AM/f'baseline_{p}_Graph.json')[1] for p in GEOMETRIES}
    forecasts={f'{c}_{p}':study.forecast(refs[p],profiles[c,p]['descriptor']['schedule']) for c in study.CONTROLS for p in GEOMETRIES}
    b.save('forecasts.json',forecasts);b.event('All 8 forecasts frozen before crossed responses',8)
    b.save('source_binding.json',dict(package_sha256=PACKAGE_SHA,controls=selected,source=cert,
        payload_sha256={c:previous.study.prior.digest(raw) for c,raw in inputs.items()},
        schedules={f'{c}_{p}':profiles[c,p]['descriptor']['schedule'] for c in inputs for p in GEOMETRIES}))
    cells={};new_crosses=0;aliases=0
    for policy in GEOMETRIES:
        for engine in ('Graph','Rope'):
            be,br=prepare(b,payload,policy,engine,'baseline_'+policy,profiles['baseline',policy])
            base=report(b,be,br,policy,'baseline_'+policy+'_'+engine)
            require({k:v for k,v in base.items() if k!='landmarks'}=={k:v for k,v in refs[policy].items() if k!='landmarks'},'Complete B6am reference report')
            bind_factual(base,read(SOURCE/f'baseline_{policy}_result.json'))
            base_name=f'baseline_{policy}_{engine}.json';b.save(base_name,base)
            for index,control in enumerate(study.CONTROLS,1):
                label=control+'_'+policy;b.event(f'{policy} {engine} control {index}/4 {control}',0)
                ce,cr=prepare(b,inputs[control],policy,engine,label,profiles[control,policy])
                factual=report(b,ce,cr,policy,label+'_'+engine)
                bind_factual(factual,read(SOURCE/(label+'_result.json')))
                require(factual['input']==base['input'],'Equal reconstructed H1 counts')
                names={'00':base_name,'11':label+'_'+engine+'_11.json'};b.save(names['11'],factual)
                if base['dispatch']==factual['dispatch']:
                    crossed0,crossed1=base,factual;names.update({'01':names['00'],'10':names['11']})
                    if engine=='Graph':aliases+=2
                else:
                    crossed0=report(b,be,br,policy,label+'_'+engine+'_01',factual['dispatch'])
                    crossed1=report(b,ce,cr,policy,label+'_'+engine+'_10',base['dispatch'])
                    for kind,result in [('01',crossed0),('10',crossed1)]:
                        names[kind]=label+'_'+engine+'_'+kind+'.json';b.save(names[kind],result)
                    if engine=='Graph':new_crosses+=2
                effects=study.factorial(dict(zip(('00','01','10','11'),(base,crossed0,crossed1,factual))),forecasts[label])
                if engine=='Graph':cells[label]=dict(control=control,policy=policy,files={engine:names},prediction=forecasts[label],**effects)
                else:
                    require({k:cells[label][k] for k in effects}==effects,'Complete factorial replay')
                    for key,name in names.items():require(json.loads((b.folder/cells[label]['files']['Graph'][key]).read_text())==json.loads((b.folder/name).read_text()),'Complete report replay '+label+' '+key)
                    cells[label]['files'][engine]=names
                del ce;gc.collect();b.event(f'Completed {policy} {engine} controls / 4',index)
            del be;gc.collect()
    rows=[dict(label=label,**row) for label,row in sorted(cells.items())]
    scores=study.score(rows);b.save('factorials.json',rows);b.save('scores.json',scores)
    require(new_crosses==12 and aliases==4,'Fixed crossover and alias counts')
    return dict(status='completed',factorials=8,new_crossed_cells=12,aliased_crossed_cells=4,factual_cells=10,
        all_Graph_Rope_reports_equal=True,new_model_fits=0,gates={k:scores[k] for k in ('event_prediction_20pct','event_dispatch_dominance_20pct','class_separation')},
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args();folder=a.run_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validation binding')
    for name,d in v['evidence'].items():require(sha(ROOT/name)==d,'Test evidence identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6ap A | 4 controls x 2 policies | 12 new crosses + 4 aliases, Graph/Rope\nOutput: {folder}\n'
        'One worker | 3600 s | 4 GiB RAM | 128 MiB outputs | no resume/automatic retry.\n'
        'All forecasts saved before crosses. Interrupted output remains incomplete. ETA unavailable: compressed costs vary.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));raise
    finally:b.save('manifest.json',dict(schema='b6ap-partition-crossover-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,geometries=GEOMETRIES,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: readout only; no next study automatic.',flush=True)


if __name__=='__main__':main()
