"""B6an: fixed calibration/evaluation pilot for conditional H2 response prediction."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_first_divergence as previous
from v2.predictive_growth import block_profile_prediction as study


ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/block_profile_prediction'
PACKAGE=previous.BASE/'readout_20261031/package_index.json'
PACKAGE_SHA='CCCE6A8F41BB61623CB05BCB1A1FFD1AE398EA349298E5B357113F1FE0D99EE4'
SOURCE_AM=previous.BASE/'B23_interior_two_passes_20261031'
SOURCE_AL=previous.SOURCE
PLAN=ROOT/'docs/prereg/HSI_v2_B6an_Block_Profile_Prediction_v0.1.md'
AUTH=ROOT/'msgs/20261031T1036_iban_to-ariadna_b6an-profile-prediction-go.md'
VALIDATION=BASE/'validation_20261031.json'
GEOMETRIES=previous.prior.GEOMETRIES
LIMITS=dict(seconds=3600,rss_bytes=4<<30,nodes=8000000,payload_bytes=128<<20,output_bytes=128<<20,
    metadata_bytes=16<<20,rope_seconds=900,workers=1,controls_per_split=8,windows_per_split=16,eligible_trials_per_split=64)
CODE=[Path(__file__),Path(study.__file__),REPO/'tests/test_block_profile_prediction.py',*previous.CODE]
sha,require=previous.sha,previous.require
trace=study.trace


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        now=time.monotonic();self.peak=max(self.peak,self.process.memory_info().rss)
        require(now-self.start<=LIMITS['seconds'],'3600-second budget exceeded')
        require(self.peak<=LIMITS['rss_bytes'],'4 GiB sampled RSS exceeded')
        if now-self.last>15:self.event(self.phase,self.done,True)

    def event(self,phase,done,heartbeat=False):
        now=time.monotonic()
        if phase!=self.phase:self.phase_start=now
        self.phase,self.done,self.last=phase,done,now;self.peak=max(self.peak,self.process.memory_info().rss)
        dt=now-self.phase_start;rate=done/dt if dt else 0
        self.save('events.jsonl',dict(phase=phase,completed_units=done,phase_seconds=dt,elapsed_seconds=now-self.start,
            phase_units_per_second=rate,sampled_peak_rss_bytes=self.peak,workers=1,heartbeat=heartbeat),append=True)
        print(f'{phase} | {done} units | {rate:.3f}/s | elapsed {now-self.start:.1f}s | RAM peak {self.peak/(1<<20):.1f} MiB | '
            'workers 1 | ETA unavailable: compressed costs vary',flush=True)


def subset_joins(joins,labels):
    records=[r for r in joins['records'] if r['label'] in labels]
    supports={tuple(r['support']) for r in records if r['support']}
    return dict(leaf_savings=sum(b-a-3 for a,b in supports),unresolved=sum(r['unresolved'] for r in records),records=records)


def second_pass(e,root,geometry,b):
    if e.rope:
        node,changed,_=trace.core.legacy_hybrid_pass(e.store,root,*geometry)
    else:
        e.store.changed=False;node=e.store.hybrid(root,*geometry,guard=b.guard);changed=e.store.changed
    return dict(output=e.counts(node),had_changes=changed)


def save_forecast_then_target(b,label,models,vectors,policy,target):
    predictions=study.predict(models,vectors,policy)
    b.save(label+'_prediction.json',dict(model_sha256=sha(b.folder/'models.json'),policy=policy,vectors=vectors,predictions=predictions,
        before_second_pass=True))
    b.event(label+': prediction persisted before H2',0)
    return predictions,target()


def cell(b,item,payload,policy,initial_descriptor,baseline=None,models=None,expected=None):
    label=item['label']+'_'+policy;reports={};targets={};timings={};predictions=None;features=None
    for engine in ('Graph','Rope'):
        times={};start=time.monotonic();b.event(label+': '+engine+' import',0)
        initial=trace.core.graph.decode(payload,128<<20)
        if engine=='Graph':e,root=trace.graph_engine(initial,b.guard)
        else:
            rope=trace.core.Rope(max_nodes=8000000,max_seconds=900,rss_limit=4<<30);original_guard=rope.guard
            def guard():b.guard();original_guard()
            rope.guard=guard;e,root=trace.rope_engine(initial,rope)
        del initial;times['source_reconstruction']=time.monotonic()-start
        start=time.monotonic();phase=label+': '+engine+f' H1 chunks / {len(initial_descriptor["schedule"]["inner"])}';b.event(phase,0)
        def notify(n,total):
            if time.monotonic()-b.last>15 or n==total:b.event(phase,n)
        root,first=trace.pass_report(e,root,GEOMETRIES[policy],item['marks'],b.guard,notify)
        times['first_pass']=time.monotonic()-start
        require(first['descriptor']==initial_descriptor,'Admitted initial D1 replay')
        if expected:require(first['output']==expected[0]['output'] and first['had_changes']==expected[0]['had_changes'],'Baseline H1 binding')
        first.pop('descriptor');start=time.monotonic();b.event(label+': '+engine+' input profile',0)
        descriptor=e.descriptor(root,GEOMETRIES[policy],b.guard);joins=study.join_summary(e,root,trace.next_marks(first))
        profile=dict(first=first,descriptor=descriptor,joins=joins)
        if baseline:
            labels={m['label'] for m in item['marks']};base_join=subset_joins(baseline['joins'],labels)
            feat=study.vectors(first,descriptor,joins,baseline['first'],baseline['descriptor'],base_join,policy,item['label'])
            profile['features']=feat
        times['feature_extraction']=time.monotonic()-start;reports[engine]=profile
        def oracle():
            start=time.monotonic();b.event(label+': '+engine+' H2 target',0)
            result=second_pass(e,root,GEOMETRIES[policy],b)
            times['second_pass_oracle']=time.monotonic()-start;return result
        if item['split']=='evaluation' and engine=='Graph':
            require(models is not None,'Evaluation models must be frozen')
            start=time.monotonic()
            # Time pure inference separately; persistence is included in total run cost.
            study.predict(models,feat['vectors'],policy);times['inference']=time.monotonic()-start
            predictions,targets[engine]=save_forecast_then_target(b,label,models,feat['vectors'],policy,oracle)
        else:targets[engine]=oracle()
        if expected:require(targets[engine]['output']==expected[1]['output'] and targets[engine]['had_changes']==expected[1]['had_changes'],'Baseline H2 binding')
        if engine=='Graph':b.save(label+'_profile.json',profile)
        timings[engine]=times;del e;gc.collect()
    require(reports['Graph']==reports['Rope'] and targets['Graph']==targets['Rope'],'Complete profile/target replay: '+label)
    result=dict(label=label,control=item['label'],split=item['split'],policy=policy,status='verified',timings=timings,
        target_counts=targets['Graph'],source_sha256=study.digest(payload),profile_sha256=sha(b.folder/(label+'_profile.json')),
        vectors=reports['Graph'].get('features',{}).get('vectors'),predictions=predictions)
    if baseline:result['target']=targets['Graph']['output']['bits']-baseline['target']['output']['bits']
    b.save(label+'_result.json',result);b.event('Completed '+label,1)
    return reports['Graph']|dict(target=targets['Graph']),result


def run(b):
    package=b.read(PACKAGE,PACKAGE_SHA);identities={r['path']:r['sha256'] for r in package['entries']}
    for row in package['entries']:
        p=ROOT/row['path'];require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Prior package identity: '+row['path']);b.guard()
    def read(p,binary=False):return b.read(p,identities[p.relative_to(ROOT).as_posix()],binary)
    old=read(SOURCE_AL/'admission.json');source=read(SOURCE_AL/'source_certificate.json');payload=read(Path(source['path']),True)
    require(source['terminal_state']==0,'Certified state 0')
    g=trace.core.graph.decode(payload,128<<20)
    def guard():b.guard();require(len(g.nodes)<=8000000,'Admission node ceiling')
    b.event('Source-only selection and admission',0)
    admission=study.admit(g,GEOMETRIES,old['baseline_descriptors'],old['windows'],guard,
        lambda split,n:b.event(f'Admission {split} eligible trials / 64',n))
    b.save('admission.json',admission)
    if admission['status']!='admitted':return dict(status=admission['status'],new_response_cells=0)
    inputs={r['label']:g.encode(128<<20,r['root']) for r in admission['accepted']}
    b.save('source_certificate.json',dict(source=source,control_payload_sha256={k:study.digest(v) for k,v in inputs.items()},
        exact_inventory='Frozen exact subtree permutation; source counts and D1 certified before responses',old_package_sha256=PACKAGE_SHA))
    del g;gc.collect();baseline={};training=[];evaluation=[]
    marks=[dict(label=f'slot-{w["id"]}-{side}',point=w[side]+1) for w in admission['windows'] for side in ('start','stop')]
    for policy in GEOMETRIES:
        expected=read(SOURCE_AM/('baseline_'+policy+'_Graph.json'))
        baseline[policy],_=cell(b,dict(label='baseline',split='reference',marks=marks),payload,policy,old['baseline_descriptors'][policy],expected=expected)
    for split in ('calibration','evaluation'):
        if split=='evaluation':
            b.event('Fit calibration-only models',0);start=time.monotonic();models=study.fit(training);fit_seconds=time.monotonic()-start
            b.save('models.json',models);b.save('calibration.json',training);model_digest=sha(b.folder/'models.json')
            b.event('Models frozen before evaluation targets',1)
        for item in [r for r in admission['accepted'] if r['split']==split]:
            for policy in GEOMETRIES:
                _,result=cell(b,item,inputs[item['label']],policy,old['baseline_descriptors'][policy],baseline[policy],models if split=='evaluation' else None)
                (training if split=='calibration' else evaluation).append(result)
                if split=='evaluation':require(sha(b.folder/'models.json')==model_digest,'Frozen evaluation model changed')
    report=study.score(evaluation)
    costs={k:sum(r['timings']['Graph'].get(k,0) for r in evaluation) for k in ('source_reconstruction','first_pass','feature_extraction','inference','second_pass_oracle')}
    report.update(evaluation_cost_seconds=costs,fit_seconds=fit_seconds,
        conditional_compute_saving=costs['feature_extraction']+costs['inference']<costs['second_pass_oracle'])
    b.save('evaluation.json',evaluation);b.save('scores.json',report)
    return dict(status='completed',new_response_cells=32,reference_cells=2,calibration_rows=16,evaluation_rows=16,
        combined_profile_usefulness=report['combined_profile_usefulness'],spatial_profile_contribution=report['spatial_profile_contribution'],
        conditional_compute_saving=report['conditional_compute_saving'],elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args();folder=a.run_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New run directory required')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validation binding')
    for name,d in v['evidence'].items():require(sha(ROOT/name)==d,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6an | 16 fixed swaps x two policies, two reference cells | Graph + Rope\nOutput: {folder}\n'
        'One worker | 3600 s | 4 GiB RAM | 128 MiB outputs | no resume or automatic retry\n'
        'Calibration precedes frozen evaluation; predictions persist before each evaluation target. ETA unavailable: compressed costs vary.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));raise
    finally:
        b.save('manifest.json',dict(schema='b6an-block-profile-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
            python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,geometries=GEOMETRIES,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: score/readout only; no model tuning on evaluation or next study automatic.',flush=True)


if __name__=='__main__':main()
