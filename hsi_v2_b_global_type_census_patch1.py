"""B6du Patch1: fixed40 intrinsic type counts on existing full compressed B22/B23/B24."""
import argparse
from datetime import datetime,timezone
import gc,hashlib,json,sys,time
from pathlib import Path
import hsi_v2_b_table_lineage_feasibility as previous
from v2.predictive_growth import global_type_census as study
from v2.predictive_growth import global_type_census_validation as checker

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/global_type_census'
PLAN=ROOT/'docs/prereg/HSI_v2_B6du_Global_Type_Census_Patch1_v0.1.md'
AUTH=previous.AUTH
PACKAGE=previous.BASE/'readout_20261106/package_index.json'
PACKAGE_SHA='39F69E231347CEB3BDF4E5BE95E15350741B66E5A1F7EBA12B43286AF2E27AA0'
REFERENCE=previous.BASE/'saved922_copy_transport_20261106'
MASKED=REPO/'results/hsi_v2/balanced_context_forecasts/B22_train_B23_B24_balanced_two1024_20261106'
OLD=REPO/'results/hsi_v2/compressed_chains/B22_B24_feasibility_20261102'
VALIDATION=BASE/'validation_patch1_20261106.json'
CHECKPOINT=previous.CHECKPOINT
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),Path(checker.__file__),REPO/'tests/test_global_type_census_patch1.py',REPO/'hsi_v2_b_global_type_census.py',REPO/'tests/test_global_type_census.py',*previous.CODE]))
sha,require=previous.sha,previous.require
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,closure_seconds=30,closure_bytes=20<<20,postrun_review_seconds=120,estimated_execution_seconds=250,node_limit=8000000,work_limit=8000000,context_limit=8000000,literal_cap=281,checkpoint=CHECKPOINT.isoformat())


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior);self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())

    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        require(datetime.now(timezone.utc)<CHECKPOINT,'Block checkpoint reached')
        require(time.monotonic()-self.start<750 and self.peak<=4<<30,'Time/RSS ceiling (120s review and30s closure reserved)')
        require(self.bytes<108<<20,'Whole-stage output ceiling')
        if time.monotonic()-self.last>15:self.progress(self.done,self.total,True)


def check_copy(c,before,after):
    n=before['summary']['chars']
    require(c['status']=='certified' and c['copies_count']==2 and c['predecessor_chars']==n and c['predecessor_sha256']==before['sha256'] and c['source_sha256']==after['sha256'],'Complete exact predecessor identity')
    require(after['summary']['chars']>=2*n+2,'Successor source bounds')
    if 'source_summary' in c:require(c['source_summary']==after['summary'],'Optional legacy source summary must match')
    require([(p['start'],p['stop']) for p in c['copies']]==[(0,n),(n+2,2*n+2)],'Two disjoint complete source copies')
    require(all(p['method']=='byte-identical' and p['slice_sha256']==before['sha256'] and p['split_pairs']==0 for p in c['copies']),'Exact full compressed-copy certificate')


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify inherited lineage package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    ids={e['path']:e for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()]['sha256'])
    m=read(REFERENCE/'manifest.json');r=read(previous.BASE/'result_validation_receipt_20261106.json')
    require(m['status']=='completed' and m['failure'] is None and m['code']==previous.code(),'Frozen completed lineage gate')
    require(r['status']=='validated' and r['manifest_sha256']==sha(REFERENCE/'manifest.json'),'Validated lineage gate')
    binding=read(REFERENCE/'source_bindings.json')['bindings'];oldbinding=read(OLD/'source_bindings.json')
    require(binding['bindings']==oldbinding,'Same global census sources')
    for d in ('23','24'):check_copy(binding['copies'][d],oldbinding[str(int(d)-1)],oldbinding[d])
    view=read(MASKED/'old_copy1_22_view.json')
    for bank in ('old','new'):
        for copy in (1,2):
            for d in ('22','23','24'):
                v=read(MASKED/f'{bank}_copy{copy}_{d}_view.json');require(v['contents']==view['contents'] and v['paths']==view['paths'],'Same fixed vocabulary everywhere')
    refs={d:read(OLD/f'B{d}_census.json') for d in ('22','23','24')}
    oldmanifest=read(OLD/'manifest.json')
    require(oldmanifest['status']=='completed' and oldmanifest.get('failure') is None and oldmanifest['artifacts']['source_bindings.json']==sha(OLD/'source_bindings.json'),'Completed old census source binding')
    for d,s in oldbinding.items():
        require(oldmanifest['artifacts'][f'B{d}_census.json']==sha(OLD/f'B{d}_census.json'),'Old marginal artifact identity')
        oldinputs=[v for k,v in oldmanifest['inputs'].items() if k.replace('\\','/').split('/')[-1]==f'baseline_B{d}.bin']
        require(oldinputs==[dict(sha256=s['sha256'],bytes=s['bytes'])],'Old census exact source input')
        require(ids[s['path']]['sha256']==s['sha256'] and ids[s['path']]['bytes']==s['bytes'],'Source in immutable package')
        require(refs[d]['initial']=={k:s['summary'][k] for k in ('chars','bits','ones')},'Bound old marginal')
    b.save('vocabulary.json',dict(contents=view['contents'],paths=view['paths'],weights=view['weights'],class_definition=dict(rank=2,bottom=1,children=1,child_ones=0,value=0),source_bindings=binding))
    return view,oldbinding,refs


def execute(b):
    view,sources,refs=inputs(b);results={};costs={}
    for d in ('22','23','24'):
        b.guard();source=sources[d];p=ROOT/source['path'];require(p.stat().st_size<=128<<20,'Compressed payload ceiling')
        raw=p.read_bytes();require(len(raw)==source['bytes'] and hashlib.sha256(raw).hexdigest().upper()==source['sha256'],'Payload identity before parse')
        b.inputs[source['path']]=dict(sha256=source['sha256'],bytes=len(raw))
        def notify(phase,done,total):
            label=f'B{d} / {phase}'
            if b.phase!=label:b.begin(label,total)
            b.progress(done,total)
        started=time.monotonic();c=study.ExactCensus(view['contents'],view['paths'],guard=b.guard,notify=notify)
        fragment,initial,rawnodes=c.parse(raw);del raw;parsed=time.monotonic()
        require(initial==refs[d]['initial'],'Exact source counts')
        measured=study.measure(c,fragment);produced=time.monotonic();verified=checker.measure(c,fragment)
        require(measured==verified,'All totals match independent assembly (shared parser)')
        oldrank=next(row for row in refs[d]['ranks'] if row['rank']==2)
        require(measured['rank2']=={k:oldrank[k] for k in ('L','W','Z')},'Full rank2 old census marginal')
        part=study.coverage(measured)
        cost=dict(source_nodes=rawnodes,forest_nodes=len(c.nodes),boundary_nodes=len(c.seq),composition_seconds=parsed-started,producer_seconds=produced-parsed,checker_seconds=time.monotonic()-produced,sampled_peak_rss_bytes=b.peak)
        b.save(f'B{d}_census.json',dict(depth=int(d),source=source,initial=initial,counts=measured,coverage=part,cost=cost,checks=dict(alternative_assembly=True,old_rank2_LWZ=True),shared_parser=True))
        results[d]=measured;costs[d]=cost;del c;gc.collect();b.guard()
    transitions={}
    for d in ('23','24'):
        before=results[str(int(d)-1)];after=results[d]
        transitions[d]=dict(remainder=study.residual(before,after),copy_multiplier=2,all_intrinsic_cells_nonnegative=True,remainder_is_independent_information=False,remainder_is_exclusively_H=False)
    result=dict(status='completed-global-fixed-type-census',counts=results,transitions=transitions,controls_unchanged=True,predictor_verdict_unchanged=True,new_H_calls=0,new_P_calls=0,new_sources=0,global_S_computed=False,independent_historical_validation=False,costs=costs)
    b.save('comparison.json',result);return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',required=True,type=Path);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New census output directory')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation');v=json.loads(VALIDATION.read_text())
    require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved census')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior and prior+250+120+30<=900 and (CHECKPOINT-datetime.now(timezone.utc)).total_seconds()>=900-prior,'Full resource estimate and checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6du | B22/B23/B24 full compressed sources,40 fixed types\nOutput:{folder}\n900s/4GiB/128MiB incl prior{prior}s;120s review+30s closure reserved;one worker,no resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=execute(b);require(code()==v['code'],'Frozen code after census');b.guard();status='completed';print('Completed: all three sources,40types,alternate assembly and copy residuals. Validate readout; no globalS or new dynamics model.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid';print('STOP: '+failure+'. Preserve outputs; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-global-type-census-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


if __name__=='__main__':main()
