"""B6cb A: exhaustive physical-representative sensitivity at fixed inventories."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_matched_pair_assignments as previous
from v2.predictive_growth import representative_sensitivity as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/representative_sensitivity'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='99004028E552C9A570CEA5C283FA8E0290E098160092C812DD142C47D22D575B'
BANK=previous.SOURCE
REFERENCE=previous.BASE/'B22_B23_B24_64_assignments_20261102/enumerate'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cb_Representative_Sensitivity_v0.1.md'
AUTH=ROOT/'msgs/20261102T2341_iban_to-ariadna_b6cb-complete-representatives-a.md'
VALIDATION=BASE/'validation_20261102.json'
PHASES=('prepare','cert22','cert23','cert24','enumerate','verify')
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_representative_sensitivity_readout.py',REPO/'tests/test_representative_sensitivity.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,source_payload_bytes=128<<20,groups_per_depth=104,total_groups=230,
    physical_pairs=115,total_cohorts=50000,context_literal_bytes_per_depth=4<<20,nodes_per_store=8000000,directed_queries_per_context=250000,
    new_candidates=0,new_H_calls=0,global_P_calls=0,historical_interventions=0)
sha,require=previous.sha,previous.require
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6cb phase time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def indexed(b):
    b.begin('Immutable B6ca package',2340);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2340,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2340,2340);ids={e['path']:e['sha256'] for e in p['entries']}
    return lambda p,binary=False:b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)


def prepare(b,read):
    verification=read(BANK/'verify/verification.json');require(verification['verdict']=='verified-common-pair-search','Certified saved bank')
    matched=read(BANK/'match/matching.json');banks={d:read(BANK/f'bank{d}/bank.json') for d in study.DEPTHS}
    b.begin('All physical pairs of the six frozen signatures',18);catalog=study.prepare(banks,matched,b.guard);b.progress(18,18)
    expected={'22':[9,1,24,2,2,14],'23':[2,3,7,2,5,5],'24':[4,2,10,6,12,5]}
    require(all([len(x['pairs']) for x in catalog[d]['blocks']]==expected[d] for d in study.DEPTHS),'Exact frozen production pair counts')
    b.save('catalog.json',catalog);b.save('reference.json',read(REFERENCE/'analysis.json'));b.save('original_cohorts.json',read(REFERENCE/'cohorts.json'))
    return dict(status='completed',verdict='all-fixed-inventory-pairs-prepared',coverage={d:dict(physical_pairs=c['physical_pairs'],groups=len(c['rows']),candidate_combinations=c['candidate_combinations']) for d,c in catalog.items()})


def parents(b,root,phase,expected):
    i=PHASES.index(phase)
    if not i:return {}
    prior=PHASES[i-1];m=b.read(root/prior/'manifest.json',expected.upper());chain=dict(m['stage_manifests']);chain[prior]=expected.upper()
    require(set(chain)==set(PHASES[:i]),'Complete prior phase chain')
    for p,h in chain.items():
        m=b.read(root/p/'manifest.json',h);require(m['status']=='completed' and m['code']==code(),'Completed frozen phase '+p)
        for name,digest in m['artifacts'].items():require(sha(root/p/name)==digest,'Phase artifact '+p+'/'+name)
    return chain


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--phase',choices=PHASES,required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='prepare' else root.is_dir()),'New bounded phase folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for f,h in v['evidence'].items():require(sha(ROOT/f)==h,'Validation evidence')
    require(a.phase=='prepare' or a.parent_manifest_sha256,'Exact preceding phase')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None;chain={}
    print(f'B6cb A | {a.phase} | all representatives of the six unchanged inventories\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker. No checkpoint/resume, retry, new candidates or H/global P.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        chain=parents(b,root,a.phase,a.parent_manifest_sha256);read=indexed(b)
        def stage(phase,name):
            m=b.read(root/phase/'manifest.json',chain[phase]);return b.read(root/phase/name,m['artifacts'][name])
        if a.phase=='prepare':result=prepare(b,read)
        elif a.phase.startswith('cert'):
            import hsi_v2_b_representative_sensitivity_readout as checker
            d=a.phase[-2:];catalog=stage('prepare','catalog.json');census,lengths,_=previous.previous.source_info(read,d)
            result=checker.certify(b,read(previous.previous.SOURCES/f'baseline_B{d}.bin',True),catalog[d]['rows'],census,lengths,d)
        elif a.phase=='enumerate':
            catalog=stage('prepare','catalog.json');reference=stage('prepare','reference.json');original=stage('prepare','original_cohorts.json');results={};summaries={}
            for d,c in catalog.items():
                cert=stage('cert'+d,'summary.json');require(cert['status']=='completed' and cert['certified_ids']==[r['id'] for r in c['rows']],'Every involved group certified')
                b.begin(f'B{d} exhaustive physical cohorts',c['candidate_combinations']);results[d]=study.enumerate_cohorts(c,reference,d,b.guard,b.progress)
                b.save(f'B{d}_cohorts.json',results[d]);summaries[d]=study.summarize(results[d],reference,original[d],d)
            analysis=dict(by_depth=summaries,block_orientations={d:study.orientations(catalog[d],results[d]) for d in study.DEPTHS},comparisons=study.comparisons(results,reference),historical_p_values=False,independent_samples=False)
            b.save('analysis.json',analysis);result=dict(status='completed',verdict='complete-representative-sensitivity',coverage={d:dict(attempted=x['attempted'],compatible=x['compatible'],incompatible=x['incompatible']) for d,x in results.items()})
        else:
            import hsi_v2_b_representative_sensitivity_readout as checker
            catalog=stage('prepare','catalog.json');reference=stage('prepare','reference.json');original=stage('prepare','original_cohorts.json')
            banks={d:read(BANK/f'bank{d}/bank.json') for d in study.DEPTHS};matched=read(BANK/'match/matching.json')
            b.begin('Independent pair types and recursive cohort census',42996);results={d:stage('enumerate',f'B{d}_cohorts.json') for d in study.DEPTHS}
            result=checker.verify(banks,matched,catalog,reference,original,results,stage('enumerate','analysis.json'),b.guard);b.save('verification.json',result);b.progress(result['cohorts_checked'],42996)
        require(code()==v['code'],'Frozen core unchanged');result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,
            external_review=False,new_candidates=0,new_H_calls=0,global_P_calls=0,historical_interventions=0)
        b.save('summary.json',result);status='completed';print('Completed: '+result['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. Partial evidence retained; no automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cb-representative-sensitivity-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,stage_manifests=chain,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after the authorized sensitivity contrast and readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
