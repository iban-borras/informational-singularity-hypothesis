"""B6cd A: exhaustive representative sensitivity of the B6cc panel 7 inversion."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_inventory_sensitivity as previous
from v2.predictive_growth import inversion_sensitivity as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/inversion_sensitivity'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='BB87BEB68B7F62A18346D30CD0480766F9BB027489FB862BE2A5BD76D7C74B65'
BANK=previous.BANK
SOURCE=previous.SOURCE
REFERENCE=previous.BASE/'B22_B23_B24_eight_inventories_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cd_Inversion_Sensitivity_v0.1.md'
AUTH=ROOT/'msgs/20261103T0854_iban_to-ariadna_b6cd-panel7-complete-a.md'
VALIDATION=BASE/'validation_20261103.json'
PHASES=('prepare','cert22','cert23','cert24','enumerate','verify')
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_inversion_sensitivity_readout.py',REPO/'tests/test_inversion_sensitivity.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,source_payload_bytes=128<<20,groups_per_depth=150,total_groups=370,
    physical_pairs=185,total_cohorts=150000,cohorts_per_depth=100000,context_literal_bytes_per_depth=4<<20,nodes_per_store=8000000,directed_queries_per_context=250000,
    new_candidates=0,new_H_calls=0,global_P_calls=0,historical_interventions=0)
sha,require=previous.sha,previous.require
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6cd phase time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def indexed(b):
    b.begin('Immutable B6cc package',2452);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2452,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2452,2452);ids={e['path']:e['sha256'] for e in p['entries']}
    return lambda p,binary=False:b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)


def prepare(b,read):
    require(read(BANK/'verify/verification.json')['verdict']=='verified-common-pair-search','Certified saved bank')
    selection=read(REFERENCE/'prepare/selection.json');panel=selection['panels'][6]
    require(panel['panel']==7 and panel['status']=='compatible' and [b['signature_index'] for b in panel['matched']['blocks']]==[471,117,191,378,7,351],'Unchanged B6cc panel 7')
    matched=panel['matched'];banks={d:read(BANK/f'bank{d}/bank.json') for d in study.DEPTHS}
    b.begin('All physical pairs of the unchanged panel 7 inventories',18);catalog=study.prepare(banks,matched,b.guard);b.progress(18,18)
    expected={'22':[9,1,2,25,1,11],'23':[48,3,6,5,1,12],'24':[15,1,12,21,2,10]}
    require(all([len(x['pairs']) for x in catalog[d]['blocks']]==expected[d] for d in study.DEPTHS),'Exact frozen panel 7 pair counts')
    require([catalog[d]['candidate_combinations'] for d in study.DEPTHS]==[4950,51840,75600],'All 132390 planned cohorts')
    require(all(len(catalog[d]['rows'])<=cap for d,cap in zip(study.DEPTHS,(98,150,122))),'Per-source theoretical group ceilings')
    reference=read(REFERENCE/'analyze/analyses.json')['7'];original=read(REFERENCE/'analyze/cohorts.json')['7']
    require([reference['by_depth'][d]['original_mask'] for d in study.DEPTHS]==[38,12,16],'Same original masks')
    require(all(reference['by_depth'][d]['metrics']['W']['total_weight']==1338 and reference['by_depth'][d]['metrics']['W']['mean']['numerator']==669 and reference['by_depth'][d]['metrics']['W']['mean']['denominator']==1 for d in study.DEPTHS),'Fixed panel 7 reference')
    b.save('matched.json',matched);b.save('catalog.json',catalog);b.save('reference.json',reference);b.save('original_cohorts.json',original)
    return dict(status='completed',verdict='panel7-all-representatives-prepared',coverage={d:dict(physical_pairs=c['physical_pairs'],groups=len(c['rows']),candidate_combinations=c['candidate_combinations']) for d,c in catalog.items()})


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
    print(f'B6cd A | {a.phase} | all representatives of the unchanged panel 7 inventories\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker. No checkpoint/resume, retry, new candidates or H/global P.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        chain=parents(b,root,a.phase,a.parent_manifest_sha256);read=indexed(b)
        def stage(phase,name):
            m=b.read(root/phase/'manifest.json',chain[phase]);return b.read(root/phase/name,m['artifacts'][name])
        if a.phase=='prepare':result=prepare(b,read)
        elif a.phase.startswith('cert'):
            import hsi_v2_b_inversion_sensitivity_readout as checker
            d=a.phase[-2:];catalog=stage('prepare','catalog.json');census,lengths,_=SOURCE.source_info(read,d)
            result=checker.certify(b,read(SOURCE.SOURCES/f'baseline_B{d}.bin',True),catalog[d]['rows'],census,lengths,d)
        elif a.phase=='enumerate':
            catalog=stage('prepare','catalog.json');reference=stage('prepare','reference.json');original=stage('prepare','original_cohorts.json');results={};summaries={}
            for d,c in catalog.items():
                cert=stage('cert'+d,'summary.json');require(cert['status']=='completed' and cert['certified_ids']==[r['id'] for r in c['rows']],'Every involved group certified')
                b.begin(f'B{d} exhaustive physical cohorts',c['candidate_combinations']);results[d]=study.enumerate_cohorts(c,reference,d,b.guard,b.progress)
                b.save(f'B{d}_cohorts.json',results[d]);summaries[d]=study.summarize(results[d],reference,original[d],d)
            analysis=dict(by_depth=summaries,block_orientations={d:study.orientations(catalog[d],results[d]) for d in study.DEPTHS},comparisons=study.comparisons(results,reference),historical_p_values=False,independent_samples=False)
            analysis['strict_inversion']=study.strict_inversion(analysis['comparisons']);b.save('analysis.json',analysis);result=dict(status='completed',verdict='complete-panel7-inversion-sensitivity',coverage={d:dict(attempted=x['attempted'],compatible=x['compatible'],incompatible=x['incompatible']) for d,x in results.items()})
        else:
            import hsi_v2_b_inversion_sensitivity_readout as checker
            catalog=stage('prepare','catalog.json');reference=stage('prepare','reference.json');original=stage('prepare','original_cohorts.json')
            banks={d:read(BANK/f'bank{d}/bank.json') for d in study.DEPTHS};matched=stage('prepare','matched.json')
            b.begin('Independent pair types and recursive cohort census',132390);results={d:stage('enumerate',f'B{d}_cohorts.json') for d in study.DEPTHS}
            result=checker.verify(banks,matched,catalog,reference,original,results,stage('enumerate','analysis.json'),b.guard);b.save('verification.json',result);b.progress(result['cohorts_checked'],132390)
        require(code()==v['code'],'Frozen core unchanged');result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,
            external_review=False,new_candidates=0,new_H_calls=0,global_P_calls=0,historical_interventions=0)
        b.save('summary.json',result);status='completed';print('Completed: '+result['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. Partial evidence retained; no automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cd-inversion-sensitivity-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,stage_manifests=chain,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after the authorized sensitivity contrast and readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
