"""B6bs A: sixteen compatible B22 targets, five fixed joint redistributions."""
import argparse,gc,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_historical_weight_exchange as previous
from v2.predictive_growth import historical_weight_cohort as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/historical_weight_cohort'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='1814E22C9AE3FDC7E1687BF3F05216EEC781C31187CE762F45C3D4C5DCFC58E0'
OLD_RUN=previous.BASE/'B22_one_fixed_exchange_20261102'
POOL=REPO/'results/hsi_v2/historical_weight_vectors/B22_saved_candidates_20261102/saved_pools.json'
SOURCE,SOURCE_SHA=previous.SOURCE,previous.SOURCE_SHA
PLAN=ROOT/'docs/prereg/HSI_v2_B6bs_Historical_Weight_Cohort_v0.1.md'
AUTH=ROOT/'msgs/20261102T1826_iban_to-ariadna_b6bs-fixed-cohort-a.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(previous.LIMITS,output_words=6,engine_cases=12,joint_cases=12,historical_interventions=5,cohort_size=16,
    per_quarter=4,source_rank=2,original_stopping_parent_chars=65536,directed_queries=250000,literal_search_bytes=64<<20,literal_certificate_bytes=4<<20)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_historical_weight_cohort_readout.py',
    REPO/'tests/test_historical_weight_cohort.py',*previous.CODE]))
sha,require,engines=previous.sha,previous.require,previous.engines


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss);self.case_peak=max(getattr(self,'case_peak',0),rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise study.Limit('B6bs total time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,raw,pool,reference,joint,census):
    for name,value in [('saved_pools.json',pool),('reference_profile.json',reference),('reference_joint.json',joint),('reference_census.json',census)]:b.save(name,value)
    b.save('reference.bin',raw);g=study.codec.decode(raw,128<<20,b.guard);s=g.summaries[g.root]
    require(reference['initial']==joint['initial']==census['initial']==dict(chars=s.chars,bits=s.bits,ones=s.ones),'Same original source')
    n=sum(r['rank']==2 for r in study.vectors.pool(pool));b.event(f'Fixed rank2 pool / {n} groups / all local and global admission checks',0)
    def notify(done):b.done=done
    selection=study.select(g,pool,census['T'],b.guard,notify);b.save('selection.json',selection)
    common=dict(selection_coverage=selection['coverage'],new_H_calls=0,workers=1,external_review=False)
    if selection['status']!='ready':
        return dict(common,status='completed',verdict=selection['status'],historical_interventions=0,words=1,engine_cases=0,joint_cases=0,
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak)
    cohort=selection['cohort'];plans=study.assignments(cohort);predictions=study.predictions(cohort,plans)
    b.save('assignments.json',plans);b.save('predictions.json',predictions)
    b.event('Sixteen original complete stopping-parent certificates',0)
    original=study.certify(g,cohort,census['T'],b.guard);b.save('reference_certificate.json',original)
    # Each arm is independently constructed from the same original source root.
    for label,p in plans.items():
        b.event(label+' / fixed whole-cohort gap permutation',0)
        word,layout=study.intervene(g,cohort,p,b.guard);b.save(label+'.bin',word);b.save(label+'_layout.json',layout)
    b.save('admission.json',dict(status='constructed-five-fixed-controls',predictions_saved_before_treatments=True,
        word_sha256={label:sha(b.folder/(label+'.bin')) for label in ('reference',*study.LABELS)}))
    del g;gc.collect();profiles={};joints={};outcomes={};costs=[]
    for i,label in enumerate(('reference',*study.LABELS),1):
        b.event(f'Word {i}/6: {label} / full profiles and joint assemblies',0);payload=(b.folder/(label+'.bin')).read_bytes()
        observed=cohort
        if label!='reference':
            g=study.codec.decode(payload,128<<20,b.guard);layout=json.loads((b.folder/(label+'_layout.json')).read_text())
            observed=study.relocate(g,cohort,layout,census['T'],b.guard);cert=study.certify(g,observed,census['T'],b.guard,True)
            require(all(cert['slots'][k]['blocks']==original['slots'][source]['blocks'] for k,source in enumerate(plans[label])),'Every complete gap vector transferred')
            b.save(label+'_cohort.json',observed);b.save(label+'_certificate.json',cert);del g;gc.collect()
        def load():return study.codec.decode(payload,128<<20,b.guard)
        gp,gcost=engines.compact.cell(b,label,load,dict(initial=reference['initial']));rp,rcost=engines.profile.cell(b,label,'Rope',load,dict(initial=reference['initial']))
        require(gp==rp and gp['fixed_point_certified'],'Complete Graph/Rope agreement '+label)
        if label=='reference':require(gp==reference,'Frozen original profile regression')
        profiles[label]=gp;costs.extend((gcost,rcost));gc.collect()
        up=previous.measure(b,label,payload,False);down=previous.measure(b,label,payload,True)
        require(up['initial']==down['initial']==reference['initial'] and up['cells']==down['cells'],'Complete joint assembly agreement '+label)
        if label=='reference':require(up['cells']==joint['cells'],'Frozen original joint regression')
        for method,result in [('upward',up),('tops',down)]:b.save(label+'_joint_'+method+'.json',result)
        joints[label]=up['cells']
        if label!='reference':
            result=study.outcome(cohort,observed,plans[label],joints['reference'],joints[label],predictions['controls'][label],profiles['reference'],gp)
            outcomes[label]=result;b.save(label+'_outcome.json',result)
        b.save(label+'_agreement.json',dict(full_Graph_Rope_equal=True,full_joint_assemblies_equal=True));gc.collect();b.guard()
    verdict='prediction-matched' if all(v['verdict']=='prediction-matched' for v in outcomes.values()) else 'prediction-refuted'
    b.save('comparison.json',dict(verdict=verdict,reference=predictions['reference'],controls=outcomes,all_labels=list(study.LABELS)))
    b.save('measurements.json',costs)
    return dict(common,status='completed',verdict=verdict,historical_interventions=5,cohort_size=len(cohort),words=6,engine_cases=12,joint_cases=12,
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak)


def run(b):
    b.event('Prior immutable package / 1832 entries',0);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==1832,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    def read(f,binary=False):return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    binding=read(OLD_RUN/'source_binding.json');require(binding['sha256']==SOURCE_SHA and binding['path']==SOURCE.relative_to(ROOT).as_posix(),'Same B22 source')
    b.save('source_binding.json',binding);pool=read(POOL)
    require(sum(r['rank']==2 for r in study.vectors.pool(pool))==3898,'Frozen rank2 inventory size')
    return pilot(b,read(SOURCE,True),pool,read(OLD_RUN/'reference_profile.json'),read(OLD_RUN/'reference_joint.json'),read(OLD_RUN/'reference_census.json'))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bs | B22 | sixteen fixed cohort sites / six words / twelve Graph-Rope cases\nOutput: {folder}\n900s TOTAL | 4GiB RSS | 8M nodes/store | 64 P calls/case | 128MiB output | one worker\n'
        'Twelve complete joint assemblies; no checkpoint/resume, retry, adaptive expansion or H. ETA unavailable: compressed rank costs vary.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
        print(f'Completed {result["verdict"]}: executed controls={result["historical_interventions"]}.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(study.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure,remaining='unresolved',new_H_calls=0))
        print(f'{status}: {error}. Partial evidence retained; no automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bs-historical-weight-cohort-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: saved independent verification and readout only.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
