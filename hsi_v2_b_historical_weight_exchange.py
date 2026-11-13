"""B6br: execute one frozen B22 gap-vector exchange; four full profiles."""
import argparse,gc,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_historical_weight_vectors as previous
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import historical_weight_exchange as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/historical_weight_exchange'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='B9BB5FDD11937C740FFA2D8CCB89C6207347B365BA57596876AFAACB816EA49E'
OLD_RUN=previous.BASE/'B22_saved_candidates_20261102'
SOURCE,SOURCE_SHA=previous.SOURCE,previous.SOURCE_SHA
PLAN=ROOT/'docs/prereg/HSI_v2_B6br_Historical_Weight_Exchange_v0.1.md'
AUTH=ROOT/'msgs/20261102T1752_iban_to-ariadna_b6br-one-gap-exchange-go.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(engines.profile.LIMITS,source_words=1,source_depth=22,output_words=2,engine_cases=4,joint_cases=4,historical_interventions=1,new_H_calls=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_historical_weight_exchange_readout.py',
    REPO/'tests/test_historical_weight_exchange.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {f.relative_to(ROOT).as_posix():sha(f) for f in CODE}


class Budget(engines.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss);self.case_peak=max(getattr(self,'case_peak',0),rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise study.Limit('B6br total time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def measure(b,label,raw,verify):
    def notify(phase,done,total):
        name=f'{label} / {phase} / {total} records'
        if name!=b.phase or done==total:b.event(name,done)
        else:b.done=done
    return study.joint.measure(raw,b.guard,notify=notify,verify=verify)


def pilot(b,raw,pair,reference,joint,census,expected_certificate=None):
    for name,value in [('pair.json',pair),('reference_profile.json',reference),('reference_joint.json',joint),('reference_census.json',census)]:b.save(name,value)
    b.save('reference.bin',raw);prediction=study.vectors.prediction(pair,joint['cells']);b.save('prediction.json',prediction)
    b.event('Bind frozen original pair / prediction saved before treatment',0)
    g=study.codec.decode(raw,128<<20,b.guard);s=g.summaries[g.root]
    require(reference['initial']==joint['initial']==census['initial']==dict(chars=s.chars,bits=s.bits,ones=s.ones),'Same complete source binding')
    before=study.vectors.certify(g,pair,census['T'],b.guard)
    if expected_certificate is not None:require(before==expected_certificate,'Unchanged B6bq source certificate')
    b.save('source_certificate.json',before)
    b.event('One exact compressed gap-vector exchange / fixed source sites',0)
    treated,layout=study.intervene(g,pair,b.guard);b.save('treated.bin',treated);b.save('layout.json',layout)
    del g;gc.collect();g=study.codec.decode(treated,128<<20,b.guard)
    relocated=study.relocate(g,pair,layout,census['T'],b.guard);after=study.treated_certificate(g,relocated,census['T'],b.guard)
    b.save('treated_pair.json',relocated);b.save('treated_certificate.json',after)
    b.save('admission.json',dict(status='constructed-one-fixed-exchange',prediction_saved_before_treatment=True,new_selection=False,
        word_sha256={label:sha(b.folder/(label+'.bin')) for label in ('reference','treated')}))
    del g;gc.collect();profiles={};joints={};costs=[]
    for i,label in enumerate(('reference','treated'),1):
        b.event(f'Word {i}/2: {label} / full Graph and Rope profiles',0)
        payload=(b.folder/(label+'.bin')).read_bytes()
        def load():return study.codec.decode(payload,128<<20,b.guard)
        gp,gcost=engines.compact.cell(b,label,load,dict(initial=reference['initial']))
        rp,rcost=engines.profile.cell(b,label,'Rope',load,dict(initial=reference['initial']))
        require(gp==rp and gp['fixed_point_certified'],'Complete Graph/Rope agreement '+label)
        if label=='reference':require(gp==reference,'Frozen original complete profile regression')
        profiles[label]=gp;costs.extend((gcost,rcost));gc.collect()
        up=measure(b,label,payload,False);down=measure(b,label,payload,True)
        require(up['initial']==down['initial']==reference['initial'] and up['cells']==down['cells'],'Complete joint assembly agreement '+label)
        if label=='reference':require(up['cells']==joint['cells'],'Frozen original joint regression')
        for method,result in [('upward',up),('tops',down)]:b.save(label+'_joint_'+method+'.json',result)
        joints[label]=up['cells'];b.save(label+'_agreement.json',dict(complete_Graph_Rope_equal=True,complete_joint_assemblies_equal=True));gc.collect();b.guard()
    comparison=study.outcome(joints['reference'],joints['treated'],prediction,pair,before,after,profiles['reference'],profiles['treated'])
    b.save('comparison.json',comparison);b.save('measurements.json',costs)
    return dict(status='completed',verdict=comparison['verdict'],words=2,engine_cases=4,joint_cases=4,historical_interventions=1,new_H_calls=0,
        observed_delta_sum_WR=comparison['delta_sum_WR'],observed_delta_sum_ZR=comparison['delta_sum_ZR'],
        full_profiles_identical=comparison['checks']['full_profiles_identical'],elapsed_seconds=time.monotonic()-b.start,
        sampled_peak_rss_bytes=b.peak,workers=1,external_review=False)


def run(b):
    b.event('Prior immutable package / 1764 entries',0);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==1764,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    def read(f,binary=False):return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    planning=read(OLD_RUN/'planning.json');require(planning['status']=='prepared-not-executed','Frozen admitted pair')
    binding=read(OLD_RUN/'source_binding.json');require(binding['sha256']==SOURCE_SHA and binding['path']==SOURCE.relative_to(ROOT).as_posix(),'Same original B22')
    pair=planning['pair'];joint=read(OLD_RUN/'reference_joint.json');prediction=read(OLD_RUN/'prediction.json')
    require(study.vectors.prediction(pair,joint['cells'])==prediction,'Exact B6bq prediction')
    b.save('source_binding.json',binding)
    return pilot(b,read(SOURCE,True),pair,read(OLD_RUN/'reference_profile.json'),joint,read(OLD_RUN/'reference_census.json'),read(OLD_RUN/'certificate.json'))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6br | B22 | one frozen gap-vector exchange / two words / four Graph-Rope cases\nOutput: {folder}\n900s TOTAL | 4GiB RSS | 8M nodes/store | 64 P calls/case | 128MiB output | one worker\n'
        'Four complete joint assemblies; no checkpoint/resume, retry, new selection or H. ETA unavailable: compressed rank costs vary.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
        print(f'Completed {result["verdict"]}: delta sum WR={result["observed_delta_sum_WR"]}, ZR={result["observed_delta_sum_ZR"]}.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(study.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure,remaining='unresolved',new_H_calls=0))
        print(f'{status}: {error}. Partial evidence retained; no automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6br-historical-weight-exchange-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: saved independent verification and readout only.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
