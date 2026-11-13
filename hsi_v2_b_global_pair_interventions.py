"""B6bj: execute four frozen B22 swaps; five full Graph/Rope profiles."""
import argparse,gc,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_continuing_global_pair as previous
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import global_pair_interventions as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/global_pair_interventions'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='4FCBF714902B758F7CCA6C2F06F7AA04609F0B494FC2FC50D060AF0CB59291AB'
OLD_RUN=previous.OLD_RUN
NEW_RUN=previous.BASE/'B22_frozen_pools_20261102'
SOURCE,SOURCE_SHA=previous.SOURCE,previous.SOURCE_SHA
PLAN=ROOT/'docs/prereg/HSI_v2_B6bj_Global_Pair_Interventions_v0.1.md'
AUTH=ROOT/'msgs/20261102T1200_iban_to-ariadna_b6bj-four-fixed-swaps.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(engines.profile.LIMITS,source_words=1,source_depth=22,output_words=5,engine_cases=10,historical_interventions=4,new_H_calls=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_global_pair_interventions_readout.py',
    REPO/'tests/test_global_pair_interventions.py',*previous.CODE]))
sha,require=previous.sha,previous.require
def code():return {f.relative_to(ROOT).as_posix():sha(f) for f in CODE}


class Budget(engines.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss);self.case_peak=max(getattr(self,'case_peak',0),rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise engines.profile.Limit('B6bj total time/RSS ceiling; remaining arms unresolved')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,raw,pairs,reference):
    b.save('pairs.json',pairs);b.save('reference.bin',raw);b.save('reference_profile.json',reference)
    predictions={label:study.predicted(pairs[label.split('_')[0]],label.split('_')[1],label.startswith('continuing')) for label in study.LABELS}
    b.save('predictions.json',predictions)
    b.event('Bind full source certificates and freeze all four predictions',0)
    g=study.codec.decode(raw,128<<20,b.guard);total=sum(r['L'] for r in reference['ranks']);s=g.summaries[g.root]
    require(reference['initial']=={k:getattr(s,k) for k in ('chars','bits','ones')},'Original complete profile binding')
    control=previous.study.witness.certify(g,pairs['control'],total,b.guard)
    continuing=previous.study.certify(g,pairs['continuing'],total,b.guard)
    b.save('source_certificates.json',dict(control=control,continuing=continuing))
    certificates={}
    for label in study.LABELS:
        kind,role=label.split('_');b.event(label+' / exact compressed swap and all A ancestor identities',0)
        treated,segments,cert=study.intervene(g,pairs[kind],role,b.guard)
        require(len(g.nodes)<=8000000,'Source construction node ceiling')
        b.save(label+'.bin',treated);b.save(label+'_segments.json',segments);b.save(label+'_identities.json',cert);certificates[label]=cert
    b.save('admission.json',dict(status='constructed-four-fixed-swaps',all_arms_from_same_reference=True,predictions_saved_before_treatments=True,
        word_sha256={label:sha(b.folder/(label+'.bin')) for label in ('reference',*study.LABELS)},new_selection=False))
    del g;gc.collect();profiles={};costs=[];outcomes={}
    for i,label in enumerate(('reference',*study.LABELS),1):
        b.event(f'Word {i}/5: '+label+' / complete Graph and Rope profiles',0)
        payload=(b.folder/(label+'.bin')).read_bytes()
        def load():return study.codec.decode(payload,128<<20,b.guard)
        expected=dict(initial=reference['initial'])
        gp,gcost=engines.compact.cell(b,label,load,expected);rp,rcost=engines.profile.cell(b,label,'Rope',load,expected)
        require(gp==rp and gp['fixed_point_certified'],'Complete Graph/Rope profile agreement '+label)
        if label=='reference':require(gp==reference,'Frozen complete B22 reference profile regression')
        else:
            outcomes[label]=study.outcome(certificates[label],predictions[label],gp,profiles['reference'])
            b.save(label+'_outcome.json',outcomes[label]);o=outcomes[label]
            print(f'{label}: M={o["M"]}; D={o["D"]}; TV={o["normalized_L_TV"]}; {o["verdict"]}',flush=True)
        profiles[label]=gp;costs.extend((gcost,rcost));b.save(label+'_agreement.json',dict(status='verified',complete_Graph_Rope_equal=True));gc.collect();b.guard()
    verdict='prediction-matched' if all(o['verdict']=='prediction-matched' for o in outcomes.values()) else 'prediction-refuted'
    comparison=dict(verdict=verdict,arms=outcomes,unique_profiles=study.profiles.contrast(profiles['continuing_unique'],profiles['control_unique']),
        equal_unique_L_distance=outcomes['control_unique']['D']==outcomes['continuing_unique']['D'],
        equal_unique_L_TV=outcomes['control_unique']['normalized_L_TV']==outcomes['continuing_unique']['normalized_L_TV'],
        different_unique_propagation=outcomes['control_unique']['M']!=outcomes['continuing_unique']['M'])
    b.save('comparison.json',comparison);b.save('measurements.json',costs)
    return dict(status='completed',verdict=verdict,words=5,engine_cases=10,historical_interventions=4,new_H_calls=0,
        observed_M={k:v['M'] for k,v in outcomes.items()},observed_D={k:v['D'] for k,v in outcomes.items()},
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,external_review=False)


def run(b):
    b.event('Prior immutable package / 1413 entries',0);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==1413,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    def read(f,binary=False):return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    old=read(OLD_RUN/'planning.json');new=read(NEW_RUN/'planning.json');binding=read(NEW_RUN/'source_binding.json')
    require(old['status']==new['status']=='admitted' and binding['sha256']==SOURCE_SHA,'Frozen witnesses and source')
    require(read(NEW_RUN/'control.json')['pair']==old['pair'],'Control unchanged')
    reference=read(NEW_RUN/'reference_profile.json');require(reference==read(previous.previous.previous.PROFILES[22].with_name('B22_Rope_profile.json')),'Old Graph/Rope reference identity')
    b.save('source_binding.json',binding);b.event('Read certified same B22 / four fixed interventions authorized',0)
    return pilot(b,read(SOURCE,True),dict(control=old['pair'],continuing=new['pair']),reference)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bj | B22 | four fixed swaps / five words / ten Graph-Rope cases\nOutput: {folder}\n900s TOTAL | 4GiB RSS | 8M nodes/store | 64 P calls/case | 128MiB output | one worker\n'
        'No checkpoint/resume, retry, new selection or H. ETA unavailable: compressed rank costs vary.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
        print(f'Completed {result["verdict"]}: M={result["observed_M"]}; D={result["observed_D"]}.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(engines.profile.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure,remaining='unresolved',new_H_calls=0,
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        print(f'{status}: {error}. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bj-global-pair-interventions-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: saved independent verification and readout only.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
