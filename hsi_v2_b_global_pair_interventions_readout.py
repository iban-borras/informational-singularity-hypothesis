"""B6bj saved global profiles, independent exact swaps and ancestor identities."""
import json,time
from pathlib import Path
import hsi_v2_b_global_pair_interventions as runner
from v2.predictive_growth import global_pair_interventions as study

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
sha=runner.sha
def read(p):return json.loads(p.read_text(encoding='utf-8'))


def check(run,b,ck):
    s=read(run/'summary.json')
    if s['status']!='completed':
        ck(s['verdict']=='unresolved' and (run/'error.json').exists(),'Partial outcome remains unresolved')
        return dict(status=s['status'],verdict='unresolved')
    ck(s['historical_interventions']==4 and s['words']==5 and s['engine_cases']==10 and s['new_H_calls']==0,'Fixed execution scope')
    ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30,'Producer resource limits')
    pairs=read(run/'pairs.json');predictions=read(run/'predictions.json');admission=read(run/'admission.json')
    raw=(run/'reference.bin').read_bytes();reference=read(run/'reference_profile.json')
    g=study.codec.decode(raw,128<<20,b.guard);total=sum(r['L'] for r in reference['ranks'])
    b.event('Recheck frozen original witnesses and all finite ancestor paths',0)
    source=dict(control=runner.previous.study.witness.certify(g,pairs['control'],total,b.guard),
        continuing=runner.previous.study.certify(g,pairs['continuing'],total,b.guard))
    ck(source==read(run/'source_certificates.json'),'Complete original source certificates')
    del g;outcomes={};independent={};profiles={}
    for label in ('reference',*study.LABELS):
        b.event(label+' / saved complete profiles and independent identities',0)
        gp=read(run/(label+'_Graph_profile.json'));rp=read(run/(label+'_Rope_profile.json'))
        study.profiles.profile.verify(gp);study.profiles.profile.verify(rp)
        ck(gp==rp and gp['fixed_point_certified'],'Complete Graph/Rope profile '+label)
        ck(sha(run/(label+'.bin'))==admission['word_sha256'][label],'Saved admitted payload '+label)
        profiles[label]=gp
        if label=='reference':ck(gp==reference,'Same frozen source profile');continue
        kind,role=label.split('_');pair=pairs[kind];pred=study.predicted(pair,role,kind=='continuing')
        ck(predictions[label]==pred,'Frozen prediction '+label)
        segments=read(run/(label+'_segments.json'));cert=read(run/(label+'_identities.json'))
        independent[label]=study.independent(raw,(run/(label+'.bin')).read_bytes(),pair,role,segments,cert,b.guard)
        outcomes[label]=study.outcome(cert,pred,gp,reference);ck(outcomes[label]==read(run/(label+'_outcome.json')),'Recomputed measured outcome '+label)
    comparison=read(run/'comparison.json');verdict='prediction-matched' if all(o['verdict']=='prediction-matched' for o in outcomes.values()) else 'prediction-refuted'
    ck(comparison['arms']==outcomes and comparison['verdict']==verdict==s['verdict'],'Complete prediction verdict')
    cross=study.profiles.contrast(profiles['continuing_unique'],profiles['control_unique']);ck(comparison['unique_profiles']==cross,'Full cross-pair profile comparison')
    sameD=outcomes['control_unique']['D']==outcomes['continuing_unique']['D'];sameTV=outcomes['control_unique']['normalized_L_TV']==outcomes['continuing_unique']['normalized_L_TV'];different=outcomes['control_unique']['M']!=outcomes['continuing_unique']['M']
    ck(comparison['equal_unique_L_distance']==sameD and comparison['equal_unique_L_TV']==sameTV and comparison['different_unique_propagation']==different,'Distance versus propagation')
    ck(s['observed_M']=={k:v['M'] for k,v in outcomes.items()} and s['observed_D']=={k:v['D'] for k,v in outcomes.items()},'Summary measurements')
    return dict(status='verified-four-historical-interventions',verdict=verdict,arms=outcomes,independent=independent,
        reference=study.profiles.summarize(reference),unique_profiles=cross,equal_unique_L_distance=sameD,equal_unique_L_TV=sameTV,
        different_unique_propagation=different,historical_response_measured=True,within_pair_matching_only=True,external_review=False)


def main():
    run=BASE/'B22_four_fixed_swaps_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bj independent saved checker | exact whole-word swaps + all A ancestor identities\n900s | 4GiB | 8M arena nodes | 128MiB | no further P/H or selection',flush=True)
    try:
        b.event('Frozen code, input and output identities',0);m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status'],'Manifest outcome')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,row in m['inputs'].items():ck(Path(path).stat().st_size==row['bytes'] and sha(Path(path))==row['sha256'],'Input '+path)
        if s['status']=='completed':
            pairs=read(run/'pairs.json');ck(pairs==dict(control=read(runner.OLD_RUN/'planning.json')['pair'],continuing=read(runner.NEW_RUN/'planning.json')['pair']),'Unchanged fixed pairs')
            ck((run/'reference.bin').read_bytes()==runner.SOURCE.read_bytes(),'Same original source bytes')
        a=check(run,b,ck);ck(sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Output ceiling')
        b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-saved-profiles-exact-words-identities',checks=checks,external_review=False,
            checker_reruns_P=False,independent_whole_word_and_ancestor_verifier=True))
        status='completed';print(f'Verified {checks} checks; {a["verdict"]}. STOP.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bj-readout-v1',status=status,checker_sha256=sha(Path(__file__)),run_manifest_sha256=sha(run/'manifest.json'),
        artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
