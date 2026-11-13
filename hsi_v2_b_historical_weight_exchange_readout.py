"""B6br separate exact whole-word permutation and saved profile/joint verification."""
import json,time,gc
from pathlib import Path
import hsi_v2_b_historical_weight_exchange as runner

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
study,sha=runner.study,runner.sha
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def check(run,b,ck):
    s=read(run/'summary.json')
    if s['status']!='completed':
        ck(s['verdict']=='unresolved' and (run/'error.json').exists(),'Partial outcome remains unresolved')
        return dict(status=s['status'],verdict='unresolved')
    ck(s['historical_interventions']==1 and s['words']==2 and s['engine_cases']==s['joint_cases']==4 and s['new_H_calls']==0,'One fixed exchange scope')
    ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30,'Producer ceilings')
    pair=read(run/'pair.json');census=read(run/'reference_census.json');old_joint=read(run/'reference_joint.json')
    prediction=read(run/'prediction.json');admission=read(run/'admission.json');layout=read(run/'layout.json')
    ck(prediction==study.vectors.prediction(pair,old_joint['cells']),'Frozen conditional prediction')
    raw=(run/'reference.bin').read_bytes();treated=(run/'treated.bin').read_bytes()
    b.event('Exact full-word permutation / separate integer arena',0)
    exact=study.independent(raw,treated,pair,layout,b.guard)
    g=study.codec.decode(raw,128<<20,b.guard);before=study.vectors.certify(g,pair,census['T'],b.guard)
    ck(before==read(run/'source_certificate.json'),'Original literal source certificate')
    del g;gc.collect();g=study.codec.decode(treated,128<<20,b.guard)
    relocated=study.relocate(g,pair,layout,census['T'],b.guard);ck(relocated==read(run/'treated_pair.json'),'Measured transported target identities')
    after=study.treated_certificate(g,relocated,census['T'],b.guard);ck(after==read(run/'treated_certificate.json'),'Treated literal complete stopping-parent certificate')
    del g;gc.collect();profiles={};joints={}
    for label in ('reference','treated'):
        b.event(label+' / saved complete profiles and joint assemblies',0)
        ck(sha(run/(label+'.bin'))==admission['word_sha256'][label],'Admitted exact payload '+label)
        gp=read(run/(label+'_Graph_profile.json'));rp=read(run/(label+'_Rope_profile.json'))
        study.whole.profiles.profile.verify(gp);study.whole.profiles.profile.verify(rp)
        ck(gp==rp and gp['fixed_point_certified'],'Complete Graph/Rope agreement '+label)
        ck(sum(row['L'] for row in gp['ranks'])==census['T'],'All matched groups remain finite '+label)
        up=read(run/(label+'_joint_upward.json'));down=read(run/(label+'_joint_tops.json'))
        ck(up['initial']==down['initial']==gp['initial'] and up['cells']==down['cells'],'Complete joint assembly agreement '+label)
        margins={}
        for row in up['cells']:
            total=margins.setdefault(row['rank'],[0,0,0])
            for i,key in enumerate(('L','W','Z')):total[i]+=row[key]
        ck([dict(rank=k,L=v[0],W=v[1],Z=v[2]) for k,v in sorted(margins.items())]==[{k:row[k] for k in ('rank','L','W','Z')} for row in gp['ranks']],'All measured joint/profile marginals '+label)
        if label=='reference':
            ck(gp==read(run/'reference_profile.json') and up['cells']==old_joint['cells'],'Frozen reference regressions')
            study.joint.bind(up['cells'],census,ck)
        profiles[label]=gp;joints[label]=up['cells']
    result=study.outcome(joints['reference'],joints['treated'],prediction,pair,before,after,profiles['reference'],profiles['treated'])
    ck(result==read(run/'comparison.json') and result['verdict']==s['verdict'],'Every measured result and verdict')
    ck(result['delta_sum_WR']==s['observed_delta_sum_WR'] and result['delta_sum_ZR']==s['observed_delta_sum_ZR'] and
       result['checks']['full_profiles_identical']==s['full_profiles_identical'],'Summary bound to measured output')
    return dict(status='verified-one-historical-gap-exchange',verdict=result['verdict'],comparison=result,independent_word=exact,
        literal_P_calls=before['literal_P_calls']+after['literal_P_calls'],historical_exchange_executed=True,
        checker_reruns_global_P=False,checker_reruns_joint_census=False,external_review=False)


def main():
    run=BASE/'B22_one_fixed_exchange_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6br checker | exact whole word + original/treated literal parents + saved full profiles/joints\n900s / 4GiB / 8M arena nodes / 128MiB / one worker; no new global P/H or selection.',flush=True)
    try:
        m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status'],'Manifest outcome')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,v in m['inputs'].items():ck(Path(path).stat().st_size==v['bytes'] and sha(Path(path))==v['sha256'],'Input '+path)
        if s['status']=='completed':
            ck(read(run/'pair.json')==read(runner.OLD_RUN/'planning.json')['pair'],'Fixed B6bq pair')
            ck(read(run/'prediction.json')==read(runner.OLD_RUN/'prediction.json'),'Fixed B6bq numerical predictions')
            ck(read(run/'source_certificate.json')==read(runner.OLD_RUN/'certificate.json'),'B6bq source certificate unchanged')
            for name in ('reference_profile.json','reference_joint.json','reference_census.json','source_binding.json'):
                ck(read(run/name)==read(runner.OLD_RUN/name),'Bound original reference '+name)
            ck((run/'reference.bin').read_bytes()==runner.SOURCE.read_bytes() and sha(runner.SOURCE)==runner.SOURCE_SHA,'Original source bytes unchanged')
        a=check(run,b,ck);ck(sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Output ceiling')
        b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-exact-word-literal-parents-saved-profiles-joints',checks=checks,
            external_review=False,checker_reruns_global_P=False,checker_reruns_joint_census=False));status='completed'
        print(f'Verified {checks} checks; {a["verdict"]}. STOP.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6br-readout-v1',status=status,checker_sha256=sha(Path(__file__)),run_manifest_sha256=sha(run/'manifest.json'),
        artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
