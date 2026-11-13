"""B6bk separate range-sum verification of every saved structural reach cell."""
import json,time
from pathlib import Path
import hsi_v2_b_propagation_distributions as runner
from v2.predictive_growth import propagation_distributions as study

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
sha=runner.sha
def read(p):return json.loads(p.read_text(encoding='utf-8'))


def check(run,b,ck):
    s=read(run/'summary.json')
    if s['status']!='completed':ck((run/'error.json').exists(),'Unresolved stop');return dict(status=s['status'])
    ck(s['source_depths']==[22,23,24] and s['historical_payloads_decoded']==s['new_P_calls']==s['new_H_calls']==s['historical_interventions']==0,'Fixed saved-only scope')
    inputs=read(run/'inputs.json');data=read(run/'distributions.json')
    for d,c in inputs['censuses'].items():
        b.event('B'+d+' / independent endpoint and range-count formulas',0);record=data['depths'][d]
        for name,allowed in (('full',study.STOPS),('intrinsic',study.INTERNAL),('boundary',study.STOPS[3:])):
            study.verify_distribution([r for r in c['histogram'] if r['termination'] in allowed],record[name],ck)
        ck(record['full']['targets']==c['T']-c['ranks'][0]['L']==s['targets'][d],'All eligible finite groups')
        ck(record['full']['positive']==sum(r['continuing_edges'] for r in c['ranks'][1:]),'Outgoing edges above rank1')
        ck(record['boundary_target_fraction']==study.ratio(record['boundary']['targets'],record['full']['targets']),'Context-limited target fraction')
        ck(record['weight_marginals']==study.weights(c['ranks']),'Separate rank weight marginals reproduced')
    for key,c in inputs['copies'].items():
        b.event(key+' / protected intrinsic copy remainder only',0);left,right=key.split('_');record=data['transitions'][key]
        hist=[dict(bottom=r['bottom'],top=r['top'],termination=r['termination'],chains=r['remainder']) for r in c['intrinsic_chains'] if r['remainder']]
        study.verify_distribution(hist,record['intrinsic_remainder'],ck)
        ck(all(r['termination'] in study.INTERNAL and r['chains']>=0 for r in hist),'Boundary excluded from protected remainder')
        a=data['depths'][left]['intrinsic'];z=data['depths'][right]['intrinsic'];rest=record['intrinsic_remainder']
        ck(z['targets']==2*a['targets']+rest['targets'],'Exact copied target denominator')
        ck(record['intrinsic_remainder_vs_predecessor_TV']==study.tv(rest,a),'Remainder comparison with own denominators')
        ck(record['all_finite_weight_remainder']==study.weights([dict(rank=r['rank'],**{k:r['remainder'][k] for k in ('L','W','Z')}) for r in c['rows']]),'Whole finite weight remainder marginal')
        ck(record['predecessor_boundary_targets_not_subtracted']==data['depths'][left]['boundary']['targets'] and not record['all_finite_reach_remainder_identified'] and
            record['weight_and_intrinsic_reach_domains_differ'] and not record['remainder_is_independent_information'],'Copy and domain limitations explicit')
    # Production transformation is also reproduced; independent cell formulas above remain separate evidence.
    ck(data==study.analyze(inputs['censuses'],inputs['copies'],b.guard),'Complete output arithmetic reproduction')
    ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30,'Producer resources')
    return dict(**data,independent_saved_reach_formulas_verified=True,historical_census_independently_recomputed=False,weight_marginals_reproduced_same_formula=True)


def main():
    run=BASE/'saved_B22_B24_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bk saved verifier | independent range formulas, no historical source decoding',flush=True)
    try:
        m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status'],'Manifest outcome')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,r in m['inputs'].items():ck(Path(path).stat().st_size==r['bytes'] and sha(Path(path))==r['sha256'],'Input '+path)
        if s['status']=='completed':
            old=read(runner.OLD_ANALYSIS);ck(read(run/'inputs.json')=={k:old[k] for k in ('censuses','copies')},'Unmodified historical inputs')
        a=check(run,b,ck);ck(sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Output ceiling')
        b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-saved-reach-and-marginals',checks=checks,external_review=False,new_historical_census=False));status='completed'
        print(f'Verified {checks} checks. STOP.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bk-readout-v1',status=status,run_manifest_sha256=sha(run/'manifest.json'),checker_sha256=sha(Path(__file__)),
        artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
