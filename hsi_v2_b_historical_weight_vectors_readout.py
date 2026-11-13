"""B6bq saved-pool reconciliation and original-source positive-witness certification."""
from pathlib import Path
import json,time
import hsi_v2_b_historical_weight_vectors as runner

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=runner.sha


def check(run,b,raw,ck):
    saved=read(run/'saved_pools.json');p=read(run/'planning.json');c=read(run/'reference_census.json');j=read(run/'reference_joint.json')
    candidates=runner.study.pool(saved);ck(p['candidates']==candidates,'Complete deduplicated saved candidate inventory')
    records=p['records'];coverage=p['coverage'];ck(len(records)==coverage['processed'] and coverage['total_saved_candidates']==len(candidates) and
        coverage['remaining']==len(candidates)-len(records),'Explicit stopped search coverage')
    for i,row in enumerate(records):ck(row['candidate_index']==i and row['source']==candidates[i],'Source-ordered processed prefix')
    ck(not coverage['global_nonexistence_claim'] and not coverage['complete_historical_census'],'Bounded pool is not population coverage')
    ck(p['literal_search_bytes']<=64<<20 and p['directed_queries']<=250000 and all(v<=250000 for v in coverage['trials_by_rank'].values()),'Search ceilings')
    g=runner.legacy.codec.decode(raw,128<<20,b.guard);b.graph=g;s=g.summaries[g.root]
    ck(c['initial']==j['initial']==dict(chars=s.chars,bits=s.bits,ones=s.ones),'Same source counts')
    runner.study.joint.bind(j['cells'],c,ck)
    certificate=None;prediction=None
    if p['pair']:
        pair=p['pair'];ck(p['status']=='prepared-not-executed','Unexecuted feasible pair')
        for role in ('left','right'):
            ck(pair[role] in records and pair[role]['features']['eligible'] and pair[role]['context']['eligible'],'Selected original eligible record')
            ck((run/(role+'.txt')).read_text(encoding='ascii')==pair['words'][role],'Saved exact target word')
        certificate=runner.study.certify(g,pair,c['T'],b.guard)
        ck(certificate==read(run/'certificate.json'),'Every directed query and independent literal certificate')
        prediction=runner.study.prediction(pair,j['cells']);ck(prediction==read(run/'prediction.json'),'Exact conditional prediction and denominator')
        a,z=(certificate['sides'][k] for k in ('left','right'));fa,fz=a['features'],z['features']
        ck(fa['W']==fa['children']+fa['direct_bits'] and fz['W']==fz['children']+fz['direct_bits'] and
           fa['Z']==fa['child_ones']+fa['direct_ones'] and fz['Z']==fz['child_ones']+fz['direct_ones'],'Own operand and lost-one accounting')
        before=fa['W']*a['reach']+fz['W']*z['reach'];after=fz['W']*a['reach']+fa['W']*z['reach']
        ck(after-before==prediction['delta_sum_WR']!=0,'Nonzero predicted weight/reach reassignment, no execution')
        ck(all(len(side['blocks'])==side['features']['children']+1 for side in certificate['sides'].values()),'All ordered gaps including empty slots')
        ck(not prediction['historical_swap_executed'] and certificate['historical_swaps']==0,'No fabricated treatment response')
    else:
        ck(p['status'] in ('bounded-no-witness','pair-trial-cap') and not (run/'certificate.json').exists() and not (run/'prediction.json').exists(),'No invented pair or response')
    return dict(verdict=p['status'],pair=p['pair'],certificate=certificate,prediction=prediction,coverage=coverage,
        positive_witness_independently_certified=bool(p['pair']),full_selector_independently_recomputed=False,
        historical_swap_executed=False,global_nonexistence_claim=False)


def main():
    run=BASE/'B22_saved_candidates_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bq verifier | saved B22 pools and original global context; no swap\n900s / 4GiB / 128MiB / one worker; bounded literal P certificates only.',flush=True)
    try:
        m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status']=='completed','Complete producer')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,v in m['inputs'].items():ck(Path(path).stat().st_size==v['bytes'] and sha(Path(path))==v['sha256'],'Input '+path)
        ck(read(run/'saved_pools.json')==read(runner.OLD_RUN/'planning.json'),'Frozen candidate pools')
        ck(read(run/'reference_census.json')==read(runner.OLD_RUN/'source_census.json') and read(run/'reference_joint.json')==read(runner.JOINT),'Original source census and joint totals')
        ck(read(run/'reference_profile.json')==read(runner.OLD_RUN/'reference_profile.json'),'Original complete profile')
        binding=read(run/'source_binding.json');ck(binding==read(runner.OLD_RUN/'source_binding.json') and sha(runner.SOURCE)==binding['sha256']==runner.SOURCE_SHA,'Source identity')
        a=check(run,b,runner.SOURCE.read_bytes(),ck)
        ck(s['source_depth']==22 and s['historical_swaps']==s['global_P_calls']==s['new_H_calls']==0 and s['verdict']==a['verdict'],'Feasibility-only scope')
        ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and sum(p.stat().st_size for p in run.iterdir() if p.is_file())<=128<<20,'Producer ceilings')
        b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-saved-pools-and-directed-feasibility',checks=checks,external_review=False,
            positive_witness_independently_certified=a['positive_witness_independently_certified'],full_selector_independently_recomputed=False));status='completed'
        print(f'Verified {checks} checks; {a["verdict"]}. STOP: no historical swap.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bq-readout-v1',status=status,run_manifest_sha256=sha(run/'manifest.json'),checker_sha256=sha(Path(__file__)),
        artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':main()
