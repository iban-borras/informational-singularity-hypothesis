"""B6bg saved integrity/rank/copy reconciliation; not a second global chain census."""
from collections import Counter
import json
from pathlib import Path
import time

import hsi_v2_b_reduction_profile as infra
import hsi_v2_b_rank_redundancy_readout as old

ROOT,REPO=infra.ROOT,infra.REPO
BASE=REPO/'results/hsi_v2/compressed_chains'
STOPS=('subordinate','tied_maximum','blocked_parent','unmatched_open_boundary','top_level_boundary')
read,sha=old.read,old.sha


def check_census(c,p,ck):
    h=c['histogram'];keys=[(r['bottom'],r['top'],r['termination']) for r in h]
    ck(keys==sorted(set(keys)) and all(1<=r['bottom']<=r['top']<=64 and type(r['chains']) is int and r['chains']>0 and r['termination'] in STOPS for r in h),'Complete positive unique chain strata')
    ranks=Counter();edges=Counter();births=Counter();tops=Counter();lengths=Counter()
    for r in h:
        a,z,w=r['bottom'],r['top'],r['chains'];births[a]+=w;tops[z]+=w;lengths[z-a]+=w
        for k in range(a,z+1):ranks[k]+=w
        for k in range(a,z):edges[k]+=w
    ck(c['T']==sum(ranks.values()) and c['E']==sum(edges.values()) and c['C']==sum(births.values())==sum(tops.values()) and c['T']==c['E']+c['C'],'Whole path partition')
    ck(c['max_rank']==max(ranks,default=0) and [r['rank'] for r in c['ranks']]==list(range(1,c['max_rank']+1)),'Full rank domain')
    for r in c['ranks']:
        k=r['rank'];ck((r['L'],r['continuing_edges'],r['births'],r['tops'])==(ranks[k],edges[k],births[k],tops[k]) and
            ranks[k]==edges[k]+tops[k] and ranks[k+1]==edges[k]+births[k+1],'Every reconstructed rank/edge/birth/top')
    expected=[dict(kind=s,chains=sum(r['chains'] for r in h if r['termination']==s),groups=sum((r['top']-r['bottom']+1)*r['chains'] for r in h if r['termination']==s)) for s in STOPS]
    ck(c['terminations']==expected and c['lengths']==[dict(edges=k,chains=v,groups=(k+1)*v) for k,v in sorted(lengths.items())],'All stop and length marginals')
    syntax=c['syntax'];ck(syntax['matched_groups']==syntax['blocked_groups']+c['T'] and
        c['initial']['chars']-c['initial']['bits']==2*syntax['matched_groups']+syntax['unmatched_open']+syntax['unmatched_close'] and
        c['source_delta']==syntax['unmatched_open']-syntax['unmatched_close'] and c['source_low']==-syntax['unmatched_close'],'Full syntax accounting')
    ck(p['status']=='complete' and p['fixed_point_certified'] and p['tail']=='zero-certified' and p['last_reducing_rank']==c['max_rank'] and
        c['initial']==p['initial'] and c['terminal']==p['terminal'] and
        [{k:r[k] for k in ('rank','L','W','Z')} for r in c['ranks']]==[{k:r[k] for k in ('rank','L','W','Z')} for r in p['ranks']],
        'Independent prior Graph/Rope complete profile binding')
    n=c['cost'];ck(all(n[k]<=8000000 for k in ('source_nodes','forest_nodes','boundary_nodes','boundary_pop_cache','boundary_pairings','peak_live_contexts')) and
        n['sampled_case_peak_rss_bytes']<=4<<30 and n['payload_bytes']<=128<<20,'Compressed cost ceilings')


def check_copies(before,after,saved,ck):
    fields=('L','W','Z','continuing_edges','births');a={r['rank']:r for r in before['ranks']};b={r['rank']:r for r in after['ranks']};rows=[]
    for k in range(1,max(before['max_rank'],after['max_rank'])+1):
        inherited={f:2*a.get(k,{}).get(f,0) for f in fields};total={f:b.get(k,{}).get(f,0) for f in fields};rest={f:total[f]-inherited[f] for f in fields}
        ck(all(v>=0 for v in rest.values()),'Nonnegative copied finite events, edges and births');rows.append(dict(rank=k,inherited=inherited,total=total,remainder=rest))
    a={(r['bottom'],r['top'],r['termination']):r['chains'] for r in before['histogram'] if r['termination'] in STOPS[:3]}
    b={(r['bottom'],r['top'],r['termination']):r['chains'] for r in after['histogram'] if r['termination'] in STOPS[:3]};chains=[]
    for low,high,stop in sorted(a.keys()|b.keys()):
        inherited=2*a.get((low,high,stop),0);total=b.get((low,high,stop),0);ck(total>=inherited,'Protected intrinsic path stratum')
        chains.append(dict(bottom=low,top=high,termination=stop,inherited=inherited,total=total,remainder=total-inherited))
    expected=dict(rows=rows,intrinsic_chains=chains,chain_births=dict(inherited=2*before['C'],total=after['C'],remainder=after['C']-2*before['C']),
        predecessor_boundary_histogram=[r for r in before['histogram'] if r['termination'] not in STOPS[:3]],
        full_chain_histogram_subtracted=False,boundary_extension_lineage='unresolved-not-traced',remainder_is_independent_information=False)
    ck(saved==expected,'Complete copy accounting, boundary exclusion and claim scope')


def check_run(run,ck):
    s=read(run/'summary.json');depths=s['verified_depths'];ck(depths in ([],[22],[22,23],[22,23,24]),'Sequential completed prefix')
    profiles=read(run/'reference_profiles.json');bindings=read(run/'source_bindings.json');copies=read(run/'copy_bindings.json');data={};transitions={}
    for d in depths:
        c=read(run/f'B{d}_census.json');check_census(c,profiles[str(d)],ck);completion=read(run/f'completed_B{d}.json')
        ck(completion['census_sha256']==sha(run/f'B{d}_census.json') and completion['source_sha256']==bindings[str(d)]['sha256'] and
            completion['historical_new_chain_histogram_independently_recomputed'] is False,'Explicit validation scope')
        source=bindings[str(d)]['summary'];ck(c['initial']=={k:source[k] for k in ('chars','bits','ones')} and
            (c['source_delta'],c['source_low'])==(source['delta'],source['low']),'Full source summary')
        if d>22:
            cert=copies[str(d)];n=data[d-1]['initial']['chars'];ck(cert['source_sha256']==bindings[str(d)]['sha256'] and
                cert['predecessor_sha256']==bindings[str(d-1)]['sha256'] and cert['copies_count']==2 and cert['predecessor_chars']==n and
                [(r['start'],r['stop']) for r in cert['copies']]==[(0,n),(n+2,2*n+2)] and all(r['method']=='byte-identical' and
                r['slice_sha256']==cert['predecessor_sha256'] for r in cert['copies']),'Reused exact copy certificates')
            key=f'{d-1}_{d}';transitions[key]=read(run/f'copies_{key}.json');check_copies(data[d-1],c,transitions[key],ck)
        data[d]=c
    if (run/'local_agreement.json').exists():
        oldc=read(REPO/'results/hsi_v2/maximum_chains/fixed_crop_20261101/census.json');local=read(run/'local_regression_census.json')
        hist=Counter((r['bottom_rank'],r['top_rank'],r['termination']) for r in oldc['paths'])
        ck(local['histogram']==[dict(bottom=a,top=z,termination=k,chains=w) for (a,z,k),w in sorted(hist.items())],'Complete saved literal local regression')
        p=read(REPO/'results/hsi_v2/profile_intensity/central_1MiB_20261101/reference_Graph_profile.json');check_census(local,p,ck)
    if s['status']=='completed':ck(depths==[22,23,24] and read(run/'copy_comparison.json')==transitions,'Full three-depth completion')
    else:ck(s['unresolved_depths']==[d for d in (22,23,24) if d not in depths] and (run/'error.json').is_file(),'Partial outcome and preserved error')
    return dict(status=s['status'],verified_depths=depths,censuses={str(k):v for k,v in data.items()},copies=transitions,
        new_global_chain_histograms_from_one_algorithm=True,global_LWZ_bound_to_prior_both_engines=True,boundary_extension_lineage='unresolved-not-traced')


def main():
    run=BASE/'B22_B24_feasibility_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=infra.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1
        if checks%1024==0:b.guard()
    print('B6bg saved arithmetic/integrity checker | no second global census\n900s | 4GiB | 128MiB | one worker',flush=True)
    try:
        b.event('Frozen identities and explicit completed/partial outcome',0);m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status'],'Manifest outcome')
        for name,h in m['code'].items():ck(sha(ROOT/name)==h,'Code '+name)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for name,v in m['inputs'].items():ck(Path(name).stat().st_size==v['bytes'] and sha(Path(name))==v['sha256'],'Input '+name)
        a=check_run(run,ck);ck(s['workers']==1 and s['new_P_calls']==s['new_H_calls']==0 and
            sum(p.stat().st_size for p in run.iterdir() if p.is_file())<=128<<20,'Execution and output scope')
        if s['status']=='completed':ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30,'Completed within bounds')
        b.guard();b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-saved-accounting',checks=checks,external_review=False,
            historical_new_histograms_independently_recomputed=False,prior_full_LWZ_and_fixed_local_literal_regression=True));status='completed'
        print(f'Verified {checks} saved checks; outcome {s["status"]}; depths {s["verified_depths"]}.\nSTOP: no automatic continuation.',flush=True)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:
        b.save('manifest.json',dict(schema='b6bg-saved-readout-v1',status=status,checker_sha256=sha(Path(__file__)),
            run_manifest_sha256=sha(run/'manifest.json'),artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':main()
