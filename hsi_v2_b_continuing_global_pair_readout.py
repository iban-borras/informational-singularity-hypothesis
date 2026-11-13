"""B6bi saved reproduction and independent literal positive-witness certificate."""
import json,time
from pathlib import Path
import hsi_v2_b_continuing_global_pair as runner
from v2.predictive_growth import continuing_global_pair as study

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
sha=runner.sha
def read(p):return json.loads(p.read_text(encoding='utf-8'))


def check(run,b,ck,source_path,old):
    s=read(run/'summary.json');ck(s['source_depth']==22 and s['historical_swaps']==s['new_P_calls']==s['new_H_calls']==0,'Unchanged execution scope')
    if s['status']!='completed':
        ck(s['verdict']=='unresolved' and (run/'error.json').is_file(),'Explicit incomplete outcome')
        return dict(status=s['status'],verdict='unresolved',treated_response_measured=False)
    control=read(run/'control.json');ck(control['pair']==old['pair'] and not control['executed'],'Exact preserved old control')
    p=read(run/'planning.json');c=read(run/'source_census.json');profile=read(run/'reference_profile.json')
    runner.previous.previous.profile_binding(c,profile)
    ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and s['original_query_graph_nodes']<=8000000,'Producer resources')
    ck(sha(source_path)==read(run/'source_binding.json')['sha256'],'Source identity')
    b.event('Replay frozen-pool filter and matching / same algorithm',0)
    g=runner.codec.decode(source_path.read_bytes(),128<<20,b.guard);b.graph=g
    filters=study.filter_pools(g,old,b.guard);ck(filters==read(run/'continuation_filters.json'),'Every frozen target classification reproduced')
    replay=study.search(g,old,filters,b.guard);ck(replay==p,'Every selection counter and first-witness decision reproduced')
    ck(s['eligible_unique']==sum(r['eligible'] for rows in filters.values() for r in rows) and
        s['frozen_unique_candidates']==sum(len(rows) for rows in filters.values()),'All frozen unique targets accounted')
    ck(s['verdict']==p['status'] and p['historical_swaps']==0 and not p['treated_outcomes_used'] and not p['global_nonexistence_claim'],'Feasibility scope')
    ck(p['literal_bytes']<=64<<20 and all(r['triples']<=250000 for r in p['strata']),'Search ceilings')
    pair=p['pair'];certificate=None
    if pair:
        ck(pair['rank']==s['rank'] and pair['A']==s['A'] and pair!=control['pair'],'Distinct second witness')
        pool=old['representative_pools'][str(pair['rank'])]
        for role in ('unique','redundant','donor'):ck(pair[role] in pool[role] and (run/(role+'.txt')).read_text(encoding='ascii')==pair['words'][role],'Frozen-pool membership and literal '+role)
        b.event('Original-source full paths and independent literal upper parser',0)
        certificate=study.certify(g,pair,c['T'],b.guard);ck(certificate==read(run/'certificate.json'),'All source-directed and literal certificate fields')
    else:ck(p['status']=='bounded-no-witness' and not (run/'certificate.json').exists(),'No invented continuation witness')
    return dict(status='verified-feasibility',verdict=p['status'],pair=pair,control=control,certificate=certificate,strata=p['strata'],
        filter_counts={k:dict(total=len(rows),eligible=sum(r['eligible'] for r in rows),reasons={reason:sum(r['reason']==reason for r in rows) for reason in sorted({r['reason'] for r in rows})}) for k,rows in filters.items()},
        selector_reproduced_same_algorithm=True,full_selector_independently_recomputed=False,independently_certified_positive_witness=bool(pair),
        global_nonexistence_claim=False,treated_response_measured=False)


def main():
    run=BASE/'B22_frozen_pools_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bi saved verifier | frozen-pool replay + literal witness check | no swap\n900s | 4GiB | 128MiB | one worker',flush=True)
    try:
        b.event('Frozen identities and unchanged B6bh control',0);m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status'],'Manifest status')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,record in m['inputs'].items():ck(Path(path).stat().st_size==record['bytes'] and sha(Path(path))==record['sha256'],'Input '+path)
        if s['status']=='completed':ck(read(run/'control.json')['certificate']==read(runner.OLD_RUN/'certificate.json'),'Preserved control certificate')
        a=check(run,b,ck,runner.SOURCE,read(runner.OLD_RUN/'planning.json'))
        ck(sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Output budget')
        b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-saved-replay-and-directed-certificate',checks=checks,external_review=False,
            full_selector_independently_recomputed=False,positive_witness_independently_certified=a.get('independently_certified_positive_witness',False)))
        status='completed';print(f'Verified {checks} checks; {a["verdict"]}. STOP: no intervention.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bi-readout-v1',status=status,checker_sha256=sha(Path(__file__)),
        run_manifest_sha256=sha(run/'manifest.json'),artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
