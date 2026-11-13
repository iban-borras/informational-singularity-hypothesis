"""B6bh saved checks and independent directed witness validity; no selector replay."""
import json,time
from pathlib import Path

import hsi_v2_b_matched_global_pair as runner
from v2.predictive_growth import matched_global_pair_verify as verify
from v2.predictive_growth import reduction_profile_scales as codec

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
sha=runner.sha
def read(p):return json.loads(p.read_text(encoding='utf-8'))


def check(run,b,ck,source_path):
    s=read(run/'summary.json');ck(s['source_depth']==22 and s['historical_swaps']==s['new_P_calls']==s['new_H_calls']==0,'Unchanged execution scope')
    if s['status']!='completed':
        ck(s['verdict']=='unresolved' and (run/'error.json').is_file(),'Explicit incomplete outcome')
        return dict(status=s['status'],verdict='unresolved',response_measured=False)
    p=read(run/'planning.json');c=read(run/'source_census.json');profile=read(run/'reference_profile.json')
    runner.previous.profile_binding(c,profile);ck(s['verdict']==p['status'] and p['historical_swaps']==0 and not p['treated_outcomes_used'],'Saved feasibility outcome')
    ck(p['coverage']['global_nonexistence_claim'] is False and p['coverage']['complete_unique_or_donor_census'] is False,'Bounded coverage disclosed')
    ck(p['coordinate_work']<=8000000 and p['literal_bytes']<=64<<20 and len(p['redundant_parents'])<=4096,'Search ceilings')
    ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30,'Completed within resources')
    births={r['rank']:r['births'] for r in c['ranks']}
    for row in p['strata']:
        k=row['rank'];pool=p['representative_pools'][str(k)]
        ck(row['redundant_parents']==sum(x['rank']==k+1 for x in p['redundant_parents'])==births.get(k+1,0),'Complete rare-parent counts')
        ck(row['redundant_targets']==len(pool['redundant']) and row['unique_representatives']==len(pool['unique'])<=2048 and row['donor_representatives']==len(pool['donor'])<=2048 and row['triples']<=250000,'Recorded pool sizes and trials')
        for role in ('unique','redundant','donor'):
            positions=[r['start'] for r in pool[role]];ck(positions==sorted(set(positions)),'Unique source-ordered representative positions')
    pair=p['pair'];certificate=None
    if pair:
        ck(p['status']=='admitted' and pair['rank']==s['rank'] and pair['A']==s['A'],'Admitted witness summary')
        pool=p['representative_pools'][str(pair['rank'])]
        for role in ('unique','redundant','donor'):ck(pair[role] in pool[role] and (run/(role+'.txt')).read_text(encoding='ascii')==pair['words'][role],'Witness from recorded pool '+role)
        binding=read(run/'source_binding.json');ck(sha(source_path)==binding['sha256'],'Original source payload identity')
        b.event('Independent balance/height/literal certificate on original B22',0)
        g=codec.decode(source_path.read_bytes(),128<<20,b.guard);b.graph=g
        certificate=verify.certify(g,pair,c['T'],b.guard);ck(certificate==read(run/'certificate.json'),'Every directed certificate query recomputed')
    else:ck(p['status']=='bounded-no-witness' and not (run/'certificate.json').exists(),'No invented witness or response')
    return dict(status='verified-feasibility',verdict=p['status'],pair=pair,certificate=certificate,strata=p['strata'],coverage=p['coverage'],
        independently_certified_positive_witness=bool(pair),full_selector_independently_recomputed=False,treated_response_measured=False)


def main():
    run=BASE/'B22_directed_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bh saved/source-directed verifier | B22 only, no search rerun or swap\n900s | 4GiB | 128MiB | one worker',flush=True)
    try:
        b.event('Frozen source/code/artifact identities',0);m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status'],'Manifest status')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,record in m['inputs'].items():ck(Path(path).stat().st_size==record['bytes'] and sha(Path(path))==record['sha256'],'Input '+path)
        a=check(run,b,ck,runner.SOURCE);ck(sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Output budget')
        b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-saved-and-directed-certificate',checks=checks,external_review=False,
            full_selector_independently_recomputed=False,positive_witness_independently_certified=a.get('independently_certified_positive_witness',False)))
        status='completed';print(f'Verified {checks} checks; {a["verdict"]}. STOP: no historical intervention.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bh-readout-v1',status=status,checker_sha256=sha(Path(__file__)),
        run_manifest_sha256=sha(run/'manifest.json'),artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
