"""B6dl: six prefixed copy2 pilots, 512 physical permutations each."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_copy2_undirected_pilot as previous
from v2.predictive_growth import copy2_undirected_pilot as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/copy2_pilot_replication'
PACKAGE=previous.BASE/'readout_20261105/package_index.json'
PACKAGE_SHA='2ECAECCBA108411ABC41320EFE9296CC86558DC6D984E37B96C0E081AA2FCA63'
REFERENCE=previous.BASE/'B22_B23_B24_copy2_512_20261105'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dl_Copy2_Pilot_Replication_v0.1.md'
AUTH=previous.AUTH
VALIDATION=BASE/'validation_20261105.json'
CODE=list(dict.fromkeys([Path(__file__),*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,attempts_per_cell=512,total_attempts=3072,seeds={f'{bank}:{d}':202611050000+offset+int(d) for bank,offset in (('old',900),('new',1000)) for d in ('22','23','24')},new_source_queries=0,new_group_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,study.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify frozen B6dk package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['failure'] is None and m['code']==previous.code(),'Frozen completed first pilot')
    first=read(REFERENCE/'comparison.json');proof=read(REFERENCE/'comparison_verification.json');summary=read(REFERENCE/'summary.json')
    require(set(first)==set(proof)=={'old','new'} and summary['verdict']=='verified-six-copy2-physical-pilots' and summary['attempts']==3072,'Complete first six-cell pilot')
    for bank in ('old','new'):
        require(proof[bank]['verdict']=='verified-three-depth-marginal-comparison' and proof[bank]['records_checked']==1536 and proof[bank]['saved_bins_checked']==61440,'Verified first profile')
    require(set(LIMITS['seeds'].values()).isdisjoint(previous.LIMITS['seeds'].values()),'Disjoint fixed seed sets')
    cells=previous.inputs(b)
    for c in cells:
        r=first[c['bank']]['rows'][c['depth']]
        require(r['original']==str(c['original']) and r['attempts']==512,'Same original and equal fixed sample size')
    return cells,first


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH) and v['auditor_verdict']=='APPROVE','Validated approved code and authority')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior<900,'Prior charged')
    folder.mkdir(parents=True);b=Budget(folder);b.start-=prior;start=time.monotonic();status='stopped-invalid';failure=None;completed=[]
    print(f'B6dl | six Q2/copy2 pilots, 512 fixed attempts each\nOutput: {folder}\nGLOBAL 900 s including {prior:.3f} s prior;4 GiB/128 MiB/one worker.\nEvery physical assignment recounted; all losses, repetitions and ties retained.\nNo retry/resume/top-up. Separate references, not joint historical trajectories.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        cells,first=inputs(b);b.save('first_comparison.json',first);pilots={bank:{} for bank in ('old','new')};checks={};comparisons={};comparison_checks={}
        for c in cells:
            bank,d=c['bank'],c['depth'];label=f'{bank}:B{d}';key=f'{bank}:{d}';count=LIMITS['attempts_per_cell'];target=next(x['original'] for x in cells if x['bank']==bank and x['depth']=='24')
            result,proof=study.run(c['data'],c['certificate'],count,LIMITS['seeds'][key],c['original'],target,b.guard,b.progress,lambda name:b.begin(label+' '+name,count))
            require(proof['attempts_checked']==512 and proof['bins_checked']==20480,'Complete physical cell')
            b.save(f'{bank}_B{d}_pilot.json',result);b.save(f'{bank}_B{d}_verification.json',proof)
            pilots[bank][d]=result;checks[key]=proof;completed.append(key)
            print(f"{label} verified: {result['summary']['full_support']}/512 full support",flush=True)
        b.begin('Verify separate center profiles from all saved bins',2)
        for i,bank in enumerate(('old','new'),1):
            comparisons[bank]=study.comparison.build(pilots[bank]);comparison_checks[bank]=study.comparison.verify(pilots[bank],comparisons[bank]);b.progress(i,2)
        require(sum(x['records_checked'] for x in comparison_checks.values())==3072 and sum(x['saved_bins_checked'] for x in comparison_checks.values())==122880,'Complete comparison domain')
        b.save('comparison.json',comparisons);b.save('comparison_verification.json',comparison_checks)
        require(code()==v['code'],'Frozen code after run');b.guard();status='completed'
        b.save('summary.json',dict(status=status,verdict='verified-second-six-copy2-physical-pilots',completed_cells=completed,first_pilot_reused=True,pooled_with_first=False,attempts=3072,physical_bins_checked=122880,full_support={k:checks[k]['full_support'] for k in checks},b23_strict_peak={k:x['b23_strict_peak'] for k,x in comparisons.items()},new_group_certificates=0,pooled=False,inferential=False,joint_peak_probability=None,elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1))
        print('Completed: six physical pilots verified. Validate descriptive readout; no automatic extra draws.\nManifest: '+str(folder/'manifest.json'),flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.engine.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid';failure=f'{type(e).__name__}: {e}'
        print('STOP: '+failure+'; partial output incomplete, no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-copy2-pilot-replication-v1',created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,status=status,failure=failure,completed_cells=completed,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'},elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))


if __name__=='__main__':main()
