"""B6dh: exact own-support marginals versus unchanged joint-support samples."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_donor_pair_core as previous
from v2.predictive_growth import exact_rectangle_marginals as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/exact_rectangle_marginals'
PACKAGE=previous.BASE/'readout_20261105/package_index.json'
PACKAGE_SHA='478292744E21D127CD6213D5090D6C6445BBAF1CF37299701BB5FB348002287A'
REFERENCE=previous.BASE/'B22_B23_B24_old_new_saved_20261105'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dh_Exact_Rectangle_Marginals_v0.1.md'
AUTH=previous.AUTH
VALIDATION=BASE/'validation_20261105.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_exact_rectangle_marginals.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,saved_attempts=49152,new_attempts=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,study.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==4346,'Complete B6dg package');b.begin('Verify inherited artifacts',4346)
    for j,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(j,4346)
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen B6dg')
    core=read(REFERENCE/'core.json');proof=read(REFERENCE/'verification.json')
    require(proof['verdict']=='verified-donor-pair-core' and proof['records_checked']==49152 and proof['core_bins_checked']==1966080,'Complete verified fixed lots')
    a=read(previous.REFERENCE/'alignment.json');require(a['alignable'] and len(a['inventory_ids'])==20 and len(a['models'])==6,'Aligned fixed models')
    common=[[p['quadratic'] for p in pair] for pair in a['models'][0]['polynomials']]
    require(all([[p['quadratic'] for p in pair] for pair in c['polynomials']]==common for c in a['models']),'Identical core maps')
    return a,core


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true',required=True);parser.add_argument('--root-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True);a=parser.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code/authority')
    require(v['auditor_verdict']=='APPROVE','Concrete B6dh approved')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior<900,'Prior compute charged')
    folder.mkdir(parents=True);b=Budget(folder);b.start-=prior;start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dh | exact marginal laws for 120 rectangles; 49152 saved assignments\nOutput: {folder}\nGLOBAL 900 s including {prior:.3f} s prior work; 4 GiB / 128 MiB / one worker.\nOwn-support and joint-support means are distinct. No new draws.\nNo resume/retry; partial output remains incomplete.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        aligned,core=inputs(b)
        b.begin('Exact row draws and same-lot marginal centres',6);result=study.build(aligned,core,b.guard,b.progress);b.save('marginals.json',result)
        b.begin('Verify independent column allocations and all balances',6);proof=study.verify(aligned,core,result,b.guard,b.progress);b.save('verification.json',proof)
        require(proof['records_checked']==49152 and proof['marginals_checked']==120,'Full fixed domain')
        b.guard();require(code()==v['code'],'Frozen code intact');status='completed'
        b.save('summary.json',dict(status=status,verdict=proof['verdict'],profiles=result['profiles'],strict_b23_peak=result['strict_b23_peak'],elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_attempts=0))
        print('Completed: all exact bin probabilities, support masses and conditioning/sampling balances verified.\nManifest: '+str(folder/'manifest.json')+'\nValidate interpretation before the next coherent continuation.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,MemoryError) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=f'{type(e).__name__}: {e}';print('STOP: '+failure,flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-exact-rectangle-marginals-v1',created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,status=status,failure=failure,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'},elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))


if __name__=='__main__':main()
