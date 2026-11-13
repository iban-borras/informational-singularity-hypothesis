"""B6dd: own-support and joint-support means on six unchanged saved lots."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_inventory_peak_decomposition as previous
from v2.predictive_growth import support_conditioning as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/support_conditioning'
PACKAGE=previous.BASE/'readout_20261105/package_index.json'
PACKAGE_SHA='35EA84BAE32906E23006FD39EB47845F1CBD46EB71F7FC1A957E08F8375F4C51'
REFERENCE=previous.BASE/'B22_B23_B24_old_new_saved_20261105'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dd_Support_Conditioning_v0.1.md'
AUTH=ROOT/'msgs/20261105T1911_iban_to-ariadna_bounded-research-autonomy.md'
VALIDATION=BASE/'validation_20261105.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_support_conditioning.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,saved_attempts=49152,new_attempts=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,study.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==4236,'Complete B6dc package');b.begin('Verify complete inherited package',4236)
    for j,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(j,4236)
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');require(manifest['status']=='completed' and manifest['code']==previous.code(),'Frozen completed B6dc')
    joint=read(REFERENCE/'decomposition.json');proof=read(REFERENCE/'verification.json')
    require(joint['status']=='completed' and proof['verdict']=='verified-inventory-peak-decomposition' and proof['records_checked']==49152,'Complete verified joint decomposition')
    pilots,_,_=previous.inputs(b)
    require(joint['inventory_ids']==pilots['old']['22']['inventory_ids'] and len(joint['inventory_ids'])==20,'Same twenty inventories')
    return pilots,joint


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true',required=True);parser.add_argument('--root-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True);a=parser.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated exact code and delegated authority')
    require(v['auditor_verdict']=='APPROVE','Internal auditor approved this design/code')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes','workers')),'Same inherited aggregate guards')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6dd | own support versus joint support / six saved lots / 49152 records\nOutput: {folder}\nGLOBAL 900 s / 4 GiB / 128 MiB, one worker. No new draws or physical recount.\nSame physical attempts; auxiliary own-support reference is not S on incomplete attempts.\nNo resume/retry; partial output on interruption is incomplete.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        pilots,joint=inputs(b)
        b.begin('Compute own-support reference and joint-support adjustment',6);result=study.build(pilots,joint,b.guard,b.progress);b.save('conditioning.json',result)
        b.begin('Independently reconstruct every bin ratio and global balance',1);check=study.verify(pilots,joint,result,b.guard);b.save('verification.json',check);b.progress(1,1)
        require(check['records_checked']==49152 and check['saved_bins_checked']==1966080,'Full fixed domain verified')
        b.guard();require(code()==v['code'],'Frozen code intact');status='completed'
        b.save('summary.json',dict(status=status,verdict=check['verdict'],profiles=result['profiles'],strict_b23_peak=result['strict_b23_peak'],
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_attempts=0,physical_recount_repeated=False,external_audit=False,inferential=False,causal=False))
        print('Completed: both support populations and M = Q + D verified for all inventories and flanks.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,MemoryError) or 'ceiling' in str(e).lower() else 'stopped-invalid';failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase)
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='incomplete-conditioning-diagnostic',failure=failure));print(f'{status}: {e}. Preserve partial output; consult before extending the cap.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6dd-support-conditioning-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nReadout before any dependent step; pause for informative findings under the delegated protocol.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
