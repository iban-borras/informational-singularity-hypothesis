"""B6dc: exact twenty-inventory decomposition of the six saved reference means."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_undirected_bank_replication as previous
from v2.predictive_growth import inventory_peak_decomposition as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/inventory_peak_decomposition'
PACKAGE=previous.BASE/'readout_20261104/package_index.json'
PACKAGE_SHA='C3E7738E18706595E76AF40A135A90D28468F043512F07BF59DDFCAF0C47AE61'
REFERENCE=previous.BASE/'B22_B23_B24_new_8192_physical_20261104'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dc_Inventory_Peak_Decomposition_v0.1.md'
AUTH=ROOT/'msgs/20261105T1932_iban_to-ariadna_b6dc-delegated-go.md'
VALIDATION=BASE/'validation_20261105.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_inventory_peak_decomposition.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,saved_attempts=49152,new_attempts=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,study.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==4202,'Complete B6db package');b.begin('Verify complete inherited package',4202)
    for j,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(j,4202)
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');require(manifest['status']=='completed' and manifest['code']==previous.code(),'Frozen completed predecessor')
    saved=read(REFERENCE/'comparison.json');check=read(REFERENCE/'comparison_verification.json')
    require(saved['status']=='completed' and check['verdict']=='verified-bank-sensitivity-comparison','Verified marginal references')
    certificates=read(previous.source.REFERENCE/'equivalences.json');proof=read(previous.source.REFERENCE/'verification.json')
    require(proof['verdict']=='verified-structural-equivalence-quotients' and proof['polynomials_checked']==240,'Certified original bins')
    inventories=[i['id'] for i in certificates['inventories']];require(len(inventories)==len(set(inventories))==20,'Twenty ordered original inventories')
    originals={bank:{c['depth']:c['original_bins'] for c in certificates['cells'] if c['bank']==bank} for bank in study.BANKS}
    pilots={bank:{} for bank in study.BANKS}
    for bank in study.BANKS:
        for d in study.DEPTHS:
            if bank=='new':folder=REFERENCE;pilot,verified=f'B{d}_pilot.json',f'B{d}_verification.json'
            elif d=='23':folder=previous.previous.REFERENCE;pilot,verified='pilot.json','verification.json'
            else:folder=previous.REFERENCE;pilot,verified=f'B{d}_pilot.json',f'B{d}_verification.json'
            p=read(folder/pilot);v=read(folder/verified);row=saved['banks'][bank]['rows'][d]
            require(v['verdict']=='verified-undirected-redistributions' and not v['additional_uncertified_ids'],'Prior physical proof')
            require(p['inventory_ids']==inventories and p['seed']==row['seed'] and p['planned_attempts']==v['attempts_checked']==8192,'Bound same ordered source')
            require(v['bins_checked']==327680 and v['full_support']==row['full_support'],'Complete previous verification')
            pilots[bank][d]=p
    return pilots,originals,saved['banks']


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
    print(f'B6dc | twenty inventories / six saved reference lots / 49152 records\nOutput: {folder}\nGLOBAL 900 s / 4 GiB / 128 MiB, one worker. No new draws or physical recount.\nOriginal certificates and full-support attempts reused intact; exact mean anatomy, no median decomposition.\nNo resume/retry; partial output on interruption is incomplete.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        pilots,originals,reference=inputs(b);b.save('original_bins.json',originals)
        b.begin('Compute all inventory means and oriented contributions',6);result=study.build(pilots,originals,b.guard,b.progress);b.save('decomposition.json',result)
        b.begin('Independently reconstruct every bin ratio and global balance',1);check=study.verify(pilots,originals,reference,result,b.guard);b.save('verification.json',check);b.progress(1,1)
        require(check['records_checked']==49152 and check['saved_bins_checked']==1966080 and check['original_bins_checked']==240,'Full fixed domain verified')
        b.guard();require(code()==v['code'],'Frozen code intact');status='completed'
        b.save('summary.json',dict(status=status,verdict=check['verdict'],peak_supporters=result['peak_supporters'],common_peak_supporters=result['common_peak_supporters'],
            sign_comparison=result['sign_comparison'],elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_attempts=0,physical_recount_repeated=False,external_audit=False,inferential=False,causal=False))
        print('Completed: all twenty contributions and both oriented flanks verified for both banks.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,MemoryError) or 'ceiling' in str(e).lower() else 'stopped-invalid';failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase)
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='incomplete-decomposition',failure=failure));print(f'{status}: {e}. Preserve partial output; consult before extending the cap.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6dc-inventory-peak-decomposition-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nReadout before any dependent step; pause for informative findings under the delegated protocol.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
