"""B6de: all single/pair support removals with matched score composition."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_support_conditioning as previous
from v2.predictive_growth import support_gate_relaxation as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/support_gate_relaxation'
PACKAGE=previous.BASE/'readout_20261105/package_index.json'
PACKAGE_SHA='602E5BB8B72D96427A350A5CE65DF8B5426D419D2068BC876613FAB670FE3DC6'
REFERENCE=previous.BASE/'B22_B23_B24_old_new_saved_20261105'
PLAN=ROOT/'docs/prereg/HSI_v2_B6de_Support_Gate_Relaxation_v0.1.md'
AUTH=ROOT/'msgs/20261105T2011_iban_to-ariadna_b6de-support-question-go.md'
VALIDATION=BASE/'validation_20261105.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_support_gate_relaxation.py',*previous.CODE]))
LIMITS=dict(previous.LIMITS,removal_sets_per_lot=210,maximum_removed=2)
Budget,sha,require=previous.Budget,previous.sha,study.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==4262,'Complete B6dd package');b.begin('Verify inherited artifacts',4262)
    for j,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(j,4262)
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');require(manifest['status']=='completed' and manifest['code']==previous.code(),'Frozen completed B6dd')
    reference=read(REFERENCE/'conditioning.json');proof=read(REFERENCE/'verification.json')
    require(proof['verdict']=='verified-support-conditioning' and proof['records_checked']==49152,'Complete prior diagnosis')
    pilots,joint=previous.inputs(b)
    b.begin('Reconstruct both predecessor support populations',1)
    previous.study.verify(pilots,joint,reference,b.guard);b.progress(1,1)
    return pilots,reference


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true',required=True);parser.add_argument('--root-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True);a=parser.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    require(v['auditor_verdict']=='APPROVE','Internal auditor approved concrete design/code')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior<900,'Preflight/tests included in aggregate 900 seconds')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes','workers')),'Inherited caps')
    folder.mkdir(parents=True);b=Budget(folder);b.start-=prior;run_start=time.monotonic();failure=None;status='stopped-invalid'
    print(f'B6de | 210 support removals x six saved lots / 49152 records\nOutput: {folder}\nGLOBAL 900 s including {prior:.3f} s prior tests/preflight, 4 GiB / 128 MiB / one worker.\nMatched retained-score populations, no new draws or physical recount.\nNo resume/retry; partial output is incomplete.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        pilots,reference=inputs(b)
        b.begin('Aggregate loss patterns and all single/pair removals',6)
        result=study.build(pilots,reference,b.guard,b.progress);b.save('relaxation.json',result)
        b.begin('Verify 1260 contrasts directly from saved rows',6)
        check=study.verify(pilots,reference,result,b.guard,b.progress);b.save('verification.json',check)
        require(check['records_checked']==49152 and check['saved_bins_checked']==1966080 and check['contrasts_checked']==1260,'Full fixed domain verified')
        b.guard();require(code()==v['code'],'Frozen code intact');status='completed'
        b.save('summary.json',dict(status=status,verdict=check['verdict'],peak_lost_after_selection=result['peak_lost_after_selection'],
            elapsed_seconds=time.monotonic()-run_start,aggregate_compute_seconds=time.monotonic()-b.start,
            sampled_peak_rss_bytes=b.peak,workers=1,new_attempts=0,physical_recount_repeated=False,external_audit=False,inferential=False,causal=False))
        print('Completed: all 1260 matched contrasts and all loss patterns verified. Interpretation remains retrospective.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,MemoryError) or 'ceiling' in str(e).lower() else 'stopped-invalid';failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase)
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='incomplete-support-relaxation',failure=failure));print(f'{status}: {e}. Preserve partial output; consult before extending caps.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6de-support-gate-relaxation-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,prior_compute_seconds=prior,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nValidate output and readout before any continuation.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
