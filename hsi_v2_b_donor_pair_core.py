"""B6dg: common donor-donor observable, with selection/score change separated."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_coefficient_alignment as previous
from v2.predictive_growth import donor_pair_core as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/donor_pair_core'
PACKAGE=previous.BASE/'readout_20261105/package_index.json'
PACKAGE_SHA='6BFFBD28977F5D3370A421F3D449001DFF3A57BD8C9E3B983472F2D1737BAF2D'
REFERENCE=previous.BASE/'B22_B23_B24_old_new_saved_20261105'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dg_Donor_Pair_Core_v0.1.md'
AUTH=previous.AUTH
VALIDATION=BASE/'validation_20261105.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_donor_pair_core.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,saved_attempts=49152,new_attempts=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,study.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==4320,'Complete B6df package');b.begin('Verify inherited artifacts',4320)
    for j,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(j,4320)
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');require(manifest['status']=='completed' and manifest['code']==previous.code(),'Frozen B6df')
    alignment=read(REFERENCE/'alignment.json');proof=read(REFERENCE/'verification.json')
    require(alignment['alignable'] and proof['verdict']=='verified-coefficient-alignment' and proof['formal_bin_evaluations']==197040,'Shared map formally verified')
    saved=previous.inputs(b);pilots,reference=previous.previous.inputs(b)
    return saved,alignment,pilots,reference


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true',required=True);parser.add_argument('--root-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True);a=parser.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code/authority')
    require(v['auditor_verdict']=='APPROVE','Concrete B6dg approved')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior<900,'Prior compute charged')
    folder.mkdir(parents=True);b=Budget(folder);b.start-=prior;start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dg | donor-donor score on 49152 unchanged assignments / 6 lots\nOutput: {folder}\nGLOBAL 900 s including {prior:.3f} s prior tests/preflight; 4 GiB / 128 MiB / one worker.\nExplicit observable change, no physical intervention or new draws.\nNo resume/retry; partial output remains incomplete.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        saved,aligned,pilots,reference=inputs(b)
        b.begin('Recalculate donor-donor bins and all support losses',6);result=study.build(saved,aligned,pilots,b.guard,b.progress);b.save('core.json',result)
        b.begin('Verify raw-coordinate bins, nesting and score/selection balances',6);proof=study.verify(saved,aligned,pilots,result,b.guard,b.progress);b.save('verification.json',proof)
        require(proof['records_checked']==49152 and proof['saved_bins_checked']==proof['core_bins_checked']==1966080,'Full fixed domain')
        require(proof['zero_linear_controls']==['old:B22','new:B22','new:B23'],'Three exact controls')
        for bank in study.BANKS:require(result['profiles'][bank]['full']==reference['profiles'][bank]['joint'],'Unchanged full reference means')
        b.guard();require(code()==v['code'],'Frozen code intact');status='completed'
        b.save('summary.json',dict(status=status,verdict=proof['verdict'],profiles=result['profiles'],strict_b23_peak=result['strict_b23_peak'],support={k:dict(full=v['full_support'],core=v['core_support']) for k,v in result['cells'].items()},elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,changed_observable=True,physical_intervention=False,new_attempts=0))
        print('Completed: common donor-donor observable and exact score/selection decomposition verified.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,MemoryError) or 'ceiling' in str(e).lower() else 'stopped-invalid';failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase)
        b.save('error.json',failure);b.save('summary.json',dict(status=status,failure=failure));print(f'{status}: {e}. Preserve partial output, no automatic extension.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6dg-donor-pair-core-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,prior_compute_seconds=prior,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nValidate readout and route coherent next recommendation to auditor.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
