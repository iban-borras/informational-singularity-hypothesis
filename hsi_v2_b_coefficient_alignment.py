"""B6df: align six certified quotient formulas before crossing margins."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_support_gate_relaxation as previous
from v2.predictive_growth import coefficient_alignment as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/coefficient_alignment'
PACKAGE=previous.BASE/'readout_20261105/package_index.json'
PACKAGE_SHA='B119E6CF0A23BE79129CA920D545ED932AA35CCB49E160ED3350AD22E26DC51F'
REFERENCE=REPO/'results/hsi_v2/structural_equivalence/B22_B23_B24_copy1_equivalence_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6df_Coefficient_Alignment_v0.1.md'
AUTH=ROOT/'msgs/20261105T2051_iban_to-ariadna_single-continuation-autonomy.md'
VALIDATION=BASE/'validation_20261105.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_coefficient_alignment.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cells=6,classes=5,contents=8,formal_bin_evaluations=197040,new_attempts=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,study.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==4293,'Complete B6de package');b.begin('Verify inherited identities',4293)
    for j,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(j,4293)
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(previous.BASE/'B22_B23_B24_old_new_saved_20261105/manifest.json')
    require(manifest['status']=='completed' and manifest['code']==previous.code(),'Frozen B6de predecessor')
    source_manifest=read(REFERENCE/'manifest.json');require(source_manifest['status']=='completed','Completed B6cn')
    for name,h in source_manifest['code'].items():require(sha(ROOT/name)==h,'Certified source code')
    saved=read(REFERENCE/'equivalences.json');proof=read(REFERENCE/'verification.json')
    require(saved['status']=='completed' and proof['verdict']=='verified-structural-equivalence-quotients' and proof['polynomials_checked']==240,'Six physically certified quotients')
    require([(c['bank'],c['depth']) for c in saved['cells']]==[(bank,d) for bank in ('old','new') for d in ('22','23','24')],'Fixed complete six-cell order')
    require(len(saved['inventories'])==20 and all(len(c['classes'])==5 and len(c['contents'])==8 for c in saved['cells']),'Fixed 5x8 /20 domain')
    return saved


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true',required=True);parser.add_argument('--root-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True);a=parser.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and amended authority')
    require(v['auditor_verdict']=='APPROVE','Internal approval of this coherent continuation')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior<900,'Prior cost included')
    folder.mkdir(parents=True);b=Budget(folder);b.start-=prior;start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6df | 6 certified models / 40 bins / 15 source pairs\nOutput: {folder}\nGLOBAL 900s including {prior:.3f}s prior tests/probe;4GiB/128MiB/one worker.\nFormal polynomial basis is NOT a physical intervention. No new draws, source reads or recounts.\nNo resume/retry; partial output remains incomplete.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        saved=inputs(b);b.begin('Align exact labels and canonical coefficients',1);r=study.build(saved,b.guard);b.save('alignment.json',r);b.progress(1,1)
        b.begin('Independent finite-difference reconstruction of all bin polynomials',6);vfy=study.verify(saved,r,b.guard,b.progress);b.save('verification.json',vfy)
        require(vfy['cells_checked']==6,'Full domain checked')
        if r['alignable']:require(vfy['formal_bin_evaluations']==197040 and vfy['polynomials_checked']==240,'Complete formal verification')
        b.guard();require(code()==v['code'],'Exact code remains frozen');status='completed'
        b.save('summary.json',dict(status=status,verdict=vfy['verdict'],alignable=r['alignable'],comparisons=r['comparisons'],elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,physical_recount_repeated=False,new_attempts=0))
        print('Completed: full alignment diagnosis and all applicable formal identities verified.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,MemoryError) or 'ceiling' in str(e).lower() else 'stopped-invalid';failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase)
        b.save('error.json',failure);b.save('summary.json',dict(status=status,failure=failure));print(f'{status}: {e}. Preserve partial results; no automatic extension.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6df-coefficient-alignment-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,prior_compute_seconds=prior,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nValidate readout; coherent continuation goes to internal auditor under amended delegation.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
