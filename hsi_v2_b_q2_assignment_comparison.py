"""B6ci: compare Q2 copies on twenty fixed inventories across B22/B23/B24."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_q2_provenance_feasibility as previous
from v2.predictive_growth import q2_assignment_comparison as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/q2_assignment_comparison'
PACKAGE=previous.BASE/'readout_20261103/package_index_revision1.json'
PACKAGE_SHA='7B8DF2133A33B7C1B36F824C34CC1E93C2B4792B0FF52D24DDC14F01CD013D83'
REFERENCE=previous.BASE/'B22_B23_B24_Q2_cross_provenance_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ci_Q2_Assignment_Comparison_v0.1.md'
AUTH=ROOT/'msgs/20261103T1227_iban_to-ariadna_b6ci-q2-assignment-comparison-go.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'v2/predictive_growth/q2_assignment_comparison_figure.py',REPO/'tests/test_q2_assignment_comparison.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,inventories=20,cells=12,physical_pairs=2840,new_candidates=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==2876,'Complete predecessor package')
    b.begin('Previous package integrity',2876)
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Prior '+e['path']);b.progress(i,2876);b.guard()
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    v=read(REFERENCE/'verification.json');m=read(REFERENCE/'manifest.json')
    require(m['status']=='completed' and m['artifacts']['verification.json']==sha(REFERENCE/'verification.json') and
        v['verdict']=='verified-q2-cross-provenance-feasibility' and v['shared_inventories']==20 and v['physical_pairs_checked']==2840,'Bound complete Q2 feasibility')
    feasible=read(REFERENCE/'feasibility.json');oldroot=previous.previous.SOURCE.BASE/'B22_B23_B24_fixed_bank_20261102';newroot=previous.REFERENCE
    matchings=dict(old=read(oldroot/'match/matching.json'),new=read(newroot/'prepare/new_matching.json'))
    catalogs={bank:read(newroot/f'prepare/{bank}_catalog.json') for bank in ('old','new')}
    banks={bank:{d:read(root/f'bank{d}/bank.json') for d in study.DEPTHS} for bank,root in (('old',oldroot),('new',newroot))}
    prior={bank:read(newroot/f'analyze/{bank}_counts.json') for bank in ('old','new')}
    check=previous.study.verify(matchings,catalogs,banks,feasible,b.guard)
    require(check==v,'Exact predecessor support replay')
    return feasible,matchings,catalogs,banks,prior


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    a=p.parse_args();folder=a.root_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New result directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for f,h in v['evidence'].items():require(sha(ROOT/f)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6ci | Q2 assignments: 20 inventories / two copies / two banks / B22-B24\nOutput: {folder}\n900 s / 4 GiB / 128 MiB; one worker. Equal, common physical, own physical weights.\nSaved pairs and certificates; no new candidates or H/P. No retry or partial resume.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(sha256=sha(f),bytes=f.stat().st_size)
        feasible,matchings,catalogs,banks,prior=inputs(b)
        matched,retained,saved=study.restrict(feasible,matchings,catalogs,prior);counts={}
        for bank in ('old','new'):
            b.begin(bank+' bank: exact orientation counts',40)
            counts[bank]=study.dist.count_pairs(retained[bank],banks[bank],matched[bank],b.guard,b.progress)
        comparison=study.compare(counts,prior,feasible['shared_inventory_ids'])
        b.save('distributions.json',counts);b.save('comparison.json',comparison)
        b.begin('Independent interval counts, moments and cross-view checks',80)
        verification=study.verify(banks,matched,counts,prior,saved,feasible['shared_inventory_ids'],comparison,b.guard)
        require(verification['common_inventories']==20 and verification['physical_pairs_checked']==2840,'All fixed support verified')
        b.save('verification.json',verification);b.progress(80,80);b.guard();require(code()==v['code'],'Frozen code intact')
        summary=dict(status='completed',verdict=verification['verdict'],common_inventories=20,cells=12,physical_pairs=2840,
            peak_valley=comparison['peak_valley'],elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,
            new_candidates=0,new_certificates=0,new_H_calls=0,global_P_calls=0,external_review=False)
        b.save('summary.json',summary);status='completed';print('Completed: '+verification['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6ci-q2-assignment-comparison-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after comparison and readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
