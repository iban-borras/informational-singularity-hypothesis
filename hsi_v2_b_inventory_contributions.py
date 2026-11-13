"""B6cj: contributions to the Q2/copy1 peak from twenty frozen inventories."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_q2_assignment_comparison as previous
from v2.predictive_growth import inventory_contributions as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/inventory_contributions'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='530B456FE1E502F930A81E29B21E53C22A58BE9E385F5D9AFE5BF0954C52A4F5'
REFERENCE=previous.BASE/'B22_B23_B24_Q2_twenty_inventories_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cj_Inventory_Contributions_v0.1.md'
AUTH=ROOT/'msgs/20261103T1241_iban_to-ariadna_b6cj-inventory-contributions-go.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'v2/predictive_growth/inventory_contributions_figure.py',REPO/'tests/test_inventory_contributions.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,inventories=20,banks=2,contributions=240,new_candidates=0,new_certificates=0,new_source_queries=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==2903,'Complete previous package')
    b.begin('Previous package integrity',2903)
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Prior '+e['path']);b.progress(i,2903);b.guard()
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed predecessor')
    for name,h in m['artifacts'].items():require(sha(REFERENCE/name)==h,'Bound predecessor artifact')
    v=read(REFERENCE/'verification.json');require(v['verdict']=='verified-q2-assignment-comparison' and v['common_inventories']==20 and v['physical_pairs_checked']==2840,'Verified source counts')
    counts=read(REFERENCE/'distributions.json');comparison=read(REFERENCE/'comparison.json');f=read(previous.REFERENCE/'feasibility.json')
    require(comparison['inventory_ids']==f['shared_inventory_ids'] and len(comparison['inventory_ids'])==20,'Same twenty fixed inventories')
    lookup={r['id']:r for r in f['inventories']};identities=[lookup[i] for i in comparison['inventory_ids']]
    require(sum(r['by_depth'][d]['total'] for rows in study.source_rows(counts).values() for r in rows for d in study.DEPTHS)==919,'All stored copy1 multiplicities')
    return counts,comparison,identities


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    a=p.parse_args();folder=a.root_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New result directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6cj | twenty inventories / Q2-copy1 / two banks / two adjacent steps\nOutput: {folder}\n900 s / 4 GiB / 128 MiB; one worker. All three inherited weights.\nFrozen integer counts only; no new source query or certificate. No retry or partial resume.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        counts,comparison,identities=inputs(b);b.begin('Per-inventory contributions and complete cancellation balances',40)
        result=study.build(counts,comparison,identities,b.guard);b.save('contributions.json',result);b.progress(40,40)
        b.begin('Integer-bin verification and frozen aggregate identities',240)
        verification=study.verify(counts,comparison,identities,result,b.guard);require(verification['contributions_checked']==240,'Complete fixed contribution domain')
        b.save('verification.json',verification);b.progress(240,240);b.guard();require(code()==v['code'],'Frozen code intact')
        b.save('summary.json',dict(status='completed',verdict=verification['verdict'],inventories=20,banks=2,contributions_checked=240,
            balances={bank:v['summaries'] for bank,v in result['by_bank'].items()},elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,
            new_source_queries=0,new_candidates=0,new_certificates=0,new_H_calls=0,global_P_calls=0,external_review=False));status='completed'
        print('Completed: '+verification['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cj-inventory-contributions-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after contribution readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
