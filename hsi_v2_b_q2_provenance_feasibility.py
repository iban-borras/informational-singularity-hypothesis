"""B6ch: saved-bank feasibility of matching inventories across Q2 provenances."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_second_assignment_bank as previous
from v2.predictive_growth import q2_provenance_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/q2_provenance_feasibility'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='EC6A3A22094227EBAE34C2FD67970240D0048013719FC7F412F99CB663DBBDCC'
REFERENCE=previous.BASE/'B22_B23_B24_second_bank_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ch_Q2_Provenance_Feasibility_v0.1.md'
AUTH=ROOT/'msgs/20261103T1211_iban_to-ariadna_b6ch-q2-cross-provenance-feasibility.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_q2_provenance_feasibility.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cells=12,type_pair_work=400000,
    new_candidates=0,new_certificates=0,new_H_calls=0,global_P_calls=0,assignment_scores=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2851,'Complete previous package')
    b.begin('Previous package integrity',2851)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,2851);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    v=read(REFERENCE/'verify/verification.json');m=read(REFERENCE/'verify/manifest.json')
    require(m['status']=='completed' and m['artifacts']['verification.json']==sha(REFERENCE/'verify/verification.json') and
        v['verdict']=='verified-second-bank-assignment-comparison' and v['certified_new_bank_groups']==2291,'Completed bound prior certification')
    require(all(v[k]['verdict']=='verified-assignment-distributions' for k in ('old_check','new_check')),'Both retained banks verified')
    oldroot=previous.SOURCE.BASE/'B22_B23_B24_fixed_bank_20261102'
    matchings=dict(old=read(oldroot/'match/matching.json'),new=read(REFERENCE/'prepare/new_matching.json'))
    catalogs={bank:read(REFERENCE/f'prepare/{bank}_catalog.json') for bank in ('old','new')}
    banks={bank:{d:read(root/f'bank{d}/bank.json') for d in study.DEPTHS} for bank,root in (('old',oldroot),('new',REFERENCE))}
    require(sum(len(x['rows']) for x in catalogs['new']['by_depth'].values())==v['certified_new_bank_groups'],'Exact certified new row domain')
    return matchings,catalogs,banks


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    a=p.parse_args();folder=a.root_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New result directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated exact code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6ch | Q2 cross-provenance feasibility / twelve cells\nOutput: {folder}\n900 s / 4 GiB / 128 MiB; one worker. Saved metadata and certificates only.\nNo new candidate, literal certificate, score, H or global P. No retry or partial resume.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(sha256=sha(f),bytes=f.stat().st_size)
        matchings,catalogs,banks=inputs(b);b.begin('Literal inventory intersection and retained physical pairs',12)
        result=study.prepare(matchings,catalogs,b.guard);b.save('feasibility.json',result);b.progress(12,12)
        b.begin('Separate incidence and type-pair verification',12)
        verification=study.verify(matchings,catalogs,banks,result,b.guard);b.save('verification.json',verification);b.progress(12,12)
        require(code()==v['code'],'Frozen code intact');b.guard()
        summary=dict(status='completed',verdict=verification['verdict'],feasibility=result['verdict'],shared_inventories=verification['shared_inventories'],
            physical_pairs=verification['physical_pairs_checked'],coverage=result['coverage'],cells=[{k:c[k] for k in ('bank','region','depth','physical_pairs')}|dict(groups=len(c['group_ids'])) for c in result['cells']],
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_candidates=0,new_certificates=0,assignment_scores=0,external_review=False)
        b.save('summary.json',summary);status='completed';print('Completed: '+result['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6ch-q2-provenance-feasibility-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
        code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after feasibility and readout. Peak/valley comparison not executed.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
