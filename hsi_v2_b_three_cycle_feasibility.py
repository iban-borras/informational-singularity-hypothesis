"""B6cl A: exhaustive three-cycle feasibility on the fixed B6ck donor domain."""
import argparse,json,sys,time
from datetime import datetime,timezone
from math import comb
from pathlib import Path
import hsi_v2_b_assignment_control_feasibility as previous
from v2.predictive_growth import three_cycle_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/three_cycle_feasibility'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='CA17FB4F774E5017D667EA400234E675D1348345FFDA21E8154BF3AF6230C45D'
REFERENCE=previous.BASE/'B22_B23_B24_copy1_pair_swaps_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cl_Three_Cycle_Feasibility_v0.1.md'
AUTH=ROOT/'msgs/20261103T1334_iban_to-ariadna_b6cl-full-three-cycles-a.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_three_cycle_feasibility.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,trials=250000,edge_updates=80000000,type_work=80000000,
    fixed_trials=232534,inventories=20,cells=6,new_candidates=0,new_certificates=0,new_source_queries=0,global_P_calls=0,new_H_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2952,'Complete B6ck package');b.begin('B6ck package integrity',2952)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,2952);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Completed frozen B6ck')
    prior=read(REFERENCE/'feasibility.json');v=read(REFERENCE/'verification.json');require(v['verdict']=='verified-assignment-control-feasibility' and v['trials_checked']==7273,'Verified complete predecessor')
    identities,cells=previous.inputs(b)
    require(prior['inventories']==identities and len(cells)==len(prior['cells'])==6,'Same inventory identities and cell coverage')
    for c,p in zip(cells,prior['cells']):
        require((c['bank'],c['depth'])==(p['bank'],p['depth']) and len(c['data']['rows'])==p['pool_groups'] and len(c['data']['donors'])==p['donor_groups'] and c['data']['expected']==p['original_bins'],'Exact B6ck domains/baselines')
    require(sum(2*comb(len(c['data']['donors']),3) for c in cells)==LIMITS['fixed_trials']<=LIMITS['trials'],'Fixed complete census within ceiling')
    return identities,cells


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Exact validated code/authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6cl A | six Q2/copy1 cells / 20 inventories / 232534 directed three-cycles\nOutput: {folder}\n900 s / 4 GiB / 128 MiB aggregate; one worker. Both directions from each original state.\nNo global treated source, null distribution or peak score. No resume: interrupted work is incomplete; no automatic retry.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,cells=inputs(b);results=[];updates=0
        for c in cells:
            n=len(c['data']['donors']);b.begin(f"{c['bank']} B{c['depth']}: directed three-cycle census",2*comb(n,3))
            result=study.enumerate_cycles(c['data'],b.guard,b.progress,update_limit=LIMITS['edge_updates']-updates);updates+=result['incident_edge_updates']
            results.append(dict(bank=c['bank'],depth=c['depth'],**result))
        require(sum(r['expected_trials'] for r in results)==LIMITS['fixed_trials'],'All fixed directed cycles')
        b.save('feasibility.json',dict(status='completed',inventories=identities,cells=results,global_treated_sources_materialized=False,null_distribution_computed=False,peak_scores_computed=False))
        checks=[];work=0
        for c,result in zip(cells,results):
            b.begin(f"{c['bank']} B{c['depth']}: independent type/interval recount",result['expected_trials'])
            check=study.verify(c['data'],result,b.guard,b.progress,type_limit=LIMITS['type_work']-work);work+=check['type_work'];checks.append(dict(bank=c['bank'],depth=c['depth'],**check))
        b.save('verification.json',dict(status='completed',verdict='verified-three-cycle-feasibility',cells=checks,trials_checked=sum(c['trials_checked'] for c in checks),bins_checked=sum(c['bins_checked'] for c in checks),shared_helpers='frozen metadata/binding; separate cycle maps and state counting algorithms',external_review=False))
        b.guard();require(code()==v['code'],'Frozen code intact')
        b.save('summary.json',dict(status='completed',verdict='verified-three-cycle-feasibility',cells=[{k:r[k] for k in ('bank','depth','pool_groups','donor_groups','expected_trials','counts','counts_by_distinct_contents','first_certified','first_pending')} for r in results],
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,trials=LIMITS['fixed_trials'],incident_edge_updates=updates,type_work=work,
            new_source_queries=0,new_certificates=0,global_P_calls=0,new_H_calls=0,null_distribution_computed=False,peak_scores_computed=False));status='completed'
        print('Completed: all 232534 directed cycles verified; all six cells and content multiplicity classes included.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No automatic retry or negative inference.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cl-three-cycle-feasibility-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at feasibility readout; no global control or distribution executed.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
