"""B6ck A: bounded census of structure/inventory/multiplicity-preserving swaps."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_inventory_contributions as previous
import hsi_v2_b_q2_provenance_feasibility as source
from v2.predictive_growth import assignment_control_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/assignment_control_feasibility'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='86D3C8650CB4E713F029D6B149D0C1D6226377FD24615BE5F97F16C0D49A09CB'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ck_Assignment_Control_Feasibility_v0.1.md'
AUTH=ROOT/'msgs/20261103T1311_iban_to-ariadna_b6ck-pair-swaps-feasibility-a.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_assignment_control_feasibility.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,trials=12000,edge_updates=4000000,type_work=20000000,
    fixed_trials=7273,inventories=20,cells=6,new_candidates=0,new_certificates=0,new_source_queries=0,global_P_calls=0,new_H_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2929,'Complete predecessor package');b.begin('Previous package integrity',2929)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,2929);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(previous.BASE/'B22_B23_B24_copy1_twenty_20261103/manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Completed frozen predecessor')
    f=read(source.BASE/'B22_B23_B24_Q2_cross_provenance_20261103/feasibility.json')
    counts=read(previous.REFERENCE/'distributions.json');comparison=read(previous.REFERENCE/'comparison.json')
    require(f['shared_inventory_ids']==comparison['inventory_ids'] and len(f['shared_inventory_ids'])==20,'Exact fixed twenty inventories')
    index={r['id']:r for r in f['inventories']};identities=[index[i] for i in f['shared_inventory_ids']]
    old=source.previous.SOURCE.BASE/'B22_B23_B24_fixed_bank_20261102';new=source.REFERENCE;cells=[]
    for bank,root in (('old',old),('new',new)):
        catalog=read(new/f'prepare/{bank}_catalog.json')
        for d in source.study.DEPTHS:
            pool=read(root/f'bank{d}/bank.json');rows=[r for r in pool['rows'] if r['quarter']==1 and r['provenance']['region']=='copy1']
            donors=next(c['group_ids'] for c in f['cells'] if (c['bank'],c['depth'],c['region'])==(bank,d,'copy1'))
            baseline=next(c['signatures'] for c in counts[bank]['blocks'] if (c['quarter'],c['region'])==(2,'copy1'))
            expected=[[r['by_depth'][d]['anti'],r['by_depth'][d]['aligned']] for r in baseline]
            certified={r['id']:r for r in catalog['by_depth'][d]['rows']}
            cells.append(dict(bank=bank,depth=d,data=study.bind(rows,donors,certified,identities,expected)))
    require([len(c['data']['donors']) for c in cells]==[49,51,54,49,45,50],'Frozen donor coverage')
    return identities,cells


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Exact validated code/authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6ck A | six Q2/copy1 cells / 20 inventories / 7273 donor transpositions\nOutput: {folder}\n900 s / 4 GiB / 128 MiB; one worker. Fixed pair totals and all content multiplicities.\nSaved words and contexts only; no global treated source, null distribution or peak score. No retry or partial resume.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,cells=inputs(b);results=[];updates=0
        for c in cells:
            n=len(c['data']['donors']);b.begin(f"{c['bank']} B{c['depth']}: incident-edge swap census",n*(n-1)//2)
            result=study.enumerate_swaps(c['data'],b.guard,b.progress,update_limit=LIMITS['edge_updates']-updates);updates+=result['incident_edge_updates']
            results.append(dict(bank=c['bank'],depth=c['depth'],**result))
        require(sum(r['expected_trials'] for r in results)==7273,'All fixed transpositions')
        b.save('feasibility.json',dict(status='completed',inventories=identities,cells=results,source_words_materialized=False,null_distribution_computed=False,peak_scores_computed=False))
        checks=[];work=0
        for c,result in zip(cells,results):
            b.begin(f"{c['bank']} B{c['depth']}: independent type/interval recount",result['expected_trials'])
            check=study.verify(c['data'],result,b.guard,b.progress,type_limit=LIMITS['type_work']-work);work+=check['type_work'];checks.append(dict(bank=c['bank'],depth=c['depth'],**check))
        b.save('verification.json',dict(status='completed',verdict='verified-assignment-control-feasibility',cells=checks,trials_checked=sum(c['trials_checked'] for c in checks),bins_checked=sum(c['bins_checked'] for c in checks),shared_helpers='frozen metadata/binding; different state counting algorithms',external_review=False))
        b.guard();require(code()==v['code'],'Frozen code intact')
        b.save('summary.json',dict(status='completed',verdict='verified-assignment-control-feasibility',cells=[{k:r[k] for k in ('bank','depth','pool_groups','donor_groups','expected_trials','counts','first_certified','first_pending')} for r in results],
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,trials=7273,incident_edge_updates=updates,type_work=work,
            new_source_queries=0,new_certificates=0,global_P_calls=0,new_H_calls=0,null_distribution_computed=False,peak_scores_computed=False));status='completed'
        print('Completed: all 7273 transpositions verified; consult per-cell feasibility and certificate needs.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6ck-assignment-control-feasibility-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at feasibility readout; no global control or distribution executed.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
