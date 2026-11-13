"""B6dj: copy2 saved-reference feasibility; no new draws or group certificates."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_pair_balance as previous
import hsi_v2_b_assignment_control_feasibility as origin
from v2.predictive_growth import copy2_reference_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/copy2_reference_feasibility'
PACKAGE=previous.BASE/'readout_20261105/package_index.json'
PACKAGE_SHA='C232EADD34C38522EB47A3DDE61923680BE06A211BDFC5AE1417A1E9397B773A'
REFERENCE=previous.BASE/'B22_B23_B24_old_new_saved_20261105'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dj_Copy2_Reference_Feasibility_v0.1.md'
AUTH=previous.AUTH
VALIDATION=BASE/'validation_20261105.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_copy2_reference_feasibility.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,target_cells=6,rows_per_cell=256,alignment_variables_per_source=80,new_attempts=0,new_source_queries=0,new_group_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,study.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==4409,'Complete B6di package');b.begin('Verify inherited artifacts',4409)
    for j,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(j,4409)
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['failure'] is None and m['code']==previous.code(),'Frozen B6di')
    source=origin.source
    f=read(source.BASE/'B22_B23_B24_Q2_cross_provenance_20261103/feasibility.json')
    proof=read(source.BASE/'B22_B23_B24_Q2_cross_provenance_20261103/verification.json')
    require(proof['verdict']=='verified-q2-cross-provenance-feasibility','Certified saved cross-provenance groups')
    counts=read(origin.previous.REFERENCE/'distributions.json');comparison=read(origin.previous.REFERENCE/'comparison.json')
    require(f['shared_inventory_ids']==comparison['inventory_ids'] and len(f['shared_inventory_ids'])==20,'Same twenty inventories')
    lookup={i['id']:i for i in f['inventories']};identities=[lookup[i] for i in f['shared_inventory_ids']]
    old=source.previous.SOURCE.BASE/'B22_B23_B24_fixed_bank_20261102';new=source.REFERENCE;cells=[]
    for bank,root in (('old',old),('new',new)):
        catalog=read(new/f'prepare/{bank}_catalog.json')
        for d in source.study.DEPTHS:
            pool=read(root/f'bank{d}/bank.json');rows=[r for r in pool['rows'] if r['quarter']==1 and r['provenance']['region']=='copy2']
            donors=next(c['group_ids'] for c in f['cells'] if (c['bank'],c['depth'],c['region'])==(bank,d,'copy2'))
            baseline=next(c['signatures'] for c in counts[bank]['blocks'] if (c['quarter'],c['region'])==(2,'copy2'))
            expected=[[r['by_depth'][d]['anti'],r['by_depth'][d]['aligned']] for r in baseline]
            certified={r['id']:r for r in catalog['by_depth'][d]['rows']}
            cells.append(dict(bank=bank,depth=d,data=study.bind(rows,donors,certified,identities,expected)))
    require([len(c['data']['donors']) for c in cells]==[81,79,72,72,78,72],'Prefix fixed donor coverage')
    control=read(REPO/'results/hsi_v2/structural_equivalence/B22_B23_B24_copy1_equivalence_20261103/equivalences.json')
    require([x['id'] for x in control['inventories']]==f['shared_inventory_ids'],'Unchanged copy1 comparison inventories')
    return identities,cells,control


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--execute',action='store_true',required=True);parser.add_argument('--root-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True);a=parser.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code/authority')
    require(v['auditor_verdict']=='APPROVE','Concrete B6dj approved')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior<900,'Prior compute charged')
    folder.mkdir(parents=True);b=Budget(folder);b.start-=prior;start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dj | six saved Q2/copy2 cells; twenty fixed inventories\nOutput: {folder}\nGLOBAL 900 s including {prior:.3f} s prior work; 4 GiB / 128 MiB / one worker.\nFull donor compatibility and potential fixed-participant coverage. No new draws or group certificates.\nNo resume/retry; partial output remains incomplete.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,cells,control=inputs(b);results=[];checks=[]
        b.begin('Global donor compatibility, certificate coverage and quotient',6)
        for c in cells:
            result=study.build(c['data'],b.guard);proof=study.verify(c['data'],result,b.guard)
            results.append(dict(bank=c['bank'],depth=c['depth'],region='copy2',result=result));checks.append(dict(bank=c['bank'],depth=c['depth'],**proof));b.progress(len(results),6)
        b.begin('Check whether class labels and coefficient maps can align',1)
        aligned=study.alignments(results,control,b.guard);b.progress(1,1)
        output=dict(status='completed',inventories=identities,cells=results,alignment=aligned,new_attempts=0,new_group_certificates=0,new_source_queries=0,null_distribution_computed=False,original_percentiles_computed=False)
        b.save('feasibility.json',output);b.save('verification.json',dict(verdict='verified-copy2-reference-feasibility',cells=checks,alignment=aligned['verification'],target_cells_checked=len(results),new_group_certificates=0,physical_metadata_reused=True))
        b.guard();require(len(results)==6 and code()==v['code'],'Complete fixed domain and frozen code');status='completed'
        b.save('summary.json',dict(status=status,verdict='verified-copy2-reference-feasibility',viable_cells=sum(t['result']['coverage']['viable'] for t in results),cells=[dict(bank=t['bank'],depth=t['depth'],status=t['result']['status'],coverage=t['result']['coverage'],metrics=t['result']['quotient']['metrics'] if t['result']['quotient'] else None) for t in results],alignment_status=aligned['status'],elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_attempts=0))
        print('Completed: all six feasibility outcomes verified; no new reference sample launched.\nManifest: '+str(folder/'manifest.json')+'\nMissing certificates or incompatible donors remain explicit. Validate readout before continuation.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,MemoryError) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=f'{type(e).__name__}: {e}';print('STOP: '+failure,flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-copy2-reference-feasibility-v1',created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,status=status,failure=failure,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'},elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))


if __name__=='__main__':main()
