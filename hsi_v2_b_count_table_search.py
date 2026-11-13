"""B6co A: bounded search on certified count tables; exact physical witness checks."""
import argparse,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_structural_equivalence as previous
import hsi_v2_b_assignment_counterexample as physical_runner
from v2.predictive_growth import count_table_search as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/count_table_search'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='57113C4FCB113C71E964F10032F0322DBD758D7C3AC29E7DB9E0AA3B2B4B9A35'
REFERENCE=previous.BASE/'B22_B23_B24_copy1_equivalence_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6co_Count_Table_Search_v0.1.md'
AUTH=ROOT/'msgs/20261103T1636_iban_to-ariadna_b6co-count-table-search-a.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_count_table_search.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,solver_seconds_per_cell=100,child_wall_seconds=120,node_limit_per_cell=50000,
    variables_per_cell=15000,constraints_per_cell=50000,coefficients_per_cell=250000,cells=6,classes_per_cell=5,contents_per_cell=8,new_bank_candidates=0,new_certificates=0,new_source_queries=0,global_P_calls=0,new_H_calls=0)
Budget,stop_child,sha,require=physical_runner.Budget,physical_runner.stop_child,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==3042,'Complete B6cn package');b.begin('B6cn package integrity',3042)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,3042);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed B6cn code')
    saved=read(REFERENCE/'equivalences.json');check=read(REFERENCE/'verification.json')
    require(check['verdict']=='verified-structural-equivalence-quotients' and check['polynomials_checked']==240,'Six certified quotient models')
    identities,cells=previous.source.inputs(b);require(identities==saved['inventories'] and len(saved['cells'])==len(cells)==6,'Same twenty inventories and six cells')
    for c in cells:
        cert=next(x for x in saved['cells'] if (x['bank'],x['depth'])==(c['bank'],c['depth']))
        require(len(cert['classes'])==5 and len(cert['contents'])==8,'Frozen five by eight domain')
        b.begin(f"{c['bank']} B{c['depth']}: recheck saved quotient against physical metadata",1)
        previous.study.verify(c['data'],cert,b.guard);b.progress(1,1);c['certificate']=cert
    return identities,cells


def search(b,model,name):
    model_name=f'{name}_model.json';output_name=f'{name}_solver.json';b.save(model_name,model)
    source=b.folder/model_name;output=b.folder/output_name;log=b.folder/f'{name}_solver.log'
    command=[sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'--solve-model',str(source),'--model-sha256',sha(source),'--solver-output',str(output)]
    env=os.environ.copy()
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):env[key]='1'
    start=time.monotonic();timed_out=False
    with log.open('xb') as stream:
        b.child=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            while b.child.poll() is None:
                b.guard()
                if time.monotonic()-start>LIMITS['child_wall_seconds']:timed_out=True;stop_child(b.child);break
                time.sleep(0.25)
            require(timed_out or b.child.returncode==0,'Solver subprocess failed; inspect '+log.name)
        finally:stop_child(b.child);b.child=None
    b.guard()
    result=dict(status=1,message='Owned child wall-time limit; no candidate accepted',x=None,is_exact_infeasibility_proof=False) if timed_out else json.loads(output.read_text(encoding='utf-8'))
    b.save(f'{name}_search.json',dict(command=command,wall_seconds=time.monotonic()-start,timed_out=timed_out,model_sha256=sha(source),solver_output_sha256=sha(output) if output.exists() else None))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');p.add_argument('--root-dir',type=Path)
    p.add_argument('--plan-sha256');p.add_argument('--validation-sha256');p.add_argument('--solve-model',type=Path);p.add_argument('--model-sha256');p.add_argument('--solver-output',type=Path);a=p.parse_args()
    if a.solve_model:
        require(a.model_sha256==sha(a.solve_model) and a.solver_output is not None and not a.solver_output.exists(),'Frozen child model and new output')
        result=study.solve(json.loads(a.solve_model.read_text(encoding='utf-8')))
        with a.solver_output.open('x',encoding='utf-8',newline='\n') as f:json.dump(result,f,separators=(',',':'));f.write('\n')
        return
    require(a.execute and a.root_dir is not None,'Explicit execution');folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256 and sha(VALIDATION)==a.validation_sha256,'Frozen contract/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated exact code/authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==physical_runner.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Reused aggregate guard has identical limits')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None;results=[]
    print(f'B6co A | six Q2/copy1 cells / 5 classes x 8 contents / 20 fixed pair totals\nOutput: {folder}\n900 s / 4 GiB aggregate parent+child / 128 MiB; one solver worker/thread.\n100 solver seconds / 50000 nodes per cell; 120 s child wall limit. No resume/retry.\nInteger product constraints are exact; a numerical proposal still needs an exact physical recount. No candidate means inconclusive.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,cells=inputs(b)
        for c in cells:
            name=f"{c['bank']}_B{c['depth']}";b.begin(name+': compile exact count products',20)
            model=study.compile_model(c['data'],c['certificate'],b.guard);b.progress(20,20)
            b.begin(name+': bounded count-table search; ETA unavailable for branch-and-bound',1);result=search(b,model,name);b.progress(1,1)
            require(result['status'] in (0,1,2),'Solver error, not a scientific negative');require(result['status']!=0 or result.get('x') is not None,'Successful solver missing vector')
            entry=dict(bank=c['bank'],depth=c['depth'],solver_status=result['status'],variables=len(model['variables']),constraints=len(model['constraints']),nonzeros=model['nonzeros'],count_variables=sum(map(len,model['y'])),product_pairs=model['product_pairs'])
            table=study.decode(model,result)
            if table is None:entry.update(status='search-inconclusive',reason=result['message'],invariance_proved=False)
            else:
                b.save(f'{name}_table.json',dict(table=table,inventory_ids=c['data']['inventory_ids']))
                b.begin(name+': lift and exact physical-pair witness verification',1);witness=study.verify_candidate(c['data'],c['certificate'],model,table);cert=witness['certificate']
                require(len(cert['moves'])>=4,'Consistent with B6ck/B6cl lower bound');b.save(f'{name}_witness.json',witness)
                entry.update(status=cert['status'],changed_slots=len(cert['moves']),changed_inventory_ids=cert['changed_inventory_ids'],additional_uncertified_ids=cert['additional_uncertified_ids']);b.progress(1,1)
            results.append(entry);b.guard();print(f"{name}: {entry['status']}",flush=True)
        require(len(results)==6 and code()==v['code'],'All cells and frozen code intact');status='completed'
        b.save('results.json',dict(status=status,inventories=identities,cells=results,search_negative_is_proof=False,null_distribution_computed=False,global_treated_source_materialized=False))
        b.save('summary.json',dict(status=status,cells=results,elapsed_seconds=time.monotonic()-b.start,sampled_peak_aggregate_rss_bytes=b.peak,workers=1,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0))
    except Exception as e:
        stop_child(b.child);status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,cells=results,unprocessed_cells=6-len(results),verdict='unresolved',failure=failure));print(f'{status}: {e}; no retry or invariance conclusion.',flush=True)
    finally:
        stop_child(b.child);b.save('manifest.json',dict(schema='b6co-count-table-search-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at witness/inconclusive readout; no new null, H/P, certificate or further search.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
