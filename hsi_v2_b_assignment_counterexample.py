"""B6cm A: bounded integer-model search, independently checked exact witnesses."""
import argparse,json,os,subprocess,sys,time
from datetime import datetime,timezone
from pathlib import Path
import psutil
import hsi_v2_b_three_cycle_feasibility as previous
from v2.predictive_growth import assignment_counterexample as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/assignment_counterexample'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='DBE4DEBD306DFC8916370233CD516270A37EE985F56B398270590E59FC3E4D61'
REFERENCE=previous.BASE/'B22_B23_B24_copy1_three_cycles_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cm_Assignment_Counterexample_v0.1.md'
AUTH=ROOT/'msgs/20261103T1359_iban_to-ariadna_b6cm-exact-witness-a.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_assignment_counterexample.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,solver_seconds_per_cell=100,child_wall_seconds=120,node_limit_per_cell=50000,
    variables_per_cell=15000,constraints_per_cell=50000,coefficients_per_cell=250000,cells=6,new_candidates=0,new_certificates=0,new_source_queries=0,global_P_calls=0,new_H_calls=0)
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    child=None
    def guard(self):
        rss=self.process.memory_info().rss
        if self.child is not None and self.child.poll() is None:
            try:rss+=psutil.Process(self.child.pid).memory_info().rss
            except psutil.NoSuchProcess:pass
        self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>LIMITS['seconds'] or self.peak>LIMITS['rss_bytes']:raise study.Limit('Aggregate time/RSS ceiling')
        if sum(p.stat().st_size for p in self.folder.iterdir() if p.is_file())>LIMITS['output_bytes']-(1<<20):raise study.Limit('Aggregate output ceiling')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2975,'Complete B6cl package');b.begin('B6cl package integrity',2975)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,2975);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen B6cl code')
    v=read(REFERENCE/'verification.json');require(v['verdict']=='verified-three-cycle-feasibility' and v['trials_checked']==232534,'Completed B6cl census')
    return previous.inputs(b)


def stop_child(child):
    if child is not None and child.poll() is None:
        child.terminate()
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:child.kill();child.wait(timeout=5)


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
    if timed_out:
        result=dict(status=1,message='Owned child wall-time limit; no candidate accepted',x=None,is_exact_infeasibility_proof=False)
    else:result=json.loads(output.read_text(encoding='utf-8'))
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
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None;results=[]
    print(f'B6cm A | six Q2/copy1 cells / 20 fixed pair totals\nOutput: {folder}\n900 s / 4 GiB aggregate parent+child / 128 MiB; one solver worker, one thread.\n100 solver seconds / 50000 nodes per cell; 120 s child wall limit. No resume/retry.\nNumerical solver proposes; exact pair recount certifies. No candidate means inconclusive.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,cells=inputs(b)
        for c in cells:
            name=f"{c['bank']}_B{c['depth']}";b.begin(name+': compile integer constraints',20)
            model=study.compile_model(c['data'],b.guard);b.progress(20,20);b.begin(name+': bounded feasibility search; ETA unknown',1)
            result=search(b,model,name);b.progress(1,1);require(result['status'] in (0,1,2),'Solver error, not a scientific negative')
            require(result['status']!=0 or result.get('x') is not None,'Successful solver missing vector')
            assignment=study.decode(c['data'],model,result);entry=dict(bank=c['bank'],depth=c['depth'],solver_status=result['status'],variables=len(model['variables']),constraints=len(model['constraints']),nonzeros=model['nonzeros'])
            if assignment is None:entry.update(status='search-inconclusive',reason=result['message'],invariance_proved=False)
            else:
                b.begin(name+': exact physical-pair witness verification',1);certificate=study.verify_assignment(c['data'],assignment)
                encoded=study.encode(model,assignment);require(not study.violations(model,encoded),'Exact model constraints for decoded witness')
                require(study.model_bins(model,encoded)==certificate['after_bins'],'Model versus independent physical bins');require(len(certificate['moves'])>=4,'Consistent with B6ck/B6cl lower bound')
                b.save(f'{name}_witness.json',dict(assignment=assignment,inventory_ids=c['data']['inventory_ids'],certificate=certificate));entry.update(status=certificate['status'],changed_slots=len(certificate['moves']),changed_inventory_ids=certificate['changed_inventory_ids'],additional_uncertified_ids=certificate['additional_uncertified_ids']);b.progress(1,1)
            results.append(entry);b.guard();print(f"{name}: {entry['status']}",flush=True)
        require(len(results)==6 and code()==v['code'],'All cells and frozen code intact');status='completed'
        b.save('results.json',dict(status=status,inventories=identities,cells=results,search_negative_is_proof=False,null_distribution_computed=False,global_treated_source_materialized=False))
        b.save('summary.json',dict(status=status,cells=results,elapsed_seconds=time.monotonic()-b.start,sampled_peak_aggregate_rss_bytes=b.peak,workers=1,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0))
    except Exception as e:
        stop_child(b.child);status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,cells=results,unprocessed_cells=6-len(results),verdict='unresolved',failure=failure));print(f'{status}: {e}; no retry or invariance conclusion.',flush=True)
    finally:
        stop_child(b.child);b.save('manifest.json',dict(schema='b6cm-assignment-counterexample-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at witness/inconclusive readout; no null, new H/P or further search.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
