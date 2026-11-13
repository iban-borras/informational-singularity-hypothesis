"""B6cp A: bounded exact invariance trees over the frozen six count-table domains."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_count_table_search as previous
from v2.predictive_growth import exact_invariance as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/exact_invariance'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='A4D89C366EE2FC2B8C812217471175B8C8DF20F621D9EA6D7050DC74F4094F11'
REFERENCE=previous.BASE/'B22_B23_B24_copy1_count_tables_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cp_Exact_Invariance_Certificate_v0.1.md'
AUTH=ROOT/'msgs/20261103T1846_iban_to-ariadna_b6cp-exact-tree-a.md'
VALIDATION=BASE/'validation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_exact_invariance.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cells=6,proof_seconds_per_cell=100,nodes_per_cell=50000,steps_per_cell=500000,
    bound_attempts_per_cell=2000000,depth_per_cell=256,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==3086,'Complete B6co package');b.begin('B6co package integrity',3086)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,3086);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};m=b.read(REFERENCE/'manifest.json',ids[(REFERENCE/'manifest.json').relative_to(ROOT).as_posix()])
    require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed predecessor code')
    # The numeric infeasibility replies are not proof premises.
    return previous.inputs(b)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256 and sha(VALIDATION)==a.validation_sha256,'Frozen contract/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated exact code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Same aggregate resource limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid';results=[]
    print(f'B6cp A | six Q2/copy1 blocks / exact integer proof and independent replay\nOutput: {folder}\n900 s / 4 GiB / 128 MiB aggregate; one worker. No solver.\nPer cell: 100 proof seconds, 50000 nodes, 500000 steps, 2000000 bound attempts, depth 256.\nTree size is unknown until closure; local ceilings leave that cell inconclusive. No retry/resume; partial trees are not proofs.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,cells=inputs(b)
        for c in cells:
            name=f"{c['bank']}_B{c['depth']}";problem=study.prepare(c['data'],c['certificate']);b.save(f'{name}_problem.json',problem)
            b.begin(name+': integer proof nodes; ETA unavailable because tree size is unknown',None)
            proof=study.prove(problem,b.guard,lambda n:b.progress(n,None),node_limit=LIMITS['nodes_per_cell'],step_limit=LIMITS['steps_per_cell'],
                attempt_limit=LIMITS['bound_attempts_per_cell'],depth_limit=LIMITS['depth_per_cell'],seconds=LIMITS['proof_seconds_per_cell'])
            b.save(f'{name}_tree.json',proof);b.progress(len(proof['nodes']),len(proof['nodes']))
            entry=dict(bank=c['bank'],depth=c['depth'],producer_status=proof['status'],work=proof['work'],reason=proof['reason'])
            if proof['status']=='invariant':
                b.begin(name+': independent excluded-slab proof replay',len(proof['nodes']))
                checked=study.verify(c['data'],c['certificate'],proof,b.guard,b.progress,node_limit=LIMITS['nodes_per_cell'],step_limit=LIMITS['steps_per_cell'])
                b.save(f'{name}_verification.json',checked);entry.update(status='verified-exact-invariance',certificate=checked)
            elif proof['status']=='counterexample-table':
                G,K=problem['shape'];table=[proof['witness'][g*K:(g+1)*K] for g in range(G)]
                words=study.quotient.lift(c['data']['words'],[r['members'] for r in c['certificate']['classes']],c['certificate']['contents'],table)
                checked=previous.study.physical.verify_assignment(c['data'],words)
                require(checked['after_bins']==study.quotient.evaluate(c['certificate']['polynomials'],table),'Physical versus quotient witness bins')
                require(len(checked['moves'])>=4,'Historical four-slot lower bound')
                b.save(f'{name}_witness.json',dict(table=table,assignment=words,certificate=checked));entry.update(status=checked['status'],changed_slots=len(checked['moves']),changed_inventory_ids=checked['changed_inventory_ids'])
            else:require(proof['status']=='incomplete','Known proof status');entry['status']='inconclusive-resource'
            results.append(entry);b.guard();print(f"{name}: {entry['status']} | {proof['work']['nodes']} nodes / {proof['work']['steps']} exact bound steps",flush=True)
        require(len(results)==6 and code()==v['code'],'Six cells and frozen code intact');status='completed'
        b.save('results.json',dict(status=status,inventories=identities,cells=results,solver_used=False,external_review=False,global_treated_source_materialized=False))
        b.save('summary.json',dict(status=status,cells=results,all_invariant=all(c['status']=='verified-exact-invariance' for c in results),elapsed_seconds=time.monotonic()-b.start,
            sampled_peak_rss_bytes=b.peak,workers=1,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0))
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,cells=results,unprocessed_cells=6-len(results),verdict='unresolved',failure=failure));print(f'{status}: {e}; no incomplete tree is accepted. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cp-exact-invariance-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at certificate/readout; no relaxed control or further experiment follows.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
