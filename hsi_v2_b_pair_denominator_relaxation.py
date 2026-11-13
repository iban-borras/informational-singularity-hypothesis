"""B6cr A: all 190 double-denominator removals in old B22; exact supported ratios."""
import argparse,json,sys,time
from collections import Counter
from itertools import combinations
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_denominator_relaxation as previous
from v2.predictive_growth import pair_denominator_relaxation as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/pair_denominator_relaxation'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='EAC37B6D4539650240782179E81A2B5697756DE63113CE5F38140169C99BD89E'
REFERENCE=previous.BASE/'B22_old_copy1_single_denominators_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cr_Pair_Denominator_Relaxation_v0.1.md'
AUTH=ROOT/'msgs/20261103T1943_iban_to-ariadna_b6cr-all-pairs-a.md'
VALIDATION=BASE/'validation_20261103.json'
PREPARATION=BASE/'preparation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_pair_denominator_relaxation.py',*previous.CODE]))
INVENTORIES=[60,156,194,195,223,224,239,250,251,314,315,325,352,353,355,356,366,399,403,412]
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cells=1,trials=190,proof_seconds_per_trial=3,nodes_per_trial=20000,
    steps_per_trial=200000,bound_attempts_per_trial=1000000,depth_per_trial=256,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
sha,require=previous.sha,previous.require
PAIRS=list(combinations(INVENTORIES,2))


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        now=time.monotonic();self.peak=max(self.peak,self.process.memory_info().rss)
        if now-self.start>LIMITS['seconds'] or self.peak>LIMITS['rss_bytes']:raise study.Limit('Aggregate time/RSS ceiling')
        if self.bytes>LIMITS['output_bytes']-(1<<20):raise study.Limit('Aggregate output ceiling')
        if now-self.last>15:self.event(self.phase,self.done,True)


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==3207,'Complete B6cq package');b.begin('B6cq package integrity',3207)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,3207);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed B6cq code')
    identities,c=previous.inputs(b)
    catalog=[(read(REFERENCE/f'old_B22_remove_{i}_problem.json'),read(REFERENCE/f'old_B22_remove_{i}_tree.json')) for i in INVENTORIES]
    return identities,c,catalog


def witness(cell,problem,point,removed,kind):
    G,K=problem['shape'];require(len(point)==G*K and all(type(x) is int and x>=0 for x in point),'Integer count vector')
    table=[point[g*K:(g+1)*K] for g in range(G)];cert=cell['certificate'];c=cell['data']
    assignment=study.quotient.lift(c['words'],[r['members'] for r in cert['classes']],cert['contents'],table)
    checked=study.verify_assignment(c,assignment,removed,kind)
    require(checked['after_bins']==study.quotient.evaluate(cert['polynomials'],table),'Physical versus quotient witness bins')
    require(checked['changed_total_inventory_ids']==list(removed),'Consistent with original exact invariance')
    return dict(table=table,assignment=assignment,inventory_ids=c['inventory_ids'],certificate=checked)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256 and sha(VALIDATION)==a.validation_sha256,'Frozen contract/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated exact code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Same aggregate resource limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid';results=[]
    print(f'B6cr A | old B22 Q2/copy1 | all 190 independent double-denominator removals\nOutput: {folder}\n900 s / 4 GiB / 128 MiB aggregate; one worker; no solver.\nPer trial: 3 proof seconds, 20000 nodes, 200000 steps, 1000000 bound attempts, depth 256.\nExact proportions require all 20 inventories supported. Zero support is separate.\nTree size unknown until closure; local ceilings leave that trial inconclusive. No retry/resume.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION,PREPARATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,c,catalog=inputs(b)
        for ordinal,removed in enumerate(PAIRS,1):
            name=f'old_B22_remove_{removed[0]}_{removed[1]}';problem=study.prepare(c['data'],c['certificate'],removed);b.save(f'{name}_problem.json',problem)
            b.begin(f'Trial {ordinal}/190, remove {removed}: proof nodes; ETA unavailable because tree size is unknown',None)
            proof=None
            for old_problem,old_proof in catalog:
                proof=study.reuse(problem,old_problem,old_proof)
                if proof is not None:break
            if proof is None:
                proof=study.prove(problem,b.guard,lambda n:b.progress(n,None),node_limit=LIMITS['nodes_per_trial'],step_limit=LIMITS['steps_per_trial'],
                    attempt_limit=LIMITS['bound_attempts_per_trial'],depth_limit=LIMITS['depth_per_trial'],seconds=LIMITS['proof_seconds_per_trial'])
            b.save(f'{name}_tree.json',proof);b.progress(len(proof['nodes']),len(proof['nodes']))
            entry=dict(removed_inventories=list(removed),reused_from_inventory=proof.get('reused_from_inventory'),producer_status=proof['status'],work=proof['work'],reason=proof['reason'],support_loss_witness=None)
            if proof['status']=='no-supported-contrast':
                b.begin(name+': independent exact proof replay',len(proof['nodes']))
                checked=study.verify(c['data'],c['certificate'],removed,proof,b.guard,b.progress,node_limit=LIMITS['nodes_per_trial'],step_limit=LIMITS['steps_per_trial'])
                b.save(f'{name}_verification.json',checked);entry.update(status=checked['verdict'],certificate=checked)
            elif proof['status']=='control-table':
                checked=witness(c,problem,proof['witness'],removed,'control');b.save(f'{name}_witness.json',checked);q=checked['certificate']
                entry.update(status=q['status'],changed_slots=len(q['moves']),changed_ratio_inventory_ids=q['changed_ratio_inventory_ids'],
                    before_totals=q['before_totals'],after_totals=q['after_totals'],additional_uncertified_ids=q['additional_uncertified_ids'])
            else:require(proof['status']=='incomplete','Known proof status');entry['status']='inconclusive-resource'
            if proof['lost_support_point'] is not None:
                checked=witness(c,problem,proof['lost_support_point'],removed,'support-loss');b.save(f'{name}_support_loss.json',checked)
                entry['support_loss_witness']=dict(status=checked['certificate']['status'],additional_uncertified_ids=checked['certificate']['additional_uncertified_ids'])
            results.append(entry);b.guard();print(f"[{ordinal}/190] remove {removed}: {entry['status']} | {proof['work']['nodes']} nodes / {proof['work']['steps']} exact bound steps",flush=True)
        require(len(results)==190 and code()==v['code'],'All 190 pairs and frozen code intact')
        require(sum(r['reused_from_inventory'] is not None for r in results)==9,'Nine predeclared reuse cases')
        require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting');status='completed'
        b.save('results.json',dict(status=status,bank='old',depth='22',inventories=identities,trials=results,solver_used=False,external_review=False,
            support_loss_existence_not_inferred_from_boxes=True,global_treated_source_materialized=False))
        b.save('summary.json',dict(status=status,trials=results,counts=dict(Counter(r['status'] for r in results)),elapsed_seconds=time.monotonic()-b.start,
            sampled_peak_rss_bytes=b.peak,workers=1,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0))
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,trials=results,unprocessed_trials=[list(p) for p in PAIRS[len(results):]],verdict='unresolved',failure=failure))
        print(f'{status}: {e}; no incomplete tree is accepted. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cr-pair-denominator-relaxation-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at bounded readout; no other block, triple relaxation or null follows.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
