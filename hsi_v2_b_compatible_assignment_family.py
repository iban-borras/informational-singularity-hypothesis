"""B6cs A: complete supported 60/412 table family with physical multiplicities."""
import argparse,json,sys,time
from datetime import datetime,timezone
from fractions import Fraction
from pathlib import Path
import hsi_v2_b_pair_denominator_relaxation as previous
from v2.predictive_growth import compatible_assignment_family as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/compatible_assignment_family'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='1560176DB10ED3BB9740FFDBCD3E5CA310F08C303F83152A747C2FC202F18337'
REFERENCE=previous.BASE/'B22_old_copy1_all_pairs_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cs_Compatible_Assignment_Family_v0.1.md'
AUTH=ROOT/'msgs/20261103T2105_iban_to-ariadna_b6cs-family-enumeration-a.md'
VALIDATION=BASE/'validation_20261103.json'
PREPARATION=BASE/'preparation_20261103.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_compatible_assignment_family.py',*previous.CODE]))
REMOVED=(60,412)
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cells=1,producer_seconds=600,nodes=20000,steps=200000,
    bound_attempts=1000000,depth=256,tables=10000,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==3802,'Complete B6cr package');b.begin('B6cr package integrity',3802)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,3802);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed B6cr code')
    identities,c,_=previous.inputs(b)
    saved=read(REFERENCE/'old_B22_remove_60_412_problem.json');witness=read(REFERENCE/'old_B22_remove_60_412_witness.json')
    return identities,c,saved,witness


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256 and sha(VALIDATION)==a.validation_sha256,'Frozen contract/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated exact code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Same aggregate resource limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6cs A | old B22 Q2/copy1 | full supported family with 60/412 released\nOutput: {folder}\n900 s / 4 GiB / 128 MiB aggregate; one worker; no solver.\nProducer: 600 s, 20000 nodes, 200000 steps, 1000000 bound attempts, depth 256, 10000 tables.\nInclude original and unchanged-proportion tables; all 20 inventories must remain supported.\nTree and family sizes unknown until closure. Partial catalogs are never normalized. No retry/resume.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION,PREPARATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,c,saved,known=inputs(b);problem=study.prepare(c['data'],c['certificate'],REMOVED);require(problem==saved,'Same exact B6cr domain');b.save('problem.json',problem)
        b.begin('Complete supported-family enumeration: nodes; ETA unavailable because tree size is unknown',None)
        proof=study.enumerate_tables(problem,b.guard,lambda n:b.progress(n,None),node_limit=LIMITS['nodes'],step_limit=LIMITS['steps'],attempt_limit=LIMITS['bound_attempts'],depth_limit=LIMITS['depth'],table_limit=LIMITS['tables'],seconds=LIMITS['producer_seconds'])
        b.save('tree.json',proof);b.progress(len(proof['nodes']),len(proof['nodes']))
        if proof['status']=='incomplete':
            status='inconclusive-resource';b.save('summary.json',dict(status=status,reason=proof['reason'],partial_tables=len(proof['tables']),family_size_unknown=True,normalized=False,work=proof['work']))
            print(f"Incomplete: {len(proof['tables'])} table points visited, total unknown. {proof['reason']}. No normalized masses or automatic retry.",flush=True)
        else:
            b.begin('Independent full-tree and table-coverage verification',len(proof['nodes']))
            checked=study.verify(c['data'],c['certificate'],REMOVED,proof,b.guard,b.progress,node_limit=LIMITS['nodes'],step_limit=LIMITS['steps'],table_limit=LIMITS['tables']);b.save('coverage_verification.json',checked)
            require(sum(known['table'],[]) in proof['tables'],'B6cr known candidate included')
            result=study.family(problem,proof);b.begin('Independent multinomial weights and physical tables',result['table_count'])
            mass_check=study.verify_multiplicities(c['data'],c['certificate'],proof,result);b.save('multiplicity_verification.json',mass_check);checks=[]
            for r in result['tables']:
                b.guard();words=study.quotient.lift(c['data']['words'],[x['members'] for x in c['certificate']['classes']],c['certificate']['contents'],r['table'])
                q=study.verify_assignment(c['data'],words,REMOVED)
                require(q['after_bins']==r['bins']==study.quotient.evaluate(c['certificate']['polynomials'],r['table']),'Independent physical and polynomial bins')
                require(r['totals']==q['after_totals'] and r['aligned_proportions']==[str(Fraction(a,n)) for (anti,a),n in zip(q['after_bins'],q['after_totals'])],'Physical support and exact ratios')
                b.save(f"table_{r['table_id']:05d}_physical.json",dict(table_id=r['table_id'],assignment=words,certificate=q));checks.append(dict(table_id=r['table_id'],status=q['status'],changed_slots=len(q['moves']),participants=len(q['participants']),additional_uncertified_ids=q['additional_uncertified_ids']))
                b.progress(len(checks),result['table_count'])
            result.update(inventory_ids=c['data']['inventory_ids'],physical_checks=checks,bank='old',depth='22',removed_inventories=list(REMOVED));b.save('family.json',result)
            status='completed';b.guard();require(code()==v['code'],'Frozen code intact');require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting')
            b.save('summary.json',dict(status=status,verdict=checked['verdict'],table_count=result['table_count'],physical_assignment_count=result['physical_assignment_count'],all_tables_physically_verified=all(q['status']=='verified-family-table' for q in checks),physical_checks=checks,coverage=checked,work=proof['work'],elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0))
            print(f"Completed: {result['table_count']} supported tables; {result['physical_assignment_count']} distinct physical literal assignments. Physical certificate needs are explicit in summary.",flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure)
        if not (folder/'summary.json').exists():b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}; no incomplete catalog is accepted. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cs-compatible-assignment-family-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at family readout; no new block, sampling null or H evolution follows.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
