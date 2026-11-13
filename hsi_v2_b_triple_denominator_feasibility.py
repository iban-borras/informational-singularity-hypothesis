"""B6cu A: all eighteen old-B23 extensions of 60/412; exact feasibility."""
import argparse,json,sys,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_assignment_family_transfer as previous
from v2.predictive_growth import triple_denominator_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/triple_denominator_feasibility'
PACKAGE=previous.BASE/'readout_20261104/package_index.json'
PACKAGE_SHA='3615722B56A289D42F84C2DBC6ECC352E232CCD2DC5F1A46C8E6BB8BA7E43B84'
REFERENCE=previous.BASE/'B23_B24_old_copy1_60_412_families_20261104'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cu_Triple_Denominator_Feasibility_v0.1.md'
AUTH=ROOT/'msgs/20261104T0946_iban_to-ariadna_b6cu-eighteen-triples-a.md'
VALIDATION=BASE/'validation_20261104.json'
PREPARATION=BASE/'preparation_20261104.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_triple_denominator_feasibility.py',*previous.CODE]))
THIRDS=tuple(i for i in previous.INVENTORIES if i not in (60,412))
TRIPLES=tuple(tuple(sorted((60,412,i))) for i in THIRDS)
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cells=1,trials=18,proof_seconds_per_trial=30,
    nodes=20000,steps=200000,bound_attempts=1000000,depth=256,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==3864,'Complete B6ct package');b.begin('B6ct package integrity',3864)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,3864);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed B6ct code')
    identities,cells=previous.source.inputs(b);selected=previous.select_cells(cells);c=selected[0]
    require(c['bank']=='old' and c['depth']=='23' and [i['id'] for i in identities]==previous.INVENTORIES,'Fixed old B23 and twenty identities')
    prepared=json.loads(PREPARATION.read_text(encoding='utf-8'));d=c['data'];cert=c['certificate'];saved=prepared['domain']
    require(prepared['triples']==[list(x) for x in TRIPLES] and saved['original_bins']==d['expected'] and saved['contents']==cert['contents'],'Prepared exact trials and bins')
    require(saved['class_sizes']==[len(g['members']) for g in cert['classes']] and saved['literal_margins']==[sum(d['words'][i]==w for i in d['donors']) for w in cert['contents']],'Own B23 capacities and margins')
    retained=[]
    for depth,path in [('22',previous.REFERENCE/'table_00001_physical.json'),('24',REFERENCE/'old_B24_table_00001_physical.json')]:
        cell=next(x for x in cells if (x['bank'],x['depth'])==('old',depth));artifact=read(path)
        checked=study.pair.verify_assignment(cell['data'],artifact['assignment'],(60,412))
        require(checked['status']=='verified-supported-control' and checked['after_bins']==artifact['certificate']['after_bins'],'Previously certified useful baseline control')
        retained.append(dict(depth=depth,cell=cell,assignment=artifact['assignment'],source_path=path.relative_to(ROOT).as_posix(),source_sha256=sha(path),baseline_bins=checked['after_bins']))
    return identities,c,retained


def witness(c,problem,point,removed):
    G,K=problem['shape'];require(len(point)==G*K and all(type(x) is int and x>=0 for x in point),'Integer count vector')
    table=[point[g*K:(g+1)*K] for g in range(G)];cert=c['certificate'];d=c['data']
    words=study.quotient.lift(d['words'],[g['members'] for g in cert['classes']],cert['contents'],table)
    q=study.verify_assignment(d,words,removed)
    require(q['after_bins']==study.quotient.evaluate(cert['polynomials'],table),'Physical versus quotient bins')
    return dict(table=table,assignment=words,inventory_ids=d['inventory_ids'],certificate=q)


def run_trial(b,c,third,retained):
    removed=tuple(sorted((60,412,third)));require(third in THIRDS,'One of eighteen fixed extensions');name=f'old_B23_add_{third}'
    problem=study.prepare(c['data'],c['certificate'],removed);b.save(name+'_problem.json',problem)
    b.begin(f'Add {third}: proof nodes; ETA unavailable because tree size is unknown',None)
    proof=study.prove(problem,b.guard,lambda n:b.progress(n,None),node_limit=LIMITS['nodes'],step_limit=LIMITS['steps'],attempt_limit=LIMITS['bound_attempts'],depth_limit=LIMITS['depth'],seconds=LIMITS['proof_seconds_per_trial'])
    b.save(name+'_tree.json',proof);entry=dict(third_inventory=third,removed_inventories=list(removed),producer_status=proof['status'],work=proof['work'],reason=proof['reason'])
    if proof['status']=='no-supported-contrast':
        b.begin(name+': independent negative-proof replay',len(proof['nodes']))
        q=study.verify(c['data'],c['certificate'],removed,proof,b.guard,b.progress,node_limit=LIMITS['nodes'],step_limit=LIMITS['steps']);b.save(name+'_verification.json',q)
        entry.update(status=q['verdict'],coverage=q)
    elif proof['status']=='control-table':
        b.begin(name+': exact physical witness',1);w=witness(c,problem,proof['witness'],removed);b.save(name+'_witness.json',w);q=w['certificate'];b.progress(1,1)
        entry.update(status=q['status'],changed_slots=len(q['moves']),participants=len(q['participants']),changed_ratio_inventory_ids=q['changed_ratio_inventory_ids'],changed_total_inventory_ids=q['changed_total_inventory_ids'],additional_uncertified_ids=q['additional_uncertified_ids'])
    else:require(proof['status']=='incomplete','Known producer status');entry['status']='inconclusive-resource'
    b.begin(name+': retained B22/B24 physical witnesses',len(retained));checks=[]
    for saved in retained:
        b.guard();q=study.verify_assignment(saved['cell']['data'],saved['assignment'],removed)
        require(q['status']=='verified-supported-control' and q['after_bins']==saved['baseline_bins'],'Known controls remain supported under weaker constraints')
        checks.append(dict(depth=saved['depth'],source_path=saved['source_path'],source_sha256=saved['source_sha256'],certificate=q));b.progress(len(checks),len(retained))
    b.save(name+'_retained_controls.json',checks)
    entry['common_control_verified']=entry['status']=='verified-supported-control' and [x['depth'] for x in checks]==['22','24']
    b.save(name+'_result.json',entry);return entry


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256 and sha(VALIDATION)==a.validation_sha256,'Frozen contract/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Same aggregate limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid';results=[]
    print(f'B6cu A | old B23 Q2/copy1 | eighteen triples containing 60/412\nOutput: {folder}\n900 s / 4 GiB / 128 MiB aggregate; one worker. Per trial: 30 s / 20000 nodes / 200000 steps / 1000000 attempts / depth 256.\nFirst useful witness per triple; full negative proof or explicit inconclusive. All twenty supports and seventeen equalities.\nRetained B22/B24 witnesses checked for each triple. No retries/resume.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION,PREPARATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,c,retained=inputs(b)
        for third in THIRDS:
            entry=run_trial(b,c,third,retained);results.append(entry);b.guard();print(f"[{len(results)}/18] add {third}: {entry['status']} | {entry['work']['nodes']} nodes | common control {entry['common_control_verified']}",flush=True)
        require(len(results)==18 and code()==v['code'],'Eighteen cases and unchanged code')
        status='completed' if all(e['status'] in ('verified-supported-control','verified-no-supported-contrast') for e in results) else 'completed-with-unresolved-cases'
        b.save('results.json',dict(status=status,bank='old',depth='23',inventories=identities,trials=results,family_enumerated=False,all_triples_tested=False,external_review=False,inferential_null=False))
        require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting')
        b.save('summary.json',dict(status=status,trials=results,counts=dict(Counter(e['status'] for e in results)),common_control_thirds=[e['third_inventory'] for e in results if e['common_control_verified']],elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0))
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure)
        b.save('summary.json',dict(status=status,trials=results,unresolved_thirds=list(THIRDS[len(results):]),verdict='unresolved',failure=failure));print(f'{status}: {e}; unresolved cases remain explicit.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cu-triple-denominator-feasibility-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at triple-feasibility readout; Next: Iban.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
