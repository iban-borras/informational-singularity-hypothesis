"""B6cv: complete old-B22/B23/B24 families under the common 60/156/412 rule."""
import argparse,json,sys,time
from datetime import datetime,timezone
from fractions import Fraction
from pathlib import Path
import hsi_v2_b_triple_denominator_feasibility as previous
import hsi_v2_b_count_table_search as source
from v2.predictive_growth import triple_assignment_family as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/triple_assignment_family'
PACKAGE=previous.BASE/'readout_20261104/package_index.json'
PACKAGE_SHA='0747F191AEEEBE473E0449BEA2FBF4323BB559FC05C0558F89FA230FB5DD605A'
REFERENCE=previous.BASE/'B23_old_copy1_eighteen_triples_20261104'
PAIR22=REPO/'results/hsi_v2/compatible_assignment_family/B22_old_copy1_60_412_family_20261103'
PAIR_LATER=REPO/'results/hsi_v2/assignment_family_transfer/B23_B24_old_copy1_60_412_families_20261104'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cv_Triple_Assignment_Family_v0.1.md'
AUTH=ROOT/'msgs/20261104T1109_iban_to-ariadna_b6cv-three-complete-families-go.md'
VALIDATION=BASE/'validation_20261104.json'
PREPARATION=BASE/'preparation_20261104.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_triple_assignment_family.py',*previous.CODE]))
REMOVED=(60,156,412)
TARGETS=(('old','22'),('old','23'),('old','24'))
INVENTORIES=previous.previous.INVENTORIES
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cells=3,producer_seconds=200,nodes=20000,steps=200000,bound_attempts=1000000,depth=256,tables=10000,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def select_cells(cells):
    chosen=[]
    for bank,depth in TARGETS:
        matches=[c for c in cells if (c['bank'],str(c['depth']))==(bank,depth)];require(len(matches)==1,'One cell per fixed target');c=matches[0];d=c['data'];cert=c['certificate']
        require(d['inventory_ids']==INVENTORIES and len(d['expected'])==20 and all(sum(p)>0 for p in d['expected']),'Same twenty supported inventories')
        require(len(d['donors'])=={'22':49,'23':51,'24':54}[depth] and len(d['rows'])=={'22':90,'23':96,'24':101}[depth],'Own frozen domain')
        require(len(cert['classes'])==5 and len(cert['contents'])==8,'Five by eight quotient');chosen.append(c)
    require(all(c['certificate']['contents']==chosen[0]['certificate']['contents'] for c in chosen),'Common literal catalog');return chosen


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==3974,'Complete B6cu package');b.begin('B6cu package integrity',3974)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,3974);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed B6cu code')
    known=read(REFERENCE/'old_B23_add_156_witness.json');require(known['certificate']['status']=='verified-supported-control','Known B23 triple witness')
    identities,cells=source.inputs(b);chosen=select_cells(cells);require([i['id'] for i in identities]==INVENTORIES,'Bound inventory identities')
    prepared=json.loads(PREPARATION.read_text(encoding='utf-8'))
    for c in chosen:
        depth=str(c['depth']);d=c['data'];cert=c['certificate'];p=next(x for x in prepared['cells'] if (x['bank'],x['depth'])==(c['bank'],depth))
        require(p['original_bins']==d['expected'] and p['contents']==cert['contents'] and p['class_sizes']==[len(g['members']) for g in cert['classes']],'Own prepared constraints')
        require(p['literal_margins']==[sum(d['words'][i]==w for i in d['donors']) for w in cert['contents']],'Own literal margins')
        reference=read(PAIR22/'family.json' if depth=='22' else PAIR_LATER/f'old_B{depth}_family.json')
        require(reference['status']=='complete-supported-family' and reference['inventory_ids']==INVENTORIES and (reference['bank'],reference['depth'])==('old',depth),'Own complete two-release reference')
        originals=[t['table'] for t in reference['tables'] if t['original_table']]
        require(originals==[[g['content_counts'] for g in cert['classes']]],'Original table identity')
        c['known_points']=[sum(t['table'],[]) for t in reference['tables']]
        if depth=='23':c['known_points'].append(sum(known['table'],[]))
        c['reference']=reference
    return identities,chosen


def run_cell(b,c,removed=REMOVED):
    name=f"{c['bank']}_B{c['depth']}";d=c['data'];cert=c['certificate'];problem=study.prepare(d,cert,removed);b.save(name+'_problem.json',problem)
    b.begin(name+': enumerate nodes; ETA unavailable because family size is unknown',None)
    proof=study.enumerate_tables(problem,b.guard,lambda n:b.progress(n,None),node_limit=LIMITS['nodes'],step_limit=LIMITS['steps'],attempt_limit=LIMITS['bound_attempts'],depth_limit=LIMITS['depth'],table_limit=LIMITS['tables'],seconds=LIMITS['producer_seconds'])
    b.save(name+'_tree.json',proof);entry=dict(bank=c['bank'],depth=c['depth'],producer_status=proof['status'],work=proof['work'],reason=proof['reason'])
    if proof['status']=='incomplete':entry.update(status='inconclusive-resource',partial_tables=len(proof['tables']),family_size_unknown=True,normalized=False)
    else:
        b.begin(name+': independent complete-tree verification',len(proof['nodes']))
        checked=study.verify(d,cert,removed,proof,b.guard,b.progress,node_limit=LIMITS['nodes'],step_limit=LIMITS['steps'],table_limit=LIMITS['tables']);b.save(name+'_coverage.json',checked)
        require({tuple(x) for x in c['known_points']}<={tuple(x) for x in proof['tables']},'Every previously known table included')
        result=study.family(problem,proof);b.begin(name+': physical multiplicities and tables',result['table_count'])
        mass=study.verify_multiplicities(d,cert,proof,result);b.save(name+'_multiplicities.json',mass);checks=[]
        for row in result['tables']:
            b.guard();words=study.quotient.lift(d['words'],[g['members'] for g in cert['classes']],cert['contents'],row['table']);q=study.verify_assignment(d,words,removed)
            require(q['after_bins']==row['bins']==study.quotient.evaluate(cert['polynomials'],row['table']),'Physical versus polynomial bins')
            require(row['totals']==q['after_totals'] and row['aligned_proportions']==[str(Fraction(a,n)) for (_,a),n in zip(q['after_bins'],q['after_totals'])],'Exact physical ratios')
            b.save(f"{name}_table_{row['table_id']:05d}_physical.json",dict(table_id=row['table_id'],assignment=words,certificate=q))
            checks.append(dict(table_id=row['table_id'],status=q['status'],changed_slots=len(q['moves']),participants=len(q['participants']),additional_uncertified_ids=q['additional_uncertified_ids']));b.progress(len(checks),result['table_count'])
        complete=all(q['status']=='verified-family-table' for q in checks)
        result.update(bank=c['bank'],depth=c['depth'],inventory_ids=d['inventory_ids'],removed_inventories=list(removed),physical_checks=checks);b.save(name+'_family.json',result)
        entry.update(status='verified-complete-supported-family' if complete else 'family-needs-certificates',coverage=checked,table_count=result['table_count'],physical_assignment_count=result['physical_assignment_count'],all_tables_physically_verified=complete,physical_checks=checks,known_table_inclusion_verified=True)
    b.save(name+'_result.json',entry);return entry


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output directory');require(sha(PLAN)==a.plan_sha256 and sha(VALIDATION)==a.validation_sha256,'Frozen contract/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Same aggregate limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid';results=[]
    print(f'B6cv | old B22, B23, B24 Q2/copy1 | complete families under 60/156/412\nOutput: {folder}\n900 s / 4 GiB / 128 MiB aggregate; one worker. Per producer: 200 s / 20000 nodes / 200000 steps / 1000000 attempts / depth 256 / 10000 tables.\nOwn margins and seventeen denominator values; all twenty supports. Include original and unchanged-proportion tables.\nPartial catalogs never normalized. No retry/resume.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION,PREPARATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        identities,cells=inputs(b)
        for c in cells:
            b.save(f"reference_B{c['depth']}.json",c['reference']);entry=run_cell(b,c);results.append(entry);b.guard()
            print(f"old B{c['depth']}: {entry['status']} | tables {entry.get('table_count','unknown')} | {entry['work']['nodes']} nodes",flush=True)
        require(len(results)==3 and code()==v['code'],'Three fixed blocks and unchanged code')
        status='completed' if all(e['status']=='verified-complete-supported-family' for e in results) else 'completed-with-unresolved-cells'
        b.save('results.json',dict(status=status,inventories=identities,cells=results,removed_inventories=list(REMOVED),external_review=False,inferential_null=False,peak_scores_computed=False))
        require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting')
        b.save('summary.json',dict(status=status,cells=results,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,solver_calls=0,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0))
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure)
        b.save('summary.json',dict(status=status,cells=results,unresolved_targets=[list(x) for x in TARGETS[len(results):]],verdict='unresolved',failure=failure));print(f'{status}: {e}; incomplete catalogs remain unresolved.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cv-triple-assignment-family-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at complete-family readout; Next: Iban.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
