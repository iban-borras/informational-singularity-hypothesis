"""B6cx A: bounded old-B23 peak-erasure search with physical verification."""
import argparse,json,sys,time
from datetime import datetime,timezone
from fractions import Fraction as F
from pathlib import Path
import hsi_v2_b_attainable_peak_range as previous
import hsi_v2_b_count_table_search as source
from v2.predictive_growth import peak_erasure_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/peak_erasure_feasibility'
PACKAGE=previous.BASE/'readout_20261104/package_index.json'
PACKAGE_SHA='FE3B46B571319497D48C124958B3ADF9F147EBD4EF95073D5942AA59F80BA2DE'
REFERENCE=previous.BASE/'B22_B23_B24_old_copy1_60_156_412_ranges_20261104'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cx_Peak_Erasure_Feasibility_v0.1.md'
AUTH=ROOT/'msgs/20261104T1551_iban_to-ariadna_b6cx-directed-peak-erasure-a.md'
VALIDATION=BASE/'validation_20261104.json'
PREPARATION=BASE/'preparation_20261104.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_peak_erasure_feasibility.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,producer_seconds=600,starts=32,seed_base=2026110400,
    moves_per_start=128,evaluations=250000,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==4045,'Complete B6cw package');b.begin('B6cw package integrity',4045)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,4045);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');require(manifest['status']=='completed' and manifest['code']==previous.code(),'Completed frozen B6cw code')
    ranges=read(REFERENCE/'ranges.json');target=F(ranges['by_depth']['24']['original_score']);require(target==F(21211,43680),'Exact B24 original threshold')
    checked=read(REFERENCE/'verification.json');require(checked['verdict']=='verified-attainable-peak-ranges' and checked['historical_binding']['inventory_depth_values']==60,'Bound historical statistic')
    identities,cells=source.inputs(b);selected=[c for c in cells if (c['bank'],str(c['depth']))==('old','23')];require(len(selected)==1,'One fixed old-B23 cell')
    c=selected[0];d=c['data'];cert=c['certificate'];require(d['inventory_ids']==ranges['inventory_ids'] and len(identities)==20,'Same twenty inventories')
    require(len(d['donors'])==51 and len(d['rows'])==96 and [len(g['members']) for g in cert['classes']]==[7,22,19,1,2] and len(cert['contents'])==8,'Own frozen physical domain')
    require(sum((F(p[1],sum(p)) for p in d['expected']),F())/20==F(ranges['by_depth']['23']['original_score'])==F(31,40),'Same original B23 score')
    problem=study.prepare(d,cert);require(problem['column_margins']==[2,2,5,13,13,10,5,1],'Own literal margins')
    return c,problem,target,ranges


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New result directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Same aggregate limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6cx A | old B23 Q2/copy1 | 51 donors, 5 x 8 table, twenty positive supports\nOutput: {folder}\n900 s / 4 GiB / 128 MiB; one worker. Producer: 600 s / 250000 evaluations / 32 prefixed starts / 128 moves per start.\nExact target 21211/43680; all denominator equalities released. First candidate physically checked.\nNo retry/resume. No candidate means inconclusive, never a proof of impossibility.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION,PREPARATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        cell,problem,target,ranges=inputs(b);b.save('problem.json',problem);b.save('reference_scores.json',dict(target=str(target),originals={d:o['original_score'] for d,o in ranges['by_depth'].items()}))
        initial=study.starts(problem,LIMITS['starts'],LIMITS['seed_base']);b.save('starts.json',initial)
        b.begin('Directed table evaluations; ETA unavailable because first witness stops search',None)
        result=study.search(problem,initial,target,b.guard,lambda n:b.progress(n,None),max_moves=LIMITS['moves_per_start'],evaluation_limit=LIMITS['evaluations'],seconds=LIMITS['producer_seconds']);b.save('search.json',result)
        witness=None;verdict='inconclusive-no-witness'
        if result['candidate'] is not None:
            b.begin('Independent physical recount and exact threshold verification',1)
            witness=study.verify_candidate(cell['data'],cell['certificate'],result['candidate'],target);b.save('witness.json',witness);b.progress(1,1);verdict=witness['status']
        b.guard();require(code()==v['code'],'Code remains frozen')
        require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting')
        status='completed';b.save('summary.json',dict(status=status,verdict=verdict,target=str(target),candidate_score=None if witness is None else witness['score'],
            original_b23=ranges['by_depth']['23']['original_score'],work=result['work'],stop_reason=result['stop_reason'],unvisited_start_indices=result['unvisited_start_indices'],
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0,
            external_review=False,global_optimum_proved=False,negative_proof=False))
        print(f"Completed: {verdict}; {result['work']['evaluations']} table evaluations; {result['work']['starts_entered']} starts entered; score {None if witness is None else witness['score']}",flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cx-peak-erasure-feasibility-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at feasibility readout; Next: Iban.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
