"""B6db: fixed physical references in the second saved bank and comparison with old."""
import argparse,json,sys,time
from datetime import datetime,timezone
from fractions import Fraction as F
from pathlib import Path
import hsi_v2_b_undirected_depth_comparison as previous
import hsi_v2_b_count_table_search as source
from v2.predictive_growth import undirected_redistributions as engine
from v2.predictive_growth import undirected_depth_comparison as study
from v2.predictive_growth import undirected_bank_replication as bank_study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/undirected_bank_replication'
PACKAGE=previous.BASE/'readout_20261104/package_index.json'
PACKAGE_SHA='6739D3E1894DE8FF117F93A148AFFFFC92D9289BCE0E76A407AE357A861D92BA'
REFERENCE=previous.BASE/'B22_B24_8192_physical_with_saved_B23_20261104'
PLAN=ROOT/'docs/prereg/HSI_v2_B6db_Undirected_Bank_Replication_v0.1.md'
AUTH=ROOT/'msgs/20261104T2202_iban_to-ariadna_b6db-second-bank-go.md'
VALIDATION=BASE/'validation_20261104.json'
PREPARATION=BASE/'preparation_20261104.json'
CODE=list(dict.fromkeys([Path(__file__),Path(bank_study.__file__),REPO/'tests/test_undirected_bank_replication.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,attempts_per_new_depth=8192,total_new_attempts=24576,seeds={'22':202611040622,'23':202611040623,'24':202611040624},new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
ORIGINALS={'22':F(69061,122100),'23':F(3307,4200),'24':F(3109,4995)}
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==4162,'Complete B6da package');b.begin('B6da package integrity',4162)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,4162);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed B6da')
    saved=read(REFERENCE/'comparison.json');v=read(REFERENCE/'comparison_verification.json');summary=read(REFERENCE/'summary.json')
    require(v['verdict']=='verified-three-depth-marginal-comparison' and summary['verdict']=='verified-three-depth-physical-references','Verified saved old bank')
    identities,cells=source.inputs(b);new={c['depth']:c for c in cells if c['bank']=='new'};require(set(new)==set(study.DEPTHS),'Three new-bank sources')
    inventory_ids=[x['id'] for x in identities];require(len(inventory_ids)==20,'Same twenty common definitions')
    problems={d:engine.previous.prepare(c['data'],c['certificate']) for d,c in new.items()}
    for d,c in new.items():
        require(c['data']['inventory_ids']==inventory_ids,'Common ordered inventory domain')
        value=sum((F(p[1],sum(p)) for p in c['data']['expected']),F())/20;require(value==ORIGINALS[d],'Exact new-bank original '+d)
    return new,problems,saved


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New result directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes','workers')),'Same aggregate limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid';completed=[]
    print(f'B6db | new Q2/copy1 | B22, B23, B24: 8192 new physical redistributions each; old bank reused\nOutput: {folder}\nGLOBAL 900 s / 4 GiB / 128 MiB; one worker, 24576 new attempts.\nOwn trees/margins/repetitions, twenty common inventories, all support losses retained.\nEvery new draw physically recounted. No quota, deduplication, directed search, retry or resume.\nInterrupted work remains incomplete; marginal centers are not a joint trajectory.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION,PREPARATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        cells,problems,saved=inputs(b);b.save('problems.json',problems);pilots={};checks={}
        b.begin('Conservative certificate coverage for all possible participating pairs',3);coverage={}
        for i,d in enumerate(study.DEPTHS,1):
            coverage[d]=study.coverage(cells[d]['data'],cells[d]['certificate']);require(not coverage[d]['missing_ids'],'All potential participants certified '+d);b.progress(i,3)
        b.save('coverage.json',coverage)
        for d in study.DEPTHS:
            c=cells[d];count=LIMITS['attempts_per_new_depth'];seed=LIMITS['seeds'][d]
            b.begin(f'B{d}: generate all fixed physical permutations and polynomial bins',count)
            result=engine.build(c['data'],c['certificate'],count,seed,ORIGINALS[d],ORIGINALS['24'],b.guard,b.progress);b.save(f'B{d}_pilot.json',result)
            b.begin(f'B{d}: independent literal recount including support loss',count)
            check=engine.verify(c['data'],c['certificate'],result,count,seed,ORIGINALS[d],ORIGINALS['24'],b.guard,b.progress);b.save(f'B{d}_verification.json',check)
            require(check['attempts_checked']==8192 and check['bins_checked']==327680,'Full physical verification '+d)
            pilots[d]=result;checks[d]=check;completed.append(d);b.guard()
            print(f"B{d} completed: {result['summary']['full_support']}/8192 with all twenty supports",flush=True)
        b.begin('Three separate references: own-original ranks and exact center profiles',1)
        comparison=study.build(pilots);verification=study.verify(pilots,comparison);b.save('depth_comparison.json',comparison);b.save('depth_verification.json',verification);b.progress(1,1)
        require(verification['records_checked']==24576 and verification['saved_bins_checked']==983040,'Complete three-depth comparison')
        b.begin('Compare both saved banks: center peaks and own-original deviations',1)
        banks=bank_study.compare(saved,comparison);bank_check=bank_study.verify(saved,comparison,banks);b.save('comparison.json',banks);b.save('comparison_verification.json',bank_check);b.progress(1,1)
        b.guard();require(code()==v['code'],'Frozen code remains unchanged');require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting')
        status='completed';verdict='verified-three-depth-physical-references' if all(c['verdict']=='verified-undirected-redistributions' for c in checks.values()) else 'comparison-needs-certificates'
        b.save('summary.json',dict(status=status,verdict=verdict,completed_new_depths=completed,reused_bank='old',statistics={d:pilots[d]['summary'] for d in study.DEPTHS},b23_strict_peak=comparison['b23_strict_peak'],new_bins_physically_checked=983040,peak_agreement=banks['peak_agreement'],sign_pattern_agreement=banks['sign_pattern_agreement'],
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0,external_review=False,inferential_null=False,pooled=False,joint_peak_probability=None))
        print(f"Completed: {verdict}; strict B23 peak flags {comparison['b23_strict_peak']}",flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(engine.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='incomplete-depth-comparison',completed_new_depths=completed,failure=failure));print(f'{status}: {e}. Partial artifacts retained; no shorter batch or automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6db-undirected-bank-replication-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at second-bank readout; Next: Iban.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
