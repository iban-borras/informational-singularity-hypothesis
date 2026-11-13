"""B6da: bounded B22/B24 physical references and saved B23 center comparison."""
import argparse,json,sys,time
from datetime import datetime,timezone
from fractions import Fraction as F
from pathlib import Path
import hsi_v2_b_undirected_replication as previous
import hsi_v2_b_count_table_search as source
from v2.predictive_growth import undirected_redistributions as engine
from v2.predictive_growth import undirected_depth_comparison as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/undirected_depth_comparison'
PACKAGE=previous.BASE/'readout_20261104/package_index.json'
PACKAGE_SHA='8AAAF71942538D17C5AE7430D238B17F622F36F008A9820F3CE9D675598F0C26'
REFERENCE=previous.BASE/'B23_old_copy1_8192_physical_20261104'
PLAN=ROOT/'docs/prereg/HSI_v2_B6da_Undirected_Depth_Comparison_v0.1.md'
AUTH=ROOT/'msgs/20261104T2136_iban_to-ariadna_b6da-depth-comparison-go.md'
VALIDATION=BASE/'validation_20261104.json'
PREPARATION=BASE/'preparation_20261104.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_undirected_depth_comparison.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,attempts_per_new_depth=8192,total_new_attempts=16384,seeds={'22':202611040522,'24':202611040524},new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
ORIGINALS={'22':F(653,2100),'23':F(31,40),'24':F(21211,43680)}
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==4123,'Complete B6cz package');b.begin('B6cz package integrity',4123)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,4123);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['code']==previous.code(),'Frozen completed B6cz')
    pilot=read(REFERENCE/'pilot.json');v=read(REFERENCE/'verification.json');summary=read(REFERENCE/'summary.json')
    require(v['verdict']=='verified-undirected-redistributions' and not v['additional_uncertified_ids'],'Verified saved B23')
    require(pilot['planned_attempts']==8192 and pilot['seed']==202611040502 and pilot['summary']==summary['statistics'],'Fixed second B23 batch only')
    identities,cells=source.inputs(b);old={c['depth']:c for c in cells if c['bank']=='old'};require(set(old)==set(study.DEPTHS),'Three old sources')
    inventory_ids=[x['id'] for x in identities];require(inventory_ids==pilot['inventory_ids'],'Same twenty inventory definitions')
    problems={d:engine.previous.prepare(c['data'],c['certificate']) for d,c in old.items()}
    require(problems['23']==read(REFERENCE/'problem.json'),'Exact reused B23 problem')
    for d,c in old.items():
        require(len(c['data']['inventory_ids'])==20 and c['data']['inventory_ids']==inventory_ids,'Complete common inventory domain')
        value=sum((F(p[1],sum(p)) for p in c['data']['expected']),F())/20;require(value==ORIGINALS[d],'Exact own original '+d)
    return old,problems,pilot


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New result directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes','workers')),'Same aggregate limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid';completed=[]
    print(f'B6da | old Q2/copy1 | B22 then B24: 8192 new physical redistributions each; B23 reused\nOutput: {folder}\nGLOBAL 900 s / 4 GiB / 128 MiB; one worker, 16384 new attempts.\nOwn trees/margins/repetitions, twenty common inventories, all support losses retained.\nEvery new draw physically recounted. No quota, deduplication, directed search, retry or resume.\nInterrupted work remains incomplete; marginal centers are not a joint trajectory.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION,PREPARATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        cells,problems,saved=inputs(b);b.save('problems.json',problems);pilots={'23':saved};checks={}
        b.begin('Conservative certificate coverage for all possible participating pairs',3);coverage={}
        for i,d in enumerate(study.DEPTHS,1):
            coverage[d]=study.coverage(cells[d]['data'],cells[d]['certificate']);require(not coverage[d]['missing_ids'],'All potential participants certified '+d);b.progress(i,3)
        b.save('coverage.json',coverage)
        for d in ('22','24'):
            c=cells[d];count=LIMITS['attempts_per_new_depth'];seed=LIMITS['seeds'][d]
            b.begin(f'B{d}: generate all fixed physical permutations and polynomial bins',count)
            result=engine.build(c['data'],c['certificate'],count,seed,ORIGINALS[d],ORIGINALS['24'],b.guard,b.progress);b.save(f'B{d}_pilot.json',result)
            b.begin(f'B{d}: independent literal recount including support loss',count)
            check=engine.verify(c['data'],c['certificate'],result,count,seed,ORIGINALS[d],ORIGINALS['24'],b.guard,b.progress);b.save(f'B{d}_verification.json',check)
            require(check['attempts_checked']==8192 and check['bins_checked']==327680,'Full physical verification '+d)
            pilots[d]=result;checks[d]=check;completed.append(d);b.guard()
            print(f"B{d} completed: {result['summary']['full_support']}/8192 with all twenty supports",flush=True)
        b.begin('Three separate references: own-original ranks and exact center profiles',1)
        comparison=study.build(pilots);verification=study.verify(pilots,comparison);b.save('comparison.json',comparison);b.save('comparison_verification.json',verification);b.progress(1,1)
        require(verification['records_checked']==24576 and verification['saved_bins_checked']==983040,'Complete three-depth comparison')
        b.guard();require(code()==v['code'],'Frozen code remains unchanged');require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting')
        status='completed';verdict='verified-three-depth-physical-references' if all(c['verdict']=='verified-undirected-redistributions' for c in checks.values()) else 'comparison-needs-certificates'
        b.save('summary.json',dict(status=status,verdict=verdict,completed_new_depths=completed,reused_depth='23',statistics={d:pilots[d]['summary'] for d in study.DEPTHS},b23_strict_peak=comparison['b23_strict_peak'],new_bins_physically_checked=655360,
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0,external_review=False,inferential_null=False,pooled=False,joint_peak_probability=None))
        print(f"Completed: {verdict}; strict B23 peak flags {comparison['b23_strict_peak']}",flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(engine.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='incomplete-depth-comparison',completed_new_depths=completed,failure=failure));print(f'{status}: {e}. Partial artifacts retained; no shorter batch or automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6da-undirected-depth-comparison-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at depth-comparison readout; Next: Iban.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
