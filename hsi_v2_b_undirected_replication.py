"""B6cz: second fixed undirected physical-redistribution batch in old B23."""
import argparse,json,sys,time
from datetime import datetime,timezone
from fractions import Fraction as F
from pathlib import Path
import hsi_v2_b_undirected_redistributions as previous
from v2.predictive_growth import undirected_redistributions as study
from v2.predictive_growth import undirected_replication as comparison

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/undirected_replication'
PACKAGE=previous.BASE/'readout_20261104/package_index.json'
PACKAGE_SHA='C8A2AD8F6CA5CD853F41865A5A5A67B5CB3A318FE192F4FF20D66A6ED31848E4'
REFERENCE=previous.BASE/'B23_old_copy1_1024_physical_20261104'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cz_Undirected_Replication_v0.1.md'
AUTH=ROOT/'msgs/20261104T2108_iban_to-ariadna_b6cz-second-undirected-batch-go.md'
VALIDATION=BASE/'validation_20261104.json'
PREPARATION=BASE/'preparation_20261104.json'
CODE=list(dict.fromkeys([Path(__file__),Path(comparison.__file__),REPO/'tests/test_undirected_replication.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,attempts=8192,seed=202611040502,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==4096,'Complete B6cy package');b.begin('B6cy package integrity',4096)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,4096);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');require(manifest['status']=='completed' and manifest['code']==previous.code(),'Completed frozen B6cy code')
    first=read(REFERENCE/'pilot.json');verified=read(REFERENCE/'verification.json');summary=read(REFERENCE/'summary.json')
    require(verified['verdict']=='verified-undirected-redistributions' and not verified['additional_uncertified_ids'],'Certified first batch')
    require(first['planned_attempts']==1024 and first['seed']==previous.LIMITS['seed'] and first['summary']==summary['statistics'],'Bound first batch')
    c,problem,original,target=previous.inputs(b);require(problem==read(REFERENCE/'problem.json'),'Unchanged complete problem')
    require(original==F(31,40) and target==F(21211,43680),'Same fixed references')
    return c,problem,original,target,first


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New result directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Same aggregate limits')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6cz | old B23 Q2/copy1 | 8192 fixed physical redistributions, seed {LIMITS["seed"]}\nOutput: {folder}\n900 s / 4 GiB / 128 MiB; one worker. Tree, margins and literal repetitions fixed.\nAll attempts retained, including support loss. Original separate; no score-directed selection, replacement or deduplication.\nEvery draw physically recounted. No retry/resume; interrupted pilot remains incomplete.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION,PREPARATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        cell,problem,original,target,first=inputs(b);b.save('problem.json',problem)
        b.begin('Generate all prefixed physical permutations and polynomial bins',LIMITS['attempts'])
        result=study.build(cell['data'],cell['certificate'],LIMITS['attempts'],LIMITS['seed'],original,target,b.guard,b.progress);b.save('pilot.json',result)
        b.begin('Independent literal recount of all attempts, including lost support',LIMITS['attempts'])
        check=study.verify(cell['data'],cell['certificate'],result,LIMITS['attempts'],LIMITS['seed'],original,target,b.guard,b.progress);b.save('verification.json',check)
        require(check['attempts_checked']==8192 and check['bins_checked']==327680,'Complete physical verification')
        b.begin('Compare separate batches and verify saved-bin arithmetic',1)
        contrast=comparison.build(first,result);comparison_check=comparison.verify(first,result,contrast);b.save('comparison.json',contrast);b.save('comparison_verification.json',comparison_check);b.progress(1,1)
        b.guard();require(code()==v['code'],'Code remains frozen');require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting')
        status='completed';b.save('summary.json',dict(status=status,verdict=check['verdict'],statistics=result['summary'],original_score=str(original),b24_threshold=str(target),
            additional_uncertified_ids=check['additional_uncertified_ids'],elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,
            new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0,external_review=False,inferential_null=False,first_batch_sha256=sha(REFERENCE/'pilot.json'),pooled=False))
        q=result['summary'];c=q['conditional']['original_comparison']
        print(f"Completed: {check['verdict']}; {q['full_support']}/8192 with full support; original comparison below/equal/above {c['below']}/{c['equal']}/{c['above']}",flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='incomplete-pilot',failure=failure));print(f'{status}: {e}. No shorter pilot substituted and no automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cz-undirected-replication-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at undirected-pilot readout; Next: Iban.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
