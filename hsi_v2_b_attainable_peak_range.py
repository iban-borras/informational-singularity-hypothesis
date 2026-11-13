"""B6cw: exact attainable ranges on the three complete B6cv families."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_triple_assignment_family as previous
from v2.predictive_growth import attainable_peak_range as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/attainable_peak_range'
PACKAGE=previous.BASE/'readout_20261104/package_index.json'
PACKAGE_SHA='682B4F6283D0A009BCC44343BCA9A75C0C30D5358E13337C606874D703215DF6'
REFERENCE=previous.BASE/'B22_B23_B24_old_copy1_60_156_412_families_20261104'
HISTORY=REPO/'results/hsi_v2/inventory_contributions/B22_B23_B24_copy1_twenty_20261103/contributions.json'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cw_Attainable_Peak_Range_v0.1.md'
AUTH=ROOT/'msgs/20261104T1215_iban_to-ariadna_b6cw-attainable-peak-range-go.md'
VALIDATION=BASE/'validation_20261104.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_attainable_peak_range.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,tables=9,inventories=20,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==4024,'Complete B6cv package');b.begin('Saved package integrity',4024)
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,4024);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    manifest=read(REFERENCE/'manifest.json');require(manifest['status']=='completed' and manifest['code']==previous.code(),'Completed frozen B6cv code')
    families={}
    for d,count in zip(study.DEPTHS,(2,2,5)):
        f=read(REFERENCE/f'old_B{d}_family.json');coverage=read(REFERENCE/f'old_B{d}_coverage.json');mass=read(REFERENCE/f'old_B{d}_multiplicities.json')
        require(f['table_count']==count and coverage['verdict']=='verified-complete-supported-family' and mass['verdict']=='verified-physical-multiplicities','Verified complete family and mass')
        require(f['inventory_ids']==previous.INVENTORIES and f['removed_inventories']==[60,156,412],'Same twenty inventories and three releases')
        require([c['table_id'] for c in f['physical_checks']]==[r['table_id'] for r in f['tables']] and all(c['status']=='verified-family-table' and not c['additional_uncertified_ids'] for c in f['physical_checks']),'Every physical table verified')
        families[d]=f
    return families,read(HISTORY)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New result directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for p,h in v['evidence'].items():require(sha(ROOT/p)==h,'Validation evidence')
    require(all(LIMITS[k]==previous.LIMITS[k] for k in ('seconds','rss_bytes','output_bytes')),'Same aggregate limits')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6cw | old B22/B23/B24 Q2/copy1 | nine saved tables, twenty equally weighted inventories\nOutput: {folder}\n900 s / 4 GiB / 128 MiB; one worker. Exact intervals and conditional centers.\nNo new enumeration, source query or certificate. No retry/resume; interrupted output is not a completed result.',flush=True)
    try:
        for p in (PLAN,AUTH,VALIDATION):b.inputs[str(p)]=dict(sha256=sha(p),bytes=p.stat().st_size)
        families,history=inputs(b);b.begin('Exact table scores and family ranges',9)
        result=study.build(families,b.guard);b.save('ranges.json',result);b.progress(9,9)
        b.begin('Integer-bin verification and historical indicator binding',9)
        checked=study.verify(families,result,b.guard);binding=study.bind_history(families,history,result)
        require(checked['tables_checked']==9 and binding['inventory_depth_values']==60,'Full fixed scope')
        b.save('verification.json',dict(**checked,historical_binding=binding));b.progress(9,9);b.guard();require(code()==v['code'],'Code remains frozen')
        require(b.bytes==sum(p.stat().st_size for p in folder.iterdir() if p.is_file()),'Exact output byte accounting')
        b.save('summary.json',dict(status='completed',verdict=checked['verdict'],tables_checked=9,
            strict_peak_forced_by_families=result['strict_peak_forced_by_families'],strict_peak_forced_by_fixed_bins=result['strict_peak_forced_by_fixed_bins'],
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_source_queries=0,new_certificates=0,new_H_calls=0,global_P_calls=0,external_review=False));status='completed'
        print(f"Completed: exact family separation={result['strict_peak_forced_by_families']}; outer fixed-bin separation={result['strict_peak_forced_by_fixed_bins']}",flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,MemoryError) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cw-attainable-peak-range-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP at attainable-range readout; Next: Iban.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
