"""B6t: exact cut map and bounded constructed witnesses for the saved B6q pair."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_global_h_core_certificate as old
from v2.predictive_growth import cut_survival as core, copy_reactivation as response


PLAN = old.ROOT/'docs/prereg/HSI_v2_B6t_Cut_Survival_v0.1.md'
AUTH = old.ROOT/'msgs/20261027T0030_iban_to-ariadna_b6t-cut-survival-go.md'
VALIDATION = old.BASE/'b6t_validation_20261027.json'
CODE = [*old.CODE,Path(__file__),*(old.REPO/'v2/predictive_growth'/f'{n}.py' for n in
        ('cut_survival','copy_reactivation','ordered_provenance_oracle')),
        old.REPO/'tests/test_cut_survival.py']


def code():
    return {p.relative_to(old.ROOT).as_posix():old.sha(p.read_bytes()) for p in CODE}


def pair(budget):
    m = json.loads(budget.read(old.Q/'manifest.json',
        '932FDA48F8BB3B85EB7AABB24B361BA4A906303DCDED9DF6745720A054858A29'))
    def read(name): return budget.read(old.Q/name,m['artifacts'][name])
    actual,ideal = (read('exception_669_'+n+'.txt').decode('ascii') for n in ('source','model'))
    certificate = json.loads(read('exception_certificate.json'))
    leaf, = certificate['cores']
    old.require(certificate['class_key']=='b24-c0003' and leaf['score_id']==669
                and leaf['type']==[9,9] and len(actual)==129,'Fixed core identity')
    old.require(old.differences(actual,ideal)==leaf['differences'],'Complete saved difference set')
    points = core.delta(actual,ideal)
    old.require(points==[61,67,81,85,103,105],'Fixed D differs')
    return actual,ideal,points


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['run','verify'],required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--verify-dir',type=Path)
    p.add_argument('--plan-sha256',required=True)
    p.add_argument('--validation-sha256',required=True)
    p.add_argument('--manifest-sha256')
    p.add_argument('--execute',action='store_true')
    a = p.parse_args(); a.run_dir = a.run_dir.resolve()
    old.require(a.execute,'Explicit --execute required')
    if a.stage=='verify': old.require(a.verify_dir and a.manifest_sha256,'Verify folder and run identity required')
    folder = old.fresh(a.run_dir if a.stage=='run' else a.verify_dir)
    budget = old.Budget(); results = []; records = []
    print(f'B6t {a.stage}: fixed pair, 643 constructed contexts | workers 1 | no resume\n'
          f'Limits: 120 s, 512 MiB | no historical source navigation\nOutput: {folder}',flush=True)
    try:
        budget.read(PLAN,a.plan_sha256.upper())
        validation = json.loads(budget.read(VALIDATION,a.validation_sha256.upper()))
        old.require(validation['status']=='validated' and validation['code']==code(),'Validated code differs')
        for rel,h in validation['inputs'].items(): budget.read(old.ROOT/rel,h)
        if a.stage=='verify':
            m = json.loads(budget.read(a.run_dir/'manifest.json',a.manifest_sha256.upper()))
            old.require(m['status']=='completed' and m['code']==code(),'Run identity/status')
            for rel,entry in m['inputs'].items(): budget.read(old.ROOT/rel,entry['sha256'])
            for name,h in m['artifacts'].items():
                old.require(Path(name).name==name,'Artifact path')
                budget.read(a.run_dir/name,h)
            records = json.loads((a.run_dir/'certificates.json').read_text())
        actual,ideal,points = pair(budget)
        mapping = core.cut_map(points,len(actual),old.GEOMETRY[2])
        if a.stage=='verify':
            old.require(mapping==json.loads((a.run_dir/'cut_map.json').read_text()),'Saved conditional map differs')
        old.dump(folder/'cut_map.json',mapping)
        specs = core.cases(len(actual),old.GEOMETRY[2])
        old.require(len(specs)==643 and (a.stage=='run' or len(records)==len(specs)),'Fixed bank size')
        phase = time.monotonic()
        for i,spec in enumerate(specs):
            g,start = core.build(actual,spec,old.GEOMETRY); budget.graph = g; budget.guard()
            payload = g.encode(16 << 20)
            expected = core.prediction(points,len(actual),spec,old.GEOMETRY[2])
            metadata = dict(case=spec,source_sha256=old.sha(payload),source_chars=g.summaries[g.root].chars,
                            core_start=start,prediction=expected)
            if a.stage=='run':
                cert = response.certify(g,g.root,start,actual,ideal,old.GEOMETRY,budget.guard)
                records.append(dict(**metadata,certificate=cert))
            else:
                row = records[i]; cert = row['certificate']
                old.require({k:v for k,v in row.items() if k!='certificate'}==metadata,'Fixture identity/prediction')
                response.verify(old.Source(payload,budget.guard),cert,actual,ideal,start,old.GEOMETRY,budget.guard)
            core.check_prediction(cert,expected,start)
            results.append(dict(name=spec['name'],family=spec['family'],cut=spec['cut'],
                retained=expected['retained'],output_differences=cert['output_difference_count']))
            if (i+1)%64==0 or i+1==len(specs):
                elapsed = time.monotonic()-phase; rate = (i+1)/max(elapsed,1e-9)
                print(f'{a.stage}: {i+1}/{len(specs)} contexts | {elapsed:.1f} s | {rate:.1f} contexts/s | '
                      f'ETA {(len(specs)-i-1)/rate:.1f} s | peak {budget.peak/(1<<20):.1f} MiB | workers 1',flush=True)
        if a.stage=='run': old.dump(folder/'certificates.json',records)
        budget.guard(); status,error = 'completed',None
    except (ValueError,OSError,KeyError,old.Limit,old.graph.Unresolved) as exc:
        status = 'resource-unresolved' if isinstance(exc,old.Limit) else 'stopped-invalid'; error = str(exc)
    families = defaultdict(lambda:dict(cases=0,positive=0,zero=0,output_images=0))
    for row in results:
        f = families[row['family']]; f['cases'] += 1; f['output_images'] += row['output_differences']
        f['positive' if row['output_differences'] else 'zero'] += 1
    summary = dict(stage=a.stage,status=status,error=error,checked_contexts=len(results),families=dict(families),
        results=results,active_seconds=time.monotonic()-budget.start,sampled_peak_rss_bytes=budget.peak,
        historical_state_reads=0,historical_occurrences_tested=0,large_full_H_outputs_computed=0,
        claim='constructed possibility for the saved pair; no historical occurrence or frequency claim')
    old.dump(folder/'summary.json',summary)
    old.dump(folder/'manifest.json',dict(schema='b6t-cut-survival-v1',status=status,command=sys.argv,
        created_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,limits=old.LIMITS,
        inputs=budget.inputs,code=code(),artifacts={f.name:old.sha(f.read_bytes()) for f in folder.iterdir() if f.is_file()}))
    print(f'{status} | {len(results)} contexts | {summary["active_seconds"]:.3f} s | '
          f'peak {budget.peak/(1<<20):.1f} MiB\nReport: {folder/"summary.json"}\n'
          f'STOP: {error or "fixed bank complete; no historical search follows"}',flush=True)
    return 0 if status=='completed' else 2


if __name__=='__main__':
    raise SystemExit(main())
