"""B6eg bounded metacontrol of fixed-slot genealogical conditioning."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from hsi_v2_b_seam_repair import Budget, ROOT, sha
from v2.predictive_growth import genealogical_control as study
from v2.predictive_growth.historical_bridge_certificate import require, Limit


def execute(b,cfg):
    b.save('criteria_before_filtering.json',dict(levels=study.LEVELS,observed=[0,1,0,1]*2,
        primary='B6ef same-content lag1 on fixed base-origin edges',copies=[1,2,4],
        historical_queries=0,exposure='B6ef synthetic catalog already exposed',
        C4_is_value_anchor_not_genealogy=True,coarser_levels_do_not_waive_mandatory_relations=True))
    all_results=[];first=None;edge_ids=None
    for copies in (1,2,4):
        b.guard();path=ROOT/cfg['prior_run']/f'balanced_copies{copies}.json'
        require(path.stat().st_size<=1<<20,'Bounded saved synthetic catalog')
        source=json.loads(path.read_text(encoding='utf8'))
        require(source['copies']==copies and source['feasible']==36 and source['weights']==[1]*4,'Frozen synthetic domain')
        edges=[{k:v for k,v in row.items() if k!='physical_count'} for row in source['support']]
        if edge_ids is None:edge_ids=edges
        else:require(edges==edge_ids,'Fixed observable support across whole copies')
        prior=None;levels=[]
        for level in study.LEVELS:
            b.guard();b.log('filter',f'{copies} whole copies; {level["name"]}; fixed36 origin assignments')
            out=study.filter_level(source['records'],level,[0,1,0,1]*2)
            b.save(f'copies{copies}_{level["name"]}.json',out)
            require(out['feasible']==level['expected'] and out['gate']==level['gate'],'Fixed cardinality and gate predictions')
            selected={tuple(x) for x in out['assignments']}
            if prior is not None:require(selected<prior,'Strict nested same-slot family')
            prior=selected;levels.append(out)
        if first is None:first=levels
        else:require(levels==first,'Identical complete families/spectra under copying')
        all_results.append(dict(copies=copies,levels=levels))
    b.save('replication_and_nesting.json',dict(verified=True,fixed_base_origin_support=edge_ids,whole_copies=[1,2,4],
        levels_per_copy=5,strict_inclusions_per_copy=4,observable_relabelled=False))
    observed=[0,1,0,1]*2;opposite=[1,0,1,0]*2
    c3=first[3]
    require({tuple(a) for a in c3['assignments']}=={tuple(observed),tuple(opposite)},'Explicit mobile/constant-score witness')
    require(c3['spectrum']==[dict(numerator=0,denominator=1,assignments=2)],'C3 primary constant zero')
    # Gate fixtures are diagnoses, not fabricated historical certificates.
    gates=dict(unknown=study.gate([observed],[0],observed,unresolved=True),
        empty=study.gate([],[],observed),observed_outside=study.gate([opposite],[0],observed))
    require(gates==dict(unknown='unresolved',empty='invalid-empty',observed_outside='invalid-observed-outside'),'No false independence or mobility verdict')
    b.save('gate_controls.json',gates)
    return dict(status='completed',synthetic_metacontrol_only=True,historical_queries=0,H_P_passes=0,
        input_catalogs=3,level_cases=15,cardinalities=[x['feasible'] for x in first],
        gates=[x['gate'] for x in first],whole_copy_invariance=True,strict_nested_families=True,
        historical_cohort_certified=False,historical_null_law_validated=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();cfg=json.loads(args.validation.read_text(encoding='utf8'));require(cfg['status']=='approved','Concrete auditor gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print(f'B6eg | synthetic saved-catalog metacontrol |15level-cases |900s/4GiB/128MiB | output {args.output} | no resume; partial cases retained',flush=True)
    try:
        result=execute(b,cfg);b.save('summary.json',result);status=result['status']
        b.log('completed','Definition metacontrol saved; independent result review next; no historical score')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events)
        b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),invocation=[sys.executable,*sys.argv],
            elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,
            rss_peak_bytes=b.peak,workers=1,limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),
            artifacts={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in args.output.iterdir() if f.is_file()}))


if __name__=='__main__':main()
