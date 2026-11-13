"""B6ao v0.2: frozen predictors on twelve certified distance-family controls."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_block_profile_prediction as previous
from v2.predictive_growth import fixed_predictor_distance as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/fixed_predictor_distance'
SOURCE=previous.BASE/'B23_two_cohorts_20261031'
OLD_BASE=REPO/'results/hsi_v2/fixed_predictor_robustness'
PACKAGE=OLD_BASE/'readout_20261031/package_index.json'
PACKAGE_SHA='DF364D76EB2134B02EBC9A6F4132E167099602D8B9A24635040EDE95E63C2974'
MODEL_SHA='F359890399716A488685022CC763B016D0F4FBB82D484CB736800183148AE21B'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ao_Fixed_Predictor_Robustness_v0.2.md'
AUTH=ROOT/'msgs/20261031T1219_iban_to-ariadna_b6ao-v02-correction-go.md'
VALIDATION=BASE/'validation_20261031.json'
CODE=[Path(__file__),Path(study.__file__),REPO/'tests/test_fixed_predictor_distance.py',REPO/'v2/predictive_growth/fixed_predictor_robustness.py',*previous.CODE]
LIMITS={k:previous.LIMITS[k] for k in ('seconds','rss_bytes','nodes','payload_bytes','output_bytes','metadata_bytes','rope_seconds','workers')}
LIMITS.update(windows=64,controls=12,controls_per_family=6,fixed_pairs=12)
GEOMETRIES=previous.GEOMETRIES
sha,require=previous.sha,previous.require
Budget=previous.Budget


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def run(b):
    package=b.read(PACKAGE,PACKAGE_SHA);identities={r['path']:r['sha256'] for r in package['entries']}
    for row in package['entries']:
        p=ROOT/row['path'];require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Prior artifact identity: '+row['path']);b.guard()
    def read(p,binary=False):return b.read(p,identities[p.relative_to(ROOT).as_posix()],binary)
    old=read(previous.SOURCE_AL/'admission.json');cert=read(previous.SOURCE_AL/'source_certificate.json')
    saved=read(OLD_BASE/'B23_four_families_20261031/admission.json')
    proposal_raw=read(OLD_BASE/'readout_20261031/support_capacity_diagnostic.json',True);proposal=json.loads(proposal_raw)
    b.save('fixed_proposal.json',proposal_raw)
    require(cert['terminal_state']==0,'Source state');payload=read(Path(cert['path']),True)
    model_bytes=read(SOURCE/'models.json',True);require(study.prior.digest(model_bytes)==MODEL_SHA,'Frozen model identity')
    b.save('models.json',model_bytes);models=json.loads(model_bytes);b.event('B6an models frozen byte-for-byte; no fit',1)
    g=study.trace.core.graph.decode(payload,128<<20)
    def guard():b.guard();require(len(g.nodes)<=8000000,'Admission node budget')
    def notify(phase,n):
        if not phase.startswith('Source windows') or n%8==0:b.event(phase,n)
    admission=study.admit(g,GEOMETRIES,old['baseline_descriptors'],saved,proposal,guard,notify)
    b.save('admission.json',admission)
    if admission['status']!='admitted':return dict(status=admission['status'],new_response_cells=0,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)
    inputs={r['label']:g.encode(128<<20,r['root']) for r in admission['accepted']}
    b.save('source_certificate.json',dict(source=cert,control_payload_sha256={k:study.prior.digest(v) for k,v in inputs.items()},
        old_package_sha256=PACKAGE_SHA,model_sha256=MODEL_SHA,selection_before_responses=True))
    del g;gc.collect();baseline={};rows=[];index=0
    marks=[m for item in admission['accepted'] for m in item['marks']]
    for policy in GEOMETRIES:
        index+=1;b.event(f'Cell {index}/26 baseline {policy}',0)
        baseline[policy],_=previous.cell(b,dict(label='baseline',split='reference',marks=marks),payload,policy,old['baseline_descriptors'][policy],
            expected=read(previous.SOURCE_AM/('baseline_'+policy+'_Graph.json')))
    for item in admission['accepted']:
        for policy in GEOMETRIES:
            index+=1;b.event(f'Cell {index}/26 {item["family"]} {item["label"]} {policy}',0)
            _,row=previous.cell(b,item,inputs[item['label']],policy,old['baseline_descriptors'][policy],baseline[policy],models)
            require(sha(b.folder/'models.json')==MODEL_SHA,'Model mutation');rows.append(row)
    families={r['label']:r['family'] for r in admission['accepted']};scores=study.score(rows,families)
    costs={k:sum(r['timings']['Graph'].get(k,0) for r in rows) for k in ('source_reconstruction','first_pass','feature_extraction','inference','second_pass_oracle')}
    scores.update(graph_cost_seconds=costs,conditional_compute_saving=costs['feature_extraction']+costs['inference']<costs['second_pass_oracle'])
    b.save('evaluation.json',rows);b.save('scores.json',scores)
    return dict(status='completed',new_response_cells=24,reference_cells=2,new_fit_rows=0,models_sha256=MODEL_SHA,
        candidate_gates={k:v['passed'] for k,v in scores['gates'].items()},elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args();folder=a.run_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validation binding')
    for path,d in v['evidence'].items():require(sha(ROOT/path)==d,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6ao v0.2 | 2 families x 6 disjoint swaps x 2 policies + 2 references = 26 cells\nFrozen B6an models; no fit. Output: {folder}\n'
        'One worker | 3600 s | 4 GiB RAM | 128 MiB outputs | no resume or automatic retry; interruption preserves partial evidence only.\n'
        'ETA unavailable: compressed costs vary. Forecasts persist before H2 targets.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));raise
    finally:b.save('manifest.json',dict(schema='b6ao-frozen-distance-v02',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,geometries=GEOMETRIES,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: readout only; no refit or next study automatic.',flush=True)


if __name__=='__main__':main()
