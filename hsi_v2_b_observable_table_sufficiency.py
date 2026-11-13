"""B6ds: exact table-sufficiency diagnostic on the twelve frozen masked views."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time
import hsi_v2_b_context_prediction_evaluation as previous
from v2.predictive_growth import observable_table_sufficiency as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/observable_table_sufficiency'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ds_Observable_Table_Sufficiency_v0.1.md'
AUTH=previous.AUTH
PACKAGE=previous.BASE/'readout_20261106/package_index.json'
PACKAGE_SHA='AA9070F49DEBDED351ED03FEDF8C6ACF251E883EA82E72EA41829BC40FFC44AC'
REFERENCE=previous.BASE/'B23_B24_frozen_forecasts_20261106'
VALIDATION=BASE/'validation_20261106.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_observable_table_sufficiency.py',*previous.CODE]))
sha,require=previous.sha,previous.require
CHECKPOINT=previous.CHECKPOINT
LIMITS={**previous.LIMITS,'target_original_scores':0,'opened_originals_rechecked':8,'estimated_execution_seconds':120,'new_draws':0,'views':12,'inventory_blocks':240}


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior);self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify inherited evaluation package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        path=ROOT/e['path'];require(path.stat().st_size==e['bytes'] and sha(path)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    ids={e['path']:e['sha256'] for e in package['entries']}
    read=lambda path:b.read(path,ids[path.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');receipt=read(previous.BASE/'result_validation_receipt_20261106.json')
    require(m['status']=='completed' and m['failure'] is None and m['code']==previous.code(),'Frozen completed B6dr')
    require(receipt['status']=='validated' and receipt['manifest_sha256']==sha(REFERENCE/'manifest.json'),'Validated B6dr')
    views={f'{bank}:copy{c}:{d}':read(previous.MASKED/f'{bank}_copy{c}_{d}_view.json') for bank in ('old','new') for c in (1,2) for d in (22,23,24)}
    originals=read(REFERENCE/'originals.json')
    require(set(originals)=={k for k in views if not k.endswith(':22')},'Eight already opened originals')
    return views,originals


def execute(b):
    views,originals=inputs(b);cells={};checks={};b.begin('Certify complete crosspath blocks',12)
    for i,(key,v) in enumerate(views.items(),1):
        b.guard();r=study.certify(v);require(r['table_shape']==[5,8] and r['checked_inventory_blocks']==20,'Fixed vocabulary')
        cells[key]=r
        if key in originals:
            if r['complete']:
                table,bins=study.table_bins(v,originals[key]['recipe']);require(bins==originals[key]['bins'],'Original table products equal physical bins')
                checks[key]=dict(status='checked',table=table,bins=bins,score=originals[key]['score'])
            else:checks[key]=dict(status='not-checked-certificate-incomplete')
        b.progress(i,12)
    require(len(cells)==12 and sum(c['checked_inventory_blocks'] for c in cells.values())==240,'Complete domain')
    result=dict(status='table-sufficient-certified' if all(c['complete'] for c in cells.values()) else 'not-certified-by-complete-block-test',cells=cells,original_checks=checks,
        retrospective_diagnostic=True,causal_attribution_of_prediction_failure=False,model_changed=False,new_draws=0,new_target_original_scores=0,
        new_payload_reads=0,known_domain_only=True)
    b.save('certificates.json',result);return result


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);args=p.parse_args();folder=args.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New diagnostic directory')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved diagnostic')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior and prior+120+30<=900 and (CHECKPOINT-datetime.now(timezone.utc)).total_seconds()>=900-prior,'Full estimate and checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6ds | twelve fixed views,240 crosspath blocks | no fitting or draws\nOutput:{folder}\n900s/4GiB/128MiB incl prior{prior}s;30s/20MiB reserved,one worker,no resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=execute(b);require(code()==v['code'],'Frozen code after diagnostic');b.guard();status='completed'
        print('Completed: '+result['status']+'. Validate the finite observable certificate; no predictor repair.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid'
        print('STOP: '+failure+'. Preserve partial output; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-observable-table-sufficiency-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,
            elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
            artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


if __name__=='__main__':main()
