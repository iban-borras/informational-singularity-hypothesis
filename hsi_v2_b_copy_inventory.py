"""B6fi circuit-coherent inventory enumeration with separate validation."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import copy_inventory as study
from v2.predictive_growth.historical_bridge_certificate import require


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check',action='store_true');a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Approval gate')
    for e in cfg['inputs']:require(sha(ROOT/e['path'])==e['sha256'],'Frozen '+e['path'])
    cfg['charged_prior_seconds']=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(cfg['stage_start'])).total_seconds()
    if not a.check:a.output.mkdir(parents=True,exist_ok=False)
    b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now().astimezone()<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Main cutoff');native()
    b.guard=guard;status='stopped-invalid'
    print('B6fi |one F4 circuit; exhaustive birth assignments |900s/4GiB/128MiB whole stage |1 worker',flush=True)
    try:
        guard();source=next(x['word'] for x in json.loads((ROOT/cfg['source_path']).read_text()) if x['n']==4)
        prior=json.loads((ROOT/cfg['census_path']).read_text())
        if a.check:
            from v2.predictive_growth import copy_inventory_check as checker
            m=json.loads((a.output/'manifest.json').read_text());require(m['status']=='completed','Producer complete')
            for name,e in m['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Output integrity')
            result=json.loads((a.output/'result.json').read_text());b.log('verify','Independent event reconstruction and exhaustive recursive circuit evaluation')
            checker.verify(source,result,guard)
            require(json.loads((a.output/'gates.json').read_text())==dict(input_circuit_and_run_inventory=result['search']['status'],output_margins='NOT_EVALUATED',collision_contrast='NOT_EVALUATED'),'Unexecuted downstream gates')
        else:
            b.log('enumerate','All birth assignments; fixed syntax and complete run-word inventory')
            result=study.execute(guard)
        require(result['certificate']['source']==source,'Saved F4 identity')
        from v2.predictive_growth.donor_support_check import expected
        r=expected(source,guard)
        for key in ('units','classes','pairs'):require(r[key]==prior[key],'Parent donor catalogue')
        if a.check:
            receipt=dict(status='passed',manifest_sha256=sha(a.output/'manifest.json'),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak)
            with (a.output.parent/'independent_result_validation_20261112.json').open('x') as f:json.dump(receipt,f,indent=2)
        else:
            b.save('result.json',result);b.save('gates.json',dict(input_circuit_and_run_inventory=result['search']['status'],output_margins='NOT_EVALUATED',collision_contrast='NOT_EVALUATED'))
        status='completed';b.log('completed','Independent certificate/search verified' if a.check else 'Finite search saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
