"""B6fl balanced saved post-H selection with unchanged proof engines."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import ROOT,Budget,sha
from v2.predictive_growth import post_h_ladder as study, balanced_ladder as selector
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
    b.guard=guard;status='stopped-invalid';bank=ROOT/cfg['bank'];sources={r['n']:r['word'] for r in json.loads((bank/'sources.json').read_text())}
    print('B6fl |6 balanced-selection strata F4/F5/F6 |cost before solving |900s/4GiB/128MiB |1 worker',flush=True)
    try:
        guard();prepared=[];costs=[]
        bank_summary=json.loads((bank/'summary.json').read_text());records={}
        for row in bank_summary['cases']:
            if row['kind']=='sweep':
                guard();saved=json.loads((bank/(row['case']+'.json')).read_text());records[row['case']]=dict(geometry=saved['geometry'],actual=saved['actual'])
        selection=selector.select(bank_summary,sources,records,guard)
        cases=selection['selected'];case_total=len(cases)
        if not a.check:b.save('selection_before_costs.json',selection)
        if a.check:
            from v2.predictive_growth import post_h_ladder_check as checker
            from v2.predictive_growth.copy_inventory_check import _render
            from v2.predictive_growth.post_h_inventory_check import _relaxed
            manifest=json.loads((a.output/'manifest.json').read_text());require(manifest['status']=='completed','Producer completion')
            for name,e in manifest['artifacts'].items():require(sha(a.output/name)==e['sha256'],'Output integrity')
        if a.check:
            from v2.predictive_growth.balanced_ladder_check import verify_selection
            require(selection==json.loads((a.output/'selection_before_costs.json').read_text()),'Saved selection')
            verify_selection(bank_summary,sources,records,selection,guard)
        for index,case in enumerate(cases):
            n=case['n'];name=case['case']
            guard();b.log('cost',f'{index+1}/{case_total} {name}; complete event certificate and exact candidate bound')
            trace=json.loads((bank/(name+'.json')).read_text())
            require(trace['geometry']==case['geometry'] and selector.balanced(trace['actual']),'Selected balanced geometry')
            require(trace['actual_description']['balance']['balanced'] is True,'Selected trace balance metadata')
            if a.check:
                record=json.loads((a.output/(name+'_prepared.json')).read_text());parent=checker.reconstruct(n,guard)
                require(record['parent']==parent and parent['source']==sources[n],'Parent ancestry')
                cert=checker.reconstruct_post(n,sources[n],trace,guard);require(record['certificate']==cert,'Post-H ancestry')
                estimate=record['cost'];expected=checker.cost(cert)
                require(estimate==dict(chars=len(cert['source']),runs=len(checker._slots(cert['source'])),largest_length_group=expected['maximum'],run_assignments=expected['total'],birth_variables=expected['births'],birth_assignments=2**expected['births'],C1_old_caps_eligible=expected['total']<=100000 and expected['maximum']<=8,C2_old_birth_cap_eligible=expected['births']<=16),'Independent cost')
                observed=[cert['nodes'][i]['value'] for i in cert['roots']]
                require(_render(cert,observed,guard)==cert['source'],'Observed C2 membership')
            else:
                parent,cert=study.prepare(n,trace,guard);require(parent['source']==sources[n],'Saved Fn source')
                estimate=study.cost(cert);b.save(name+'_prepared.json',dict(parent=parent,certificate=cert,cost=estimate))
            prepared.append((name,cert,estimate,trace['actual_description']['balance']));costs.append(dict(case=name,**estimate))
        duplicates={}
        for name,cert,_,_ in prepared:duplicates.setdefault(cert['source'],[]).append(name)
        duplicate_groups=sorted(names for names in duplicates.values() if len(names)>1)
        if a.check:require(duplicate_groups==json.loads((a.output/'duplicate_output_groups.json').read_text()),'Identical outputs')
        else:b.save('duplicate_output_groups.json',duplicate_groups)
        if a.check:require(costs==json.loads((a.output/'costs_before_solving.json').read_text()),'Cost-first record')
        else:b.save('costs_before_solving.json',costs)
        summary=[]
        for index,(name,cert,estimate,balance) in enumerate(prepared):
            guard();b.log('verify' if a.check else 'prove',f'{index+1}/{case_total} {name}; inventory/copy propagation, bounded fallback only')
            if a.check:
                result=json.loads((a.output/(name+'_proof.json')).read_text());proof=result['proof'];outcome=result['outcome']
                checker.verify_propagation(cert,proof,guard)
                if proof['status']=='singleton':expected=dict(C1='singleton-by-proof',C1_words=[cert['source']],C2_words='singleton-by-inclusion',C2_assignment_count=None,enumerated=0)
                elif not estimate['C1_old_caps_eligible']:expected=dict(C1='unresolved-cost-cap',C1_words=None,C2_words='unresolved',C2_assignment_count=None,enumerated=0)
                else:
                    total,words=_relaxed(cert,guard);require(total==estimate['run_assignments'],'Fallback coverage')
                    expected=dict(C1='singleton-by-enumeration' if len(words)==1 else 'mobile-relaxed',C1_words=words,C2_words='singleton-by-inclusion' if len(words)==1 else 'unresolved',C2_assignment_count=None,enumerated=total)
                require(outcome==expected,'Independent outcome')
            else:
                proof=study.propagate(cert,guard);outcome=study.finish(cert,estimate,proof,guard);b.save(name+'_proof.json',dict(proof=proof,outcome=outcome))
            summary.append(dict(case=name,chars=estimate['chars'],runs=estimate['runs'],balanced=balance['balanced'],candidate_assignments=estimate['run_assignments'],proof=proof['status'],actions=len(proof['actions']),C1=outcome['C1'],C1_sources=None if outcome['C1_words'] is None else len(outcome['C1_words']),C2=outcome['C2_words'],C2_assignment_count=None,enumerated=outcome['enumerated']))
        if a.check:
            require(summary==json.loads((a.output/'summary.json').read_text()),'Full ladder summary')
            with (a.output.parent/'independent_result_validation_20261113.json').open('x') as f:json.dump(dict(status='passed',manifest_sha256=sha(a.output/'manifest.json'),cases=case_total,missing_strata=len(selection['missing']),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak),f,indent=2)
        else:b.save('summary.json',summary)
        status='completed';b.log('completed','Selected states verified' if a.check else 'Selected states saved; separate checker next')
    finally:
        if not a.check:
            b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),elapsed_seconds=time.monotonic()-b.start,rss_peak_bytes=b.peak,invocation=[sys.executable,*sys.argv],artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
