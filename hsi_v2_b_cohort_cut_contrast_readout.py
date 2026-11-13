"""Reconcile B6ah saved cases and exact paired policy interactions, without H updates."""
import argparse
from datetime import datetime,timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path

import hsi_v2_b_cohort_cut_contrast as experiment
from v2.predictive_growth import interiteration_lineages as core


ROOT=Path(__file__).resolve().parent.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
def require(ok,reason):
    if not ok:raise ValueError(reason)
def rational(x):
    if x is None:return None
    x=Fraction(x);return dict(numerator=x.numerator,denominator=x.denominator,decimal=float(x))
def gain(obs):
    return Fraction(obs['transformed_bits'],obs['predecessor_bits']) if obs['predecessor_bits'] else None


def reconcile(run,digest):
    require(sha(run/'manifest.json')==digest.upper(),'Run manifest identity')
    m=read(run/'manifest.json');s=read(run/'summary.json')
    require(m['schema']=='b6ah-cohort-cut-v1' and m['status']==s['status'],'Schema/status')
    for name,h in m['artifacts'].items():require(Path(name).name==name and sha(run/name)==h,'Artifact: '+name)
    for name,h in m['code'].items():require(sha(ROOT/name)==h,'Code: '+name)
    for name,x in m['inputs'].items():
        p=Path(name);require(p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],'Input: '+name)
    require(m['geometries']=={k:list(v) for k,v in experiment.GEOMETRIES.items()},'Policies')
    require(read(run/'selection_before_payload.json')==experiment.selection(experiment.N22),'Fixed selection')
    old=core.selection(experiment.N22);selection=read(run/'selection_before_payload.json')
    all_windows=sorted([(w['start'],w['stop']) for w in old]+
        [(w['start'],w['stop']) for group in selection.values() for w in group])
    require(all(a[1]<=b[0] for a,b in zip(all_windows,all_windows[1:])),'Cross-cohort overlap')
    expected=['baseline_shifted']+[f'{c}_{k}_{p}' for c in ('A','B') for k in ('rotate','reverse') for p in ('original','shifted')]
    existing={name:read(run/(name+'_result.json')) for name in expected if (run/(name+'_result.json')).exists()}
    require(len(existing)==s['cases'],'Saved case count')
    require(sum(e['status']=='verified-observables' for e in existing.values())==s['verified_cases'],'Verified count')
    require(sum(not e['admissible'] for e in existing.values())==s['invalid_cases'],'Invalid count')
    if s['status']=='completed':require(len(existing)==len(expected),'Completed scope')
    original=read(run/'baseline_original_reused.json') if (run/'baseline_original_reused.json').exists() else None
    if original:
        require(original['status']=='verified-observables' and [x['depth'] for x in original['verification']]==[23,24],
                'Reused baseline verification')
        source=original['initial_summary']
    else:source=None
    controls={};initial={}
    for cohort in ('A','B'):
        p=run/f'cohort_{cohort}.json'
        if not p.exists():continue
        data=read(p);sample=data['sample'];windows=selection[cohort]
        require(len(sample)==len(windows) and all(all(a[k]==b[k] for k in b) for a,b in zip(sample,windows)),
                'Sample identity/coordinates')
        require([c['name'] for c in data['controls']]==['rotate','reverse'],'Controls')
        for c in data['controls']:
            key=f'{cohort}_{c["name"]}';controls[key]=c;f=run/(key+'_initial.json')
            if not f.exists():continue
            d=read(f);initial[key]=d;assignment=c['assignment']
            require(d['assignment']==assignment and sorted(assignment)==list(range(len(windows))),'Assignment bijection')
            require(all(sample[i]['delta']==sample[j]['delta'] for i,j in enumerate(assignment)),'Delta groups')
            if source:require(all(d['initial_summary'][k]==source[k] for k in ('chars','bits','ones','delta')),'Inventory totals')
            require(d['admissible']==(d['initial_summary']['low']>=0),'Admission')
            require(0<=d['changed_masks']<=d['changed_slots']<=len(windows),'Word/mask mobility')
            if len({v['sha256'] for v in sample})==len(sample):
                require(d['changed_slots']==sum(i!=j for i,j in enumerate(assignment)),'Distinct-word mobility')
            if len({v['mask_sha256'] for v in sample})==len(sample):
                require(d['changed_masks']==sum(i!=j for i,j in enumerate(assignment)),'Distinct-mask mobility')
            require(len(d['ledger'])==len(windows),'Ledger length')
            for i,entry in enumerate(d['ledger']):
                j=assignment[i]
                require(entry==dict(slot=i,origin=j,source_chars=[windows[j]['start'],windows[j]['stop']],
                    assigned_chars=[windows[i]['start'],windows[i]['stop']]),'Initial ledger')
    verified={};invalid=[]
    for name,e in existing.items():
        case=e['case'];policy=case['policy'];require(e['geometry']==list(experiment.GEOMETRIES[policy]),'Case policy')
        if not e['admissible']:
            require(e['status']=='inadmissible-negative-prefix' and not initial[name.rsplit('_',1)[0]]['admissible'],'Invalid case')
            invalid.append(name);continue
        require(e['status']=='verified-observables','Case not verified')
        producer=rows(run/(name+'_producer.jsonl'));replay=rows(run/(name+'_replay.jsonl'))
        require(producer==replay==e['observations'] and [x['depth'] for x in producer]==[23,24],'Two-horizon replay')
        require(rows(run/(name+'_producer_passes.jsonl'))==rows(run/(name+'_replay_passes.jsonl'))==
            [dict(depth=o['depth'],**r) for o in producer for r in o['pass_curve']],'Pass logs')
        key=name.rsplit('_',1)[0] if name!='baseline_shifted' else None
        if key:
            desc=initial[key];require(desc['admissible'] and (run/(key+'_B22.bin')).exists(),'Paired input')
            ledger=desc['ledger'];intervals=[dict(origin=r['origin'],chars=r['assigned_chars']) for r in ledger]
        else:intervals=[]
        require(e['direct_lineages']['22']==intervals,'Start intervals')
        prev=source
        for depth,o in zip((23,24),producer):
            require(prev is not None,'Baseline source missing');curve=o['pass_curve'];n=prev['bits']
            require(len(curve)==o['passes'] and curve[0]['input_chars']==prev['chars']+4,'Frame/pass count')
            require([r['pass_number'] for r in curve]==list(range(1,len(curve)+1)) and
                    all(a['output_chars']==b['input_chars'] for a,b in zip(curve,curve[1:])), 'Pass sequence')
            require(all(r['had_changes'] and r['output_chars']>1 for r in curve[:-1]) and
                    (not curve[-1]['had_changes'] or curve[-1]['output_chars']<=1),'Stop rule')
            mass=sum(r['output_bits'] for r in curve[:-1])
            require(o['transformed_bits']==mass and o['predecessor_bits']==n and o['direct_inherited_bits']==2*n and
                    o['literal_bits']==3 and o['bits']==2*n+3+mass,'Exact bit accounting')
            require(o['transformed_gain']==(mass/n if n else None) and o['terminal_bits']==curve[-1]['output_bits'] and
                    o['terminal_ones']==curve[-1]['output_ones'],'Derived observables')
            intervals=[dict(origin=r['origin'],chars=[x+shift for x in r['chars']])
                for shift in (0,prev['chars']+2) for r in intervals]
            require(e['direct_lineages'][str(depth)]==intervals,'Direct-image ledger')
            pending=read(run/f'{name}_B{depth}_pending.json')
            require(pending['status']=='provisional-unverified' and pending['observation']==o and
                    pending['direct_lineages']==intervals and
                    pending['terminal_state']==int(curve[-1]['output_bits']==curve[-1]['output_ones']),'Pending/final')
            prev=o
        verified[name]=producer
    if original:verified['baseline_original']=original['observations']
    effects=[]
    for cohort in ('A','B'):
        for control in ('rotate','reverse'):
            key=f'{cohort}_{control}'
            for depth in (23,24):
                record=dict(cohort=cohort,control=control,depth=depth)
                for policy in ('original','shifted'):
                    name=f'{key}_{policy}';base='baseline_'+policy
                    if name in verified and base in verified:
                        o=verified[name][depth-23];b=verified[base][depth-23];a,z=gain(o),gain(b)
                        delta=None if a is None or z is None else a-z
                        record[policy]=dict(bits=o['bits'],baseline_bits=b['bits'],bit_difference=o['bits']-b['bits'],
                            transformed_bits=o['transformed_bits'],gain=rational(a),gain_difference=rational(delta),
                            passes=o['passes'],baseline_passes=b['passes'])
                    else:record[policy]=None
                a=record['original'];b=record['shifted']
                if a and b and a['gain_difference'] and b['gain_difference']:
                    aa=a['gain_difference'];bb=b['gain_difference']
                    record['interaction']=rational(Fraction(bb['numerator'],bb['denominator'])-Fraction(aa['numerator'],aa['denominator']))
                else:record['interaction']=None
                effects.append(record)
    return dict(schema='b6ah-readout-v1',status='saved-evidence-reconciled',run=s,run_manifest_sha256=digest.upper(),
        scientific_status='completed-descriptive' if len(existing)==9 and len(verified)==10 else 'incomplete-or-excluded',
        checked_artifacts=len(m['artifacts']),checked_code=len(m['code']),checked_inputs=len(m['inputs']),
        verified_cases=sorted(verified),invalid_cases=invalid,missing_cases=[x for x in expected if x not in existing],
        initial_controls=initial,effects=effects,new_H_trajectories=0,created_utc=datetime.now(timezone.utc).isoformat())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    require(not a.output.exists(),'Preserve previous reconciliation');result=reconcile(a.run_dir.resolve(),a.manifest_sha256)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(f'{result["scientific_status"]} | {len(result["verified_cases"])} verified incl. reused baseline | {a.output}')


if __name__=='__main__':main()
