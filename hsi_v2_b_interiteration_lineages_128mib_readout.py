"""Reconcile saved B6ag v0.2 records; no new evolution or source selection."""
import argparse
from datetime import datetime,timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent.parent
OLD=ROOT/'hsi_agents_project/results/hsi_v2/interiteration_lineages/B22_B24_fixed_20261028'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest().upper()
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def rows(path):return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]
def require(ok,reason):
    if not ok:raise ValueError(reason)
def ratio(f):
    f=Fraction(f)
    return dict(numerator=f.numerator,denominator=f.denominator,decimal=float(f))


def reconcile(run,digest):
    require(sha(run/'manifest.json')==digest.upper(),'Run manifest identity')
    manifest=read(run/'manifest.json');summary=read(run/'summary.json')
    require(manifest['schema']=='b6ag-lineages-v2' and summary['status']==manifest['status'],'Run schema/status')
    for name,h in manifest['artifacts'].items():
        require(Path(name).name==name and sha(run/name)==h,'Artifact: '+name)
    for name,h in manifest['code'].items():require(sha(ROOT/name)==h,'Code: '+name)
    for name,v in manifest['inputs'].items():
        p=Path(name);require(p.stat().st_size==v['bytes'] and sha(p)==v['sha256'],'Input: '+name)
    require(manifest['limits']['payload_bytes']==128<<20,'128 MiB allowance')
    for name in ('selection_before_payload.json','sample_identity.json','fixed_controls.json'):
        require(sha(run/name)==sha(OLD/name),'Original fixed design differs: '+name)
    windows=read(run/'selection_before_payload.json');source=read(run/'B22_binding.json')['summary']
    cases=read(run/'fixed_controls.json');expected={c['name']:c['assignment'] for c in cases}
    history={r['depth']:r for r in read(next(Path(p) for p in manifest['inputs'] if p.endswith('predictions_before_log.json')))}
    metrics=rows(run/'codec_sizes.jsonl')
    for m in metrics:
        f=run/(m['label']+'.bin')
        if f.exists():require(f.stat().st_size==m['required_bytes']<=m['allowed_bytes'],'Codec byte accounting')
    complete=[];invalid=[];unfinished=[];observations={}
    fields=('pass_number','input_chars','output_chars','output_bits','output_ones','had_changes')
    for name,assignment in expected.items():
        result=run/(name+'_result.json')
        if not result.exists():
            unfinished.append(dict(case=name,initial_saved=(run/(name+'_initial.json')).exists(),
                provisional_depths=[n for n in (23,24) if (run/f'{name}_B{n}_pending.json').exists()]))
            continue
        e=read(result);require(e['case']==dict(name=name,assignment=assignment),'Case assignment')
        require(e['initial_summary']==source,'Preserved ancestor summary') if name=='baseline' else require(
            all(e['initial_summary'][k]==source[k] for k in ('chars','bits','ones','delta')),'Preserved ancestor inventory')
        if e['status']=='inadmissible-negative-prefix':
            require(not e['admissible'] and e['initial_summary']['low']<0,'Inadmissibility')
            invalid.append(name);continue
        require(e['status']=='verified-observables' and e['admissible'],'Final case validation')
        producer=rows(run/(name+'_producer.jsonl'));oracle=rows(run/(name+'_oracle.jsonl'))
        require(producer==oracle==e['observations'] and [o['depth'] for o in producer]==[23,24],'Full replay curves')
        pp=rows(run/(name+'_producer_passes.jsonl'));rp=rows(run/(name+'_replay_passes.jsonl'))
        require(pp==rp==[dict(depth=o['depth'],**r) for o in producer for r in o['pass_curve']],'Per-pass durable logs')
        intervals=[dict(origin=j,chars=[windows[i]['start'],windows[i]['stop']]) for i,j in enumerate(assignment)]
        require(e['direct_lineages']['22']==intervals,'Initial lineage ledger')
        prev=source
        for depth,obs in zip((23,24),producer):
            curve=obs['pass_curve'];require(len(curve)==obs['passes'],'Pass count')
            require(curve[0]['input_chars']==prev['chars']+4,'Frame start')
            require([r['pass_number'] for r in curve]==list(range(1,len(curve)+1)),'Pass numbering')
            require(all(a['output_chars']==b['input_chars'] for a,b in zip(curve,curve[1:])),'Pass continuity')
            require(all(r['had_changes'] and r['output_chars']>1 for r in curve[:-1]) and
                    (not curve[-1]['had_changes'] or curve[-1]['output_chars']<=1),'Stopping rule')
            mass=sum(r['output_bits'] for r in curve[:-1]);b=prev['bits']
            require(obs['transformed_bits']==mass and obs['predecessor_bits']==b and
                    obs['direct_inherited_bits']==2*b and obs['literal_bits']==3 and obs['bits']==2*b+3+mass,'Exact mass')
            require(obs['transformed_gain']==mass/b and obs['terminal_bits']==curve[-1]['output_bits'] and
                    obs['terminal_ones']==curve[-1]['output_ones'],'Derived values')
            intervals=[dict(origin=r['origin'],chars=[x+shift for x in r['chars']])
                       for shift in (0,prev['chars']+2) for r in intervals]
            require(e['direct_lineages'][str(depth)]==intervals,'Propagated direct aliases')
            pending=read(run/f'{name}_B{depth}_pending.json')
            require(pending['status']=='provisional-unverified' and pending['observation']==obs and
                    pending['direct_lineages']==intervals and
                    pending['terminal_state']==int(curve[-1]['output_bits']==curve[-1]['output_ones']),'Pending/final consistency')
            if name=='baseline':
                require(curve==[{k:r[k] for k in fields} for r in history[depth]['passes']],'Historical baseline curve')
                require([obs[k] for k in ('chars','bits','ones')]==[history[depth][k] for k in ('structural','observable','ones')],'Baseline totals')
                require(read(run/f'baseline_B{depth}_binding.json')==e['verification'][depth-23],'Identity receipt')
            prev=obs
        sampled=read(run/'sample_identity.json')
        require(len({s['sha256'] for s in sampled})==len(sampled) and
                len({s['mask_sha256'] for s in sampled})==len(sampled),'Distinct selected words/masks')
        require(e['changed_slots']==e['changed_masks']==sum(i!=j for i,j in enumerate(assignment)),'Actual mobility')
        complete.append(name);observations[name]=producer
    require(len(complete)==summary['verified_cases'] and len(complete)+len(invalid)==summary['cases'] and
            len(invalid)==summary['invalid_controls'],'Case count reconciliation')
    if summary['status']=='completed':require(not unfinished,'Completed run with missing cases')
    effects=[];baseline=observations.get('baseline')
    if baseline:
        for name,obs in observations.items():
            for o,b in zip(obs,baseline):
                gain=Fraction(o['transformed_bits'],o['predecessor_bits']);ref=Fraction(b['transformed_bits'],b['predecessor_bits'])
                effects.append(dict(case=name,depth=o['depth'],bits=o['bits'],ones=o['ones'],chars=o['chars'],passes=o['passes'],
                    predecessor_bits=o['predecessor_bits'],transformed_bits=o['transformed_bits'],
                    bit_difference=o['bits']-b['bits'],transformed_mass_difference=o['transformed_bits']-b['transformed_bits'],
                    normalized_gain=ratio(gain),gain_difference=ratio(gain-ref),relative_gain_difference=ratio((gain-ref)/ref),
                    growth=ratio(Fraction(o['bits'],o['predecessor_bits'])),
                    differing_pass_records=sum(a!=z for a,z in zip(o['pass_curve'],b['pass_curve']))+abs(len(o['pass_curve'])-len(b['pass_curve'])),
                    terminal_bits=o['terminal_bits'],terminal_ones=o['terminal_ones']))
    return dict(schema='b6ag-v2-reconciliation',status='saved-evidence-reconciled',run=summary,
        scientific_status='completed-descriptive' if len(complete)==5 else 'incomplete-or-excluded',
        run_manifest_sha256=digest.upper(),checked_artifacts=len(manifest['artifacts']),checked_code=len(manifest['code']),
        checked_inputs=len(manifest['inputs']),same_fixed_sample_and_controls=True,complete_cases=complete,
        inadmissible_cases=invalid,unfinished_cases=unfinished,effects=effects,codec_sizes=metrics,
        new_H_trajectories=0,created_utc=datetime.now(timezone.utc).isoformat())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    require(not a.output.exists(),'Preserve previous reconciliation')
    value=reconcile(a.run_dir.resolve(),a.manifest_sha256)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(value,f,indent=2);f.write('\n')
    print(f'{value["scientific_status"]} | {len(value["complete_cases"])}/5 verified cases | {len(value["effects"])} paired rows | {a.output}')


if __name__=='__main__':main()
