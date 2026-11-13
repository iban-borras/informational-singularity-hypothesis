"""Reconcile saved B6aj cells and independently check their factorial arithmetic."""
import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path

import hsi_v2_b_inherited_current_policy as experiment


ROOT, require, sha, cross = experiment.ROOT, experiment.require, experiment.sha, experiment.cross


def read(path): return json.loads(path.read_text(encoding='utf-8'))


def check(value, expected):
    require(value['denominator'] > 0 and
            value['numerator']*expected.denominator == expected.numerator*value['denominator'], 'Exact arithmetic mismatch')
    require(value['decimal'] == float(expected), 'Displayed decimal mismatch')


def verify_arithmetic(report, cells):
    indexed = {(c['subject'], c['inherited'], c['current']):c for c in cells}
    expected_cells = {(s,h,p) for s in cross.SUBJECTS for h in cross.POLICIES for p in cross.POLICIES}
    require(len(cells) == 20 and set(indexed) == expected_cells, 'Twenty-cell coverage')
    common = min(26, min(len(c['observation']['pass_curve'])-1 for c in cells))
    require(report['common_k'] == common, 'Common-prefix coverage')
    keys = {(s,k) for s in cross.SUBJECTS[1:] for k in [*range(1,common+1),'stopped']}
    require(len(report['rows']) == len(keys) and {(r['subject'],r['k']) for r in report['rows']} == keys, 'Contrast row coverage')
    count = 0
    # Direct per-row sums and integer cross-products; no analysis prefix table or contrasts() call.
    for row in report['rows']:
        values = {}
        for h, hl in zip(cross.POLICIES, ('O','S')):
            for p, pl in zip(cross.POLICIES, ('O','S')):
                a = indexed[row['subject'],h,p]['observation']; b = indexed['baseline',h,p]['observation']
                def total(o):
                    count = len(o['pass_curve'])-1 if row['k'] == 'stopped' else row['k']
                    return sum(o['pass_curve'][j]['output_bits'] for j in range(count))
                ta,tb,na,nb = total(a),total(b),a['predecessor_bits'],b['predecessor_bits']
                difference = Fraction(ta*nb-tb*na,na*nb); key = hl+pl; item=row['cells'][key]
                check(item['control_gain'],Fraction(ta,na)); check(item['baseline_gain'],Fraction(tb,nb))
                check(item['effect'],difference); count += 3
                require(item['sign'] == (difference>0)-(difference<0), 'Cell sign mismatch')
                values[key] = difference
        coefficients = dict(current_O=(-1,1,0,0),current_S=(0,0,-1,1),inherited_O=(-1,0,1,0),
                            inherited_S=(0,-1,0,1),interaction=(1,-1,-1,1),diagonal=(-1,0,0,1))
        for name, weights in coefficients.items():
            check(row['contrasts'][name],sum(w*values[key] for w,key in zip(weights,('OO','OS','SO','SS')))); count+=1
        for name,a,b in [('current_at_O','OO','OS'),('current_at_S','SO','SS'),('inherited_at_O','OO','SO'),
                         ('inherited_at_S','OS','SS'),('diagonal','OO','SS')]:
            require(row['sign_flips'][name] == (values[a]*values[b] < 0), 'Conditional sign mismatch')
    return count


def reconcile(run, digest):
    require(sha(run/'manifest.json') == digest.upper(), 'Run manifest identity')
    m=read(run/'manifest.json'); summary=read(run/'summary.json')
    require(m['status'] == summary['status'] == 'completed' and summary['verified_new_cases'] == 10, 'Incomplete run')
    for name,d in m['artifacts'].items():
        require(Path(name).name == name and sha(run/name) == d, 'Saved artifact identity: '+name)
    for name,d in m['code'].items(): require(sha(ROOT/name) == d, 'Code identity: '+name)
    for name,item in m['inputs'].items():
        p=Path(name); require(p.stat().st_size == item['bytes'] and sha(p) == item['sha256'], 'Source identity: '+name)
    inventory=read(run/'source_inventory.json'); diagonals=read(run/'diagonal_reused.json')
    require(len(inventory) == len(diagonals) == 10, 'Source/diagonal coverage')
    require([(s['subject'],s['inherited']) for s in inventory] ==
            [(s,h) for s in cross.SUBJECTS for h in cross.POLICIES], 'Fixed source order')
    cells=list(diagonals)
    for source in inventory:
        subject,h,p = source['subject'],source['inherited'],source['current']
        require(h != p and p in cross.POLICIES, 'Opposite policy only')
        label=subject+'_'+h
        oldname='baseline_original_reused.json' if label == 'baseline_original' else label+'_result.json'
        oldpath=experiment.SOURCE/oldname
        require(str(oldpath) in m['inputs'], 'Unbound prior result')
        old=read(oldpath)
        oldsource=Path(source['path'])
        require(str(oldsource) in m['inputs'] and sha(oldsource) == source['sha256'], 'B23 binary binding')
        receipt=read(oldsource.with_name(oldsource.stem+'_pending.json'))
        require(cross.source_state(old,receipt) == source['terminal_state'] and
                old['observations'][0] == source['observation'], 'Saved B23/state identity')
        diagonal=next(c for c in diagonals if c['subject'] == subject and c['inherited'] == h)
        require(diagonal['observation'] == old['observations'][1], 'Reused diagonal changed')
        name=label+'_to_'+p; entry=read(run/(name+'_result.json'))
        require((entry['subject'],entry['inherited'],entry['current']) == (subject,h,p), 'Cell identity')
        require(entry['geometry'] == list(experiment.GEOMETRIES[p]) == m['geometries'][p], 'Current geometry')
        certificate=read(run/(name+'_source_certificate.json'))
        require(all(certificate[k] == v for k,v in source.items()) and
                certificate['status'] == 'identity-state-summary-admitted', 'Source certificate')
        require(entry['source_sha256'] == source['sha256'] and entry['source_terminal_state'] == source['terminal_state']
                and entry['source_observation'] == source['observation'], 'Evolution source')
        for engine in ('producer','replay'):
            require(read(run/f'{name}_{engine}.json') == entry['observation'], 'Complete observable replay')
            rows=[json.loads(s) for s in (run/f'{name}_{engine}_passes.jsonl').read_text().splitlines()]
            require(rows == entry['observation']['pass_curve'], 'Full pass replay')
        pending=read(run/f'{name}_B24_pending.json')
        require(pending['status'] == 'provisional-unverified' and pending['observation'] == entry['observation']
                and pending['terminal_state'] == entry['terminal_state']
                and pending['direct_lineages'] == entry['direct_lineages'], 'Checkpoint binding')
        cells.append(entry)
    result=read(run/'factorial.json')
    require(result == cross.analyse(cells), 'Published factorial reconciliation')
    count=verify_arithmetic(result,cells)
    old_equal=ROOT/'hsi_agents_project/results/hsi_v2/equal_pass/B6ah_all_common_20261028/equal_pass.json'
    require(sha(old_equal) == '85DBCEE57B258216FC67A95849AA7C37BEF488FE2018AAB5086AB1EBCE9B6E54', 'B6ai identity')
    prior={(r['cohort']+'_'+r['control'],r['k']):r for r in read(old_equal)['rows'] if r['depth'] == 24}
    for row in result['rows']:
        if row['k'] == 'stopped': oldrow=prior[row['subject'],1]; metric='stopped_effect'
        else: oldrow=prior[row['subject'],row['k']]; metric='effect'
        for key,policy in [('OO','original'),('SS','shifted')]:
            require(row['cells'][key]['effect'] == oldrow[policy][metric], 'B6ai diagonal recovery')
    return dict(schema='b6aj-reconciliation-v1',status='saved-evidence-and-arithmetic-verified',
        run_manifest_sha256=digest.upper(),created_utc=datetime.now(timezone.utc).isoformat(),
        checked_artifacts=len(m['artifacts']),checked_code=len(m['code']),checked_inputs=len(m['inputs']),
        complete_cells=len(cells),checked_scalar_fractions=count,common_k=result['common_k'],
        prior_diagonal_recovered=True,new_H_trajectories=0,run=summary,
        independent_scope='integer cross-product arithmetic and separately executed Graph/Rope; same saved scientific sources')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    require(not a.output.exists(),'Preserve previous reconciliation')
    result=reconcile(a.run_dir.resolve(),a.manifest_sha256)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(f'Verified | {result["complete_cells"]} cells | {result["checked_scalar_fractions"]} fractions | {a.output}')


if __name__ == '__main__':main()
