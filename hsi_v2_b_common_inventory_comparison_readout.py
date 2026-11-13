"""B6by checker: size-first subset enumeration and raw labelled permutation laws."""
from collections import Counter,defaultdict
from itertools import combinations
from fractions import Fraction
from math import factorial,prod
import json
import hsi_v2_b_common_inventory_comparison as runner
from hsi_v2_b_provenance_weight_permutation_readout import raw_histograms,polynomial_product,moments

s=runner.study
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def inventory(rows):
    material=Counter(r['material'] for r in rows)
    paths=Counter(tuple(map(tuple,r['context'])) for r in rows)
    return tuple(sorted(material.elements())),tuple(sorted(paths.elements()))


def verify_match(inputs,saved,guard=lambda:None):
    keys=sorted(set((r['quarter'],r['region']) for rows in inputs.values() for r in rows));selected={d:[] for d in s.DEPTHS};states=0
    runner.require([r['key'] for r in saved['blocks']]==[list(k) for k in keys],'All original spatial/provenance blocks')
    for key,record in zip(keys,saved['blocks']):
        parts={d:sorted([r for r in inputs[d] if (r['quarter'],r['region'])==key],key=lambda r:r['id']) for d in s.DEPTHS};banks={}
        for d,rows in parts.items():
            bank=defaultdict(list)
            for size in range(len(rows)+1):
                for indices in combinations(range(len(rows)),size):
                    group=[rows[i] for i in indices];bank[inventory(group)].append(tuple(r['id'] for r in group));states+=1
                guard()
            banks[d]={sig:sorted(ids) for sig,ids in bank.items()}
        common=[sig for sig in banks['22'] if sig in banks['23'] and sig in banks['24']]
        top=max(map(lambda sig:len(sig[0]),common));options=sorted(sig for sig in common if len(sig[0])==top);chosen=options[0]
        packed=lambda sig:dict(materials=list(sig[0]),paths=[[list(p) for p in path] for path in sig[1]])
        runner.require(record['input_sizes']=={d:len(p) for d,p in parts.items()} and record['enumerated_subsets']=={d:2**len(p) for d,p in parts.items()},'Every possible original subset')
        runner.require(record['maximum_size']==top and record['common_signatures_by_size']=={str(n):sum(len(sig[0])==n for sig in common) for n in sorted({len(sig[0]) for sig in common})},'Common support and maximality')
        expected=[]
        for sig in options:
            first=[r for r in parts['22'] if r['id'] in banks['22'][sig][0]]
            expected.append(dict(signature=packed(sig),subset_counts={d:len(banks[d][sig]) for d in s.DEPTHS},
                variable_W_QP=len({r['W'] for r in first})>1 and len({r['R'] for r in first})>1))
        runner.require(record['maximum_options']==expected and record['chosen_signature']==packed(chosen),'Every maximal margin and fixed lexicographic tie rule')
        for d in s.DEPTHS:
            ids=banks[d][chosen][0];lookup={r['id']:r for r in parts[d]};selected[d].extend(lookup[i] for i in ids)
            runner.require(record['representatives'][d]==list(ids) and record['chosen_signature_subsets'][d]==[list(v) for v in banks[d][chosen]],'Fixed IDs and all alternate historical subsets')
            for k in ('W','Z'):
                values=[sum(lookup[i][k]*lookup[i]['R'] for i in ids) for ids in banks[d][chosen]]
                runner.require(record['observed_score_ranges'][d][k]==dict(minimum=min(values),maximum=max(values)),'Exact alternate-subset score bounds')
    for d in selected:selected[d].sort(key=lambda r:r['id'])
    runner.require(saved['selected']==selected and saved['selected_size']==len(selected['22']) and saved['original_sizes']=={d:len(v) for d,v in inputs.items()},'Complete selected subsets')
    runner.require(saved['maximal_signature_combinations']==prod(len(b['maximum_options']) for b in saved['blocks']) and
        saved['fixed_signature_subset_combinations']=={d:prod(len(b['chosen_signature_subsets'][d]) for b in saved['blocks']) for d in s.DEPTHS},'All independent block choices counted')
    runner.require(saved['any_maximal_signature_informative_W_QP']==any(o['variable_W_QP'] for b in saved['blocks'] for o in b['maximum_options']),'Alternative maximal-support identifiability')
    return states


def check(run,b):
    m=read(run/'manifest.json');runner.require(m['status']=='completed' and m['code']==runner.code(),'Completed frozen producer')
    for name,h in m['artifacts'].items():runner.require(runner.sha(run/name)==h,'Producer artifact '+name)
    data=read(run/'cohorts.json');states=bins=raw_states=0;out=[]
    for c in range(2):
        matched=read(run/f'cohort{c}_match.json');analysis=read(run/f'cohort{c}_analysis.json')
        b.begin(f'Cohort {c+1}/2 independent all-size subset enumeration',None)
        states+=verify_match({d:data[d][c] for d in s.DEPTHS},matched,b.guard)
        if not matched['selected_size']:
            runner.require(analysis==s.analyze(matched),'Empty support explicitly uninformative');out.append(dict(cohort=c,status=analysis['status']));continue
        for d,rows in matched['selected'].items():
            for law,case in analysis['laws'].items():
                groups=s.laws.groups(rows,law);raw=[]
                for i,(block,saved) in enumerate(zip(groups,case['blocks'])):
                    part=block['rows'];b.begin(f'B{d} cohort {c+1} / {law} / raw block {i+1}/{len(groups)}',factorial(len(part)))
                    h=raw_histograms(part,b.guard,b.progress);raw.append(h);raw_states+=factorial(len(part))
                    factor=prod(factorial(v) for v in Counter(r['R'] for r in part).values())
                    for k in ('W','Z'):
                        runner.require(h[k]==Counter({score:count*factor for score,count in s.laws.prior.unpack(saved['histograms'][k]).items()}),'Every raw common block coefficient')
                        bins+=len(h[k])
                runner.require(len(groups)==len(case['blocks']),'Same number of nonempty blocks')
                meta=s.laws.cardinality(groups);runner.require(case['cardinality']==meta,'Same reference multiplicities at every depth')
                for k in ('W','Z'):
                    h=polynomial_product([v[k] for v in raw],b.guard);expected=Counter({score:count*meta['reach_alias_factor'] for score,count in s.laws.prior.unpack(case['histograms'][k]).items()})
                    runner.require(h==expected and sum(h.values())==meta['labelled_permutations'],'Every complete common-law coefficient');bins+=len(h)
                    desc=analysis['by_depth'][d]['laws'][law][k];ms=[moments(g['rows'],k) for g in groups]
                    runner.require(desc['mean']==s.laws.prior.rational(sum(v[0] for v in ms)) and desc['variance']==s.laws.prior.rational(sum(v[1] for v in ms)),'Separate moment formulas')
                    normalized=s.laws.prior.packed(Counter({score:count//meta['reach_alias_factor'] for score,count in h.items()}))
                    runner.require(desc==s.laws.prior.describe(normalized,rows,k),'All original scores, tails and G values')
                    runner.require(case['calibration'][k]==s.laws.prior.calibration(normalized),'Scalar finite-law CDF calibration')
        runner.require(analysis==s.analyze(matched,b.guard),'All balances, alternate-subset ranges and identifiability status')
        out.append(dict(cohort=c,selected=matched['selected_size'],status=analysis['status']))
    return dict(status='verified',verdict='matched-inventories-and-laws-verified',cohorts=out,enumerated_subsets=states,checked_histogram_bins=bins,raw_labelled_block_states=raw_states,
        independent_counts='size-first combinations; raw labelled permutations and integer-polynomial products',
        shared_helpers='source extraction, grouping, cardinality and rational/derived presentation',new_P_calls=0,new_H_calls=0,source_decodings=0,external_review=False)


if __name__=='__main__':runner.main()
