"""B6by: separate exact material/path margins; never match their joint pairing."""
from collections import Counter,defaultdict
from fractions import Fraction
from math import prod
import hashlib
from .cohort_scale_transfer import extract,selection,laws

require,Limit=selection.require,selection.Limit
DEPTHS=('22','23','24')


def enrich(chosen,certs,copy,saved):
    rows=extract(chosen,certs,copy['predecessor_chars'])
    require(rows==saved,'Same previously certified cohort rows')
    for cohort,source in zip(rows,chosen['cohorts']):
        for r,s in zip(cohort,source):
            word=s['word'];a=s['source']['start'];ctx=s['context'];path=ctx['path'];f=s['features']
            require(hashlib.sha256(word.encode('ascii')).hexdigest().upper()==f['source_sha256'],'Literal target identity')
            require([word[g['start']-a:g['stop']-a] for g in f['gaps']]==r['blocks'],'Ordered gap vectors in literal target')
            require(len(path)==r['R']+1 and [p['unique'] for p in path]==[True]*r['R']+[False],'Complete unique-maximum path')
            child=dict(start=s['source']['start'],stop=s['source']['stop'],rank=2);shape=[]
            for p in path:
                require(p['child']==child and p['parent']['rank']==max(child['rank'],p['other_max_rank'])+1,'Connected rank path')
                require((p['other_max_rank']<child['rank']) if p['unique'] else (p['other_max_rank']>child['rank']),'Unique prefix and subordinate stop')
                shape.append([child['rank'],p['parent']['rank'],p['other_max_rank'],p['unique']]);child=p['parent']
            require(child==ctx['stop_parent'],'Same stopping parent')
            r.update(material=word,context=shape)
    return rows


def signature(rows):
    return tuple(sorted(r['material'] for r in rows)),tuple(sorted(tuple(tuple(p) for p in r['context']) for r in rows))


def packed_signature(sig):return dict(materials=list(sig[0]),paths=[[list(p) for p in path] for path in sig[1]])


def subset_bank(rows,guard=lambda:None):
    require(len(rows)<=8 and len({r['id'] for r in rows})==len(rows),'At most eight distinct physical slots per block')
    rows=sorted(rows,key=lambda r:r['id']);bank=defaultdict(list)
    for mask in range(1<<len(rows)):
        part=[r for i,r in enumerate(rows) if mask>>i&1]
        bank[signature(part)].append(tuple(r['id'] for r in part))
        if mask%64==0:guard()
    return {k:sorted(v) for k,v in bank.items()}


def match(cohorts,guard=lambda:None):
    require(set(cohorts)==set(DEPTHS),'Exactly three bound depths')
    keys=sorted({(r['quarter'],r['region']) for rows in cohorts.values() for r in rows})
    selected={d:[] for d in DEPTHS};blocks=[]
    for q,region in keys:
        rows={d:sorted([r for r in cohorts[d] if (r['quarter'],r['region'])==(q,region)],key=lambda r:r['id']) for d in DEPTHS}
        banks={d:subset_bank(rows[d],guard) for d in DEPTHS};common=set.intersection(*(set(v) for v in banks.values()))
        maximum=max(len(s[0]) for s in common);options=sorted(s for s in common if len(s[0])==maximum);chosen=options[0]
        lookup={d:{r['id']:r for r in rows[d]} for d in DEPTHS};representatives={};ranges={};all_subsets={}
        for d in DEPTHS:
            ids=banks[d][chosen][0];representatives[d]=list(ids);selected[d].extend(lookup[d][i] for i in ids)
            alternatives=banks[d][chosen];all_subsets[d]=[list(x) for x in alternatives]
            ranges[d]={k:dict(minimum=min(sum(lookup[d][i][k]*lookup[d][i]['R'] for i in ids) for ids in alternatives),
                             maximum=max(sum(lookup[d][i][k]*lookup[d][i]['R'] for i in ids) for ids in alternatives)) for k in ('W','Z')}
        def informative(s):
            if not s[0]:return False
            first=[lookup['22'][i] for i in banks['22'][s][0]]
            return laws.prior.reference_moments(first,'W')[1]>0
        blocks.append(dict(key=[q,region],input_sizes={d:len(rows[d]) for d in DEPTHS},enumerated_subsets={d:1<<len(rows[d]) for d in DEPTHS},
            common_signatures_by_size={str(n):sum(len(s[0])==n for s in common) for n in sorted({len(s[0]) for s in common})},
            maximum_size=maximum,maximum_options=[dict(signature=packed_signature(s),subset_counts={d:len(banks[d][s]) for d in DEPTHS},
                variable_W_QP=informative(s)) for s in options],chosen_signature=packed_signature(chosen),
            representatives=representatives,chosen_signature_subsets=all_subsets,observed_score_ranges=ranges))
    for d in DEPTHS:selected[d].sort(key=lambda r:r['id'])
    require(len({len(v) for v in selected.values()})==1,'Equal common-cohort sizes')
    return dict(blocks=blocks,selected=selected,selected_size=len(selected['22']),
        original_sizes={d:len(cohorts[d]) for d in DEPTHS},maximal_signature_combinations=prod(len(b['maximum_options']) for b in blocks),
        any_maximal_signature_informative_W_QP=any(o['variable_W_QP'] for b in blocks for o in b['maximum_options']),
        fixed_signature_subset_combinations={d:prod(len(b['chosen_signature_subsets'][d]) for b in blocks) for d in DEPTHS})


def analyze(matched,guard=lambda:None,notify=lambda phase,done,total:None):
    rows=matched['selected'];n=matched['selected_size']
    if not n:return dict(status='empty-common-support',laws={},by_depth={},sensitivity={},historical_p_values=False)
    cases={name:laws.law(rows['22'],name,guard,notify) for name in laws.LAWS};per_depth={};sensitivity={}
    for d in DEPTHS:
        require(signature(rows[d])==signature(rows['22']),'Equal overall marginal inventories')
        for name in laws.LAWS:
            groups=laws.groups(rows[d],name);base=laws.groups(rows['22'],name)
            require([b['key'] for b in groups]==[b['key'] for b in base] and all(signature(a['rows'])==signature(b['rows']) for a,b in zip(groups,base)),'Equal block marginal inventories')
        adjusted={name:dict(case,analysis={k:laws.prior.describe(case['histograms'][k],rows[d],k) for k in ('W','Z')}) for name,case in cases.items()}
        per_depth[d]=laws.summarize(rows[d],adjusted);sensitivity[d]={}
        for k in ('W','Z'):
            lo=sum(b['observed_score_ranges'][d][k]['minimum'] for b in matched['blocks']);hi=sum(b['observed_score_ranges'][d][k]['maximum'] for b in matched['blocks'])
            mean=cases['quarters_provenance']['analysis'][k]['mean'];mu=Fraction(mean['numerator'],mean['denominator']);den=sum(r[k] for r in rows[d])
            sensitivity[d][k]=dict(minimum_score=lo,maximum_score=hi,minimum_QP_residual_G=laws.prior.rational((lo-mu)/den) if den else None,
                maximum_QP_residual_G=laws.prior.rational((hi-mu)/den) if den else None,scope='All historical subsets of the chosen marginal signatures; not a probability law')
    variable=cases['quarters_provenance']['analysis']['W']['variance']['numerator']>0
    return dict(status='comparable-variable-QP' if variable else 'matched-but-QP-degenerate',laws=cases,by_depth=per_depth,sensitivity=sensitivity,
        primary='W',secondary='Z',historical_p_values=False,causal_composition_explanation=False,
        same_null_laws_by_matched_margins=True,structural_context_scope='Rank dependency path through subordinate stop, not the full parent tree or contents')
