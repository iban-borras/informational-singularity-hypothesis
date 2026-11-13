"""B6cd A: all representatives of the immutable B6cc panel 7 inventories."""
from collections import Counter
from fractions import Fraction
from itertools import combinations,product
from math import prod
from . import matched_pair_assignments as prior

support,exact=prior.support,prior.exact
require,Limit=prior.require,prior.Limit
DEPTHS=prior.DEPTHS


def signature(rows):return tuple(sorted(r['word'] for r in rows)),tuple(sorted(support.path(r) for r in rows))


def prepare(banks,matched,guard=lambda:None):
    active=[b for b in matched['blocks'] if b['common_signatures']];require(len(active)==6,'Six frozen inventories');out={}
    for d in DEPTHS:
        by_id={r['id']:r for r in banks[d]['rows']};require(len(by_id)==len(banks[d]['rows']),'Unique saved bank IDs')
        blocks=[];used={}
        for b in active:
            sig=b['common_signatures'][0];words=tuple(matched['catalog']['words'][i] for i in sig['material_ids'])
            paths=tuple(tuple(map(tuple,matched['catalog']['paths'][i])) for i in sig['context_ids']);wanted=(words,paths)
            pool=sorted((r for r in by_id.values() if (r['quarter'],r['provenance']['region'])==(b['quarter'],b['region']) and r['word'] in words and support.path(r) in paths),key=support.site_key)
            pairs=[]
            for a,z in combinations(pool,2):
                guard()
                if signature([a,z])!=wanted or not support.disjoint(a,z):continue
                require(a['features']['W']!=z['features']['W'] and a['context']['reach']!=z['context']['reach'],'Nondegenerate frozen pair')
                pair=[a['id'],z['id']];pairs.append(pair);used.update({r['id']:r for r in (a,z)})
            require(len(pairs)==sig['physical_pair_counts'][d] and pairs and b['representatives'][d] in pairs,'All frozen physical pairs including original')
            blocks.append(dict(key=[b['quarter'],b['region']],pairs=pairs,original_index=pairs.index(b['representatives'][d]),materials=list(words),paths=[[list(t) for t in p] for p in paths]))
        require(len(used)<=150,'Directed group ceiling');require(sum(len(b['pairs']) for b in blocks)<=185,'Physical pair ceiling')
        rows=sorted(used.values(),key=support.site_key);out[d]=dict(rows=rows,blocks=blocks,candidate_combinations=prod(len(b['pairs']) for b in blocks),
            original_indices=[b['original_index'] for b in blocks],physical_pairs=sum(len(b['pairs']) for b in blocks))
    require(sum(x['candidate_combinations'] for x in out.values())<=150000 and sum(len(x['rows']) for x in out.values())<=370,'Total cohort/group ceiling')
    require(sum(x['physical_pairs'] for x in out.values())<=185,'Total physical pair ceiling')
    return out


def enumerate_cohorts(catalog,reference,depth,guard=lambda:None,notify=lambda a,b:None):
    lookup={r['id']:r for r in catalog['rows']};blocks=catalog['blocks'];records=[];masks=Counter();hist={k:Counter() for k in ('W','Z')};duplicate_ancestry=0
    total=prod(len(b['pairs']) for b in blocks)
    if total>100000:raise Limit('Cohort enumeration ceiling')
    require(total==catalog['candidate_combinations'],'Complete Cartesian domain')
    baseline=tuple(catalog['original_indices']);original_count=0;original=reference['by_depth'][depth];table=reference['orbits'][depth]['assignments']
    for ordinal,indices in enumerate(product(*(range(len(b['pairs'])) for b in blocks))):
        if ordinal%128==0:guard();notify(ordinal,total)
        rows=[lookup[i] for b,j in zip(blocks,indices) for i in b['pairs'][j]]
        conflict=next(([i,j] for i,a in enumerate(rows) for j,z in enumerate(rows[i+1:],i+1) if not support.disjoint(a,z)),None)
        if conflict is not None:
            records.append(dict(pair_indices=list(indices),status='overlapping-parents',conflict=conflict));continue
        require(len({r['id'] for r in rows})==12,'Twelve distinct physical groups');mask=0
        for i in range(6):
            pair=rows[2*i:2*i+2];dest=sorted(pair,key=support.path);donors=sorted(pair,key=lambda r:r['word']);mask|=int(dest[0]['word']==donors[1]['word'])<<i
        scores={k:sum(r['features'][k]*r['context']['reach'] for r in rows) for k in ('W','Z')}
        require(scores==table[mask]['scores'],'Same fixed canonical assignment scores')
        require(sum(r['features']['W'] for r in rows)==reference['by_depth'][depth]['metrics']['W']['total_weight'] and
            sum(r['features']['Z'] for r in rows)==reference['by_depth'][depth]['metrics']['Z']['total_weight'],'Same fixed weight denominators')
        anchors=[(r['ancestry']['anchor_depth'],tuple(r['ancestry']['target']),tuple(r['ancestry']['parent'])) for r in rows]
        repeated=len(set(anchors))<12;duplicate_ancestry+=repeated
        records.append(dict(pair_indices=list(indices),status='compatible',mask=mask,repeated_direct_anchor=repeated));masks[mask]+=1
        for k in hist:hist[k][scores[k]]+=1
        if indices==baseline:require(mask==original['original_mask'],'Original canonical mask');original_count+=1
    notify(total,total);require(original_count==1 and sum(masks.values())>0,'Original appears exactly once and remains compatible')
    return dict(records=records,attempted=total,compatible=sum(masks.values()),incompatible=total-sum(masks.values()),
        mask_counts=[dict(mask=i,count=masks[i]) for i in range(64)],histograms={k:exact.packed(h) for k,h in hist.items()},
        original_exact_cohort_count=original_count,cohorts_with_repeated_direct_anchor=duplicate_ancestry)


def orientations(catalog,result):
    lookup={r['id']:r for r in catalog['rows']};out=[]
    for i,b in enumerate(catalog['blocks']):
        counts=Counter()
        for ids in b['pairs']:
            rows=[lookup[x] for x in ids];dest=sorted(rows,key=support.path);counts[int(dest[0]['word']==max(r['word'] for r in rows))]+=1
        out.append(dict(key=b['key'],physical_pair_orientations=[counts[0],counts[1]],compatible_cohort_orientations=[sum(x['count'] for x in result['mask_counts'] if (x['mask']>>i&1)==bit) for bit in (0,1)]))
    return out


def summarize(result,reference,rows,depth):
    out={}
    for k,h in result['histograms'].items():
        desc=exact.describe(h,rows,k);hist=exact.unpack(h);total=sum(hist.values());base=reference['by_depth'][depth]['metrics'][k]
        mu=Fraction(base['mean']['numerator'],base['mean']['denominator']);den=base['total_weight'];mean=Fraction(desc['mean']['numerator'],desc['mean']['denominator'])
        counts=dict(negative=sum(c for v,c in hist.items() if v<mu),zero=sum(c for v,c in hist.items() if v==mu),positive=sum(c for v,c in hist.items() if v>mu))
        out[k]=dict(distribution=desc,reference_mean_S=exact.rational(mu),residual_G=dict(minimum=exact.rational((min(hist)-mu)/den) if den else None,
            maximum=exact.rational((max(hist)-mu)/den) if den else None,mean=exact.rational((mean-mu)/den) if den else None),
            residual_sign_counts=counts,residual_sign_fractions={s:exact.rational(Fraction(c,total)) for s,c in counts.items()},
            normalized_residual_defined=bool(den),original_sign_invariant=(counts['negative']==total if base['residual_S']['numerator']<0 else counts['positive']==total if base['residual_S']['numerator']>0 else counts['zero']==total) if den else None)
    return dict(compatible=result['compatible'],incompatible=result['incompatible'],realizable_masks=sum(r['count']>0 for r in result['mask_counts']),
        metrics=out,frequency_scope='Every compatible physical 12-ID cohort once; overlapping cohorts are not independent samples',
        fixed_reference='B6cc panel 7 uniform 64 assignments; not refitted to representative frequencies',historical_p_values=False)


def comparisons(results,reference):
    out=[]
    for before,after in (('22','23'),('23','24'),('22','24')):
        metrics={}
        for k in ('W','Z'):
            a,b=exact.unpack(results[before]['histograms'][k]),exact.unpack(results[after]['histograms'][k]);hist=Counter()
            for x,n in a.items():
                for y,m in b.items():hist[y-x]+=n*m
            total=sum(hist.values());den=reference['by_depth'][before]['metrics'][k]['total_weight']
            counts=dict(negative=sum(c for v,c in hist.items() if v<0),zero=hist[0],positive=sum(c for v,c in hist.items() if v>0))
            metrics[k]=dict(histogram=exact.packed(hist),cartesian_cohort_pairs=total,delta_G_range=[exact.rational(Fraction(v,den)) if den else None for v in (min(hist),max(hist))],
                sign_counts=counts,sign_fractions={s:exact.rational(Fraction(c,total)) for s,c in counts.items()})
        out.append(dict(before=before,after=after,metrics=metrics,scope='Finite Cartesian combinations; no statistical independence or historical p-value'))
    return out


def strict_inversion(comparisons):
    pairs=[c for c in comparisons if c['after']=='24']
    require(len(pairs)==2 and {c['before'] for c in pairs}=={'22','23'},'Both B24 contrasts required')
    return {k:(all(c['metrics'][k]['delta_G_range'][1]['numerator']<0 for c in pairs)
        if all(c['metrics'][k]['delta_G_range'][1] is not None for c in pairs) else None) for k in ('W','Z')}
