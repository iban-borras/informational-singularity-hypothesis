"""B6cc A: eight fixed inventory panels, one coordinate-ordered witness each."""
from collections import Counter
from itertools import combinations
from . import matched_pair_assignments as prior

support,exact=prior.support,prior.exact
require,Limit=prior.require,prior.Limit
DEPTHS=prior.DEPTHS
PANELS=8


def indices(count):
    require(count>=9,'At least nine signatures for eight distinct alternatives')
    return [j*(count-1)//PANELS for j in range(1,PANELS+1)]


def conflicts(rows):
    return [[a['id'],z['id']] for a,z in combinations(rows,2) if not support.disjoint(a,z)]


def select(banks,matched,guard=lambda:None):
    active=[b for b in matched['blocks'] if b['common_signatures']];require(len(active)==6,'Six occupied blocks')
    panels=[];used={d:{} for d in DEPTHS};work=0
    for j in range(PANELS):
        chosen={d:[] for d in DEPTHS};blocks=[]
        for block in active:
            ix=indices(len(block['common_signatures']))[j];sig=block['common_signatures'][ix]
            words=tuple(matched['catalog']['words'][i] for i in sig['material_ids'])
            paths=tuple(tuple(map(tuple,matched['catalog']['paths'][i])) for i in sig['context_ids']);representatives={}
            for d in DEPTHS:
                pool=sorted((r for r in banks[d]['rows'] if (r['quarter'],r['provenance']['region'])==(block['quarter'],block['region']) and r['word'] in words and support.path(r) in paths),key=support.site_key)
                pairs=[]
                for a,z in combinations(pool,2):
                    work+=1
                    if work>1000000:raise Limit('Inventory pair work ceiling')
                    guard()
                    if tuple(sorted((a['word'],z['word'])))!=words or tuple(sorted((support.path(a),support.path(z))))!=paths or not support.disjoint(a,z):continue
                    require(a['features']['W']!=z['features']['W'] and a['context']['reach']!=z['context']['reach'],'Nondegenerate saved signature')
                    pairs.append([a,z])
                require(len(pairs)==sig['physical_pair_counts'][d] and pairs,'Frozen physical pair count')
                pair=pairs[0];representatives[d]=[r['id'] for r in pair];chosen[d].extend(pair);used[d].update({r['id']:r for r in pair})
            blocks.append(dict(quarter=block['quarter'],region=block['region'],signature_index=ix,signature_count=len(block['common_signatures']),
                common_signatures=[sig],representatives=representatives))
        bad={d:conflicts(rows) for d,rows in chosen.items()}
        panels.append(dict(panel=j+1,status='incompatible' if any(bad.values()) else 'compatible',conflicts=bad,
            matched=dict(status='feasible-pair-support',informative_blocks=6,catalog=matched['catalog'],blocks=blocks,selected=chosen)))
    rows={d:sorted(v.values(),key=support.site_key) for d,v in used.items()}
    require(all(len(v)<=96 for v in rows.values()) and sum(map(len,rows.values()))<=288,'Selected ID ceiling')
    return dict(panels=panels,rows=rows,selection_pair_attempts=work,selection_uses_scores=False)


def extract(panel,certificates,paths):
    require(panel['status']=='compatible','Only compatible complete triples scored');certs={};pcs={}
    for d in DEPTHS:
        ids={r['id'] for r in panel['matched']['selected'][d]};certs[d]=dict(certificates[d])
        certs[d]['slots']=[s for s in certificates[d]['slots'] if s['id'] in ids];pcs[d]=[p for p in paths[d] if p['id'] in ids]
    return prior.extract(panel['matched'],certs,pcs)


def summarize(selection,analyses):
    rows=[];eligible=0;patterns=0;separated=0;signs={d:Counter() for d in DEPTHS};differences={key:Counter() for key in ('23-22','24-23','24-22')}
    for panel in selection['panels']:
        label=str(panel['panel']);a=analyses[label]
        if panel['status']!='compatible':
            require(a==dict(status='incompatible',conflicts=panel['conflicts']),'Unresolved panel retained without replacement')
            rows.append(dict(panel=panel['panel'],status='incompatible'));continue
        eligible+=1;values={d:a['by_depth'][d]['metrics']['W']['residual_S']['numerator'] for d in DEPTHS}
        pattern=values['22']<0 and values['23']<0 and values['24']>0
        # Residuals within a panel share centre and denominator, but numerators may reduce differently.
        observed={d:a['by_depth'][d]['metrics']['W']['position']['observed'] for d in DEPTHS}
        higher=observed['24']>max(observed['22'],observed['23'])
        patterns+=pattern;separated+=higher
        for d,v in values.items():signs[d]['negative' if v<0 else 'positive' if v>0 else 'zero']+=1
        for before,after in (('22','23'),('23','24'),('22','24')):
            delta=observed[after]-observed[before];differences[after+'-'+before]['negative' if delta<0 else 'positive' if delta>0 else 'zero']+=1
        rows.append(dict(panel=panel['panel'],status='completed',original_sign_pattern=pattern,B24_strictly_above_both=higher,
            residuals={k:{d:a['by_depth'][d]['metrics'][k]['residual_G'] for d in DEPTHS} for k in ('W','Z')},
            reference={k:{name:a['by_depth']['22']['metrics'][k][name] for name in ('mean','total_weight','variance')} for k in ('W','Z')}))
    packed=lambda c:{k:c[k] for k in ('negative','zero','positive')}
    usage={d:Counter(r['id'] for p in selection['panels'] for r in p['matched']['selected'][d]) for d in DEPTHS}
    return dict(planned=PANELS,evaluable=eligible,incompatible=PANELS-eligible,original_sign_pattern_count=patterns,B24_strictly_above_both_count=separated,
        primary_sign_counts={d:packed(c) for d,c in signs.items()},difference_sign_counts={k:packed(c) for k,c in differences.items()},panels=rows,
        group_usage={d:dict(unique_ids=len(c),total_slots=sum(c.values()),ids_used_in_multiple_panels=sum(v>1 for v in c.values()),
            multiplicities=[dict(id=i,panels=c[i]) for i in sorted(c)]) for d,c in usage.items()},
        scope='Eight deterministic inventory panels; one fixed witness per signature/depth; no population or representative robustness claim',historical_p_values=False,independent_panels=False)
