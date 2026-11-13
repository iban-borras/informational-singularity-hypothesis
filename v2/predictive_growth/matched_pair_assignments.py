"""B6ca: the 64 canonical assignments of the twelve immutable B6bz witnesses."""
from collections import Counter
from fractions import Fraction
from itertools import combinations
import hashlib
from . import common_support_bank as support
from . import conditional_weight_permutation as exact

require,Limit=support.require,support.Limit
DEPTHS=support.DEPTHS


def extract(matched,certificates,paths):
    require(matched['status']=='feasible-pair-support' and matched['informative_blocks']==6,'Six certified nondegenerate blocks')
    active=[b for b in matched['blocks'] if b['common_signatures']];out={}
    for d in DEPTHS:
        original=matched['selected'][d];cert=certificates[d];pc={p['id']:p for p in paths[d]};slots={p['id']:p for p in cert['slots']}
        ids=[r['id'] for r in original]
        require(len(ids)==len(set(ids))==12 and set(ids)==set(slots)==set(pc),'Exactly twelve original certified IDs')
        require(cert['status']=='certified-original-cohort' and not cert['historical_exchange_executed'],'Original literal certificates')
        require(ids==[i for b in active for i in b['representatives'][d]],'No replacement of fixed representatives')
        require(all(support.disjoint(a,b) for a,b in combinations(original,2)),'All stopping parents disjoint')
        rows=[]
        for r in original:
            c=slots[r['id']];f=r['features'];ctx=r['context'];word=r['word'];a=r['source']['start'];p=pc[r['id']]
            require(c['features']==f and c['quarter']==r['quarter'] and c['reach']==ctx['reach'] and c['termination']==ctx['termination']=='subordinate' and c['stop_parent']==ctx['stop_parent'],'Bound original certificate')
            require(tuple(f[k] for k in ('rank','bottom','children','child_ones','value'))==(2,1,1,0,0),'Unchanged compatible class')
            require(hashlib.sha256(word.encode('ascii')).hexdigest().upper()==f['source_sha256'],'Exact target word identity')
            require(c['blocks']==[word[g['start']-a:g['stop']-a] for g in f['gaps']] and len(c['blocks'])==2 and all(set(g)<=set('01') for g in c['blocks']),'Exact ordered bit vectors')
            require(f['W']==1+sum(map(len,c['blocks'])) and f['Z']==sum(g.count('1') for g in c['blocks']),'Certified weight accounting')
            shape=[list(t) for t in support.path(r)]
            require(p['path']==shape and p['ancestry']==r['ancestry'] and len(shape)==ctx['reach']+1 and [t[3] for t in shape]==[True]*ctx['reach']+[False],'Bound complete certified path')
            rows.append(dict(id=r['id'],quarter=r['quarter'],region=r['provenance']['region'],source=[a,r['source']['stop']],
                W=f['W'],Z=f['Z'],R=ctx['reach'],material=word,context=shape,blocks=c['blocks'],ancestry=r['ancestry']))
        for b in active:
            pair=[r for r in rows if (r['quarter'],r['region'])==(b['quarter'],b['region'])];sig=b['common_signatures'][0]
            require(sorted(r['material'] for r in pair)==[matched['catalog']['words'][i] for i in sig['material_ids']] and
                sorted(r['context'] for r in pair)==[matched['catalog']['paths'][i] for i in sig['context_ids']],'Same chosen separate inventories')
        out[d]=rows
    return out


def groups(rows):
    keys=sorted({(r['quarter'],r['region']) for r in rows});parts=[[r for r in rows if (r['quarter'],r['region'])==k] for k in keys]
    require(len(rows)==12 and len({r['id'] for r in rows})==12 and len(parts)==6 and all(len(p)==2 for p in parts),'Exactly six pairs and twelve distinct slots')
    for p in parts:
        require(len({r['W'] for r in p})==len({r['R'] for r in p})==len({r['material'] for r in p})==2,'Every primary block nondegenerate')
        require(all(type(r[k]) is int and r[k]>=0 for r in p for k in ('W','Z','R')) and all(r['W']>0 and r['Z']<=r['W'] for r in p),'Nonnegative integer weights and reach')
    return parts


def canonical(rows):
    blocks=[];mask=0
    for i,part in enumerate(groups(rows)):
        destinations=sorted(part,key=lambda r:r['context']);donors=sorted(part,key=lambda r:r['material'])
        require(destinations[0]['context']!=destinations[1]['context'],'Different complete paths')
        bit=int(destinations[0]['material']==donors[1]['material']);mask|=bit<<i
        blocks.append(dict(key=[part[0]['quarter'],part[0]['region']],donors=[dict(material=r['material'],W=r['W'],Z=r['Z']) for r in donors],
            destinations=[dict(context=r['context'],R=r['R']) for r in destinations],source_ids_by_context=[r['id'] for r in destinations],original_orientation=bit))
    return blocks,mask


def enumerate_assignments(rows,guard=lambda:None,notify=lambda a,b:None):
    blocks,original=canonical(rows);states=[];hist={k:Counter() for k in ('W','Z')}
    for mask in range(64):
        guard();bits=[mask>>i&1 for i in range(6)];contributions=[]
        for bit,b in zip(bits,blocks):contributions.append({k:sum(b['donors'][j^bit][k]*b['destinations'][j]['R'] for j in range(2)) for k in ('W','Z')})
        scores={k:sum(c[k] for c in contributions) for k in ('W','Z')};states.append(dict(mask=mask,orientations=bits,scores=scores,block_scores=contributions))
        for k in ('W','Z'):hist[k][scores[k]]+=1
        notify(mask+1,64)
    return dict(blocks=blocks,original_mask=original,assignments=states,histograms={k:exact.packed(h) for k,h in hist.items()},labelled_assignments=64)


def analyze(cohorts,guard=lambda:None,notify=lambda d,a,b:None):
    require(set(cohorts)==set(DEPTHS),'Exactly B22/B23/B24');orbits={};by_depth={}
    for d in DEPTHS:
        rows=cohorts[d];orbit=enumerate_assignments(rows,guard,lambda a,b:notify(d,a,b));orbits[d]=orbit;metrics={}
        for k in ('W','Z'):
            desc=exact.describe(orbit['histograms'][k],rows,k);den=sum(r[k] for r in rows);mean=Fraction(desc['mean']['numerator'],desc['mean']['denominator'])
            observed=sum(r[k]*r['R'] for r in rows);res=observed-mean
            require(orbit['assignments'][orbit['original_mask']]['scores'][k]==observed,'Original lies at its canonical mask')
            moments=[exact.reference_moments(p,k) for p in groups(rows)]
            require(desc['mean']==exact.rational(sum(m[0] for m in moments)) and desc['variance']==exact.rational(sum(m[1] for m in moments)),'Analytic block moments')
            metrics[k]=dict(**desc,total_weight=den,residual_S=exact.rational(res),residual_G=exact.rational(res/den) if den else None)
        by_depth[d]=dict(original_mask=orbit['original_mask'],original_orientations=orbit['assignments'][orbit['original_mask']]['orientations'],metrics=metrics)
    ref=orbits['22'];reference_blocks=[{k:b[k] for k in ('key','donors','destinations')} for b in ref['blocks']]
    for d in DEPTHS:
        require([{k:b[k] for k in ('key','donors','destinations')} for b in orbits[d]['blocks']]==reference_blocks and
            orbits[d]['assignments']==ref['assignments'] and orbits[d]['histograms']==ref['histograms'],'Identical canonical law point by point')
    details=[]
    for i,b in enumerate(ref['blocks']):
        values={}
        for d in DEPTHS:
            p=groups(cohorts[d])[i];values[d]={}
            for k in ('W','Z'):
                observed=sum(r[k]*r['R'] for r in p);mean=exact.reference_moments(p,k)[0]
                values[d][k]=dict(observed=observed,mean=exact.rational(mean),residual_S=exact.rational(observed-mean))
        details.append(dict(key=b['key'],orientations={d:by_depth[d]['original_orientations'][i] for d in DEPTHS},metrics=values))
    comparisons=[]
    for before,after in (('22','23'),('23','24'),('22','24')):
        deltas={};parts=[]
        for i,b in enumerate(details):parts.append(dict(key=b['key'],orientation_changed=b['orientations'][before]!=b['orientations'][after],
            delta_S={k:b['metrics'][after][k]['observed']-b['metrics'][before][k]['observed'] for k in ('W','Z')}))
        for k in ('W','Z'):
            delta=by_depth[after]['metrics'][k]['position']['observed']-by_depth[before]['metrics'][k]['position']['observed'];den=by_depth[before]['metrics'][k]['total_weight']
            require(delta==sum(p['delta_S'][k] for p in parts),'Exact cross-depth block balance')
            deltas[k]=dict(delta_S=delta,delta_G=exact.rational(Fraction(delta,den)) if den else None,
                delta_residual_G=exact.rational(Fraction(delta,den)) if den else None)
        comparisons.append(dict(before=before,after=after,changed_blocks=sum(p['orientation_changed'] for p in parts),blocks=parts,metrics=deltas))
    return dict(status='completed',verdict='exact-matched-64-assignment-contrast',orbits=orbits,by_depth=by_depth,block_details=details,comparisons=comparisons,
        same_original_orientations=len({v['original_mask'] for v in by_depth.values()})==1,
        same_original_scores={k:len({v['metrics'][k]['position']['observed'] for v in by_depth.values()})==1 for k in ('W','Z')},
        calibration={k:exact.calibration(h) for k,h in ref['histograms'].items()},same_reference_law=True,primary='W',secondary='Z',
        historical_p_values=False,causal_composition_explanation=False,independent_lineages_certified=False)
