"""B6dd: own-support marginal means versus the unchanged joint-support mean."""
from fractions import Fraction as F
from math import lcm
from .inventory_peak_decomposition import BANKS,DEPTHS,EDGES,require

KINDS=('joint','own','adjustment')


def build(pilots,joint,guard=lambda:None,notify=lambda a,b:None):
    ids=joint['inventory_ids'];m=len(ids);cells={};profiles={};peaks={};edges={};done=0
    require(m>0 and len(set(ids))==m and set(pilots)==set(BANKS),'Full inventory/bank domain')
    require(joint['status']=='completed' and joint['conditional_on_all_supports'] is True,'Verified joint reference')
    for bank in BANKS:
        require(set(pilots[bank])==set(DEPTHS),'Three sources');cells[bank]={}
        for d in DEPTHS:
            p=pilots[bank][d];sums=[F() for _ in ids];counts=[0]*m
            require(p['inventory_ids']==ids and p['status']=='completed' and len(p['records'])==p['planned_attempts']>0,'Fixed ordered source')
            require(all(p[k] is False for k in ('directed','top_up','original_inserted')),'Unmodified references')
            for j,r in enumerate(p['records']):
                guard();require(r['index']==j and len(r['bins'])==m,'All saved records/bins')
                for i,b in enumerate(r['bins']):
                    require(len(b)==2 and all(type(x) is int and x>=0 for x in b),'Nonnegative integer pairs')
                    if sum(b):sums[i]+=F(b[1],sum(b));counts[i]+=1
            own=[x/k if k else None for x,k in zip(sums,counts)];mu=joint['cells'][bank][d]['mean'];k=joint['cells'][bank][d]['full_support']
            require(len(mu)==m,'All joint inventory means')
            adjustment=[F(x)-y if x is not None and y is not None else None for x,y in zip(mu,own)]
            cells[bank][d]=dict(attempts=len(p['records']),joint_support=k,own_support=counts,joint=mu,own=[str(x) if x is not None else None for x in own],adjustment=[str(x) if x is not None else None for x in adjustment])
            done+=1;notify(done,6)
        profiles[bank]={key:[None if any(v is None for v in cells[bank][d][key]) else str(sum(map(F,cells[bank][d][key]),F())/m) for d in DEPTHS] for key in KINDS}
        peaks[bank]={key:None if None in v else F(v[1])>F(v[0]) and F(v[1])>F(v[2]) for key,v in profiles[bank].items()}
        edges[bank]={}
        for label,a,b in EDGES:
            contributions={key:[str((F(y)-F(x))/m) if x is not None and y is not None else None for x,y in zip(cells[bank][a][key],cells[bank][b][key])] for key in KINDS}
            totals={key:None if None in v else str(sum(map(F,v),F())) for key,v in contributions.items()}
            edges[bank][label]=dict(contributions=contributions,totals=totals)
    return dict(status='completed',inventory_ids=ids,cells=cells,profiles=profiles,strict_b23_peak=peaks,edges=edges,
                own_reference_is_joint_score=False,zero_imputed=False,pooled=False,inferential=False,causal=False)


def verify(pilots,joint,result,guard=lambda:None):
    """Recompute both selected populations and rational sums, without build."""
    require(result['status']=='completed' and all(result[k] is False for k in ('own_reference_is_joint_score','zero_imputed','pooled','inferential','causal')),'Distinct descriptive estimands')
    ids=result['inventory_ids'];m=len(ids);require(ids==joint['inventory_ids'] and m>0 and len(set(ids))==m,'Exact ordered inventory domain')
    require(joint['status']=='completed' and joint['conditional_on_all_supports'] is True,'Complete joint reference')
    require(set(pilots)==set(result['cells'])==set(result['profiles'])==set(result['strict_b23_peak'])==set(result['edges'])==set(BANKS),'Exactly two banks')
    checked=0;checked_bins=0
    for bank in BANKS:
        require(set(pilots[bank])==set(result['cells'][bank])==set(DEPTHS),'Exactly three sources');values={}
        for d in DEPTHS:
            p=pilots[bank][d];require(p['inventory_ids']==ids and p['status']=='completed' and len(p['records'])==p['planned_attempts']>0,'Bound complete source')
            require(all(p[k] is False for k in ('directed','top_up','original_inserted')),'Unchanged physical sample')
            own=[[] for _ in ids];both=[[] for _ in ids];selected=[]
            for j,r in enumerate(p['records']):
                guard();bins=r['bins'];require(r['index']==j and len(bins)==m,'All records and bins');checked+=1;checked_bins+=2*m
                require(all(len(b)==2 and all(type(x) is int and x>=0 for x in b) for b in bins),'Nonnegative integer bins')
                missing=[i for i,(a,b) in zip(ids,bins) if a+b==0];require(missing==r['lost_support_inventory_ids'],'Exact lost inventory labels')
                for i,(a,b) in enumerate(bins):
                    if a+b:own[i].append((b,a+b))
                if missing:require(r['score'] is None,'No joint score for incomplete support');continue
                selected.append(j);den=m*lcm(*(a+b for a,b in bins));num=0
                for i,(a,b) in enumerate(bins):both[i].append((b,a+b));num+=b*(den//m//(a+b))
                require(str(F(num,den))==r['score'],'Reconstructed saved score')
            averages=[]
            for population in (both,own):
                row=[]
                for pairs in population:
                    den=lcm(*(b for _,b in pairs)) if pairs else 1
                    row.append(F(sum(a*(den//b) for a,b in pairs),den*len(pairs)) if pairs else None)
                averages.append(row)
            mu,q=averages;delta=[a-b if a is not None and b is not None else None for a,b in zip(mu,q)]
            source=joint['cells'][bank][d];require(source['support_indices']==selected and source['full_support']==len(selected),'Identical B6dc selected attempts')
            require(source['mean']==[str(x) if x is not None else None for x in mu],'Recomputed B6dc inventory means')
            values[d]=dict(joint=mu,own=q,adjustment=delta)
            expected=dict(attempts=len(p['records']),joint_support=len(selected),own_support=list(map(len,own)),**{key:[str(v) if v is not None else None for v in row] for key,row in values[d].items()})
            require(result['cells'][bank][d]==expected,'All populations and exact per-inventory adjustments')
        profiles={key:[str(sum(values[d][key],F())/m) if None not in values[d][key] else None for d in DEPTHS] for key in KINDS}
        require(result['profiles'][bank]==profiles,'Exact auxiliary and joint mean profiles')
        flags={key:None if None in row else F(row[1])-F(row[0])>0 and F(row[1])-F(row[2])>0 for key,row in profiles.items()}
        require(result['strict_b23_peak'][bank]==flags,'Strict peaks; undefined is not false')
        for j in range(3):
            if profiles['joint'][j] is not None:require(F(profiles['joint'][j])==F(profiles['own'][j])+F(profiles['adjustment'][j]),'M = Q + D')
        expected_edges={}
        for label,a,b in EDGES:
            contributions={key:[str((y-x)/m) if x is not None and y is not None else None for x,y in zip(values[a][key],values[b][key])] for key in KINDS}
            totals={key:None if None in v else str(sum((F(x) for x in v),F())) for key,v in contributions.items()}
            expected_edges[label]=dict(contributions=contributions,totals=totals)
            if totals['joint'] is not None:require(F(totals['joint'])==F(totals['own'])+F(totals['adjustment']),'Oriented edge identity')
        require(result['edges'][bank]==expected_edges,'All inventory and global oriented edges')
    return dict(verdict='verified-support-conditioning',records_checked=checked,saved_bins_checked=checked_bins,producer_reused=False,physical_recount_repeated=False)
