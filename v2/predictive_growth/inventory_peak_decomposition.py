"""B6dc: additive inventory anatomy of fixed complete-support references."""
from fractions import Fraction as F
from math import lcm

BANKS=('old','new')
DEPTHS=('22','23','24')
EDGES=(('23-22','22','23'),('24-23','23','24'))
KINDS=('mean','original','deviation')


def require(ok,message):
    if not ok:raise ValueError(message)


def signs(ids,values):
    if any(x is None for x in values):return None
    v=list(map(F,values))
    return dict(positive=[i for i,x in zip(ids,v) if x>0],negative=[i for i,x in zip(ids,v) if x<0],zero=[i for i,x in zip(ids,v) if x==0],
                positive_mass=str(sum((x for x in v if x>0),F())),negative_mass=str(sum((x for x in v if x<0),F())),net=str(sum(v,F())))


def build(pilots,original_bins,guard=lambda:None,notify=lambda a,b:None):
    require(set(pilots)==set(original_bins)==set(BANKS),'Two complete banks')
    ids=pilots['old']['22']['inventory_ids'];m=len(ids)
    require(m>0 and len(set(ids))==m,'Unique ordered inventory domain');cells={};edges={};supporters={};done=0
    for bank in BANKS:
        require(set(pilots[bank])==set(original_bins[bank])==set(DEPTHS),'Three depths')
        cells[bank]={};edges[bank]={}
        for d in DEPTHS:
            p=pilots[bank][d];records=p['records'];ob=original_bins[bank][d]
            require(p['status']=='completed' and len(records)==p['planned_attempts']>0,'Complete fixed attempts')
            require(p['inventory_ids']==ids and len(ob)==m,'Common inventory order')
            require(all(p[k] is False for k in ('directed','top_up','original_inserted')),'Undirected unmodified sample')
            require(all(len(b)==2 and all(type(x) is int and x>=0 for x in b) and sum(b)>0 for b in ob),'Original full support')
            o=[F(b[1],sum(b)) for b in ob];sums=[F() for _ in ids];kept=[];losses=[0]*m
            for j,r in enumerate(records):
                guard();bins=r['bins'];require(r['index']==j and len(bins)==m,'All ordered records/bins')
                require(all(len(b)==2 and all(type(x) is int and x>=0 for x in b) for b in bins),'Nonnegative integer pairs')
                lost=[i for i,b in zip(ids,bins) if sum(b)==0];require(lost==r['lost_support_inventory_ids'],'Recorded support losses')
                for k,b in enumerate(bins):losses[k]+=sum(b)==0
                if lost:require(r['score'] is None,'No partial score')
                else:
                    ratios=[F(b[1],sum(b)) for b in bins];require(str(sum(ratios,F())/m)==r['score'],'Saved score')
                    sums=[a+b for a,b in zip(sums,ratios)];kept.append(j)
            k=len(kept);mu=[x/k for x in sums] if k else [None]*m
            cells[bank][d]=dict(attempts=len(records),full_support=k,support_indices=kept,loss_counts=losses,
                mean=[str(x) if x is not None else None for x in mu],original=list(map(str,o)),
                deviation=[str(a-b) if b is not None else None for a,b in zip(o,mu)])
            done+=1;notify(done,6)
        for label,a,b in EDGES:
            contributions={key:[str((F(y)-F(x))/m) if x is not None and y is not None else None for x,y in zip(cells[bank][a][key],cells[bank][b][key])] for key in KINDS}
            edges[bank][label]=dict(contributions=contributions,balance={key:signs(ids,v) for key,v in contributions.items()})
        left=edges[bank]['23-22']['contributions']['mean'];right=edges[bank]['24-23']['contributions']['mean']
        supporters[bank]=None if any(v is None for v in left+right) else [i for i,x,y in zip(ids,left,right) if F(x)>0 and F(y)<0]
    comparisons={}
    for label,_,_ in EDGES:
        comparisons[label]={}
        for key in KINDS:
            a=edges['old'][label]['contributions'][key];b=edges['new'][label]['contributions'][key]
            comparisons[label][key]=dict(same_nonzero=[i for i,x,y in zip(ids,a,b) if x is not None and y is not None and F(x)*F(y)>0],
                opposite=[i for i,x,y in zip(ids,a,b) if x is not None and y is not None and F(x)*F(y)<0],
                zero_or_undefined=[i for i,x,y in zip(ids,a,b) if x is None or y is None or F(x)*F(y)==0])
    common=None if any(v is None for v in supporters.values()) else [i for i in ids if all(i in v for v in supporters.values())]
    return dict(status='completed',inventory_ids=ids,cells=cells,edges=edges,sign_comparison=comparisons,peak_supporters=supporters,common_peak_supporters=common,
                conditional_on_all_supports=True,median_decomposed=False,pooled=False,inferential=False,causal=False)


def verify(pilots,original_bins,reference,result,guard=lambda:None):
    """Integer-denominator reconstruction; no calls to build or signs."""
    require(result['status']=='completed' and result['conditional_on_all_supports'] is True,'Complete conditional result')
    require(all(result[k] is False for k in ('median_decomposed','pooled','inferential','causal')),'Descriptive mean decomposition only')
    ids=result['inventory_ids'];m=len(ids);require(m>0 and len(set(ids))==m,'Unique inventory IDs')
    require(set(result['cells'])==set(result['edges'])==set(pilots)==set(original_bins)==set(reference)==set(BANKS),'Complete banks')
    checked=0;bins_checked=0;vectors={};supporters={}
    for bank in BANKS:
        require(set(result['cells'][bank])==set(pilots[bank])==set(original_bins[bank])==set(DEPTHS),'Complete depths')
        require(set(result['edges'][bank])=={e[0] for e in EDGES},'Exactly two oriented flanks');vectors[bank]={}
        for d in DEPTHS:
            p=pilots[bank][d];require(p['inventory_ids']==ids and p['status']=='completed' and len(p['records'])==p['planned_attempts']>0,'Bound complete pilot')
            require(all(p[k] is False for k in ('directed','top_up','original_inserted')),'Unmodified reference policy')
            kept=[];ratios=[[] for _ in ids];losses=[0]*m
            for j,r in enumerate(p['records']):
                guard();require(r['index']==j and len(r['bins'])==m,'Full ordered record domain');checked+=1;bins_checked+=m*2
                missing=[]
                for k,pair in enumerate(r['bins']):
                    require(len(pair)==2 and all(type(x) is int and x>=0 for x in pair),'Integer nonnegative bins')
                    if pair[0]+pair[1]==0:missing.append(ids[k]);losses[k]+=1
                require(missing==r['lost_support_inventory_ids'],'Exact missing inventory labels')
                if missing:require(r['score'] is None,'Partial score undefined');continue
                kept.append(j);den=m*lcm(*(sum(b) for b in r['bins']));num=0
                for k,(neg,pos) in enumerate(r['bins']):
                    ratios[k].append((pos,neg+pos));num+=pos*(den//m//(neg+pos))
                require(str(F(num,den))==r['score'],'Integer score reconstruction')
            mu=[]
            for values in ratios:
                den=lcm(*(b for _,b in values)) if values else 1
                mu.append(F(sum(a*(den//b) for a,b in values),den*len(values)) if values else None)
            ob=original_bins[bank][d];require(len(ob)==m and all(len(b)==2 and all(type(x) is int and x>=0 for x in b) and sum(b)>0 for b in ob),'Certified original domain')
            originals=[F(pos,neg+pos) for neg,pos in ob];offsets=[a-b if b is not None else None for a,b in zip(originals,mu)]
            vectors[bank][d]=dict(mean=mu,original=originals,deviation=offsets)
            expected=dict(attempts=len(p['records']),full_support=len(kept),support_indices=kept,loss_counts=losses,
                **{key:[str(v) if v is not None else None for v in vals] for key,vals in vectors[bank][d].items()})
            require(result['cells'][bank][d]==expected,'Exact inventory means, originals, deviations and support')
            row=reference[bank]['rows'][d]
            require(row['attempts']==len(p['records']) and row['full_support']==len(kept),'Saved B6db support counts')
            require(str(sum(originals,F())/m)==row['original']==p['original_score'],'Original mean reconstructed')
            require((str(sum(mu,F())/m) if kept else None)==row['mean'],'Reference center reconstructed')
        for label,a,b in EDGES:
            entry=result['edges'][bank][label];require(set(entry['contributions'])==set(entry['balance'])==set(KINDS),'All three decompositions')
            for key in KINDS:
                v=[(y-x)/m if x is not None and y is not None else None for x,y in zip(vectors[bank][a][key],vectors[bank][b][key])]
                require(entry['contributions'][key]==[str(x) if x is not None else None for x in v],'All oriented contributions')
                if any(x is None for x in v):expected=None
                else:
                    positive=[i for i,x in zip(ids,v) if x>0];negative=[i for i,x in zip(ids,v) if x<0];zero=[i for i,x in zip(ids,v) if x==0]
                    expected=dict(positive=positive,negative=negative,zero=zero,positive_mass=str(sum((v[ids.index(i)] for i in positive),F())),negative_mass=str(sum((v[ids.index(i)] for i in negative),F())),net=str(sum(v,F())))
                    global_edge=F(reference[bank]['rows'][b][key])-F(reference[bank]['rows'][a][key]) if key!='deviation' else F(reference[bank]['original_minus_center'][b]['mean'])-F(reference[bank]['original_minus_center'][a]['mean'])
                    require(sum(v,F())==global_edge,'Exact reconstruction of saved global edge')
                require(entry['balance'][key]==expected,'Complete signed balance')
        a=result['edges'][bank]['23-22']['contributions']['mean'];b=result['edges'][bank]['24-23']['contributions']['mean']
        supporters[bank]=None if None in a+b else [ids[k] for k in range(m) if F(a[k])>0>F(b[k])]
    require(result['peak_supporters']==supporters,'Full two-flank supporter sets')
    common=None if None in supporters.values() else [i for i in ids if i in supporters['old'] and i in supporters['new']]
    require(result['common_peak_supporters']==common,'Exact intersection, no selected inventory subset')
    expected={}
    for label,_,_ in EDGES:
        expected[label]={}
        for key in KINDS:
            groups=dict(same_nonzero=[],opposite=[],zero_or_undefined=[])
            for i,x,y in zip(ids,result['edges']['old'][label]['contributions'][key],result['edges']['new'][label]['contributions'][key]):
                cat='zero_or_undefined' if x is None or y is None or F(x)==0 or F(y)==0 else 'same_nonzero' if (F(x)>0)==(F(y)>0) else 'opposite';groups[cat].append(i)
            expected[label][key]=groups
    require(result['sign_comparison']==expected,'Zero-aware cross-bank sign partition')
    return dict(verdict='verified-inventory-peak-decomposition',records_checked=checked,saved_bins_checked=bins_checked,original_bins_checked=6*m*2,producer_reused=False,physical_recount_repeated=False)
