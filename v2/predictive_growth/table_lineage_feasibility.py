"""B6dt: through-stop copy certificates, not inferred dynamics from sample differences."""
from collections import Counter,defaultdict
from itertools import product
import hashlib,json
from .context_prediction_preparation import require,path


def local_context(row):
    c=row['context'];steps=c.get('path',[]);source=row['source']
    if not c.get('eligible') or c.get('reason')!='internal' or c.get('termination')!='subordinate':return 'not-internal-subordinate'
    if not steps or c.get('reach')!=len(steps)-1:return 'incomplete-path'
    child={k:source[k] for k in ('rank','start','stop')}
    if child['rank']!=2:return 'not-rank2'
    for i,step in enumerate(steps):
        p=step['parent'];rival=step['other_max_rank']
        if step['child']!=child:return 'disconnected-path'
        if not p['start']<child['start']<child['stop']<p['stop']:return 'invalid-containment'
        if p['rank']!=1+max(child['rank'],rival):return 'invalid-ranks'
        if i<len(steps)-1:
            if not step['unique'] or rival>=child['rank']:return 'nonunique-prefix'
        elif step['unique'] or rival<=child['rank']:return 'not-strictly-subordinate'
        child=p
    if child!=c['stop_parent']:return 'incomplete-stop'
    return None


def identity(row):
    """Relative internal geometry only; ancestors above the stop are irrelevant."""
    a=row['source']['start'];f=row['features']
    obj=dict(word=row['word'],features={k:f[k] for k in ('rank','bottom','children','child_ones','value','W','Z')},
        path=[dict(child=[s['child']['start']-a,s['child']['stop']-a,s['child']['rank']],
                   parent=[s['parent']['start']-a,s['parent']['stop']-a,s['parent']['rank']],rival=s['other_max_rank'],unique=s['unique']) for s in row['context']['path']])
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest().upper()


def trace(row,depth,lengths):
    s=row['source'];p=row['context']['stop_parent'];a,z,x,y=s['start'],s['stop'],p['start'],p['stop']
    require(x<=a<z<=y,'Source contained in stopping parent')
    initial=(a,z,x,y);route=[];states={str(depth):dict(source=[a,z],parent=[x,y])};d=depth
    while d>=22:
        n=lengths[str(d)];offsets=[o for o in (0,n+2) if o<=x<y<=o+n]
        if not offsets:break
        require(len(offsets)==1,'Unique copy preimage');o=offsets[0]
        route.append(dict(depth=d,copy=1 if o==0 else 2));a-=o;z-=o;x-=o;y-=o;d-=1
        states[str(d)]=dict(source=[a,z],parent=[x,y])
    require(row['ancestry']==dict(anchor_depth=d,target=[a,z],parent=[x,y],route=route,unresolved_beyond_anchor=True),'Saved ancestry reconstruction')
    # A second route reconstruction uses absolute cumulative offsets.
    cumulative=0
    for step in route:
        cumulative+=0 if step['copy']==1 else lengths[str(step['depth'])]+2
        expected=dict(source=[initial[0]-cumulative,initial[1]-cumulative],parent=[initial[2]-cumulative,initial[3]-cumulative])
        require(states[str(step['depth']-1)]==expected,'Independent cumulative preimage')
    n=lengths[str(depth)];target_offsets=[o for o in (0,n+2) if o<=s['start']<s['stop']<=o+n]
    if target_offsets:
        o=target_offsets[0];protected=o<=p['start']<p['stop']<=o+n;region='copy1' if o==0 else 'copy2'
        provenance=dict(region=region,protected=protected,canonical_target=[s['start']-o,s['stop']-o],
            canonical_parent=[p['start']-o,p['stop']-o] if protected else None,mate_start=s['start']+(n+2 if o==0 else -n-2) if protected else None)
    else:provenance=dict(region='outside-two-direct-copies',protected=False,canonical_target=None,canonical_parent=None,mate_start=None)
    require(row['provenance']==provenance,'Target region and protected parent separately verified')
    reason=local_context(row)
    return dict(states=states,route=route,anchor_depth=d,anchor_kind='B22-derived-prefix' if d==21 else f'B{d}-source',
        local_context_certified=reason is None,reason=reason,immediate_copy_preserved=reason is None and bool(route),identity=identity(row),
        history_before_anchor_known=False)


def physical(depth,state):return (depth,*state['source'],*state['parent'])


def table(v,rows):
    out=[[0]*len(v['contents']) for _ in v['paths']];paths=[tuple(map(tuple,p)) for p in v['paths']]
    for r in rows:out[paths.index(path(r))][v['contents'].index(r['word'])]+=1
    require([sum(row[c] for row in out) for c in range(len(v['counts']))]==v['counts'],'Content margins from rows')
    return out


def bins(v,t):
    out=[]
    for inv in v['inventories']:
        g,h=inv['paths'];c,d=inv['contents'];p=[0,0]
        for x,y in ((c,d),(d,c)):
            aligned=(v['weights'][x]-v['weights'][y])*(len(v['paths'][g])-len(v['paths'][h]))>0
            p[int(aligned)]+=t[g][x]*t[h][y]
        out.extend(p)
    return out


def analyse(rows,views,lengths,guard=lambda:None):
    proofs={};cohorts={};byphysical=defaultdict(list);byanchor=defaultdict(list)
    for key,rs in rows.items():
        depth=int(key.split(':')[-1]);items=[]
        for r in rs:
            guard();p=trace(r,depth,lengths);p.update(id=r['id'],cohort=key);items.append(p)
            pk=physical(depth,p['states'][str(depth)]);byphysical[pk].append((key,r['id'],p['identity'],p['local_context_certified']))
            if p['local_context_certified']:
                anchor=physical(p['anchor_depth'],p['states'][str(p['anchor_depth'])]);byanchor[anchor].append((key,r['id'],p['identity']))
        proofs[key]=items;t=table(views[key],rs)
        cohorts[key]=dict(entries=len(rs),table=t,local_context_certified=sum(p['local_context_certified'] for p in items),
            immediate_copy_preserved=sum(p['immediate_copy_preserved'] for p in items),anchor_counts=dict(Counter(p['anchor_kind'] for p in items)),
            unresolved=[dict(id=p['id'],reason=p['reason'] or 'parent-outside-certified-copy') for p in items if not p['immediate_copy_preserved']])
    for mapping in (byphysical,byanchor):
        for members in mapping.values():require(len({x[2] for x in members})==1,'Same certified interval has same through-stop identity')
    transitions=[]
    for depth in (22,23):
        links=[];matched_source=set();matched_target=set()
        for key,items in proofs.items():
            if int(key.split(':')[-1])!=depth+1:continue
            for p in items:
                if not p['local_context_certified'] or str(depth) not in p['states']:continue
                pk=physical(depth,p['states'][str(depth)]);members=[m for m in byphysical.get(pk,[]) if m[3]]
                if members:
                    require(all(m[2]==p['identity'] for m in members),'Matched through-stop identity')
                    target=physical(depth+1,p['states'][str(depth+1)]);matched_source.add(pk);matched_target.add(target)
                    links.append(dict(target_cohort=key,target_id=p['id'],source_physical=list(pk),source_entries=[list(m[:2]) for m in members]))
        transitions.append(dict(source_depth=depth,target_depth=depth+1,source_distinct_physical=sum(k[0]==depth for k in byphysical),
            target_distinct_physical=sum(k[0]==depth+1 for k in byphysical),matched_source_physical=len(matched_source),matched_target_physical=len(matched_target),links=links,
            observed_sampled_copy_links=bool(links),link_record_unit='target-cohort-entry'))
    controls=[]
    for key,rs in rows.items():
        depth=int(key.split(':')[-1]);v=views[key];t=cohorts[key]['table']
        for destination in range(depth+1,25):
            if not all(p['local_context_certified'] for p in proofs[key]):
                controls.append(dict(cohort=key,destination=destination,status='not-certified-internal-context'));continue
            images=[]
            for choices in product((1,2),repeat=destination-depth):
                offset=sum(0 if choice==1 else lengths[str(d)]+2 for d,choice in zip(range(depth+1,destination+1),choices))
                images.append(dict(copies=list(choices),offset=offset,groups=[dict(id=r['id'],source=[r['source']['start']+offset,r['source']['stop']+offset],parent=[r['context']['stop_parent']['start']+offset,r['context']['stop_parent']['stop']+offset]) for r in rs]))
            k=len(images);scaled=[[k*n for n in row] for row in t];require(bins(v,scaled)==[k*k*n for n in bins(v,t)],'Copy union bin scaling')
            controls.append(dict(cohort=key,destination=destination,status='exact-copy-control',images=images,multiplicity=k,table_per_image=t,union_table=scaled,
                bin_multiplier=k*k,score_and_support_preserved=True,independent_replicas=False,transformed_H_branch_measured=False))
    return dict(cohorts=cohorts,proofs=proofs,transitions=transitions,copy_controls=controls,
        cohort_entries=sum(len(v) for v in rows.values()),distinct_physical_sites=len(byphysical),certified_anchor_classes=len(byanchor),
        physical_multiplicities=[dict(key=list(k),members=[list(x[:2]) for x in v]) for k,v in sorted(byphysical.items())],
        anchor_multiplicities=[dict(key=list(k),kind='B22-derived-prefix' if k[0]==21 else f'B{k[0]}-source',members=[list(x[:2]) for x in v]) for k,v in sorted(byanchor.items())],
        historical_independence_claim=False,new_H_calls=0,new_payload_queries=0)
