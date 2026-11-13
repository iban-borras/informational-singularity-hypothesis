"""B6bq: saved B22 feasibility using ordered direct-gap vectors; no exchange."""
from collections import Counter,defaultdict
from . import historical_weight_pair as prior

require,Limit=prior.require,prior.Limit
pool,Context,compatible,prediction=prior.pool,prior.Context,prior.compatible,prior.prediction
joint=prior.joint


def gap(text,a,b,origin):
    block=text[a:b];require(set(block)<=set('01'),'Direct gap contains only bits')
    return dict(start=origin+a,stop=origin+b,bits=len(block),ones=block.count('1'),sha256=prior.digest(block))


def features(text,row,guard=lambda:None):
    tree=prior.local.forest(text,guard)
    require(0 in tree and tree[0]['stop']==len(text) and all(g['rank'] is not None for g in tree.values()),'One complete all-finite candidate')
    root=tree[0];children=[tree[k] for k in root['children']]
    require(root['rank']==row['rank'] and root['value']==row['value'] and len(text)==row['chars'] and
        text.count('0')+text.count('1')==row['bits'] and text.count('1')==row['ones'],'Candidate source descriptor')
    d=len(children);q=sum(g['value'] for g in children)
    if not d or q==d:return dict(eligible=False,reason='no-zero-child')
    cursor=1;gaps=[]
    for child in children:
        gaps.append(gap(text,cursor,child['start'],row['start']));cursor=child['stop']
    gaps.append(gap(text,cursor,len(text)-1,row['start']))
    c=prior.chains.census(tree);node=next(n for n in c['nodes'] if n['start']==0);path=next(p for p in c['paths'] if p['id']==node['chain'])
    return dict(eligible=True,rank=root['rank'],bottom=path['bottom_rank'],children=d,child_ones=q,
        W=root['W'],Z=root['Z'],value=root['value'],direct_bits=sum(x['bits'] for x in gaps),
        direct_ones=sum(x['ones'] for x in gaps),gaps=gaps,source_sha256=prior.digest(text))


def search(g,planning,total,guard=lambda:None,notify=lambda done:None,trial_cap=250000):
    candidates=pool(planning);literals=prior.prior.Literals(g,guard);context=Context(g,total,guard)
    records=[];banks=defaultdict(list);trials=Counter();reasons=Counter();pair=None;capped=False
    for i,row in enumerate(candidates):
        guard();text=literals.get(row);f=features(text,row,guard);record=dict(candidate_index=i,source=row,features=f)
        if not f['eligible']:reasons[f['reason']]+=1
        else:
            ctx=context.reach(row);record['context']=ctx
            if not ctx['eligible']:reasons[ctx['reason']]+=1
            else:
                key=tuple(f[k] for k in ('rank','bottom','children','child_ones'))+(ctx['termination'],)
                for old in banks[key]:
                    if trials[f['rank']]>=trial_cap:capped=True;break
                    trials[f['rank']]+=1
                    if compatible(old,record):
                        require(old['source']['stop']<=row['start'],'Same-rank disjoint groups in source order')
                        pair=dict(left=old,right=record,words=dict(left=literals.get(old['source']),right=text));break
                banks[key].append(record);reasons['eligible']+=1
        records.append(record);notify(i+1)
        if pair or capped:break
    return dict(status='prepared-not-executed' if pair else 'pair-trial-cap' if capped else 'bounded-no-witness',pair=pair,
        candidates=candidates,records=records,coverage=dict(total_saved_candidates=len(candidates),processed=len(records),
            remaining=len(candidates)-len(records),reasons=dict(reasons),trials_by_rank=dict(trials),
            complete_historical_census=False,global_nonexistence_claim=False),
        literal_search_bytes=literals.bytes,directed_queries=context.calls,unique_query_intervals=len(context.records),historical_swaps=0)


def certify(g,pair,total,guard=lambda:None):
    """Original-source ancestry plus independent literal P and all direct gap sites."""
    import hsi_v2_b_maximum_chains_readout as replay
    q=Context(g,total,guard);out={};literal_bytes=0;calls=0
    for role in ('left','right'):
        record=pair[role];row=record['source'];ctx=q.reach(row)
        require(ctx==record['context'] and ctx['eligible'],'Reproduced original global reach')
        p=ctx['stop_parent'];text=prior.prior.model_text(g,g.sub(g.root,p['start'],p['stop']),ceiling=1<<20);literal_bytes+=len(text)
        if literal_bytes>4<<20:raise Limit('Literal context certificate ceiling')
        profile,tree,c=replay.reconstruct(text,guard=guard);calls+=profile['probe'];offset=row['start']-p['start'];root=tree[offset]
        require(root['stop']==row['stop']-p['start'] and root['rank']==row['rank'],'Independent target inside exact stopping parent')
        node=next(n for n in c['nodes'] if n['start']==offset);path=next(v for v in c['paths'] if v['id']==node['chain'])
        children=[tree[k] for k in root['children']]
        starts=[offset+1]+[v['stop'] for v in children];ends=[v['start'] for v in children]+[root['stop']-1]
        gaps=[gap(text,a,b,p['start']) for a,b in zip(starts,ends)];blocks=[text[a:b] for a,b in zip(starts,ends)]
        word=text[offset:root['stop']]
        f=dict(eligible=True,rank=root['rank'],bottom=path['bottom_rank'],children=len(children),child_ones=sum(v['value'] for v in children),
            W=root['W'],Z=root['Z'],value=root['value'],direct_bits=sum(map(len,blocks)),direct_ones=sum(v.count('1') for v in blocks),
            gaps=gaps,source_sha256=prior.digest(word))
        require(word==pair['words'][role] and f==record['features'],'Every independent literal target and ordered gap feature')
        require(len(gaps)==len(children)+1 and root['value']==0 and len(children)>f['child_ones'] and
            node['remaining_edges']==ctx['reach'] and path['termination']==ctx['termination'],'Neutral child and independent full internal reach')
        out[role]=dict(features=f,reach=node['remaining_edges'],termination=path['termination'],context_sha256=prior.digest(text),context_chars=len(text),
            stop_parent=p,literal_profile=profile,blocks=blocks,word_sha256=prior.digest(word))
    require(compatible(pair['left'],pair['right']),'Exact matched class, different W and R')
    require(pair['left']['source']['stop']<=pair['right']['source']['start'],'Disjoint source groups')
    return dict(status='certified-feasible-not-executed',sides=out,source_interval_queries=[dict(start=a,stop=b,summary=s) for (a,b),s in sorted(q.records.items())],
        literal_context_bytes=literal_bytes,literal_P_calls=calls,all_matched_source_groups_finite=True,
        matching='same rank/bottom/stop/direct-child count and child-one sum; at least one zero child; different W and global R',
        policy='exchange ordered d+1 direct-bit gaps, including empty gaps; keep children in order',historical_swaps=0,global_P_calls=0,new_H_calls=0)
