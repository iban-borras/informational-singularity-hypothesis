"""B6bz A: bounded candidate bank; separate pair margins, no association score."""
from collections import Counter
import hashlib
from itertools import combinations
from . import historical_cohort_feasibility as selection

require,Limit=selection.require,selection.Limit
DEPTHS=('22','23','24')
REGIONS=('copy1','copy2','outside-two-direct-copies')
STRATA=ATTEMPTS=32


def draw(depth,stratum,attempt,count):
    require(count>0,'Nonempty ordinal stratum')
    return int.from_bytes(hashlib.sha256(f'B6bz-v1:{depth}:{stratum}:{attempt}'.encode('ascii')).digest(),'big')%count


def path(row):
    return tuple((s['child']['rank'],s['parent']['rank'],s['other_max_rank'],s['unique']) for s in row['context']['path'])


def bank(g,index,total,n,depth,guard=lambda:None,notify=lambda a,b:None):
    literals=selection.coordinates.Literals(g,guard);ctx=selection.cohort.vectors.Context(g,total,guard)
    strata=[];rows=[];records=[]
    for i in range(STRATA):
        a,z=i*index.length//STRATA,(i+1)*index.length//STRATA
        lo,hi=index.before(a),index.before(z);count=hi-lo;seen=set()
        strata.append(dict(stratum=i,start=a,stop=z,first_ordinal=lo,stop_ordinal=hi,local_compatible_occurrences=count))
        for attempt in range(ATTEMPTS):
            guard();r=dict(stratum=i,attempt=attempt,ordinal=None,reason='empty-stratum')
            if count:
                ordinal=lo+draw(depth,i,attempt,count);r['ordinal']=ordinal
                if ordinal in seen:r['reason']='duplicate-ordinal'
                else:
                    seen.add(ordinal);source=index.at(ordinal);c=ctx.reach(source);r.update(source=source,context=c,reason=c['reason'])
                    if c['eligible']:
                        p=c['stop_parent']
                        if c['termination']!='subordinate':r['reason']='other-termination'
                        elif p['stop']-p['start']>selection.PARENT_CAP:r['reason']='parent-cap'
                        elif not a<=p['start']<p['stop']<=z:r['reason']='parent-crosses-stratum'
                        else:
                            word=literals.get(source);f=selection.cohort.vectors.features(word,source,guard)
                            require(f['eligible'] and tuple(f[k] for k in ('rank','bottom','children','child_ones','value'))==(2,1,1,0,0),'Exact compatibility class')
                            item=dict(id=f'b{depth}s{i:02d}a{attempt:02d}',quarter=i//8,stratum=i,attempt=attempt,ordinal=ordinal,
                                source=source,word=word,features=f,context=c,provenance=selection.provenance(source,c,n))
                            rows.append(item);r.update(reason='admitted',selected_id=item['id'])
                if len(g.nodes)>8000000:raise Limit('Bank query graph node ceiling')
            records.append(r);notify(i*ATTEMPTS+attempt+1,STRATA*ATTEMPTS)
    require(sum(s['local_compatible_occurrences'] for s in strata)==index.total,'Full spatial compatible index partition')
    return dict(depth=depth,rows=rows,records=records,strata=strata,coverage=dict(attempts=len(records),admitted=len(rows),
        reasons=dict(Counter(r['reason'] for r in records)),local_compatible_occurrences=index.total,
        full_eligible_census=False,random_population_sample=False),index_work=index.work,literal_search_bytes=literals.bytes,
        directed_queries=ctx.calls,source_interval_queries=[dict(start=a,stop=z,summary=s) for (a,z),s in sorted(ctx.records.items())])


def disjoint(a,b):
    x,y=a['context']['stop_parent'],b['context']['stop_parent']
    return x['stop']<=y['start'] or y['stop']<=x['start']


def site_key(row):return row['source']['start'],row['source']['stop'],row['id']


def ancestry(row,depth,lengths):
    """Only fully contained stopping parents follow certified direct copies."""
    a,z=row['source']['start'],row['source']['stop'];p=row['context']['stop_parent'];x,y=p['start'],p['stop'];route=[]
    while depth>=22:
        n=lengths[str(depth)];offset=next((o for o in (0,n+2) if o<=x<y<=o+n),None)
        if offset is None:break
        route.append(dict(depth=depth,copy=1 if offset==0 else 2));a-=offset;z-=offset;x-=offset;y-=offset;depth-=1
    return dict(anchor_depth=depth,target=[a,z],parent=[x,y],route=route,unresolved_beyond_anchor=True)


def match(banks,guard=lambda:None,notify=lambda a,b:None,pair_limit=400000):
    words=sorted({r['word'] for rows in banks.values() for r in rows});paths=sorted({path(r) for rows in banks.values() for r in rows})
    wi={w:i for i,w in enumerate(words)};pi={p:i for i,p in enumerate(paths)};blocks=[];work=0;selected={d:[] for d in DEPTHS}
    for quarter in range(4):
        for region in REGIONS:
            pools={d:sorted((r for r in banks[d] if r['quarter']==quarter and r['provenance']['region']==region),key=site_key) for d in DEPTHS}
            tables={};counts={}
            for d,rows in pools.items():
                table={};reasons=Counter()
                for a,b in combinations(rows,2):
                    work+=1
                    if work>pair_limit:raise Limit('Pair work ceiling')
                    if work%256==0:guard()
                    if not disjoint(a,b):reasons['overlapping-parents']+=1;continue
                    if a['features']['W']==b['features']['W']:reasons['equal-W']+=1;continue
                    if a['context']['reach']==b['context']['reach']:reasons['equal-R']+=1;continue
                    sig=tuple(sorted((wi[a['word']],wi[b['word']]))),tuple(sorted((pi[path(a)],pi[path(b)])))
                    if sig not in table:table[sig]=dict(count=0,ids=[a['id'],b['id']])
                    table[sig]['count']+=1;reasons['admitted-pair']+=1
                tables[d]=table;counts[d]=dict(candidates=len(rows),distinct_signatures=len(table),reasons=dict(reasons))
            common=sorted(set.intersection(*(set(tables[d]) for d in DEPTHS)))
            rows=[]
            for sig in common:rows.append(dict(material_ids=list(sig[0]),context_ids=list(sig[1]),physical_pair_counts={d:tables[d][sig]['count'] for d in DEPTHS}))
            representatives={d:tables[d][common[0]]['ids'] if common else [] for d in DEPTHS}
            if common:
                for d in DEPTHS:
                    lookup={r['id']:r for r in pools[d]};selected[d].extend(lookup[i] for i in representatives[d])
            blocks.append(dict(quarter=quarter,region=region,coverage=counts,common_signatures=rows,representatives=representatives))
            notify(len(blocks),12)
    return dict(status='feasible-pair-support' if any(selected.values()) else 'bounded-no-pair-support',
        catalog=dict(words=words,paths=[[list(s) for s in p] for p in paths]),blocks=blocks,selected=selected,examined_pairs=work,
        informative_blocks=sum(bool(b['common_signatures']) for b in blocks),association_scores_computed=False,
        full_eligible_census=False,larger_subsets_searched=False,independence_claim=False)
