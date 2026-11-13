"""B6bz: separate pair enumeration and exact directed source/literal certificates."""
from collections import Counter
import hashlib
from itertools import combinations
from v2.predictive_growth import common_support_bank as study
from v2.predictive_growth.interiteration_lineages_binary import binary

require=study.require


def verify(banks,matched,guard=lambda:None):
    words=sorted({r['word'] for bank in banks.values() for r in bank['rows']})
    def context(r):return tuple((p['child']['rank'],p['parent']['rank'],p['other_max_rank'],p['unique']) for p in r['context']['path'])
    paths=sorted({context(r) for bank in banks.values() for r in bank['rows']})
    require(matched['catalog']==dict(words=words,paths=[[list(p) for p in path] for path in paths]),'Complete exact catalog')
    attempted=0
    for d,bank in banks.items():
        require(bank['depth']==int(d) and len(bank['strata'])==32 and len(bank['records'])==1024,'Fixed complete attempt bank')
        lookup={r['id']:r for r in bank['rows']};require(len(lookup)==len(bank['rows']),'Unique bank IDs');admitted=[]
        size=bank['strata'][-1]['stop']
        for i,s in enumerate(bank['strata']):
            require((s['stratum'],s['start'],s['stop'])==(i,i*size//32,(i+1)*size//32),'Fixed spatial partition')
            require(s['first_ordinal']==(bank['strata'][i-1]['stop_ordinal'] if i else 0),'Contiguous ordinal cover')
            seen=set();n=s['stop_ordinal']-s['first_ordinal'];require(n==s['local_compatible_occurrences'] and n>=0,'Ordinal stratum count')
            for attempt in range(32):
                r=bank['records'][32*i+attempt];attempted+=1
                require((r['stratum'],r['attempt'])==(i,attempt),'Attempt order')
                if not n:require(r['ordinal'] is None and r['reason']=='empty-stratum','Explicit empty stratum');continue
                h=int(hashlib.sha256(f'B6bz-v1:{d}:{i}:{attempt}'.encode('ascii')).hexdigest(),16)
                ordinal=s['first_ordinal']+h%n;require(r['ordinal']==ordinal,'Fixed namespace draw')
                if ordinal in seen:require(r['reason']=='duplicate-ordinal','Repeated ordinal rejected');continue
                seen.add(ordinal)
                c=r['context'];expected=c['reason']
                if c['eligible']:
                    p=c['stop_parent']
                    expected=('other-termination' if c['termination']!='subordinate' else 'parent-cap' if p['stop']-p['start']>65536 else
                        'parent-crosses-stratum' if not s['start']<=p['start']<p['stop']<=s['stop'] else 'admitted')
                require(r['reason']==expected,'All context admission decisions')
                if r['reason']=='admitted':
                    item=lookup[r['selected_id']];admitted.append(item['id']);p=item['context']['stop_parent'];f=item['features']
                    require(item['ordinal']==ordinal and item['stratum']==i and item['quarter']==i//8 and item['source']==r['source'] and item['context']==r['context'],'Selected attempt binding')
                    require(item['context']['eligible'] and item['context']['termination']=='subordinate' and s['start']<=p['start']<p['stop']<=s['stop'] and p['stop']-p['start']<=65536,'Admitted parent bounds')
                    require(tuple(f[k] for k in ('rank','bottom','children','child_ones','value'))==(2,1,1,0,0) and len(item['word'])<=8192,'Exact bank class')
        require(admitted==list(lookup) and bank['coverage']['admitted']==len(lookup) and bank['coverage']['attempts']==1024 and
            bank['coverage']['reasons']==dict(Counter(r['reason'] for r in bank['records'])),'All admissions and rejections accounted')
        require(bank['strata'][-1]['stop_ordinal']==bank['coverage']['local_compatible_occurrences'],'Full compatible count')
    enumerated=0;blocks=[];selected={d:[] for d in study.DEPTHS}
    for q in range(4):
        for region in study.REGIONS:
            tables={};coverage={}
            for d in study.DEPTHS:
                rows=sorted((r for r in banks[d]['rows'] if r['quarter']==q and r['provenance']['region']==region),key=lambda r:(r['source']['start'],r['source']['stop'],r['id']))
                table={};reasons=Counter()
                for a,b in combinations(rows,2):
                    enumerated+=1
                    if enumerated>400000:raise study.Limit('Independent pair ceiling')
                    if enumerated%256==0:guard()
                    x,y=a['context']['stop_parent'],b['context']['stop_parent']
                    if max(x['start'],y['start'])<min(x['stop'],y['stop']):reasons['overlapping-parents']+=1;continue
                    if a['features']['W']==b['features']['W']:reasons['equal-W']+=1;continue
                    if a['context']['reach']==b['context']['reach']:reasons['equal-R']+=1;continue
                    sig=tuple(sorted((a['word'],b['word']))),tuple(sorted((context(a),context(b))))
                    table.setdefault(sig,[]).append([a['id'],b['id']]);reasons['admitted-pair']+=1
                tables[d]=table;coverage[d]=dict(candidates=len(rows),distinct_signatures=len(table),reasons=dict(reasons))
            common=sorted(k for k in tables['22'] if k in tables['23'] and k in tables['24']);entries=[]
            for mats,ctxs in common:entries.append(dict(material_ids=[words.index(w) for w in mats],context_ids=[paths.index(p) for p in ctxs],
                physical_pair_counts={d:len(tables[d][mats,ctxs]) for d in study.DEPTHS}))
            reps={d:tables[d][common[0]][0] if common else [] for d in study.DEPTHS}
            for d in study.DEPTHS:
                lookup={r['id']:r for r in banks[d]['rows']};selected[d].extend(lookup[i] for i in reps[d])
            blocks.append(dict(quarter=q,region=region,coverage=coverage,common_signatures=entries,representatives=reps))
    positive=sum(bool(b['common_signatures']) for b in blocks)
    require(matched['blocks']==blocks and matched['selected']==selected and matched['examined_pairs']==enumerated and matched['informative_blocks']==positive,'Independent complete pair matching')
    require(matched['status']==('feasible-pair-support' if positive else 'bounded-no-pair-support') and matched['association_scores_computed'] is False,'Feasibility only')
    return dict(status='completed',verdict='verified-common-pair-search',attempts_checked=attempted,independently_enumerated_pairs=enumerated,informative_blocks=positive,
        selector_independently_reimplemented=False,negative_claim_scope='only the fixed bank and pairs; not larger subsets or full sources')


def certify(b,raw,rows,census,lengths,depth):
    if not rows:return dict(status='completed',verdict='empty-witness-set',certified_ids=[],literal_P_calls=0,literal_context_bytes=0,checked_source_queries=0)
    s=study.selection;require(len(rows)<=24,'Bounded witnesses')
    b.begin(f'B{depth} independent exact source reader',None);arena=s.exact.Arena(b.guard);records,ids,root=binary(raw,arena,128<<20);word=ids[root];del records,ids
    g=s.cohort.codec.decode(raw,128<<20,b.guard);b.begin(f'B{depth} complete-parent literal P certificates',len(rows))
    cert=s.cohort.certify(g,rows,census['T'],b.guard);b.save('literal_certificates.json',cert)
    import hsi_v2_b_maximum_chains_readout as replay
    extra_calls=0;paths=[]
    for i,r in enumerate(rows,1):
        b.guard();p=r['context']['stop_parent'];text=s.cohort.vectors.prior.prior.model_text(g,g.sub(g.root,p['start'],p['stop']),ceiling=65536)
        profile,tree,_=replay.reconstruct(text,guard=b.guard);extra_calls+=profile['probe'];parent_of={v:k for k,n in tree.items() for v in n['children']}
        offset=r['source']['start']-p['start'];trace=[]
        while offset in parent_of:
            at=parent_of[offset];parent=tree[at];child=tree[offset];rival=max((tree[k]['rank'] for k in parent['children'] if k!=offset),default=0)
            unique=child['rank']>rival;trace.append((child['rank'],parent['rank'],rival,unique));offset=at
            if not unique:break
        require(tuple(trace)==study.path(r),'Independent complete literal rank path')
        require(study.ancestry(r,int(depth),lengths)==r['ancestry'] and s.provenance(r['source'],r['context'],lengths[depth])==r['provenance'],'Directed copy ancestry')
        literal=arena.join([arena.add(1 if c=='(' else 2) if c in '()' else arena.add(3,(1,int(c))) for c in r['word']])
        arena.equal(arena.sub(word,r['source']['start'],r['source']['stop']),literal)
        paths.append(dict(id=r['id'],path=[list(v) for v in trace],ancestry=r['ancestry']));b.progress(i,len(rows))
    b.save('path_certificates.json',paths);queries=cert['source_interval_queries'];b.begin(f'B{depth} independent source interval summaries',len(queries))
    for i,q in enumerate(queries,1):
        values=arena.sums[arena.sub(word,q['start'],q['stop'])]
        require(all(q['summary'][name]==values[k] for k,name in enumerate(s.exact.FIELDS)),'Independent exact directed source interval')
        b.guard();b.progress(i,len(queries))
    return dict(status='completed',verdict='all-directed-witnesses-certified',certified_ids=[r['id'] for r in rows],literal_P_calls=cert['literal_P_calls']+extra_calls,
        literal_context_bytes=cert['literal_context_bytes'],literal_replays_per_parent=2,checked_source_queries=len(queries),arena_nodes=len(arena.nodes),
        whole_copy_certificates='reused unchanged from prior package; no full copy replay in this stage')
