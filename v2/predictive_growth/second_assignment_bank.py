"""B6cg A: second fixed selector and common support across both banks.

Bank and attempt checker retain the B6bz algorithms with only a new namespace
and candidate ID prefix; no frozen predecessor is modified.
"""
from collections import Counter
from copy import deepcopy
from itertools import combinations
from fractions import Fraction as F
import hashlib
from . import common_support_bank as support
from . import assignment_distribution_feasibility as feasibility
from . import assignment_distributions as distributions

study=support
require,Limit,DEPTHS=support.require,support.Limit,support.DEPTHS
selection,STRATA,ATTEMPTS=support.selection,support.STRATA,support.ATTEMPTS
ancestry=support.ancestry
NAMESPACE='B6cg-v1'


def draw(depth,stratum,attempt,count):
    require(count>0,'Nonempty ordinal stratum')
    return int.from_bytes(hashlib.sha256(f'{NAMESPACE}:{depth}:{stratum}:{attempt}'.encode('ascii')).digest(),'big')%count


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
                            item=dict(id=f'cg{depth}s{i:02d}a{attempt:02d}',quarter=i//8,stratum=i,attempt=attempt,ordinal=ordinal,
                                source=source,word=word,features=f,context=c,provenance=selection.provenance(source,c,n))
                            rows.append(item);r.update(reason='admitted',selected_id=item['id'])
                if len(g.nodes)>8000000:raise Limit('Bank query graph node ceiling')
            records.append(r);notify(i*ATTEMPTS+attempt+1,STRATA*ATTEMPTS)
    require(sum(s['local_compatible_occurrences'] for s in strata)==index.total,'Full spatial compatible index partition')
    return dict(depth=depth,rows=rows,records=records,strata=strata,coverage=dict(attempts=len(records),admitted=len(rows),
        reasons=dict(Counter(r['reason'] for r in records)),local_compatible_occurrences=index.total,
        full_eligible_census=False,random_population_sample=False),index_work=index.work,literal_search_bytes=literals.bytes,
        directed_queries=ctx.calls,source_interval_queries=[dict(start=a,stop=z,summary=s) for (a,z),s in sorted(ctx.records.items())])



def verify_bank(banks,matched,guard=lambda:None):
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
                h=int(hashlib.sha256(f'B6cg-v1:{d}:{i}:{attempt}'.encode('ascii')).hexdigest(),16)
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


def signature(matched,s):
    c=matched['catalog']
    return tuple(c['words'][i] for i in s['material_ids']),tuple(tuple(map(tuple,c['paths'][i])) for i in s['context_ids'])


def common_support(old,new):
    """Intersect literal inventories, never local catalog IDs or score signs."""
    left,right=deepcopy(old),deepcopy(new);coverage=[]
    require(len(old['blocks'])==len(new['blocks'])==12,'All quarter/provenance blocks')
    for i,(a,b) in enumerate(zip(old['blocks'],new['blocks'])):
        require((a['quarter'],a['region'])==(b['quarter'],b['region']),'Same block order')
        x={signature(old,s):j for j,s in enumerate(a['common_signatures'])}
        y={signature(new,s):j for j,s in enumerate(b['common_signatures'])}
        shared=sorted(x.keys()&y.keys());lost=sorted(x.keys()-y.keys());gained=sorted(y.keys()-x.keys())
        require(len(x)==len(a['common_signatures']) and len(y)==len(b['common_signatures']),'Unique literal signatures')
        left['blocks'][i]['common_signatures']=[a['common_signatures'][x[k]] for k in shared]
        right['blocks'][i]['common_signatures']=[b['common_signatures'][y[k]] for k in shared]
        coverage.append(dict(quarter=a['quarter']+1,region=a['region'],old=len(x),new=len(y),retained=len(shared),
            retained_old_indices=[x[k] for k in shared],retained_new_indices=[y[k] for k in shared],
            lost_old_indices=[x[k] for k in lost],gained_new_indices=[y[k] for k in gained]))
    return left,right,coverage


def physical_key(row):
    p=row['context']['stop_parent'];return row['source']['start'],row['source']['stop'],p['start'],p['stop']


def reusable(newbanks,certified):
    """Reuse only a certified identical physical target and full scientific row."""
    result={}
    for d in DEPTHS:
        old={physical_key(r):r for r in certified['by_depth'][d]['rows']};found={}
        require(len(old)==len(certified['by_depth'][d]['rows']),'Unique certified physical targets')
        for r in newbanks[d]['rows']:
            previous=old.get(physical_key(r))
            if previous is None:continue
            for key in ('word','features','context','provenance','ancestry','quarter'):
                require(r[key]==previous[key],'Reused complete scientific row: '+key)
            found[r['id']]=previous['id']
        result[d]=found
    return result


def subset_counts(full,coverage):
    out=deepcopy(full)
    for b,c in zip(out['blocks'],coverage):
        b['signatures']=[b['signatures'][i] for i in c['retained_old_indices']]
        for i,s in enumerate(b['signatures']):s['signature_index']=i
    out['common_signatures']=sum(len(b['signatures']) for b in out['blocks'])
    return out


def compare(old_full,old_counts,new_counts,coverage):
    old=distributions.summarize(old_counts);new=distributions.summarize(new_counts);blocks=[]
    def shape(b,mode):
        if b['status']!='complete':return None
        return distributions.trajectory([distributions.exact(b['by_depth'][d]['modes'][mode]['mean_q']) for d in DEPTHS])
    for i,c in enumerate(coverage):
        a,b=old['blocks'][i],new['blocks'][i];m=c['retained'];row=dict(coverage=c,status='complete' if m else 'empty-shared-support')
        row['shapes']={mode:dict(old_full=shape(old_full['blocks'][i],mode),old_retained=shape(a,mode),new_retained=shape(b,mode),
            retained_shape_matches=(shape(a,mode)==shape(b,mode)) if m else None,
            original_shape_matches=(shape(old_full['blocks'][i],mode)==shape(b,mode)) if m else None) for mode in distributions.MODES}
        comparisons={}
        if m:
            for d in DEPTHS:
                delta=[distributions.exact(y['by_depth'][d]['q'])-distributions.exact(x['by_depth'][d]['q'])
                    for x,y in zip(old_counts['blocks'][i]['signatures'],new_counts['blocks'][i]['signatures'])]
                require(len(delta)==m,'Shared support size')
                comparisons[d]=dict(increased=sum(x>0 for x in delta),unchanged=sum(x==0 for x in delta),decreased=sum(x<0 for x in delta),
                    delta_equal_mean=distributions.rational(sum(delta)/m),mean_conditional_tv=distributions.rational(sum(abs(x) for x in delta)/m))
        row['between_banks']=comparisons;blocks.append(row)
    return dict(old_retained_analysis=old,new_retained_analysis=new,blocks=blocks,
        support_totals={key:sum(c[key] for c in coverage) for key in ('old','new','retained')},
        old_lost=sum(len(c['lost_old_indices']) for c in coverage),new_only=sum(len(c['gained_new_indices']) for c in coverage),
        common_physical_weights='pooled over three depths separately within each bank; not fixed across banks',
        independent_samples=False,historical_p_values=False,global_cohort_compatibility=False)

