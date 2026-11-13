"""B6cy: fixed-attempt physical permutations, support loss and descriptive ranks."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import lcm
import random,re
from . import peak_erasure_feasibility as previous

require,Limit,quotient=previous.require,previous.Limit,previous.quotient


def summarize(records,ids,original,target):
    require(records and ids,'Nonempty fixed attempt/inventory domains')
    original,target=F(original),F(target);n=len(records);m=len(ids)
    good=[r for r in records if not r['lost_support_inventory_ids']];k=len(good)
    values=sorted(F(r['score']) for r in good);hist=Counter(values);patterns=Counter(tuple(r['lost_support_inventory_ids']) for r in records)
    assignments=lambda rr:len({tuple(r['donor_content_indices']) for r in rr})
    tables=lambda rr:len({tuple(sum(r['table'],[])) for r in rr})
    below=sum(v<original for v in values);equal=sum(v==original for v in values);above=k-below-equal;erased=sum(v<=target for v in values)
    return dict(attempts=n,full_support=k,full_support_fraction=str(F(k,n)),support_loss=n-k,
        loss_count_histogram=[sum(len(r['lost_support_inventory_ids'])==i for r in records) for i in range(m+1)],
        loss_by_inventory=[dict(inventory_id=i,count=sum(i in r['lost_support_inventory_ids'] for r in records)) for i in ids],
        loss_patterns=[dict(inventory_ids=list(p),count=c) for p,c in sorted(patterns.items())],
        distinct_physical_assignments=assignments(records),distinct_tables=tables(records),supported_distinct_physical_assignments=assignments(good),supported_distinct_tables=tables(good),
        conditional=dict(score_distribution=[dict(score=str(v),count=hist[v]) for v in sorted(hist)],minimum=str(values[0]) if k else None,maximum=str(values[-1]) if k else None,
            mean=str(sum(values,F())/k) if k else None,quartiles=[str(values[(a*k+b-1)//b-1]) for a,b in ((1,4),(1,2),(3,4))] if k else None,
            original_comparison=dict(below=below,equal=equal,above=above,empirical_percentile_interval=[str(F(below,k)),str(F(below+equal,k))] if k else None),
            at_or_below_b24=erased,at_or_below_b24_fraction=str(F(erased,k)) if k else None))


def build(cell,certificate,count,seed,original,target,guard=lambda:None,notify=lambda a,b:None):
    require(type(count) is int and count>0 and type(seed) is int,'Fixed count and seed')
    groups=[g['members'] for g in certificate['classes']];contents=certificate['contents'];donors=cell['donors']
    base=[contents.index(cell['words'][i]) for i in donors];rng=random.Random(seed);records=[]
    problem=previous.prepare(cell,certificate)
    for index in range(count):
        guard();labels=base[:];rng.shuffle(labels);words=cell['words'][:]
        for i,k in zip(donors,labels):words[i]=contents[k]
        table=quotient.project(words,groups,contents);previous.valid_table(problem,table);bins=quotient.evaluate(certificate['polynomials'],table)
        lost=[i for i,p in zip(cell['inventory_ids'],bins) if sum(p)==0]
        score=None if lost else str(sum((F(p[1],sum(p)) for p in bins),F())/len(bins))
        records.append(dict(index=index,donor_content_indices=labels,table=table,bins=bins,lost_support_inventory_ids=lost,score=score));notify(index+1,count)
    return dict(status='completed',seed=seed,planned_attempts=count,inventory_ids=cell['inventory_ids'],donor_ids=[cell['rows'][i]['id'] for i in donors],
        original_score=str(F(original)),b24_threshold=str(F(target)),original_inserted=False,top_up=False,directed=False,
        records=records,summary=summarize(records,cell['inventory_ids'],original,target))


# B6cx physical recount snapshot; support loss is now an outcome, not an error.
def physical_recount(cell,assignment):
    rows=cell['rows'];original=[r['word'] for r in rows];D=set(cell['donors'])
    require(len(assignment)==len(rows) and all(assignment[i]==original[i] for i in range(len(rows)) if i not in D),'Full physical domain, fixed nondonors')
    require(Counter(assignment[i] for i in D)==Counter(original[i] for i in D),'Exact literal multiplicities');weights={}
    for word in set(original+assignment):
        m=re.fullmatch(r'\(([01]*)\(([01]+)\)([01]*)\)',word);require(m is not None,'Same local tree');a,b,c=m.groups();require('0' in b,'Zero child/root');weights[word]=len(a)+len(c)+1
    require(all(weights[r['word']]==r['features']['W'] for r in rows),'Literal source weights')
    moved=[i for i in range(len(rows)) if original[i]!=assignment[i]]
    for a,b in combinations(moved,2):require(max(rows[a]['source']['start'],rows[b]['source']['start'])>=min(rows[a]['source']['stop'],rows[b]['source']['stop']),'Disjoint changed targets')
    def count(words):
        bins=[[0,0] for _ in cell['signatures']];used=set()
        for u,v in combinations(range(len(rows)),2):
            a,b=rows[u]['context']['stop_parent'],rows[v]['context']['stop_parent']
            if max(a['start'],b['start'])<min(a['stop'],b['stop']):continue
            paths=tuple(sorted(tuple((x['child']['rank'],x['parent']['rank'],x['other_max_rank'],x['unique']) for x in rows[i]['context']['path']) for i in (u,v)))
            pair=(tuple(sorted((words[u],words[v]))),paths)
            if pair not in cell['signatures']:continue
            i=cell['signatures'].index(pair);sign=(weights[words[u]]-weights[words[v]])*(rows[u]['context']['reach']-rows[v]['context']['reach']);require(sign!=0,'Informative pair')
            bins[i][int(sign>0)]+=1;used.update((rows[u]['id'],rows[v]['id']))
        return bins,used
    before,_=count(original);after,used=count(assignment);require(before==cell['expected'],'Saved original bins')
    return dict(bins=after,lost_support_inventory_ids=[i for i,p in zip(cell['inventory_ids'],after) if not sum(p)],
        participants=len(used),additional_uncertified_ids=sorted(used-cell['certified']),changed_slots=len(moved))


def verify(cell,certificate,result,count,seed,original,target,guard=lambda:None,notify=lambda a,b:None):
    """Physical bins and integer sums; never calls build, summarize or evaluate."""
    ids=cell['inventory_ids'];m=len(ids);original=F(original);target=F(target)
    require(result['status']=='completed' and result['seed']==seed and result['planned_attempts']==count and len(result['records'])==count,'Complete fixed attempt domain')
    require(result['inventory_ids']==ids and result['donor_ids']==[cell['rows'][i]['id'] for i in cell['donors']],'Bound inventories and physical donor order')
    require(result['original_score']==str(original) and result['b24_threshold']==str(target) and all(result[k] is False for k in ('original_inserted','top_up','directed')),'Fixed references and unguided policy')
    baseline=sum((F(p[1],sum(p)) for p in cell['expected']),F())/m;require(original==baseline,'Exact original baseline')
    contents=certificate['contents'];groups=[g['members'] for g in certificate['classes']];donors=cell['donors']
    labels0=[contents.index(cell['words'][i]) for i in donors];rng=random.Random(seed);values=[];losses=Counter();patterns=Counter();lengths=Counter();receipts=[];missing=set()
    all_assign=set();all_tables=set();good_assign=set();good_tables=set();below=equal=above=erased=0
    for j,r in enumerate(result['records']):
        guard();labels=r['donor_content_indices'];require(r['index']==j and len(labels)==len(donors) and all(type(k) is int and 0<=k<len(contents) for k in labels),'Ordered complete literal recipe')
        require(Counter(labels)==Counter(labels0),'Original physical literal multiplicities')
        expected_labels=labels0[:];rng.shuffle(expected_labels);require(labels==expected_labels,'Exact prefixed fresh-copy random recipe')
        words=cell['words'][:]
        for slot,k in zip(donors,labels):words[slot]=contents[k]
        table=[[sum(words[i]==w for i in group) for w in contents] for group in groups]
        require(table==r['table'],'Direct projection of the actual physical assignment')
        check=physical_recount(cell,words);bins=check['bins'];lost=check['lost_support_inventory_ids']
        require(bins==r['bins'] and lost==r['lost_support_inventory_ids'],'All forty physical bins and lost inventories')
        patterns[tuple(lost)]+=1;lengths[len(lost)]+=1;losses.update(lost);a=tuple(labels);t=tuple(x for row in table for x in row);all_assign.add(a);all_tables.add(t)
        if lost:require(r['score'] is None,'Undefined full score with any support loss')
        else:
            n=list(map(sum,bins));den=m*lcm(*n);num=sum(p[1]*(den//m//v) for p,v in zip(bins,n));value=F(num,den)
            require(r['score']==str(value),'Exact physical score');values.append(value);good_assign.add(a);good_tables.add(t)
            cross=num*original.denominator-original.numerator*den;below+=cross<0;equal+=cross==0;above+=cross>0
            erased+=num*target.denominator<=target.numerator*den
        missing.update(check['additional_uncertified_ids']);receipts.append(dict(index=j,participants=check['participants'],changed_slots=check['changed_slots'],additional_uncertified_ids=check['additional_uncertified_ids']));notify(j+1,count)
    k=len(values);ordered=sorted(values);hist=Counter(ordered);common=lcm(*(v.denominator for v in values)) if k else 1
    mean=F(sum(v.numerator*(common//v.denominator) for v in values),common*k) if k else None
    expected=dict(attempts=count,full_support=k,full_support_fraction=str(F(k,count)),support_loss=count-k,
        loss_count_histogram=[lengths[i] for i in range(m+1)],loss_by_inventory=[dict(inventory_id=i,count=losses[i]) for i in ids],
        loss_patterns=[dict(inventory_ids=list(p),count=n) for p,n in sorted(patterns.items())],
        distinct_physical_assignments=len(all_assign),distinct_tables=len(all_tables),supported_distinct_physical_assignments=len(good_assign),supported_distinct_tables=len(good_tables),
        conditional=dict(score_distribution=[dict(score=str(v),count=n) for v,n in sorted(hist.items())],minimum=str(ordered[0]) if k else None,maximum=str(ordered[-1]) if k else None,
            mean=str(mean) if k else None,quartiles=[str(ordered[(k+3)//4-1]),str(ordered[(k+1)//2-1]),str(ordered[(3*k+3)//4-1])] if k else None,
            original_comparison=dict(below=below,equal=equal,above=above,empirical_percentile_interval=[str(F(below,k)),str(F(below+equal,k))] if k else None),
            at_or_below_b24=erased,at_or_below_b24_fraction=str(F(erased,k)) if k else None))
    require(result['summary']==expected,'Complete independently recomputed summary, repetitions retained')
    return dict(verdict='verified-undirected-redistributions' if not missing else 'pilot-needs-certificates',attempts_checked=count,full_support=k,
        bins_checked=count*m*2,additional_uncertified_ids=sorted(missing),physical_receipts=receipts,producer_reused=False,global_source_recertified=False)
