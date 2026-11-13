"""B6cx A: bounded directed table search, followed by an exact physical recount."""
from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import lcm
import random,re,time
from . import structural_equivalence as quotient

require,Limit=quotient.require,quotient.Limit


def prepare(cell,certificate):
    groups=[g['members'] for g in certificate['classes']];contents=certificate['contents']
    original=quotient.project(cell['words'],groups,contents)
    require(original==certificate['original_table'] and quotient.evaluate(certificate['polynomials'],original)==cell['expected'],'Bound original table and bins')
    require(set(sum(groups,[]))==set(cell['donors']) and len(sum(groups,[]))==len(cell['donors']),'Partition of donor slots')
    p=dict(inventory_ids=cell['inventory_ids'],polynomials=certificate['polynomials'],original_table=original,
        row_margins=list(map(len,groups)),column_margins=[sum(cell['words'][i]==w for i in cell['donors']) for w in contents])
    valid_table(p,original);return p


def valid_table(problem,table):
    rows,columns=problem['row_margins'],problem['column_margins']
    require(len(table)==len(rows) and all(len(r)==len(columns) for r in table),'Full table dimensions')
    require(all(type(x) is int and x>=0 for r in table for x in r),'Nonnegative integer counts')
    require(list(map(sum,table))==rows and [sum(r[j] for r in table) for j in range(len(columns))]==columns,'Exact own margins')


def starts(problem,count=32,seed_base=2026110400):
    require(type(count) is int and count>0,'Positive prefix length');result=[]
    tokens=[k for k,n in enumerate(problem['column_margins']) for _ in range(n)]
    for j in range(count):
        if j==0:table=[r[:] for r in problem['original_table']]
        else:
            words=tokens[:];random.Random(seed_base+j).shuffle(words);table=[];offset=0
            for n in problem['row_margins']:
                table.append([words[offset:offset+n].count(k) for k in range(len(problem['column_margins']))]);offset+=n
        valid_table(problem,table);result.append(dict(index=j,seed=None if j==0 else seed_base+j,table=table))
    return result


def neighbours(table):
    for g,h in combinations(range(len(table)),2):
        for c,d in combinations(range(len(table[0])),2):
            for sign in (1,-1):
                cells=((g,c,sign),(h,d,sign),(g,d,-sign),(h,c,-sign))
                if any(table[a][b]+v<0 for a,b,v in cells):continue
                other=[r[:] for r in table]
                for a,b,v in cells:other[a][b]+=v
                yield [g,h,c,d,sign],other


def measure(problem,table):
    bins=quotient.evaluate(problem['polynomials'],table)
    require(len(bins)==len(problem['inventory_ids'])>0 and all(type(x) is int and x>=0 for p in bins for x in p),'Exact nonnegative bins')
    lost=[i for i,p in zip(problem['inventory_ids'],bins) if sum(p)==0]
    partial=sum((F(p[1],sum(p)) for p in bins if sum(p)),F())/len(bins)
    return dict(table=[r[:] for r in table],bins=bins,lost_support_inventory_ids=lost,partial_score=str(partial),score=None if lost else str(partial))


def search(problem,initials,target,guard=lambda:None,notify=lambda n:None,max_moves=128,evaluation_limit=250000,seconds=600):
    target=F(target);require(0<=target<=1,'Target in [0,1]')
    require(type(max_moves) is int and max_moves>=0 and type(evaluation_limit) is int and evaluation_limit>=0 and seconds>=0,'Bounded search limits')
    require([s['index'] for s in initials]==list(range(len(initials))) and initials,'Ordered nonempty start prefix')
    for s in initials:valid_table(problem,s['table'])
    start=time.monotonic();evaluations=0;records=[];best_supported=None;found=None;stop_reason='prefix-exhausted';active=None
    class LocalLimit(Exception):pass
    def assess(table):
        nonlocal evaluations,best_supported
        if evaluations>=evaluation_limit:raise LocalLimit('evaluation-limit')
        if time.monotonic()-start>=seconds:raise LocalLimit('producer-time-limit')
        if evaluations%64==0:guard()
        value=measure(problem,table);evaluations+=1;notify(evaluations)
        if value['score'] is not None and (best_supported is None or F(value['score'])<F(best_supported['score'])):best_supported=value
        return value
    def key(v):return len(v['lost_support_inventory_ids']),F(v['partial_score'])
    def success(v):return v['score'] is not None and F(v['score'])<=target
    try:
        for s in initials:
            active=dict(index=s['index'],seed=s['seed'],initial=None,accepted=[],reason='pending');records.append(active)
            current=assess(s['table']);active['initial']=current
            if success(current):found=current;active['reason']='candidate-at-start';stop_reason='candidate';break
            for _ in range(max_moves):
                best=None;best_move=None
                for move,table in neighbours(current['table']):
                    value=assess(table)
                    if success(value):
                        found=value;active['accepted'].append(dict(move=move,state=value));active['reason']='candidate-after-move';stop_reason='candidate';break
                    if key(value)<key(current) and (best is None or key(value)<key(best)):best=value;best_move=move
                if found is not None:break
                if best is None:active['reason']='local-minimum';break
                current=best;active['accepted'].append(dict(move=best_move,state=current))
            else:active['reason']='move-limit'
            if found is not None:break
    except LocalLimit as e:
        stop_reason=str(e)
        if active is not None:active['reason']=stop_reason
    return dict(status='candidate' if found is not None else 'inconclusive',stop_reason=stop_reason,target=str(target),candidate=found,best_supported=best_supported,
        starts=records,unvisited_start_indices=[s['index'] for s in initials[len(records):]],
        work=dict(evaluations=evaluations,starts_entered=len(records),accepted_moves=sum(len(r['accepted']) for r in records),seconds=time.monotonic()-start),
        global_optimum_proved=False,negative_proof=False,uniform_sampling=False)


# Physical B6cv checker snapshot with all inventory denominators released.
def verify_assignment(cell,assignment):
    rows=cell['rows'];original=[r['word'] for r in rows];D=set(cell['donors'])
    require(len(assignment)==len(rows) and all(assignment[i]==original[i] for i in range(len(rows)) if i not in D),'Full physical domain, fixed nondonors')
    require(Counter(assignment[i] for i in D)==Counter(original[i] for i in D),'Exact literal multiplicities');weights={}
    for word in set(original+assignment):
        m=re.fullmatch(r'\(([01]*)\(([01]+)\)([01]*)\)',word);require(m is not None,'Same local tree');a,b,c=m.groups();require('0' in b,'Zero child/root');weights[word]=len(a)+len(c)+1
    require(all(weights[r['word']]==r['features']['W'] for r in rows),'Literal source weights')
    moves=[dict(id=r['id'],slot=i,before=original[i],after=assignment[i]) for i,r in enumerate(rows) if original[i]!=assignment[i]]
    for a,b in combinations([r['slot'] for r in moves],2):require(max(rows[a]['source']['start'],rows[b]['source']['start'])>=min(rows[a]['source']['stop'],rows[b]['source']['stop']),'Disjoint changed targets')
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
    lost=[i for i,p in zip(cell['inventory_ids'],after) if sum(p)==0];require(not lost,'Full support for every candidate')
    cross=[sum(a)*b[1]-a[1]*sum(b) for a,b in zip(before,after)]
    missing=sorted(used-cell['certified'])
    return dict(status='candidate-needs-certificates' if missing else 'verified-supported-assignment',before_bins=before,after_bins=after,
        before_totals=list(map(sum,before)),after_totals=list(map(sum,after)),cross_products=cross,
        changed_ratio_inventory_ids=[i for i,x in zip(cell['inventory_ids'],cross) if x],
        changed_total_inventory_ids=[i for i,a,b in zip(cell['inventory_ids'],before,after) if sum(a)!=sum(b)],
        lost_support_inventory_ids=lost,moves=moves,participants=sorted(used),additional_uncertified_ids=missing,
        all_denominators_released=True,checker='exact-physical-pair-recount',producer_reused=False)


def verify_candidate(cell,certificate,proposal,target):
    groups=[g['members'] for g in certificate['classes']];contents=certificate['contents'];table=proposal['table']
    require(len(table)==len(groups) and all(len(r)==len(contents) for r in table),'Full candidate dimensions')
    require(all(type(x) is int and x>=0 for r in table for x in r),'Integer candidate counts')
    require(list(map(sum,table))==list(map(len,groups)),'Own class capacities')
    require([sum(r[j] for r in table) for j in range(len(contents))]==[sum(cell['words'][i]==w for i in cell['donors']) for w in contents],'Own literal margins')
    assignment=quotient.lift(cell['words'],groups,contents,table);check=verify_assignment(cell,assignment);bins=check['after_bins']
    require(bins==proposal['bins']==quotient.evaluate(certificate['polynomials'],table),'Physical, proposal and polynomial bins')
    totals=list(map(sum,bins));common=lcm(*totals);numerator=sum(p[1]*(common//n) for p,n in zip(bins,totals));denominator=len(bins)*common
    target=F(target);require(numerator*target.denominator<=target.numerator*denominator,'Exact peak-erasure threshold')
    score=F(numerator,denominator);require(proposal['score']==proposal['partial_score']==str(score) and proposal['lost_support_inventory_ids']==[],'Exact supported proposal score')
    return dict(status='verified-peak-erasing-assignment' if not check['additional_uncertified_ids'] else 'candidate-needs-certificates',
        table=table,assignment=assignment,inventory_ids=cell['inventory_ids'],score=str(score),target=str(target),target_minus_score=str(target-score),
        certificate=check,threshold_checked_with_integer_cross_product=True,global_optimum_proved=False)
