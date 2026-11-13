"""B6bp A: bounded saved-pool feasibility for an exact direct-bit-block exchange."""
from collections import Counter,defaultdict
from dataclasses import asdict
from fractions import Fraction
import hashlib

from . import profile_intensity as local, maximum_chains as chains
from . import matched_global_pair as prior, joint_chain_weights as joint

require,Limit=prior.require,prior.Limit
RANKS=(2,3,4,5)
FIELDS=('node','start','stop','chars','bits','ones','rank','value','ancestors','boundary')


def digest(text):return hashlib.sha256(text.encode('ascii')).hexdigest().upper()
def rational(x):return joint.ratio(x.numerator,x.denominator)


def pool(planning):
    rows={}
    for roles in planning['representative_pools'].values():
        for candidates in roles.values():
            for old in candidates:
                if old['rank'] not in RANKS:continue
                row={k:old[k] for k in FIELDS};key=row['rank'],row['start']
                if key in rows:require(rows[key]==row,'Consistent duplicate candidate descriptor')
                rows[key]=row
    return [rows[k] for k in sorted(rows)]


def features(text,row,guard=lambda:None):
    tree=local.forest(text,guard)
    require(0 in tree and tree[0]['stop']==len(text) and all(g['rank'] is not None for g in tree.values()),'One complete all-finite candidate')
    root=tree[0];children=[tree[k] for k in root['children']]
    require(root['rank']==row['rank'] and root['value']==row['value'] and len(text)==row['chars'] and
        text.count('0')+text.count('1')==row['bits'] and text.count('1')==row['ones'],'Candidate source descriptor')
    cursor=1;runs=[]
    for child in children:
        if cursor<child['start']:runs.append((cursor,child['start']))
        cursor=child['stop']
    if cursor<len(text)-1:runs.append((cursor,len(text)-1))
    if len(runs)>1:return dict(eligible=False,reason='multiple-direct-runs')
    d=len(children);q=sum(g['value'] for g in children)
    if not d or q==d:return dict(eligible=False,reason='no-zero-child')
    left,right=runs[0] if runs else (1,1);block=text[left:right]
    require(set(block)<=set('01'),'Pure direct bit block')
    c=chains.census(tree);node=next(n for n in c['nodes'] if n['start']==0);path=next(p for p in c['paths'] if p['id']==node['chain'])
    return dict(eligible=True,rank=root['rank'],bottom=path['bottom_rank'],children=d,child_ones=q,
        W=root['W'],Z=root['Z'],value=root['value'],direct_bits=len(block),direct_ones=block.count('1'),
        block_start=row['start']+left,block_stop=row['start']+right,block_sha256=digest(block),source_sha256=digest(text))


class Context:
    def __init__(self,g,total,guard=lambda:None,query_cap=250000):
        self.g=g;self.guard=guard;self.cap=query_cap;self.records={};self.calls=0
        s=g.summaries[g.root]
        require(total==(s.chars-s.bits-s.delta+2*s.low)//2,'Prior complete census: every matched source group finite')

    def summary(self,a,b):
        self.calls+=1
        if self.calls>self.cap:raise Limit('Directed query ceiling')
        self.guard();require(0<=a<=b<=self.g.summaries[self.g.root].chars,'Query inside original source')
        s=self.g.summaries[self.g.sub(self.g.root,a,b)];self.records[a,b]=asdict(s);return s

    def balanced(self,a,b):
        s=self.summary(a,b);require(s.delta==s.low==0,'Complete direct-child gap');return s

    def group(self,row):
        a,b,r=row['start'],row['stop'],row['rank'];s=self.summary(a,b)
        require(self.summary(a,a+1).delta==1 and self.summary(b-1,b).delta==-1,'Original group endpoints')
        self.balanced(a+1,b-1);require(s.high==r and s.bits>0,'Finite source group rank by height')

    def reach(self,row):
        self.group(row);child=row;trace=[];reach=0
        for a,b,rank in reversed(row['ancestors']):
            p=dict(start=a,stop=b,rank=rank);self.group(p)
            require(a<child['start']<child['stop']<b,'Strict parent containment')
            left=self.balanced(a+1,child['start']);right=self.balanced(child['stop'],b-1)
            rival=max(left.high,right.high)
            require(rank==1+max(child['rank'],rival),'Direct-child rank accounting')
            unique=rank==child['rank']+1 and rival<child['rank']
            trace.append(dict(parent=p,child={k:child[k] for k in ('start','stop','rank')},other_max_rank=rival,unique=unique))
            if not unique:
                stop='tied_maximum' if child['rank']==rank-1 else 'subordinate'
                return dict(eligible=b-a<=1<<20,reason='internal' if b-a<=1<<20 else 'stop-parent-size',reach=reach,termination=stop,stop_parent=p,path=trace)
            reach+=1;child=p
        return dict(eligible=False,reason='context-boundary',reach=reach,path=trace)


def compatible(a,b):
    return tuple(a['features'][k] for k in ('rank','bottom','children','child_ones'))==tuple(b['features'][k] for k in ('rank','bottom','children','child_ones')) and \
        a['context']['termination']==b['context']['termination'] and a['context']['reach']!=b['context']['reach'] and a['features']['W']!=b['features']['W']


def prediction(pair,rows):
    a,b=pair['left'],pair['right'];x,y=a['features'],b['features'];ra,rb=a['context']['reach'],b['context']['reach'];rank=x['rank']
    selected=[r for r in rows if r['rank']==rank and r['termination'] in joint.INTERNAL]
    totals=joint.stats(selected);dw=(y['W']-x['W'])*(ra-rb);dz=(y['Z']-x['Z'])*(ra-rb)
    return dict(rank=rank,domain='all intrinsic targets at the matched rank',before=totals,delta_sum_WR=dw,delta_sum_ZR=dz,
        delta_mean_R_W=joint.ratio(dw,totals['W']),delta_mean_R_Z=joint.ratio(dz,totals['Z']),
        delta_unweighted_R=0,all_rank_LWZ_unchanged_if_executed=True,all_unweighted_joint_cells_unchanged_if_executed=True,
        historical_swap_executed=False,sign_reversal_guaranteed=False)


def search(g,planning,total,guard=lambda:None,notify=lambda done:None,trial_cap=250000):
    candidates=pool(planning);literals=prior.Literals(g,guard);context=Context(g,total,guard)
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
                        pair=dict(left=old,right=record,words=dict(left=literals.get(old['source']),right=text))
                        break
                banks[key].append(record);reasons['eligible']+=1
        records.append(record);notify(i+1)
        if pair or capped:break
    return dict(status='prepared-not-executed' if pair else 'pair-trial-cap' if capped else 'bounded-no-witness',pair=pair,
        candidates=candidates,records=records,coverage=dict(total_saved_candidates=len(candidates),processed=len(records),
            remaining=len(candidates)-len(records),reasons=dict(reasons),trials_by_rank=dict(trials),
            complete_historical_census=False,global_nonexistence_claim=False),
        literal_search_bytes=literals.bytes,directed_queries=context.calls,unique_query_intervals=len(context.records),historical_swaps=0)


def certify(g,pair,total,guard=lambda:None):
    """Original-source interval checks plus independent literal P of stopping parents."""
    import hsi_v2_b_maximum_chains_readout as replay
    q=Context(g,total,guard);out={};literal_bytes=0;calls=0
    for role in ('left','right'):
        record=pair[role];row=record['source'];ctx=q.reach(row);require(ctx==record['context'] and ctx['eligible'],'Reproduced original global reach')
        p=ctx['stop_parent'];text=prior.model_text(g,g.sub(g.root,p['start'],p['stop']),ceiling=1<<20);literal_bytes+=len(text)
        if literal_bytes>4<<20:raise Limit('Literal context certificate ceiling')
        profile,tree,c=replay.reconstruct(text,guard=guard);calls+=profile['probe'];offset=row['start']-p['start'];root=tree[offset]
        require(root['stop']==row['stop']-p['start'] and root['rank']==row['rank'],'Independent target inside exact stopping parent')
        node=next(n for n in c['nodes'] if n['start']==offset);path=next(v for v in c['paths'] if v['id']==node['chain'])
        children=[tree[k] for k in root['children']];cursor=offset+1;runs=[]
        for child in children:
            if cursor<child['start']:runs.append((cursor,child['start']))
            cursor=child['stop']
        if cursor<root['stop']-1:runs.append((cursor,root['stop']-1))
        require(len(runs)<=1,'One literal direct bit run')
        a,b=runs[0] if runs else (offset+1,offset+1);block=text[a:b];word=text[offset:root['stop']]
        f=dict(eligible=True,rank=root['rank'],bottom=path['bottom_rank'],children=len(children),child_ones=sum(v['value'] for v in children),
            W=root['W'],Z=root['Z'],value=root['value'],direct_bits=len(block),direct_ones=block.count('1'),
            block_start=p['start']+a,block_stop=p['start']+b,block_sha256=digest(block),source_sha256=digest(word))
        require(word==pair['words'][role] and f==record['features'],'Every independent literal target feature')
        require(root['value']==0 and len(children)>f['child_ones'] and node['remaining_edges']==ctx['reach'] and path['termination']==ctx['termination'],'Neutral child and independent full internal reach')
        out[role]=dict(features=f,reach=node['remaining_edges'],termination=path['termination'],context_sha256=digest(text),context_chars=len(text),
            stop_parent=p,literal_profile=profile,block=block,word_sha256=digest(word))
    require(compatible(pair['left'],pair['right']),'Exact matched class, different W and R')
    require(pair['left']['source']['stop']<=pair['right']['source']['start'],'Disjoint source groups')
    return dict(status='certified-feasible-not-executed',sides=out,source_interval_queries=[dict(start=a,stop=b,summary=s) for (a,b),s in sorted(q.records.items())],
        literal_context_bytes=literal_bytes,literal_P_calls=calls,all_matched_source_groups_finite=True,
        matching='same rank/bottom/stop/direct-child count and child-one sum; at least one zero child; different W and global R',
        historical_swaps=0,global_P_calls=0,new_H_calls=0)
