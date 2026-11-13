"""B6bh: coordinate witnesses on the frozen B6bg forest; no interventions."""
from collections import Counter,defaultdict
import hashlib

from . import compressed_chains as prior
from .historical_bridge_certificate import require,Limit,model_text

RANKS=(2,3,4,5)
MAX_GROUP=8192


class Coordinates:
    def __init__(self,census,fragment,guard=lambda:None,work_limit=8000000):
        self.c=census;self.fragment=fragment;self.guard=guard;self.work_limit=work_limit;self.work=0
        self.sizes=[];self.bits=[];self.ones=[]
        for n in census.nodes:
            if n.tag==2:
                size=self.sizes[n.a]+self.sizes[n.b];bits=self.bits[n.a]+self.bits[n.b];ones=self.ones[n.a]+self.ones[n.b]
            elif n.tag==3:size=self.sizes[n.a]+2;bits=self.bits[n.a];ones=self.ones[n.a]
            else:size=bits=n.bits;ones=n.ones
            self.sizes.append(size);self.bits.append(bits);self.ones.append(ones)
        self.seqsize=[0]
        for a,b,_ in census.seq[1:]:self.seqsize.append(self.slength(a)+self.slength(b))

    def slength(self,key):return self.sizes[-key-1]+1 if key<0 else self.seqsize[key]

    def tick(self):
        self.work+=1
        if self.work>self.work_limit:raise Limit('Coordinate traversal work ceiling')
        if self.work%1024==0:self.guard()

    def descriptor(self,key,start,ancestors,boundary):
        n=self.c.nodes[key]
        return dict(node=key,start=start,stop=start+self.sizes[key],chars=self.sizes[key],bits=self.bits[key],ones=self.ones[key],
                    rank=n.rank,value=n.value,ancestors=list(ancestors),boundary=list(boundary))

    def walk(self,predicate,quota=None,stats=None):
        """Source-order occurrence walk; optional first-q per DAG/depth/boundary state."""
        counts=[]
        for n in self.c.nodes:
            counts.append(counts[n.a]+counts[n.b] if n.tag==2 else counts[n.a]+int(predicate(n)) if n.tag==3 else 0)
        seqcounts=[0]
        def scount(key):return counts[-key-1] if key<0 else seqcounts[key]
        for a,b,_ in self.c.seq[1:]:seqcounts.append(scount(a)+scount(b))
        close,f,opens=self.fragment;start=self.slength(close)
        todo=[('O',opens,start+self.sizes[f],(),('top',)),('F',f,start,(),('top',)),('C',close,0,(),('top',))]
        seen=Counter();stats={} if stats is None else stats;stats.update(quota=quota,skipped_states=0,skipped_goal_occurrences=0,yielded=0)
        while todo:
            kind,key,start,anc,boundary=todo.pop();self.tick()
            count=counts[key] if kind=='F' else scount(key)
            if not count:continue
            state=(kind,key,len(anc),boundary[0])
            if quota is not None:
                if seen[state]>=quota:
                    stats['skipped_states']+=1;stats['skipped_goal_occurrences']+=count;continue
                seen[state]+=1
            if kind!='F':
                if key<0:
                    node=-key-1;todo.append(('F',node,start+int(kind=='O'),(),('unmatched',start) if kind=='O' else ('top',)))
                else:
                    a,b,_=self.c.seq[key];todo.extend(((kind,b,start+self.slength(a),(),boundary),(kind,a,start,(),boundary)))
                continue
            n=self.c.nodes[key]
            if n.tag==2:todo.extend((('F',n.b,start+self.sizes[n.a],anc,boundary),('F',n.a,start,anc,boundary)))
            elif n.tag==3:
                row=self.descriptor(key,start,anc,boundary)
                if predicate(n):stats['yielded']+=1;yield row
                nextanc=anc+((start,row['stop'],n.rank),) if n.rank else ()
                nextboundary=boundary if n.rank else ('blocked',start,row['stop'])
                todo.append(('F',n.a,start+1,nextanc,nextboundary))

    def maximal_children(self,parent):
        node=self.c.nodes[parent['node']];rank=node.rank-1;todo=[(node.a,parent['start']+1)];out=[]
        anc=tuple(tuple(a) for a in parent['ancestors'])+((parent['start'],parent['stop'],node.rank),)
        while todo:
            key,start=todo.pop();self.tick();n=self.c.nodes[key]
            if n.maximum<rank:continue
            if n.tag==2:todo.extend(((n.b,start+self.sizes[n.a]),(n.a,start)))
            elif n.tag==3 and n.rank==rank:out.append(self.descriptor(key,start,anc,parent['boundary']))
        return out


class Literals:
    def __init__(self,graph,guard=lambda:None,byte_limit=64<<20):
        self.g=graph;self.guard=guard;self.byte_limit=byte_limit;self.bytes=0;self.cache={}

    def get(self,row,ceiling=MAX_GROUP):
        a,b=row['start'],row['stop'];require(0<=b-a<=ceiling,'Bounded literal witness')
        if (a,b) not in self.cache:
            if self.bytes+b-a>self.byte_limit:raise Limit('Cumulative literal witness byte ceiling')
            self.guard();text=model_text(self.g,self.g.sub(self.g.root,a,b),ceiling=ceiling)
            self.bytes+=len(text);self.cache[a,b]=text
        return self.cache[a,b]


def signature(row):return tuple(row[k] for k in ('rank','chars','bits','ones','value'))
def digest(text):return hashlib.sha256(text.encode('ascii')).hexdigest().upper()
def ancestors(row):return {a[0] for a in row['ancestors']}


def search(index,literals,quota=4,pool_cap=2048,trial_cap=250000,notify=lambda phase,done:None):
    """One witness, ranks2..5; complete rare parents, bounded representative other pools."""
    c=index.c;rare=[];rare_stats={};parent_counts=Counter();targets={r:[] for r in RANKS}
    predicate=lambda n:n.rank in (3,4,5,6) and c.nodes[n.a].multiplicity>=2
    notify('Enumerate every redundant parent in fixed strata',0)
    for p in index.walk(predicate,stats=rare_stats):
        if len(rare)>=4096:raise Limit('Redundant parent occurrence ceiling')
        children=index.maximal_children(p);require(len(children)>=2,'Redundant parent occurrence')
        p['maximal_children']=len(children);rare.append(p);parent_counts[p['rank']]+=1
        for child in children:
            if child['chars']<=MAX_GROUP:
                word=literals.get(child);child.update(parent=p,sha256=digest(word));targets[child['rank']].append(child)
    wanted={signature(t) for rows in targets.values() for t in rows};unique={r:[] for r in RANKS};donors={r:[] for r in RANKS}
    sampled={};overflows=Counter();notify('Bounded unique-parent representatives by compressed context',0)
    predicate=lambda n:n.rank in (3,4,5,6) and c.nodes[n.a].multiplicity==1
    for p in index.walk(predicate,quota,sampled):
        child=index.maximal_children(p);require(len(child)==1,'Unique maximum parent');u=child[0];rank=u['rank']
        if u['chars']>MAX_GROUP or signature(u) not in wanted:continue
        if len(unique[rank])>=pool_cap:overflows['unique_'+str(rank)]+=1;continue
        p['maximal_children']=1;u.update(parent=p,sha256=digest(literals.get(u)));unique[rank].append(u)
    donor_stats={};notify('Bounded common-donor representatives by compressed context',0)
    for d in index.walk(lambda n:n.rank in (1,2,3,4),quota,donor_stats):
        rank=d['rank']+1
        if d['chars']>MAX_GROUP:continue
        if len(donors[rank])>=pool_cap:overflows['donor_'+str(rank)]+=1;continue
        donors[rank].append(d)
    strata=[];pair=None;notify('Literal equality, donor exclusions and equal ancestor unions',0)
    for rank in RANKS:
        for pool in (targets[rank],unique[rank],donors[rank]):pool.sort(key=lambda x:x['start'])
        s=dict(rank=rank,redundant_parents=parent_counts[rank+1],redundant_targets=len(targets[rank]),unique_representatives=len(unique[rank]),
               donor_representatives=len(donors[rank]),literal_pairs=0,triples=0,donors_outside=0,status='bounded-no-witness')
        strata.append(s)
        if pair:s['status']='not-searched-after-witness';continue
        us=defaultdict(list)
        for u in unique[rank]:us[u['sha256']].append(u)
        capped=False
        for r in targets[rank]:
            for u in us[r['sha256']]:
                if literals.get(r)!=literals.get(u):continue
                s['literal_pairs']+=1;pu,pr=u['parent'],r['parent']
                require(pu['stop']<=pr['start'] or pr['stop']<=pu['start'],'Equal-rank parents disjoint')
                for d in donors[rank]:
                    if d['value']!=u['value']:continue
                    if s['triples']>=trial_cap:capped=True;break
                    s['triples']+=1
                    if s['triples']%1024==0:
                        notify('Literal equality, donor exclusions and equal ancestor unions',sum(x['triples'] for x in strata));index.guard()
                    if any(max(d['start'],p['start'])<min(d['stop'],p['stop']) for p in (pu,pr)):continue
                    s['donors_outside']+=1;au=ancestors(u)|ancestors(d);ar=ancestors(r)|ancestors(d)
                    if len(au)!=len(ar):continue
                    pair=dict(rank=rank,unique=u,redundant=r,donor=d,A=len(au),moved_chars=u['chars']+d['chars'],
                              ancestors_unique=sorted(au),ancestors_redundant=sorted(ar),
                              words=dict(unique=literals.get(u),redundant=literals.get(r),donor=literals.get(d)))
                    s['status']='admitted';break
                if pair or capped:break
            if pair or capped:break
        if capped:s['status']='triple-cap'
        elif not targets[rank]:s['status']='no-redundant-target-under-size'
    return dict(status='admitted' if pair else 'bounded-no-witness',pair=pair,strata=strata,redundant_parents=rare,
        representative_pools={str(r):dict(unique=unique[r],donor=donors[r],redundant=targets[r]) for r in RANKS},
        coverage=dict(rare=rare_stats,unique=sampled,donor=donor_stats,pool_overflows=dict(overflows),
                      complete_unique_or_donor_census=False,global_nonexistence_claim=False),
        limits=dict(per_state_quota=quota,per_rank_role_pool=pool_cap,triples_per_rank=trial_cap),
        coordinate_work=index.work,literal_bytes=literals.bytes,treated_outcomes_used=False,historical_swaps=0)
