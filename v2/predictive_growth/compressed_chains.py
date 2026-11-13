"""Exact forest summaries with shared unmatched boundaries; no global P or expansion."""
from array import array
from collections import Counter
from dataclasses import dataclass
import time

from . import operation_state_graph as codec
from .historical_bridge_certificate import require,Limit

STOPS=('subordinate','tied_maximum','blocked_parent','unmatched_open_boundary','top_level_boundary')
INTERNAL=STOPS[:3]


@dataclass(frozen=True,slots=True)
class Forest:
    tag:int=0
    a:int=0
    b:int=0
    bits:int=0
    ones:int=0
    children:int=0
    q:int=0
    blocked:bool=False
    maximum:int=0
    multiplicity:int=0
    bottom:int=0
    rank:int=0
    W:int=0
    Z:int=0
    value:int=0


class Census:
    def __init__(self,guard=lambda:None,node_limit=8000000,work_limit=8000000,context_limit=8000000,notify=lambda phase,done,total:None):
        self.guard=guard;self.node_limit=node_limit;self.work_limit=work_limit;self.context_limit=context_limit
        self.notify=notify
        self.nodes=[Forest()];self.cats={};self.groups={};self.runs={}
        self.seq=[(0,0,0)];self.scats={};self.pops={};self.folds=0;self.context_peak=0

    def add(self,node):
        if len(self.nodes)>=self.node_limit:raise Limit('Semantic forest node ceiling')
        self.nodes.append(node)
        if len(self.nodes)%1024==0:self.guard()
        return len(self.nodes)-1

    def run(self,bits,ones):
        if not bits:return 0
        key=bits,ones
        if key not in self.runs:self.runs[key]=self.add(Forest(tag=1,bits=bits,ones=ones))
        return self.runs[key]

    def cat(self,a,b):
        if not a:return b
        if not b:return a
        x,y=self.nodes[a],self.nodes[b]
        if x.children==y.children==0:return self.run(x.bits+y.bits,x.ones+y.ones)
        key=a,b
        if key not in self.cats:
            maximum=max(x.maximum,y.maximum)
            multiplicity=min(2,(x.multiplicity if x.maximum==maximum else 0)+(y.multiplicity if y.maximum==maximum else 0))
            bottom=(x.bottom if x.maximum==maximum and x.multiplicity else y.bottom) if multiplicity==1 else 0
            self.cats[key]=self.add(Forest(tag=2,a=a,b=b,bits=x.bits+y.bits,ones=x.ones+y.ones,
                children=x.children+y.children,q=x.q+y.q,blocked=x.blocked or y.blocked,
                maximum=maximum,multiplicity=multiplicity,bottom=bottom))
        return self.cats[key]

    def group(self,content):
        if content not in self.groups:
            f=self.nodes[content];w=f.bits+f.children;r=f.maximum+1 if w and not f.blocked else 0
            if r>64:raise Limit('Structural rank ceiling64')
            value=int(f.ones+f.q==w) if r else 0;bottom=f.bottom if r and f.multiplicity==1 else r
            self.groups[content]=self.add(Forest(tag=3,a=content,children=1,q=value,blocked=not bool(r),
                maximum=r,multiplicity=int(bool(r)),bottom=bottom,rank=r,W=w if r else 0,Z=f.ones+f.q-value if r else 0,value=value))
        return self.groups[content]

    # Sequence zero is empty; negative IDs are singleton forest IDs. Positive
    # nodes concatenate sequences without listing their possibly billions of frames.
    def length(self,s):return 1 if s<0 else self.seq[s][2]

    def scat(self,a,b):
        if not a:return b
        if not b:return a
        key=a,b
        if key not in self.scats:
            if len(self.seq)>=self.node_limit:raise Limit('Boundary sequence node ceiling')
            self.scats[key]=len(self.seq);self.seq.append((a,b,self.length(a)+self.length(b)))
            if len(self.seq)%1024==0:self.guard()
        return self.scats[key]

    def pop(self,s,front):
        require(s!=0,'Nonempty boundary pop')
        if s<0:return -s-1,0
        key=s,front
        if key in self.pops:return self.pops[key]
        siblings=[];node=s
        while node>0:
            a,b,_=self.seq[node];siblings.append(b if front else a);node=a if front else b
        value=-node-1;rest=0
        for other in reversed(siblings):rest=self.scat(rest,other) if front else self.scat(other,rest)
        if len(self.pops)>=self.work_limit:raise Limit('Boundary pop cache ceiling')
        self.pops[key]=(value,rest)
        return value,rest

    def join(self,left,right):
        ac,af,ao=left;bc,bf,bo=right
        while ao and bc:
            self.folds+=1
            if self.folds>self.work_limit:raise Limit('Boundary pairing work ceiling')
            if self.folds%1024==0:self.guard()
            x,ao=self.pop(ao,False);y,bc=self.pop(bc,True);g=self.group(self.cat(x,y))
            if ao:
                outer,rest=self.pop(ao,False);ao=self.scat(rest,-self.cat(outer,g)-1)
            else:af=self.cat(af,g)
        if bc:
            first,rest=self.pop(bc,True);bc=self.scat(-self.cat(af,first)-1,rest)
            return self.scat(ac,bc),bf,bo
        if ao:
            last,rest=self.pop(ao,False);ao=self.scat(rest,-self.cat(last,bf)-1)
            return ac,af,self.scat(ao,bo)
        return ac,self.cat(af,bf),bo

    def parse(self,raw):
        require(len(raw)<=128<<20 and len(raw)>=codec.HEADER.size,'Bounded source payload')
        magic,version,count,root,flags=codec.HEADER.unpack_from(raw)
        require(magic==codec.MAGIC and version==1 and flags==0 and count>0 and root==count-1,'Canonical lossless DAG header')
        if count>self.node_limit:raise Limit('Source DAG node ceiling')
        close,center,opens=array('q'),array('I'),array('q');chars,bits,ones=array('Q'),array('Q'),array('Q')
        used=bytearray(count);pos=codec.HEADER.size
        for i in range(count):
            if i%4096==0:self.notify('source DAG records',i,count)
            if i%1024==0:self.guard()
            require(pos<len(raw),'Complete DAG record');tag=raw[pos];pos+=1
            if tag==codec.EMPTY:fragment=(0,0,0);size=nb=no=0
            elif tag==codec.OPEN:fragment=(0,0,-1);size=1;nb=no=0
            elif tag==codec.CLOSE:fragment=(-1,0,0);size=1;nb=no=0
            elif tag==codec.RUN:
                require(pos+16<=len(raw),'Complete run record');nb,no=codec.op.COUNTS.unpack_from(raw,pos);pos+=16
                require(0<nb<2**63 and no in (0,nb),'Lossless homogeneous input run');size=nb;fragment=(0,self.run(nb,no),0)
            elif tag==codec.CONCAT:
                require(pos+8<=len(raw),'Complete concat record');a,b=codec.PAIR.unpack_from(raw,pos);pos+=8
                require(a<i and b<i and chars[a]>0 and chars[b]>0,'Backward nonempty source edges');used[a]=used[b]=1
                fragment=self.join((close[a],center[a],opens[a]),(close[b],center[b],opens[b]))
                size,nb,no=chars[a]+chars[b],bits[a]+bits[b],ones[a]+ones[b]
            else:raise ValueError('Opaque or unknown source record')
            require(size<2**63,'Source occurrence size domain')
            a,f,b=fragment;close.append(a);center.append(f);opens.append(b);chars.append(size);bits.append(nb);ones.append(no)
        require(pos==len(raw) and all(used[:root]),'No trailing or unreachable source records')
        self.notify('source DAG records',count,count)
        return (close[root],center[root],opens[root]),dict(chars=chars[root],bits=bits[root],ones=ones[root]),count

    def finish(self,fragment,initial):
        pending={};live=0
        def add(node,context,weight):
            nonlocal live
            if not weight:return
            row=pending.setdefault(node,{})
            if context not in row:live+=1
            row[context]=row.get(context,0)+weight;self.context_peak=max(self.context_peak,live)
            if live>self.context_limit:raise Limit('Live parent-context ceiling')
        sequence={}
        def sadd(node,context,weight):
            nonlocal live
            if node<0:add(-node-1,context,weight)
            elif node:
                row=sequence.setdefault(node,{})
                if context not in row:live+=1
                row[context]=row.get(context,0)+weight;self.context_peak=max(self.context_peak,live)
                if live>self.context_limit:raise Limit('Live boundary-context ceiling')
        c,f,o=fragment;sadd(c,0,1);add(f,0,1);sadd(o,1,1)
        self.notify('shared boundary records',0,len(self.seq)-1)
        for i in range(len(self.seq)-1,0,-1):
            if i%4096==0:self.notify('shared boundary records',len(self.seq)-1-i,len(self.seq)-1);self.guard()
            contexts=sequence.pop(i,{});live-=len(contexts)
            for ctx,weight in contexts.items():
                a,b,_=self.seq[i];sadd(a,ctx,weight);sadd(b,ctx,weight)
        rows={};hist=Counter();edges=Counter();births=Counter();matched=blocked=0
        self.notify('forest parent contexts',0,len(self.nodes))
        for i in range(len(self.nodes)-1,-1,-1):
            if i%4096==0:self.notify('forest parent contexts',len(self.nodes)-1-i,len(self.nodes));self.guard()
            contexts=pending.pop(i,{});live-=len(contexts)
            if not contexts:continue
            n=self.nodes[i]
            if n.tag==2:
                for ctx,weight in contexts.items():add(n.a,ctx,weight);add(n.b,ctx,weight)
            elif n.tag==3:
                weight=sum(contexts.values());matched+=weight
                if n.rank:
                    row=rows.setdefault(n.rank,[0,0,0]);row[0]+=weight;row[1]+=weight*n.W;row[2]+=weight*n.Z
                    if n.bottom==n.rank:births[n.rank]+=weight
                    for ctx,m in contexts.items():
                        if ctx<3:stop=('top_level_boundary','unmatched_open_boundary','blocked_parent')[ctx]
                        else:
                            parent,tied=divmod(ctx-3,2)
                            require(0<n.rank<parent,'Finite child below parent rank')
                            if n.rank==parent-1 and not tied:edges[n.rank]+=m;continue
                            stop='tied_maximum' if n.rank==parent-1 else 'subordinate'
                        hist[n.bottom,n.rank,stop]+=m
                else:blocked+=weight
                childctx=3+2*n.rank+int(self.nodes[n.a].multiplicity>=2) if n.rank else 2
                add(n.a,childctx,weight)
        require(not pending and not sequence and live==0,'All context weights consumed')
        self.notify('forest parent contexts',len(self.nodes),len(self.nodes))
        maximum=max(rows,default=0);ranks=[];tops=Counter();reconstructed=Counter();lengths=Counter()
        for (a,z,stop),weight in hist.items():
            tops[z]+=weight;lengths[z-a]+=weight
            for r in range(a,z+1):reconstructed[r]+=weight
        for r in range(1,maximum+1):
            l,w,z=rows[r];require(reconstructed[r]==l and l==edges[r]+tops[r] and rows.get(r+1,[0])[0]==edges[r]+births[r+1],'Rank-flow and chain reconstruction')
            ranks.append(dict(rank=r,L=l,W=w,Z=z,continuing_edges=edges[r],births=births[r],tops=tops[r]))
        t=sum(r['L'] for r in ranks);e=sum(edges.values());paths=sum(hist.values())
        require(t==e+paths and paths==sum(births.values()),'Complete path partition')
        terminal=dict(chars=initial['chars']-sum(r['W']+r['L'] for r in ranks),bits=initial['bits']-sum(r['W']-r['L'] for r in ranks),ones=initial['ones']-sum(r['Z'] for r in ranks))
        return dict(initial=initial,terminal=terminal,ranks=ranks,T=t,E=e,C=paths,max_rank=maximum,
            histogram=[dict(bottom=a,top=z,termination=s,chains=w) for (a,z,s),w in sorted(hist.items())],
            lengths=[dict(edges=k,chains=v,groups=(k+1)*v) for k,v in sorted(lengths.items())],
            terminations=[dict(kind=s,chains=sum(w for (a,z,k),w in hist.items() if k==s),groups=sum((z-a+1)*w for (a,z,k),w in hist.items() if k==s)) for s in STOPS],
            syntax=dict(matched_groups=matched,blocked_groups=blocked,unmatched_open=self.length(o),unmatched_close=self.length(c)),
            source_delta=self.length(o)-self.length(c),source_low=-self.length(c))


def measure(raw,guard=lambda:None,notify=lambda phase,done,total:None,**limits):
    c=Census(guard,notify=notify,**limits);started=time.monotonic();fragment,initial,count=c.parse(raw);parsed=time.monotonic();out=c.finish(fragment,initial)
    out['cost']=dict(source_nodes=count,forest_nodes=len(c.nodes),boundary_nodes=len(c.seq),boundary_pop_cache=len(c.pops),
        boundary_pairings=c.folds,peak_live_contexts=c.context_peak,largest_shared_boundary=max((n[2] for n in c.seq),default=0),
        composition_seconds=parsed-started,context_seconds=time.monotonic()-parsed)
    return out


def subtract_copies(before,after):
    fields=('L','W','Z','continuing_edges','births');aa={r['rank']:r for r in before['ranks']};bb={r['rank']:r for r in after['ranks']};rows=[]
    for rank in range(1,max(before['max_rank'],after['max_rank'])+1):
        inherited={k:2*aa.get(rank,{}).get(k,0) for k in fields};total={k:bb.get(rank,{}).get(k,0) for k in fields}
        remainder={k:total[k]-inherited[k] for k in fields};require(all(v>=0 for v in remainder.values()),'Protected group/edge/birth copies')
        rows.append(dict(rank=rank,inherited=inherited,total=total,remainder=remainder))
    def inventory(c):return {(r['bottom'],r['top'],r['termination']):r['chains'] for r in c['histogram'] if r['termination'] in INTERNAL}
    left,right=inventory(before),inventory(after);chains=[]
    for a,z,s in sorted(left.keys()|right.keys()):
        inherited=2*left.get((a,z,s),0);total=right.get((a,z,s),0);require(total>=inherited,'Protected internally terminated chains')
        chains.append(dict(bottom=a,top=z,termination=s,inherited=inherited,total=total,remainder=total-inherited))
    return dict(rows=rows,intrinsic_chains=chains,chain_births=dict(inherited=2*before['C'],total=after['C'],remainder=after['C']-2*before['C']),
        predecessor_boundary_histogram=[r for r in before['histogram'] if r['termination'] not in INTERNAL],
        full_chain_histogram_subtracted=False,boundary_extension_lineage='unresolved-not-traced',remainder_is_independent_information=False)
