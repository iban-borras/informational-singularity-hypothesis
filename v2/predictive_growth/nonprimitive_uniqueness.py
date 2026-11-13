"""B6fb literal falsification suite for a fixed-schedule all-depth theorem."""
import re
from collections import defaultdict
from .bit_run_uniqueness import literal_counter,rows
from .historical_bridge_certificate import require


def prune(w):return re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0])),w)


def construct(bits,guard=lambda:None):
    require(len(bits)==6 and set(bits)<=set('01'),'Six supplied decisions')
    snapshots=[''];frames=[];projected=[]
    for terminal in bits:
        guard();base=snapshots[-1]+'0';f='('+base+')1';frames.append(f);stages=[]
        while True:
            guard();require(len(f)<=2<<20,'Literal ceiling');stages.append(f);after=prune(f)
            if after==f:break
            f=after
        projected.append(stages);s=base+''.join(stages)+('0' if terminal=='1' else '');require(len(s)<=2<<20,'Snapshot ceiling');snapshots.append(s)
    return snapshots,frames,projected


def catalog(bits):
    out={'0','1','01'}
    r='0'
    for n in range(2,7):
        r+='0'+'10'*n+('0' if bits[n-2]=='1' else '');out.update([r,'10'*n,'10'*n+'0'])
    return out


def evaluate(bits,guard=lambda:None):
    _,_,stages=construct(bits,guard);records=[];words=set();nonprimitive=set()
    for n,group in enumerate(stages,1):
        require(len(group)==n+1,'Projection coverage')
        for j,w in enumerate(group):
            guard();c=literal_counter(w);records.append(dict(n=n,j=j,chars=len(w),runs=rows(c)));words.update(t for _,t,_ in c);nonprimitive.update(t for a,t,z in c if (a,z)!=('(',')'))
    margins=defaultdict(list)
    for w in sorted(words):margins[(len(w),w.count('1'))].append(w)
    return dict(bits=bits,rows=records,distinct_words=len(words),nonprimitive_words=len(nonprimitive),catalog_misses=sorted(words-catalog(bits)),collisions=[dict(length=l,ones=o,words=ws) for (l,o),ws in sorted(margins.items()) if len(ws)>1])


def scope_controls(guard=lambda:None):
    s,f,_=construct('010000',guard);naked=prune(s[1]);boundary='10100'
    require(naked=='00101' and any(w==boundary and (a,z)!=('(',')') for a,w,z in literal_counter(f[2])),'Naked scope control')
    words=[]
    for bits in ('100000','010000'):
        s,f,_=construct(bits,guard);w=prune(prune(s[2]))+'0';require(any(t==w and (a,z)!=('(',')') for a,t,z in literal_counter(f[4])),'Cross-schedule occurrence');words.append(w)
    require(words[0]!=words[1] and [(len(w),w.count('1')) for w in words]==[(14,5)]*2,'Different schedule collision')
    return dict(status='passed',naked_snapshot_words=[naked,boundary],naked_snapshot_margins=[5,2],cross_schedule_words=words,cross_schedule_margins=[14,5])
