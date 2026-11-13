"""B6bu: prefix-fixed spatial cohorts on compressed occurrence coordinates."""
from collections import Counter
import hashlib
from . import matched_global_pair as coordinates
from . import historical_weight_cohort as cohort
from . import source_provenance_verify as exact

require,Limit=cohort.require,cohort.Limit
STRATA,COHORTS,ATTEMPTS=32,2,64
PARENT_CAP=65536


class Occurrences(coordinates.Coordinates):
    """Rank/select by occurrence start; no enumeration of repeated DAG instances."""
    def __init__(self,census,fragment,predicate,guard=lambda:None,work_limit=8000000):
        super().__init__(census,fragment,guard,work_limit)
        self.wanted=[n.tag==3 and predicate(n,self.sizes[i]) for i,n in enumerate(census.nodes)]
        self.counts=[]
        for i,n in enumerate(census.nodes):
            self.tick()
            self.counts.append(self.counts[n.a]+self.counts[n.b] if n.tag==2 else self.counts[n.a]+int(self.wanted[i]) if n.tag==3 else 0)
        self.seqcounts=[0]
        for a,b,_ in census.seq[1:]:self.tick();self.seqcounts.append(self.scount(a)+self.scount(b))
        close,f,opens=fragment;start=self.slength(close)
        self.roots=[('C',close,0,(),('top',)),('F',f,start,(),('top',)),('O',opens,start+self.sizes[f],(),('top',))]
        self.total=sum(self.count(s) for s in self.roots)
        self.length=sum(self.length_of(s) for s in self.roots)

    def scount(self,k):return self.counts[-k-1] if k<0 else self.seqcounts[k]
    def count(self,s):return self.counts[s[1]] if s[0]=='F' else self.scount(s[1])
    def length_of(self,s):return self.sizes[s[1]] if s[0]=='F' else self.slength(s[1])

    def children(self,s):
        kind,key,start,anc,boundary=s
        if kind!='F':
            if key<0:return [('F',-key-1,start+int(kind=='O'),(),('unmatched',start) if kind=='O' else ('top',))]
            a,b,_=self.c.seq[key]
            return [(kind,a,start,(),boundary),(kind,b,start+self.slength(a),(),boundary)]
        n=self.c.nodes[key]
        if n.tag==2:return [('F',n.a,start,anc,boundary),('F',n.b,start+self.sizes[n.a],anc,boundary)]
        if n.tag==3:
            stop=start+self.sizes[key]
            return [('F',n.a,start+1,anc+((start,stop,n.rank),) if n.rank else (),boundary if n.rank else ('blocked',start,stop))]
        return []

    def before(self,position):
        require(0<=position<=self.length,'Prefix coordinate domain');total=0;todo=list(self.roots)
        while todo:
            s=todo.pop();self.tick();n=self.count(s)
            if not n or s[2]>=position:continue
            if s[2]+self.length_of(s)<=position:total+=n;continue
            if s[0]=='F' and self.wanted[s[1]]:total+=1
            todo.extend(self.children(s))
        return total

    def at(self,ordinal):
        require(type(ordinal) is int and 0<=ordinal<self.total,'Occurrence ordinal domain');todo=list(reversed(self.roots))
        while todo:
            s=todo.pop();self.tick();n=self.count(s)
            if ordinal>=n:ordinal-=n;continue
            if s[0]=='F' and self.wanted[s[1]]:
                if ordinal==0:return self.descriptor(s[1],s[2],s[3],s[4])
                ordinal-=1
            todo.extend(reversed(self.children(s)))
        raise ValueError('Occurrence index exhausted')


def compatible(c,n,size):
    child=c.nodes[n.a]
    return size<=8192 and n.rank==2 and n.bottom==1 and n.value==0 and child.children==1 and child.q==0


def draw(depth,cohort_id,stratum,attempt,count):
    require(count>0,'Nonempty ordinal stratum')
    key=f'B6bu-v1:{depth}:{cohort_id}:{stratum}:{attempt}'
    return int.from_bytes(hashlib.sha256(key.encode('ascii')).digest(),'big')%count


def provenance(row,context,n):
    a,b=row['start'],row['stop'];p=context['stop_parent']
    for label,start in [('copy1',0),('copy2',n+2)]:
        if start<=a<b<=start+n:
            protected=start<=p['start']<p['stop']<=start+n
            return dict(region=label,protected=protected,canonical_target=[a-start,b-start],
                canonical_parent=[p['start']-start,p['stop']-start] if protected else None,
                mate_start=a+(n+2 if label=='copy1' else -n-2) if protected else None)
    return dict(region='outside-two-direct-copies',protected=False,canonical_target=None,canonical_parent=None,mate_start=None)


def copy_certificate(raw,n,guard=lambda:None):
    arena=exact.Arena(guard);_,ids,root=exact.binary(raw,arena);word=ids[root]
    require(0<n and 2*n+5<=arena.sums[word][exact.N],'Predecessor frame bounds')
    arena.equal(arena.sub(word,0,n),arena.sub(word,n+2,2*n+2))
    def symbols(text):
        return arena.join([arena.add(1 if x=='(' else 2) if x in '()' else arena.add(3,(1,int(x))) for x in text])
    arena.equal(arena.sub(word,n,n+2),symbols('0('));arena.equal(arena.sub(word,2*n+2,2*n+5),symbols('0)1'))
    return dict(status='exact-two-source-intervals-equal',predecessor_chars=n,intervals=[[0,n],[n+2,2*n+2]],
        anchor='B22-derived prefix; no independently recovered B21 snapshot',arena_nodes=len(arena.nodes),equality_split_pairs=len(arena.equal_pairs),
        complement_is_independent_information=False)


def select(g,index,total,n,depth=22,guard=lambda:None,notify=lambda done,total:None):
    vectors=cohort.vectors;literals=coordinates.Literals(g,guard);ctx=vectors.Context(g,total,guard)
    size=index.length;strata=[]
    for i in range(STRATA):
        a,b=i*size//STRATA,(i+1)*size//STRATA;lo,hi=index.before(a),index.before(b)
        strata.append(dict(stratum=i,start=a,stop=b,first_ordinal=lo,stop_ordinal=hi,local_compatible_occurrences=hi-lo))
    require(sum(s['local_compatible_occurrences'] for s in strata)==index.total,'Full spatial partition of local-compatible occurrences')
    cohorts=[];records=[];slots=[]
    for k in range(COHORTS):
        chosen=[]
        for s in strata:
            count=s['local_compatible_occurrences'];seen=set();admitted=None;used=0
            for attempt in range(ATTEMPTS if count else 0):
                guard();used+=1;ordinal=s['first_ordinal']+draw(depth,k,s['stratum'],attempt,count)
                record=dict(cohort=k,stratum=s['stratum'],attempt=attempt,ordinal=ordinal)
                if ordinal in seen:record['reason']='duplicate-ordinal';records.append(record);continue
                seen.add(ordinal);row=index.at(ordinal);c=ctx.reach(row)
                record.update(source=row,context=c);reason=c['reason']
                if c['eligible']:
                    p=c['stop_parent']
                    if c['termination']!='subordinate':reason='other-termination'
                    elif p['stop']-p['start']>PARENT_CAP:reason='parent-cap'
                    elif not s['start']<=p['start']<p['stop']<=s['stop']:reason='parent-crosses-stratum'
                    else:
                        word=literals.get(row);f=vectors.features(word,row,guard)
                        require(f['eligible'] and (f['rank'],f['bottom'],f['children'],f['child_ones'],f['value'])==(2,1,1,0,0),'Selected exact compatibility class')
                        admitted=dict(id=f'c{k}s{s["stratum"]:02d}',quarter=s['stratum']//8,stratum=s['stratum'],source=row,word=word,features=f,context=c,
                            provenance=provenance(row,c,n));chosen.append(admitted);reason='admitted'
                record['reason']=reason;records.append(record)
                if len(g.nodes)>8000000:raise Limit('Selection graph node ceiling')
                if admitted:break
            slots.append(dict(cohort=k,stratum=s['stratum'],status='admitted' if admitted else 'bounded-no-admission',attempts=used,unused_budget=ATTEMPTS-used,
                selected_id=admitted['id'] if admitted else None))
            notify(k*STRATA+s['stratum']+1,COHORTS*STRATA)
        cohorts.append(chosen)
    supports=[];mate_links=[]
    for k,chosen in enumerate(cohorts):
        physical={(r['source']['start'],r['source']['stop']):r for r in chosen};links=[]
        for row in chosen:
            p=row['provenance']
            if not p['protected']:continue
            start=p['mate_start'];target=index.at(index.before(start));require(target['start']==start,'Exact indexed copy mate')
            key=target['start'],target['stop'];word=literals.get(target);context=ctx.reach(target);f=vectors.features(word,target,guard)
            mate=dict(id=row['id']+'m',quarter=min(3,4*start//size),source=target,word=word,features=f,context=context,provenance=provenance(target,context,n))
            require(word==row['word'] and context['reach']==row['context']['reach'] and context['termination']==row['context']['termination'] and
                mate['provenance']['protected'] and mate['provenance']['canonical_parent']==p['canonical_parent'] and
                mate['provenance']['canonical_target']==p['canonical_target'],'Complete copied stopping-parent context')
            physical.setdefault(key,mate);links.append(dict(original=row['id'],mate=physical[key]['id'],canonical_target=p['canonical_target']))
        supports.append(list(physical.values()));mate_links.append(links)
    return dict(cohorts=cohorts,supports=supports,mate_links=mate_links,strata=strata,slots=slots,records=records,
        coverage=dict(local_compatible_occurrences=index.total,slot_budget=COHORTS*STRATA,admitted=sum(map(len,cohorts)),
            reasons=dict(Counter(r['reason'] for r in records)),attempts=len(records),full_eligible_census=False,random_population_sample=False),
        index_work=index.work,literal_search_bytes=literals.bytes,directed_queries=ctx.calls,
        source_interval_queries=[dict(start=a,stop=b,summary=s) for (a,b),s in sorted(ctx.records.items())])


def describe(selection):
    out=[]
    for rows in selection['cohorts']:
        parents=[(r['context']['stop_parent']['start'],r['context']['stop_parent']['stop']) for r in rows]
        families=[tuple(r['provenance']['canonical_target']) if r['provenance']['protected'] else ('unprotected',r['source']['start']) for r in rows]
        out.append(dict(selected=len(rows),complete=len(rows)==STRATA,quarters=dict(Counter(str(r['quarter']) for r in rows)),
            unique_W=len({r['features']['W'] for r in rows}),reach_counts=dict(Counter(str(r['context']['reach']) for r in rows)),
            unique_target_words=len({r['word'] for r in rows}),unique_physical_parents=len(set(parents)),
            direct_copy_families=len(set(families)),regions=dict(Counter(r['provenance']['region'] for r in rows)),
            protected=sum(r['provenance']['protected'] for r in rows),nondegenerate=len({r['features']['W'] for r in rows})>1 and len({r['context']['reach'] for r in rows})>1,
            overlapping_parent_pairs=sum(a[0]<b[1] and b[0]<a[1] for i,a in enumerate(parents) for b in parents[i+1:])))
    sites=[{(r['source']['start'],r['source']['stop']) for r in rows} for rows in selection['cohorts']]
    return dict(cohorts=out,shared_physical_targets_between_cohorts=len(sites[0]&sites[1]),
        distinct_families_are_not_independent=True,exchanges=0,permutation_laws=0)
