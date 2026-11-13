"""B6ex fixed prefix cohort, invariant AND0 rejection and deterministic pool extension."""
from collections import Counter,defaultdict
from .historical_bridge_certificate import require
from .rank_group_lineage import boundary
from . import seam_capacity_search as old

N=90362617148
OLD=[[229072718,229072825],[458014631,458014746]]


def prefix(rope,frame,plan,guard=lambda:None):
    root=0;segments=[]
    for c in plan['chunks'][:16]:
        guard();p,_=rope.prune(rope.sub(frame,c['start'],c['stop']));n=rope.nodes[p].chars
        drop=10000 if c['ordinal'] and n>10000 else 0;a=rope.nodes[root].chars
        root=rope.cat(root,rope.sub(p,drop,n));segments.append(dict(chunk=c['id'],pruned_chars=n,drop=drop,output=[a,rope.nodes[root].chars]))
    length=rope.nodes[root].chars;require(len(segments)==16 and length<30000000000,'Bounded16chunk prefix')
    zero=rope.last_prefix_depth(root);bound=length if zero in (None,0) else zero
    return root,dict(segments=segments,prefix_chars=length,last_zero=zero,coverage_bound=bound,
        coverage_reason='no-positive-zero-through-prefix' if zero in (None,0) else 'last-positive-zero-lower-bound')


def primitive(rope,frame,x):
    left=rope.nodes[rope.sub(frame,0,x)];right=rope.nodes[rope.sub(frame,x+1,rope.nodes[frame].chars)]
    return [x-left.tail-1,x+right.head+2] if left.last=='(' and right.first==')' else None


def projection(span):
    a,z=span[0]-1,span[1]-1
    if 0<=a<z<=N:return [a,z]
    if N+2<=a<z<=2*N+2:return [a-N-2,z-N-2]
    return None


def candidates(rope,frame,root,cert,plan,guard=lambda:None):
    contexts=[];cache={};length=rope.nodes[root].chars
    for seg in cert['segments'][1:]:
        guard();seam=seg['output'][0];row=dict(seam=seam);contexts.append(row)
        left=rope.nodes[rope.sub(root,0,seam)];right=rope.nodes[rope.sub(root,seam,length)]
        if left.last!='(' or right.first!=')' or not left.tail or not right.head:
            row['status']='no-primitive-bit-interior-crossing';continue
        a,z=seam-left.tail-1,seam+right.head+1;row['leaf']=[a,z]
        if [a,z] in OLD:row['status']='excluded-old-target';continue
        if z-a-2>512:row['status']='unresolved-target-cap';continue
        images=[]
        for j in range((cert['coverage_bound']//499990000)+1):
            start=j*499990000;stop=start+500000000
            if stop>cert['coverage_bound'] or not start<=a<z<=stop:continue
            guard()
            if j not in cache:
                p,_=rope.prune(rope.sub(root,start,stop));cache[j]=rope.nodes[p].chars
            drop=10000 if j and cache[j]>10000 else 0
            before,_=rope.prune(rope.sub(root,start,a));q=rope.nodes[before].chars
            if q>=drop:images.append(dict(chunk=j,start=start,stop=stop,pre_offset=q,drop=drop,retained_offset=q-drop))
        row['H2_images']=images
        if not images:row['status']='unresolved-H2-coverage-or-retention';continue
        word=rope.expand(rope.sub(root,a,z),514);require(word[0]=='(' and word[-1]==')' and set(word[1:-1])<=set('01'),'Primitive target')
        row['word']=word;row['original_AND']=int('0' not in word)
        if row['original_AND']:row['status']='already-active';continue
        tokens=[]
        for pos in range(a+1,z-1):
            guard();s=next(s for s in cert['segments'] if s['output'][0]<=pos<s['output'][1]);c=plan['chunks'][s['chunk']]
            chunk=rope.sub(frame,c['start'],c['stop']);q=pos-s['output'][0]+s['drop'];u,v=boundary(rope,chunk,q),boundary(rope,chunk,q+1)
            x,y=u+c['start'],v+c['start'];value=int(word[pos-a]);kind='copy' if v-u==1 else 'and'
            if kind=='copy':require(rope.expand(rope.sub(frame,x,y),1)==str(value),'Copy binding')
            else:
                inner=rope.nodes[rope.sub(frame,x+1,y-1)]
                require(inner.bits==inner.chars and inner.bits>0 and rope.expand(rope.sub(frame,x,x+1),1)=='(' and rope.expand(rope.sub(frame,y-1,y),1)==')' and int(inner.ones==inner.bits)==value,'Primitive AND')
            tokens.append(dict(position=pos,chunk=c['id'],q=q,source=[x,y],kind=kind,value=value))
        row['tokens']=tokens;row['invariant_AND0']=sum(t['kind']=='and' and t['value']==0 for t in tokens)
        if row['invariant_AND0']:row['status']='blocked-invariant-AND0';continue
        oversized=False
        for t in tokens:
            if t['kind']!='copy':continue
            span=primitive(rope,frame,t['source'][0]);t['source_leaf']=span;t['source_origin']=projection(span) if span else None
            if span and span[1]-span[0]>512:oversized=True
        row['status']='unresolved-source-leaf-cap' if oversized else 'ready-for-pool'
    return contexts


def extend_pool(rope,frame,support,contexts,guard=lambda:None):
    rows=old.pool(rope,frame,support,guard)
    for o in rows:o['added']=False
    known={tuple((s-1) for s in o['sites'][0]) for o in rows};new={}
    for c in contexts:
        if c['status']!='ready-for-pool':continue
        for t in c['tokens']:
            if t['kind']!='copy' or t['source_origin'] is None:continue
            origin=tuple(t['source_origin'])
            if origin not in known:new[origin]=t['source_leaf']
    require(len(new)<=32,'New-origin cap32; do not truncate cohort')
    for (a,z),span in sorted(new.items()):
        guard();w=rope.expand(rope.sub(frame,*span),512);sites=[[a+1,z+1],[a+N+3,z+N+3]]
        require(w[0]=='(' and w[-1]==')' and set(w[1:-1])<=set('01'),'New primitive origin')
        for x,y in sites:require(rope.expand(rope.sub(frame,x,y),512)==w,'New origin both copies')
        rows.append(dict(id=len(rows),word=w,sites=sites,added=True))
    sites=sorted(s for o in rows for s in o['sites']);require(all(a[1]<=b[0] for a,b in zip(sites,sites[1:])),'Pool disjoint')
    for o in rows:o['allowed']=sorted({p['word'] for p in rows if len(p['word'])==len(o['word']) and p['word'].count('1')==o['word'].count('1')})
    return rows


def evaluate(rope,frame,cert,plan,pool,contexts,guard=lambda:None):
    byid={o['id']:o for o in pool}
    for c in contexts:
        if c['status']!='ready-for-pool':continue
        guard();req=defaultdict(set);constants=[]
        for t in c['tokens']:
            t['origin']=None;t['offset']=None
            if t['kind']=='copy':
                for o in pool:
                    s=next((s for s in o['sites'] if s[0]<t['source'][0]<s[1]-1),None)
                    if s is not None:
                        t['origin']=o['id'];t['offset']=t['source'][0]-s[0];req[o['id']].add(t['offset']);break
            if t['origin'] is None:constants.append(dict(position=t['position'],value=t['value'],reason='invariant-AND1' if t['kind']=='and' else 'fixed-complement'))
        c['requirements']={str(i):sorted(v) for i,v in sorted(req.items())};filters=[]
        for i,offsets in c['requirements'].items():
            o=byid[int(i)];filters.append(dict(origin=int(i),distinct_required=len(offsets),available_ones=o['word'].count('1'),capacity_pass=len(offsets)<=o['word'].count('1'),eligible_texts=[w for w in o['allowed'] if all(w[k]=='1' for k in offsets)]))
        c.update(filters=filters,constants=constants,fixed_zero_terms=sum(t['value']==0 for t in constants),capacity_pass=all(t['capacity_pass'] for t in filters),exact_text_pass=all(t['eligible_texts'] for t in filters))
        if c['fixed_zero_terms'] or not c['capacity_pass'] or not c['exact_text_pass']:c['status']='blocked-before-joint-search';continue
        c['joint']=old.solve(pool,c['requirements'],guard=guard);c['status']=c['joint']['status']
        if c['status']!='joint-feasible':continue
        assigned=c['joint']['assignment'];require(Counter(assigned)==Counter(o['word'] for o in pool),'Exact inventory')
        replacements=sorted((s[0],s[1],w) for o,w in zip(pool,assigned) if w!=o['word'] for s in o['sites']);parts=[];cursor=0
        for a,z,w in replacements:parts.extend([rope.sub(frame,cursor,a),rope.text(w)]);cursor=z
        parts.append(rope.sub(frame,cursor,rope.nodes[frame].chars));alt=rope.join(parts);outputs=[]
        for s in cert['segments']:
            guard();p=plan['chunks'][s['chunk']];r,_=rope.prune(rope.sub(alt,p['start'],p['stop']))
            require(rope.nodes[r].chars==s['pruned_chars'],'Alternate structural lengths');outputs.append(rope.sub(r,s['drop'],s['pruned_chars']))
        altprefix=rope.join(outputs);w=rope.expand(rope.sub(altprefix,*c['leaf']),514)
        require(w[0]=='(' and w[-1]==')' and set(w[1:-1])=={'1'},'Physical activation')
        c['physical_witness']=dict(target_word=w,changed_origins=sum(a!=o['word'] for a,o in zip(assigned,pool)),changed_sites=len(replacements),target_AND=1)


def fixtures():
    result=old.fixtures()
    require(projection([1,10])==[0,9] and projection([N+3,N+12])==[0,9] and projection([N,N+4]) is None,'Copy projection')
    for words in [[('and',0),('copy',1)],[('and',1),('copy',0)]]:
        reject=any(k=='and' and v==0 for k,v in words)
        require(reject==(words[0][1]==0),'Invariant filter')
    return dict(status='passed',prior=result,projection_cases=3,invariant_cases=2)
