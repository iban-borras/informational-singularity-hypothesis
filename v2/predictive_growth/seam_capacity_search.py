"""B6ew fixed actual seam contexts; exact inverse supports and pool constraints."""
from collections import Counter,defaultdict
from .historical_bridge_certificate import require
from .rank_group_lineage import boundary


def pool(rope,frame,support,guard=lambda:None):
    rows=[]
    require(len(support['origins'])==117,'Fixed origin pool')
    for i,o in enumerate(support['origins']):
        guard();a,z=o['origin'];w=o['word'];require(w[0]=='(' and w[-1]==')' and set(w[1:-1])<=set('01') and len(w)<=512,'Pool primitive leaf')
        sites=[[a+1,z+1],[a+90362617151,z+90362617151]]
        for x,y in sites:require(rope.expand(rope.sub(frame,x,y),512)==w,'Both mandatory words')
        rows.append(dict(id=i,word=w,sites=sites))
    sites=sorted(s for o in rows for s in o['sites']);require(all(a[1]<=b[0] for a,b in zip(sites,sites[1:])),'Disjoint pool')
    for o in rows:o['allowed']=sorted({p['word'] for p in rows if len(p['word'])==len(o['word']) and p['word'].count('1')==o['word'].count('1')})
    return rows


def solve(pool,requirements,cap=100000,guard=lambda:None):
    counts=Counter(o['word'] for o in pool);byid={o['id']:o for o in pool}
    eligible={int(k):[w for w in byid[int(k)]['allowed'] if all(w[p]=='1' for p in offsets)] for k,offsets in requirements.items()}
    order=sorted(eligible,key=lambda i:(len(eligible[i]),i));states=0;chosen={};hit=False
    def visit(j):
        nonlocal states,hit
        guard()
        states+=1
        if states>cap:hit=True;return False
        if j==len(order):return True
        i=order[j]
        for w in eligible[i]:
            if counts[w]:
                counts[w]-=1;chosen[i]=w
                if visit(j+1):return True
                counts[w]+=1;chosen.pop(i)
            if hit:return False
        return False
    found=visit(0)
    if not found:return dict(status='unresolved-state-cap' if hit else 'joint-infeasible',states=states)
    for o in pool:
        if o['id'] in chosen:continue
        w=next((w for w in o['allowed'] if counts[w]),None);require(w is not None,'Fill remainder')
        chosen[o['id']]=w;counts[w]-=1
    require(not any(counts.values()),'Exact full inventory')
    return dict(status='joint-feasible',states=states,assignment=[chosen[o['id']] for o in pool])


def contexts(rope,frame,prefix,cert,plan,pool,guard=lambda:None):
    n=rope.nodes[prefix].chars;out=[];byid={o['id']:o for o in pool}
    for segment in cert['segments'][1:]:
        guard();seam=segment['output'][0];left=rope.nodes[rope.sub(prefix,0,seam)];right=rope.nodes[rope.sub(prefix,seam,n)]
        row=dict(seam=seam)
        if left.last!='(' or right.first!=')' or left.tail==0 or right.head==0:
            row.update(status='no-primitive-bit-interior-crossing');out.append(row);continue
        a,z=seam-left.tail-1,seam+right.head+1;row['leaf']=[a,z]
        if [a,z]==[229072718,229072825]:row['status']='excluded-old-target';out.append(row);continue
        if z-a-2>512 or not 0<=a<z<=499990000:
            row['status']='unresolved-target-cap-or-coverage';out.append(row);continue
        word=rope.expand(rope.sub(prefix,a,z),514);require(word[0]=='(' and word[-1]==')' and set(word[1:-1])<=set('01'),'Complete target')
        row['word']=word;tokens=[];requirements=defaultdict(set);constants=[]
        for p in range(a+1,z-1):
            guard();s=next(s for s in cert['segments'] if s['output'][0]<=p<s['output'][1]);c=plan['chunks'][s['chunk']]
            chunk=rope.sub(frame,c['start'],c['stop']);q=p-s['output'][0]+s['drop']
            u,v=boundary(rope,chunk,q),boundary(rope,chunk,q+1);x,y=c['start']+u,c['start']+v
            target_bit=word[p-a];origin=None;offset=None
            if v-u==1:
                kind='copy';require(rope.expand(rope.sub(frame,x,y),1)==target_bit,'Copied source bit')
                for o in pool:
                    site=next((t for t in o['sites'] if t[0]<x<t[1]-1),None)
                    if site is not None:origin=o['id'];offset=x-site[0];requirements[origin].add(offset);break
                if origin is None:constants.append(dict(position=p,value=int(target_bit),reason='outside-fixed-pool'))
            else:
                kind='and';inner=rope.nodes[rope.sub(frame,x+1,y-1)]
                require(inner.chars==inner.bits and inner.bits>0 and rope.expand(rope.sub(frame,x,x+1),1)=='(' and rope.expand(rope.sub(frame,y-1,y),1)==')','Complete source primitive')
                require(int(inner.bits==inner.ones)==int(target_bit),'Source AND')
                # If this leaf is in the pool, same mask/ones fixes its AND; otherwise complement fixes it.
                matched=[o['id'] for o in pool if [x,y] in o['sites']]
                origin=matched[0] if matched else None
                constants.append(dict(position=p,value=int(target_bit),reason='complete-leaf-same-AND' if matched else 'outside-fixed-pool'))
            tokens.append(dict(position=p,chunk=c['id'],q=q,source=[x,y],kind=kind,value=int(target_bit),origin=origin,offset=offset))
        req={str(i):sorted(v) for i,v in sorted(requirements.items())};filters=[]
        for i,offsets in req.items():
            o=byid[int(i)];eligible=[w for w in o['allowed'] if all(w[k]=='1' for k in offsets)]
            filters.append(dict(origin=int(i),distinct_required=len(offsets),available_ones=o['word'].count('1'),capacity_pass=len(offsets)<=o['word'].count('1'),eligible_texts=eligible))
        fixedzeros=sum(c['value']==0 for c in constants)
        row.update(tokens=tokens,requirements=req,filters=filters,constants=constants,fixed_zero_terms=fixedzeros,
            capacity_pass=all(f['capacity_pass'] for f in filters),exact_text_pass=all(f['eligible_texts'] for f in filters),original_AND=int('0' not in word))
        if row['original_AND']:row['status']='already-active'
        elif fixedzeros or not row['capacity_pass'] or not row['exact_text_pass']:row['status']='blocked-before-joint-search'
        else:
            row['joint']=solve(pool,req,guard=guard);row['status']=row['joint']['status']
            if row['status']=='joint-feasible':
                assigned=row['joint']['assignment'];require(Counter(assigned)==Counter(o['word'] for o in pool),'Label margins')
                replacements=sorted((site[0],site[1],w) for o,w in zip(pool,assigned) if w!=o['word'] for site in o['sites'])
                pieces=[];cursor=0
                for x,y,w in replacements:pieces.extend([rope.sub(frame,cursor,x),rope.text(w)]);cursor=y
                pieces.append(rope.sub(frame,cursor,rope.nodes[frame].chars));alt=rope.join(pieces);parts=[]
                for s in cert['segments']:
                    c=plan['chunks'][s['chunk']];pruned,_=rope.prune(rope.sub(alt,c['start'],c['stop']))
                    require(rope.nodes[pruned].chars==s['pruned_chars'],'Fixed mask length')
                    parts.append(rope.sub(pruned,s['drop'],s['pruned_chars']))
                altprefix=rope.join(parts);altword=rope.expand(rope.sub(altprefix,a,z),514)
                require(altword[0]=='(' and altword[-1]==')' and set(altword[1:-1])=={'1'},'Physical target activation')
                row['physical_witness']=dict(target_word=altword,changed_origins=sum(a!=o['word'] for a,o in zip(assigned,pool)),changed_sites=len(replacements),target_AND=1)
        out.append(row)
    return out


def fixtures():
    from .historical_rope import Rope
    import re
    cases=0
    for word in ['((01)10)(11)','(01)101(','((10)0)(01)','00(11)01)']:
        r=Rope();root=r.text(word);p,_=r.prune(root);text=r.expand(p)
        for q,ch in enumerate(text):
            a,z=boundary(r,root,q),boundary(r,root,q+1);piece=word[a:z]
            reduced=re.sub(r'\(([01]+)\)',lambda m:str(int('0' not in m[1])),piece)
            require(reduced==ch,'Inverse support literal');cases+=1
    p=[dict(id=0,word='(01)',allowed=['(01)','(10)']),dict(id=1,word='(10)',allowed=['(01)','(10)'])]
    require(solve(p,{'0':[1],'1':[1]})['status']=='joint-infeasible','Shared donor conflict')
    require(solve(p,{'0':[1]})['status']=='joint-feasible','Feasible donor')
    require(solve(p,{'0':[1]},0)['status']=='unresolved-state-cap','State cap')
    require(solve(p,{'0':[1,2]})['status']=='joint-infeasible','Required count exceeds ones')
    q=[dict(id=0,word='(0011)',allowed=['(0011)','(0101)']),dict(id=1,word='(0101)',allowed=['(0011)','(0101)'])]
    require(solve(q,{'0':[1]})['status']=='joint-infeasible','Capacity passes but exact texts fail')
    require(solve(p,{'0':sorted(set([1,1]))})['status']=='joint-feasible','Shared alias counted once')
    return dict(status='passed',literal_supports=cases,joint_cases=6)
