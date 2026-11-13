"""B6fk prefixed cost-first post-H ladder and sound domain deletion proofs."""
import re,math
from collections import Counter,defaultdict
from .copy_inventory import render
from .post_h_inventory import certificate,relaxed


def parent(depth,guard=lambda:None):
    assert 1<=depth<=6
    nodes=[];snapshots=[[]];frames=[];stages=[]
    def birth(label,value):
        nodes.append(dict(op='birth',label=label,value=value));return len(nodes)-1
    for n in range(1,depth+1):
        guard();base=snapshots[-1]+[birth(f'n{n}:base',0)]
        current=['(']+base+[')',birth(f'n{n}:suffix',1)];frames.append(current)
        if n==depth:break
        projected=[]
        while True:
            guard();projected.append(current);text=render(current,[x['value'] for x in nodes]);following=[];start=0
            for m in re.finditer(r'\([01]+\)',text):
                following.extend(current[start:m.start()]);inputs=current[m.start()+1:m.end()-1]
                nodes.append(dict(op='and',inputs=inputs,value=int(all(nodes[i]['value'] for i in inputs))))
                following.append(len(nodes)-1);start=m.end()
            following.extend(current[start:])
            if following==current:break
            current=following
        stages.append(projected);snapshots.append(base+[t for stage in projected for t in stage]+[birth(f'n{n}:terminal',0)])
    root=frames[-1];positions=defaultdict(list)
    for i,t in enumerate(root):
        if type(t) is int:positions[t].append(i)
    return dict(nodes=nodes,frames=frames,stages=stages,snapshots=snapshots,root=root,
        source=render(root,[x['value'] for x in nodes]),roots=[i for i,x in enumerate(nodes) if x['op']=='birth'],
        copy_classes=[dict(origin=i,positions=p) for i,p in sorted(positions.items())])


def prepare(depth,trace,guard=lambda:None):
    p=parent(depth,guard);raw=[];kept=[]
    for chunk in trace['chunks']:
        for local,t in enumerate(chunk['tokens']):
            pos=len(raw);raw.append(dict(raw_position=pos,local=local,**t))
            if local>=chunk['drop']:kept.append(pos)
    trim=dict(raw_tokens=raw,retained_raw_positions=kept,deleted_raw_positions=sorted(set(range(len(raw)))-set(kept)))
    return p,certificate(dict(certificate=p),trace,trim)


def slots(cert):
    return [dict(start=m.start(),stop=m.end(),observed=m[0],origins=cert['root'][m.start():m.end()]) for m in re.finditer('[01]+',cert['source'])]


def cost(cert):
    rows=slots(cert);counts=Counter(r['observed'] for r in rows);sizes=Counter(len(r['observed']) for r in rows);total=1
    for length,size in sorted(sizes.items()):
        number=math.factorial(size)
        for word,n in counts.items():
            if len(word)==length:number//=math.factorial(n)
        total*=number
    return dict(chars=len(cert['source']),runs=len(rows),largest_length_group=max(sizes.values(),default=0),run_assignments=total,
        birth_variables=len(cert['roots']),birth_assignments=2**len(cert['roots']),C1_old_caps_eligible=total<=100000 and max(sizes.values(),default=0)<=8,
        C2_old_birth_cap_eligible=len(cert['roots'])<=16)


def compatible(origins,word):
    values={}
    for origin,bit in zip(origins,word):
        if origin in values and values[origin]!=bit:return False
        values[origin]=bit
    return True


def propagate(cert,guard=lambda:None):
    rows=slots(cert);counts=Counter(r['observed'] for r in rows)
    domains=[sorted(w for w in counts if len(w)==len(r['observed']) and compatible(r['origins'],w)) for r in rows]
    initial=[list(d) for d in domains];actions=[];rounds=0
    def remove(slot,words,rule,word=None):
        if not words:return
        domains[slot]=[w for w in domains[slot] if w not in words]
        assert rows[slot]['observed'] in domains[slot]
        action=dict(rule=rule,slot=slot,removed=sorted(words))
        if word is not None:action['word']=word
        actions.append(action)
    while True:
        guard();rounds+=1;before=len(actions);allowed={}
        for row,domain in zip(rows,domains):
            for offset,origin in enumerate(row['origins']):
                values={w[offset] for w in domain}
                allowed[origin]=allowed.get(origin,{'0','1'})&values
        assert all(allowed.values())
        for i,(row,domain) in enumerate(zip(rows,domains)):
            remove(i,[w for w in domain if any(bit not in allowed[o] for o,bit in zip(row['origins'],w))],'copy')
        for word,target in sorted(counts.items()):
            guard();minimum=sum(d==[word] for d in domains);maximum=sum(word in d for d in domains)
            assert minimum<=target<=maximum
            if minimum==target:
                for i,d in enumerate(domains):
                    if len(d)>1 and word in d:remove(i,[word],'saturated',word)
            if maximum==target:
                for i,d in enumerate(domains):
                    if word in d:remove(i,[w for w in d if w!=word],'required',word)
        if before==len(actions):break
        assert rounds<=sum(map(len,initial))+2
    singleton=all(len(d)==1 for d in domains)
    if singleton:
        assert Counter(d[0] for d in domains)==counts
        assert all(d[0]==r['observed'] for d,r in zip(domains,rows))
    return dict(slots=rows,inventory=[dict(word=w,count=n) for w,n in sorted(counts.items())],initial_domains=initial,actions=actions,
        final_domains=domains,rounds=rounds,status='singleton' if singleton else 'incomplete')


def finish(cert,estimate,proof,guard=lambda:None):
    if proof['status']=='singleton':return dict(C1='singleton-by-proof',C1_words=[cert['source']],C2_words='singleton-by-inclusion',C2_assignment_count=None,enumerated=0)
    if not estimate['C1_old_caps_eligible']:return dict(C1='unresolved-cost-cap',C1_words=None,C2_words='unresolved',C2_assignment_count=None,enumerated=0)
    total,words=relaxed(cert,guard)
    assert total==estimate['run_assignments'] and cert['source'] in words
    return dict(C1='singleton-by-enumeration' if len(words)==1 else 'mobile-relaxed',C1_words=words,
        C2_words='singleton-by-inclusion' if len(words)==1 else 'unresolved',C2_assignment_count=None,enumerated=total)
