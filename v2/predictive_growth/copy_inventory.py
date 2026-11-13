"""B6fi explicit event ancestry and bounded circuit-coherent donor controls."""
import itertools,re
from collections import Counter,defaultdict


def render(tokens,values):
    return ''.join(str(values[t]) if isinstance(t,int) else t for t in tokens)


def inventory(word):
    return [dict(length=n,word=w,count=c) for (n,w),c in sorted(Counter((len(w),w) for w in re.findall('[01]+',word)).items())]


def build(guard=lambda:None):
    nodes=[]
    def birth(label,value):
        nodes.append(dict(op='birth',label=label,value=value));return len(nodes)-1
    def prune(tokens):
        word=render(tokens,[n['value'] for n in nodes]);out=[];pos=0
        for m in re.finditer(r'\([01]+\)',word):
            guard();out.extend(tokens[pos:m.start()]);inputs=tokens[m.start()+1:m.end()-1]
            nodes.append(dict(op='and',inputs=inputs,value=int(all(nodes[i]['value'] for i in inputs))))
            out.append(len(nodes)-1);pos=m.end()
        return out+tokens[pos:]
    snapshots=[[]];frames=[];stages=[]
    for n in range(1,5):
        guard();base=snapshots[-1]+[birth(f'n{n}:base',0)]
        frame=['(']+base+[')',birth(f'n{n}:suffix',1)];frames.append(frame)
        if n==4:break
        current=frame;projected=[]
        while True:
            projected.append(current);after=prune(current)
            if after==current:break
            current=after
        stages.append(projected)
        snapshots.append(base+[t for s in projected for t in s]+[birth(f'n{n}:terminal',0)])
    root=frames[-1];positions=defaultdict(list)
    for i,t in enumerate(root):
        if isinstance(t,int):positions[t].append(i)
    return dict(nodes=nodes,frames=frames,stages=stages,snapshots=snapshots,root=root,
        source=render(root,[n['value'] for n in nodes]),roots=[i for i,n in enumerate(nodes) if n['op']=='birth'],
        copy_classes=[dict(origin=i,positions=p) for i,p in sorted(positions.items())])


def execute(guard=lambda:None):
    cert=build(guard);nodes=cert['nodes'];roots=cert['roots'];target=inventory(cert['source'])
    reachable=set(t for t in cert['root'] if isinstance(t,int));pending=list(reachable)
    while pending:
        for j in nodes[pending.pop()].get('inputs',[]):
            if j not in reachable:reachable.add(j);pending.append(j)
    if set(roots)!={i for i in reachable if nodes[i]['op']=='birth'}:raise ValueError('Unused birth outside source closure')
    if len(roots)>16:raise ValueError('Birth-variable cap')
    admissible=[];examined=0
    for bits in itertools.product((0,1),repeat=len(roots)):
        guard();values=[];assignment=dict(zip(roots,bits))
        for i,node in enumerate(nodes):
            values.append(assignment[i] if node['op']=='birth' else int(all(values[j] for j in node['inputs'])))
        word=render(cert['root'],values);examined+=1
        if inventory(word)==target:admissible.append(dict(assignment_bits=''.join(map(str,bits)),word=word))
    observed=''.join(str(nodes[i]['value']) for i in roots)
    if not any(a['assignment_bits']==observed and a['word']==cert['source'] for a in admissible):raise ValueError('Observed assignment missing')
    words=sorted(set(a['word'] for a in admissible))
    return dict(certificate=cert,search=dict(assignments_examined=examined,root_count=len(roots),admissible=admissible,
        distinct_words=words,observed_assignment=observed,inventory=target,status='mobile' if len(words)>1 else 'blocked'))
