"""B6fj two exact post-H inventory domains on a saved fixed topology."""
import copy,itertools,math,re
from collections import Counter,defaultdict
from .copy_inventory import render,inventory


def certificate(parent,trace,trim):
    prior=parent['certificate'];nodes=copy.deepcopy(prior['nodes']);raw=[];kept=[]
    for chunk in trace['chunks']:
        for local,t in enumerate(chunk['tokens']):
            pos=len(raw);a,z=t['source'];origin=None
            if t['kind']=='and':
                inputs=prior['root'][a+1:z-1]
                assert inputs and all(type(i) is int for i in inputs)
                origin=len(nodes);nodes.append(dict(op='and',inputs=inputs,value=int(all(nodes[i]['value'] for i in inputs)),
                    event=dict(chunk=chunk['id'],local=local,raw_position=pos)))
                assert str(nodes[-1]['value'])==t['value']
            elif t['value'] in '01':
                assert z==a+1;origin=prior['root'][a];assert type(origin) is int
                assert str(nodes[origin]['value'])==t['value']
            raw.append(dict(raw_position=pos,chunk=chunk['id'],local=local,kind=t['kind'],source=t['source'],value=t['value'],origin=origin))
            if local>=chunk['drop']:kept.append(pos)
    assert kept==trim['retained_raw_positions']
    assert [{k:v for k,v in t.items() if k!='origin'} for t in raw]==trim['raw_tokens']
    root=[raw[p]['origin'] if raw[p]['origin'] is not None else raw[p]['value'] for p in kept]
    source=render(root,[n['value'] for n in nodes]);assert source==trace['actual']
    positions=defaultdict(list)
    for i,t in enumerate(root):
        if type(t) is int:positions[t].append(i)
    reachable=set(positions);pending=list(reachable)
    while pending:
        for j in nodes[pending.pop()].get('inputs',[]):
            if j not in reachable:reachable.add(j);pending.append(j)
    return dict(nodes=nodes,parent_nodes=len(prior['nodes']),roots=prior['roots'],root=root,source=source,raw=raw,
        retained_raw_positions=kept,copy_classes=[dict(origin=i,positions=p) for i,p in sorted(positions.items())],
        active_births=sorted(i for i in reachable if nodes[i]['op']=='birth'))


def relaxed(cert,guard=lambda:None):
    runs=[(m.start(),m.end(),m[0]) for m in re.finditer('[01]+',cert['source'])];groups=defaultdict(list)
    for i,(a,z,w) in enumerate(runs):groups[len(w)].append(i)
    options=[];total=1
    for length,ids in sorted(groups.items()):
        if len(ids)>8:raise ValueError('Run-group factorial cap')
        words=[runs[i][2] for i in ids];count=math.factorial(len(words))
        for n in Counter(words).values():count//=math.factorial(n)
        total*=count
        if total>100000:raise ValueError('Permutation cap')
        options.append((ids,sorted(set(itertools.permutations(words)))))
    accepted=[];examined=0
    for choices in itertools.product(*(o[1] for o in options)):
        guard();chars=list(cert['source'])
        for (ids,_),words in zip(options,choices):
            for i,w in zip(ids,words):a,z,_=runs[i];chars[a:z]=w
        examined+=1
        if all(len({chars[p] for p in c['positions']})==1 for c in cert['copy_classes']):accepted.append(''.join(chars))
    assert examined==total and len(accepted)==len(set(accepted))
    return total,sorted(accepted)


def execute(parent,trace,trim,guard=lambda:None):
    cert=certificate(parent,trace,trim);target=inventory(cert['source']);total,words=relaxed(cert,guard)
    roots=cert['roots'];nodes=cert['nodes'];admissible=[];examined=0
    if len(roots)>16:raise ValueError('Birth cap')
    for bits in itertools.product((0,1),repeat=len(roots)):
        guard();assignment=dict(zip(roots,bits));values=[]
        for i,node in enumerate(nodes):values.append(assignment[i] if node['op']=='birth' else int(all(values[j] for j in node['inputs'])))
        word=render(cert['root'],values);examined+=1
        if inventory(word)==target:admissible.append(dict(assignment_bits=''.join(map(str,bits)),word=word))
    coherent=sorted({a['word'] for a in admissible});observed=''.join(str(nodes[i]['value']) for i in roots)
    assert cert['source'] in words and any(a['assignment_bits']==observed and a['word']==cert['source'] for a in admissible)
    assert set(coherent)<=set(words)
    return dict(certificate=cert,search=dict(inventory=target,relaxed_total=total,relaxed_words=words,
        coherent_examined=examined,coherent_assignments=admissible,coherent_words=coherent,observed_assignment=observed))
