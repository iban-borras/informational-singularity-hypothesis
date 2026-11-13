"""B6fh necessary donor gate; no genealogy or H evaluation."""
import re
from collections import defaultdict


def census(source, guard=lambda: None):
    if not source or len(source)>4096 or set(source)-set('01()'):
        raise ValueError('Bounded binary parenthesis source required')
    stack=[]; groups=[]
    for i,c in enumerate(source):
        guard()
        if c=='(':stack.append(i)
        elif c==')':
            if not stack:raise ValueError('Unbalanced source')
            groups.append((stack.pop(),i+1))
    if stack:raise ValueError('Unbalanced source')
    spans=[('group',a,b) for a,b in sorted(groups)]
    spans += [('run',m.start(),m.end()) for m in re.finditer('[01]+',source)]
    units=[]; buckets=defaultdict(list)
    for kind,a,b in spans:
        word=source[a:b];mask=re.sub('[01]','*',word)
        units.append(dict(kind=kind,start=a,stop=b,word=word,mask=mask,length=len(word),ones=word.count('1')))
        buckets[kind,mask,len(word)].append(len(units)-1)
    classes=[];pairs=[]
    for (kind,mask,length),members in sorted(buckets.items()):
        words=defaultdict(list)
        for i in members:words[units[i]['word']].append(i)
        classes.append(dict(kind=kind,mask=mask,length=length,ones=None,members=members,
                            words=[dict(word=w,members=ids) for w,ids in sorted(words.items())]))
        for k,i in enumerate(members):
            for j in members[k+1:]:
                guard();u,v=units[i],units[j]
                if u['word']!=v['word'] and (u['stop']<=v['start'] or v['stop']<=u['start']):pairs.append([i,j])
    pairs.sort()
    n=sum(len(c['words'])>1 for c in classes)
    return dict(units=units,classes=classes,pairs=pairs,summary=dict(groups=len(groups),runs=len(spans)-len(groups),
        classes=len(classes),nontrivial_classes=n,distinct_disjoint_pairs=len(pairs),
        status='distinct_donors_found' if n else 'semantic_identity_only'))
