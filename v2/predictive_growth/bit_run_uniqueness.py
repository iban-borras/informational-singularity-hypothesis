"""B6ez exact compositional maximal-run census and fixed catalog."""
from collections import Counter,defaultdict
import re
from .historical_bridge_certificate import require


def classify(w):
    if w in ('0','1'):return dict(family='singleton',parameter=int(w))
    k=len(w)//2
    if k>=1 and w=='10'*k:return dict(family='A',parameter=k)
    if k>=1 and w=='10'*k+'0':return dict(family='B',parameter=k)
    m=2
    while m*m+3*m-3<=len(w):
        if m*m+3*m-3==len(w) and w=='0'+''.join('0'+'10'*k+'0' for k in range(2,m+1)):return dict(family='C',parameter=m)
        m+=1
    return None


def atom(c):
    if c in ('0','1'):return (c,c,None,None,Counter())
    if not c:return ('','',None,None,Counter())
    return ('','',c,c,Counter())


def merge(a,b):
    ah,at,af,al,ac=a;bh,bt,bf,bl,bc=b
    if af is None and bf is None:
        w=ah+bh;out=(w,w,None,None,Counter())
    elif af is None:out=(ah+bh,bt,bf,bl,bc.copy())
    elif bf is None:out=(ah,at+bt,af,al,ac.copy())
    else:
        c=ac+bc;w=at+bh
        if w:c[(al,w,bf)]+=1
        out=(ah,bt,af,bl,c)
    require(max(len(out[0]),len(out[1]))<=16384 and len(out[4])<=10000,'Run-summary cap')
    return out


def finish(s):
    h,t,f,l,c=s;c=c.copy()
    if f is None:
        if h:c[('#',h,'#')]+=1
    else:
        if h:c[('#',h,f)]+=1
        if t:c[(l,t,'#')]+=1
    require(all(len(w)<=16384 for _,w,_ in c),'Whole run cap')
    return c


def census(g,root,guard=lambda:None):
    require(len(g.nodes)<=100000,'Graph node cap');memo={}
    def visit(i):
        if i in memo:return memo[i]
        guard();n=g.nodes[i]
        if n.kind in ('0','1'):s=atom(n.kind)
        elif n.kind=='wrap':s=merge(merge(atom('('),visit(n.children[0])),atom(')'))
        else:
            s=atom('')
            for child in n.children:s=merge(s,visit(child))
        memo[i]=s;return s
    return finish(visit(root))


def rows(counter):return [dict(left=a,word=w,right=z,count=n) for (a,w,z),n in sorted(counter.items())]


def diagnose(counter):
    words=Counter()
    for (a,w,z),n in counter.items():
        if (a,z)!=('(',')'):words[w]+=n
    classes=defaultdict(list)
    for w,n in sorted(words.items()):classes[(len(w),w.count('1'))].append(dict(word=w,count=n,catalog=classify(w)))
    return dict(physical_nonprimitive_runs=sum(words.values()),distinct_nonprimitive_words=len(words),classes=[dict(length=l,ones=o,words=ws) for (l,o),ws in sorted(classes.items())],catalog_misses=[w for w in sorted(words) if classify(w) is None],collisions=[dict(length=l,ones=o,words=ws) for (l,o),ws in sorted(classes.items()) if len(ws)>1])


def literal_counter(w):
    return Counter((w[m.start()-1] if m.start() else '#',m[0],w[m.end()] if m.end()<len(w) else '#') for m in re.finditer('[01]+',w))


def literal_frame(depth,guard=lambda:None):
    w=''
    for _ in range(depth):
        guard();base=w+'0';f='('+base+')1';initial=len(f);parts=[base]
        while True:
            guard();parts.append(f);n=re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0][1:-1])),f)
            if n==f or len(n)==1:break
            f=n
        if initial<=100000000:parts.append('0')
        w=''.join(parts);require(len(w)<=2<<20,'Literal cap')
    return '('+w+'0)1'


def fixtures():
    import itertools
    cases=0
    for size in range(6):
        for chars in itertools.product('01()',repeat=size):
            w=''.join(chars);s=atom('')
            for c in w:s=merge(s,atom(c))
            require(finish(s)==literal_counter(w),'All short words census');cases+=1
    d=diagnose(literal_counter('(1)01(1)10(1)'));require(any(c['length']==2 and c['ones']==1 for c in d['collisions']),'Matched marginals counterexample')
    for k in range(1,33):require(classify('10'*k)['family']=='A' and classify('10'*k+'0')['family']=='B','Alternating catalog')
    for m in range(2,33):
        w='0'+''.join('0'+'10'*k+'0' for k in range(2,m+1));require((len(w),w.count('1'))==(m*m+3*m-3,m*(m+1)//2-1) and classify(w)['parameter']==m,'C formula')
    return dict(status='passed',all_word_cases=cases,catalog_parameter_ceiling=32,matched_marginal_counterexample=True)
