"""B6ae directed input-to-output maps at fixed H cuts; no source I/O."""
from collections import Counter
import re

from . import operation_state_graph as graph, operation_state as op
from .exception_cohort import controls as leaf_controls, sha
from .historical_bridge_certificate import require, model_text


def select(schedule, samples=16, half=256):
    outer, inner, overlap = schedule['geometry']
    chunks=[]
    for block,(pos,read_stop,stop,last) in enumerate(schedule['outer']):
        a,j=pos,0
        while a<stop:
            b=min(a+inner,stop)
            chunks.append(dict(id=len(chunks),block=block,ordinal=j,start=a,stop=b))
            a=b-overlap if b<stop else b;j+=1
    require([[c['start'],c['stop']] for c in chunks]==schedule['inner'],'Schedule chunk enumeration')
    seams=[(chunks[i-1],c) for i,c in enumerate(chunks) if c['ordinal']]
    require(samples>=2 and len(seams)>=samples and half>0,'Selection domain')
    indices=[j*(len(seams)-1)//(samples-1) for j in range(samples)]
    anchors={}
    def add(point,label):anchors.setdefault(point,[]).append(label)
    for i,b in enumerate(schedule['outer'][:-1]):add(b[2],f'outer-{i}')
    for i in indices:
        left,right=seams[i]
        add(right['start'],f'inner-start-{i}')
        add(left['stop'],f'inner-stop-{i}')
    windows=[]
    for i,(point,labels) in enumerate(sorted(anchors.items())):
        a,b=max(0,point-half),min(schedule['input_chars'],point+half)
        windows.append(dict(id=f'window-{i:03d}',anchor=point,labels=labels,start=a,stop=b,
            chunk_ids=[c['id'] for c in chunks if max(a,c['start'])<min(b,c['stop'])]))
    return dict(windows=windows,chunks=chunks,selected_seam_indices=indices,geometry=schedule['geometry'])


def measure(g,node,a,b):
    """Exact existing structural summaries over a range, without allocating DAG nodes."""
    s=g.summaries[node]
    require(0<=a<=b<=s.chars,'Measure bounds')
    if a==b:return op.Summary()
    if (a,b)==(0,s.chars):return s
    tag,data=g.nodes[node]
    if tag==graph.RUN:
        require(data[1] in (0,data[0]),'Exact run required')
        return op.run_summary(b-a,(b-a)*int(bool(data[1])))
    require(tag==graph.CONCAT,'Partial structural atom')
    left,right=data;cut=g.summaries[left].chars
    if b<=cut:return measure(g,left,a,b)
    if a>=cut:return measure(g,right,a-cut,b-cut)
    return op.join(measure(g,left,a,cut),measure(g,right,0,b-cut))


def neighbours(g,p,a,b):
    left,right=measure(g,g.root,a,p),measure(g,g.root,p+1,b)
    return ((p-left.tail-1,left.last) if left.last else None,
            (p+1+right.head,right.first) if right.first else None)


def leaf(pair):
    left,right=pair
    return (left[0]+1,right[0]) if left and right and left[1]=='(' and right[1]==')' else None


def binary_runs(window,chunk):
    a,b=max(window['start'],chunk['start']),min(window['stop'],chunk['stop'])
    text=window['text'][a-window['start']:b-window['start']]
    return [(a+m.start(),a+m.end()) for m in re.finditer('[01]+',text)]


def row(window,chunk,a,b,support,global_support,offset,drop,zeros=None):
    kind='and' if support else 'partial-leaf-copy' if global_support else 'nonleaf-copy'
    return dict(window=window['id'],chunk=chunk['id'],input_chars=[a,b],kind=kind,
        support=list(support) if support else None,zeros=zeros,pre_offset=offset,drop=drop,
        kept_from=(a if offset>=drop else b) if support else min(b,a+max(0,drop-offset)),
        retained=offset>=drop if support else offset+(b-a)>drop)


def produce(g,local,window,chunk,pruned,drop,guard=lambda:None):
    rows=[]
    for a,b in binary_runs(window,chunk):
        guard()
        support=leaf(neighbours(g,a,chunk['start'],chunk['stop']))
        global_support=leaf(neighbours(g,a,0,g.summaries[g.root].chars))
        anchor=support[0]-1 if support else a
        prefix=local.prune(local.sub(local.root,0,anchor-chunk['start']))
        offset=local.summaries[prefix].chars
        zeros=None
        if support:
            s=measure(g,g.root,*support)
            require(s.bits==s.chars,'Leaf support contains a parenthesis')
            zeros=s.bits-s.ones
            require(model_text(local,local.sub(pruned,offset,offset+1))==str(int(zeros==0)), 'Producer AND binding')
        else:
            expected=window['text'][a-window['start']:b-window['start']]
            require(model_text(local,local.sub(pruned,offset,offset+b-a))==expected,'Producer copied-range binding')
        rows.append(row(window,chunk,a,b,support,global_support,offset,drop,zeros))
    return rows


def nearest(source,nav,a,b,reverse):
    parts=[];pos=a
    for node,lo,hi in nav.cover(a,b):
        parts.append((node,lo,hi,pos));pos+=hi-lo
    for node,lo,hi,base in (reversed(parts) if reverse else parts):
        n,bits,_=source.sums[node]
        if n==bits:continue
        require(lo==0 and hi==n,'Partial nonbinary source cover')
        while source.nodes[node][0]==5:
            left,right=source.nodes[node][1]
            if reverse:
                choose_right=source.sums[right][0]>source.sums[right][1]
            else:
                choose_right=source.sums[left][0]==source.sums[left][1]
            if choose_right:base+=source.sums[left][0];node=right
            else:node=left
        require(source.nodes[node][0] in (1,2),'Nearest structural symbol')
        return base,'(' if source.nodes[node][0]==1 else ')'
    return None


def oracle_counts(source,nav,a,b):
    bits=ones=0
    for node,lo,hi in nav.cover(a,b):
        n,k,z=source.sums[node]
        if (lo,hi)==(0,n):bits+=k;ones+=z
        else:
            require(source.nodes[node][0]==3 and z in (0,n),'Partial source run')
            bits+=hi-lo;ones+=(hi-lo)*int(bool(z))
    return bits,ones


def verify(source,lengths,window,chunk,rows,pruned_chars,drop,overlap):
    nav=lengths.nav;a0,b0=chunk['start'],chunk['stop']
    n=lengths.length(a0,b0)
    require(n==pruned_chars and drop==(overlap if chunk['ordinal'] and n>overlap else 0),'Independent length/trim')
    expected=[]
    for a,b in binary_runs(window,chunk):
        local_pair=(nearest(source,nav,a0,a,True),nearest(source,nav,a+1,b0,False))
        global_pair=(nearest(source,nav,0,a,True),nearest(source,nav,a+1,nav.size,False))
        support,global_support=leaf(local_pair),leaf(global_pair)
        offset=lengths.length(a0,support[0]-1 if support else a)
        zeros=None
        if support:
            bits,ones=oracle_counts(source,nav,*support)
            require(bits==support[1]-support[0],'Independent leaf support')
            zeros=bits-ones
        expected.append(row(window,chunk,a,b,support,global_support,offset,drop,zeros))
    require(rows==expected,'Independent input-output map differs')
    return dict(status='verified',groups=len(rows))


def controls(text):
    bits=''.join(c for c in text if c in '01')
    if not bits:return []
    if '0' in bits:bank=leaf_controls('('+bits+')')
    else:bank=[dict(label=f'{family}-{r}',family=family,replicate=r,replacement='('+bits+')')
               for family in ('density','markov1') for r in range(4)]
    result=[]
    for item in bank:
        replacement=iter(item['replacement'][1:-1])
        word=''.join(next(replacement) if c in '01' else c for c in text)
        result.append(dict(label=item['label'],family=item['family'],text=word,sha256=sha(word)))
    return result


def evaluate(window,groups,text):
    actual=window['text'];base=window['start']
    require(len(text)==len(actual) and all(a==b or a in '01' and b in '01' for a,b in zip(actual,text)), 'Replacement mask')
    bits={base+i for i,c in enumerate(text) if c in '01'}
    copies,ands,sensitive=set(),set(),set();tokens={}
    for r in groups:
        if not r['retained']:continue
        a,b=r['input_chars'];q=r['pre_offset']-r['drop']
        if r['kind']=='and':
            old=actual[a-base:b-base];new=text[a-base:b-base]
            zeros=r['zeros']-old.count('0')+new.count('0')
            require(zeros>=0,'Negative counterfactual zeros')
            key=(r['chunk'],q)
            require(key not in tokens,'Duplicate AND image')
            tokens[key]=str(int(zeros==0));ands.update(range(a,b))
            sensitive.update(p for p in range(a,b) if zeros==0 or zeros==1 and text[p-base]=='0')
        else:
            for p in range(r['kept_from'],b):
                key=(r['chunk'],q+p-a)
                require(key not in tokens,'Duplicate copied image')
                tokens[key]=text[p-base];copies.add(p);sensitive.add(p)
    return dict(bits=len(bits),retained_copy_bits=len(copies),retained_AND_only_bits=len(ands-copies),
                no_retained_image_bits=len(bits-copies-ands),sensitive_bits=len(sensitive),
                sensitive_offsets=sorted(p-base for p in sensitive),
                copied_image_count=sum(max(0,r['input_chars'][1]-r['kept_from']) for r in groups if r['kind']!='and'),
                retained_AND_tokens=sum(r['retained'] for r in groups if r['kind']=='and'),
                output_tokens=tokens)


def compare(window,groups):
    reference=evaluate(window,groups,window['text']);out=reference.pop('output_tokens')
    control_rows=[]
    for item in controls(window['text']):
        result=evaluate(window,groups,item['text']);tokens=result.pop('output_tokens')
        require(tokens.keys()==out.keys(),'Replacement output coordinates changed')
        control_rows.append(dict(item,**result,changed_input_bits=sum(a!=b for a,b in zip(window['text'],item['text'])),
                                changed_output_tokens=sum(out[k]!=tokens[k] for k in out)))
    return dict(window=window['id'],reference=reference,controls=control_rows)
