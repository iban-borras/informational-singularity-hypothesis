"""B6ay: interval support through one P and historical H; no per-symbol genealogy."""
from . import rank_provenance as location
from . import reduction_profile as profile
from . import inventory_cut_context as cuts
from .historical_bridge_certificate import require


def counts(rope, root, start=None, stop=None):
    n = rope.nodes[root if start is None else rope.sub(root,start,stop)]
    return {k:getattr(n,k) for k in profile.FIELDS}


def boundary(rope, root, q):
    """Input boundary after the first q output symbols, including full AND supports."""
    result, changed = rope.prune(root)
    require(0 <= q <= rope.nodes[result].chars, 'Output boundary domain')
    offset = 0
    while True:
        n = rope.nodes[root]
        result, changed = rope.prune(root)
        if q == 0:
            return offset
        if q == rope.nodes[result].chars:
            return offset+n.chars
        if not changed:
            return offset+q
        a,b = rope.nodes[n.left],rope.nodes[n.right]
        pa,_ = rope.prune(n.left); cut = rope.nodes[pa].chars
        if location.crossing(rope,n):
            cut -= a.tail+1
            if q == cut+1:
                return offset+a.chars+b.head+1
            if q > cut+1:
                q += b.head-cut
                root,offset = n.right,offset+a.chars
                continue
        if q <= cut:
            root = n.left
        else:
            root,q,offset = n.right,q-cut,offset+a.chars


def bracket(rope, root, position):
    """Floor/ceiling output boundaries around an input boundary; logarithmic query."""
    require(0 <= position <= rope.nodes[root].chars, 'Input boundary domain')
    out,_ = rope.prune(root);lo,hi = 0,rope.nodes[out].chars
    while lo < hi:
        mid=(lo+hi)//2
        if boundary(rope,root,mid) < position:
            lo=mid+1
        else:
            hi=mid
    return (lo,lo) if boundary(rope,root,lo)==position else (lo-1,lo)


def support(rope, root, lo, hi):
    require(lo < hi, 'Nonempty output query')
    out,_=rope.prune(root)
    a,b=boundary(rope,root,lo),boundary(rope,root,hi)
    before,after=counts(rope,root,a,b),counts(rope,out,lo,hi)
    c=profile.coefficients(before,after)
    copied=after['chars']-c['L'];collapsed=c['W']+2*c['L']
    require(copied+collapsed==before['chars'], 'Full copy/collapse support accounting')
    return dict(input=[a,b],output=[lo,hi],input_counts=before,output_counts=after,
                **c,copied_input_chars=copied,collapsed_input_chars=collapsed)


def hybrid(rope, root, geometry, graph_schedule, guard=lambda:None, notify=lambda *args:None):
    schedule=cuts.rope_descriptor(rope,root,geometry,0)['schedule']
    require(schedule==graph_schedule, 'Independent Graph/Rope historical cut plan')
    require(len(schedule['outer'])<=128 and len(schedule['inner'])<=4096, 'Historical chunk ceilings')
    parts,rows,offset=[],[],0
    for i,(a,b,nonfirst) in enumerate(schedule['inner']):
        guard();node=rope.sub(root,a,b);out,changed=rope.prune(node);size=rope.nodes[out].chars
        drop=geometry[2] if nonfirst and size>geometry[2] else 0
        retained=rope.sub(out,drop,size)
        rows.append(dict(id=i,input=[a,b],nonfirst=nonfirst,drop=drop,
            pruned_chars=size,output=[offset,offset+size-drop],input_counts=counts(rope,node),
            pruned_counts=counts(rope,out),removed_counts=counts(rope,out,0,drop),
            retained_counts=counts(rope,retained),had_changes=changed))
        parts.append(retained);offset+=size-drop
        if (i+1)%32==0 or i+1==len(schedule['inner']):notify(i+1,len(schedule['inner']))
    following=rope.join(parts)
    require(counts(rope,following)=={k:sum(r['retained_counts'][k] for r in rows) for k in profile.FIELDS}, 'Whole H accounting')
    return following,dict(schedule=schedule,chunks=rows,input_counts=counts(rope,root),output_counts=counts(rope,following))


def backward(rope, root, report, start, stop):
    require(0 <= start < stop <= report['output_counts']['chars'], 'Backward H query')
    rows=[]
    for r in report['chunks']:
        x,y=max(start,r['output'][0]),min(stop,r['output'][1])
        if x>=y:continue
        a,b=r['input'];node=rope.sub(root,a,b)
        lo,hi=x-r['output'][0]+r['drop'],y-r['output'][0]+r['drop']
        row=support(rope,node,lo,hi)
        rows.append(dict(chunk=r['id'],source=[a+row['input'][0],a+row['input'][1]],
                         target=[x,y],local_support=row))
    require(sum(r['target'][1]-r['target'][0] for r in rows)==stop-start, 'Complete backward coverage')
    return rows


def forward(rope, root, report, start, stop):
    require(0 <= start < stop <= rope.nodes[root].chars, 'Forward H query')
    rows=[]
    for r in report['chunks']:
        a,b=r['input'];s,t=max(start,a)-a,min(stop,b)-a
        if s>=t:continue
        node=rope.sub(root,a,b)
        left_floor,left_ceil=bracket(rope,node,s)
        right_floor,right_ceil=bracket(rope,node,t)
        points=sorted({left_floor,right_ceil,*[v for v in (left_ceil,right_floor,r['drop'])
                                             if left_floor<=v<=right_ceil]})
        for lo,hi in zip(points,points[1:]):
            row=support(rope,node,lo,hi);u,v=row['input']
            x,y=max(s,u),min(t,v)
            require(x<y, 'Forward support intersects query')
            inside=s<=u and v<=t
            require(inside or hi-lo==1 and row['L']==1, 'Only an edge AND can mix origins')
            kept=lo>=r['drop']
            require(kept or hi<=r['drop'], 'Split at actual output trim')
            copied=row['copied_input_chars'] if inside else 0
            collapsed=row['collapsed_input_chars'] if inside else y-x
            require(copied+collapsed==y-x, 'Query-origin mass balance')
            rows.append(dict(chunk=r['id'],kind='inside' if inside else 'mixed',retained=kept,
                pretrim=[lo,hi],output=[r['output'][0]+lo-r['drop'],r['output'][0]+hi-r['drop']] if kept else None,
                whole_parent_support=[a+u,a+v],query_parent_support=[a+x,a+y],
                query_parent_counts=counts(rope,node,x,y),query_copied_chars=copied,
                query_collapsed_chars=collapsed,local_support=row))
    require(sum(r['query_copied_chars']+r['query_collapsed_chars'] for r in rows)==
            sum(max(0,min(stop,r['input'][1])-max(start,r['input'][0])) for r in report['chunks']),
            'All input occurrences, including overlap multiplicity')
    return rows


def inverse_endpoint(rope, root, report, position, expected):
    require(0<=position<report['output_counts']['chars'], 'Output endpoint domain')
    r=next(r for r in report['chunks'] if r['output'][0]<=position<r['output'][1])
    a,b=r['input'];q=position-r['output'][0]+r['drop']
    node=rope.sub(root,a,b)
    point=location.inverse_parenthesis(rope,node,q,expected)+a
    return dict(symbol=expected,source=point,output=position,chunk=r['id'])


def forward_endpoint(rope, root, report, position, expected):
    require(location.symbol(rope,root,position)==expected, 'Source endpoint symbol')
    result=[]
    for r in report['chunks']:
        a,b=r['input']
        if not a<=position<b:continue
        node=rope.sub(root,a,b);lo,_=bracket(rope,node,position-a)
        u,v=boundary(rope,node,lo),boundary(rope,node,lo+1)
        copied=(u,v)==(position-a,position-a+1)
        retained=lo>=r['drop']
        result.append(dict(chunk=r['id'],source=position,symbol=expected,
            status=('copied' if copied else 'collapsed')+('-retained' if retained else '-trimmed'),
            parent_support=[a+u,a+v],output=r['output'][0]+lo-r['drop'] if retained else None))
    require(result, 'Endpoint input occurrence coverage')
    return result


def matched(rope, root, start, stop):
    if not 0<=start<stop<=rope.nodes[root].chars:
        return dict(matched=False,reason='endpoint-order-or-domain')
    a,b=location.symbol(rope,root,start),location.symbol(rope,root,stop-1)
    middle=rope.nodes[rope.sub(root,start+1,stop-1)] if stop-start>=2 else None
    ok=a=='(' and b==')' and middle is not None and middle.delta==0 and middle.low>=0
    return dict(matched=ok,start=start,stop=stop,open_symbol=a,close_symbol=b,
        interior_delta=middle.delta if middle else None,interior_low=middle.low if middle else None)


def merge(intervals):
    result=[]
    for a,b in sorted(intervals):
        if result and a<=result[-1][1]:result[-1][1]=max(b,result[-1][1])
        else:result.append([a,b])
    return result


def survival(rope, root, start, stop, rows):
    kept=merge([r['query_parent_support'] for r in rows if r['retained']])
    removed=merge([r['query_parent_support'] for r in rows if not r['retained']])
    all_parents=merge(kept+removed)
    require(all_parents==[[start,stop]], 'Unique input-domain coverage')
    lost=[];cursor=start
    for a,b in kept:
        if a>cursor:lost.append([cursor,a])
        cursor=b
    if cursor<stop:lost.append([cursor,stop])
    def total(intervals):return {k:sum(counts(rope,root,a,b)[k] for a,b in intervals) for k in profile.FIELDS}
    by_state={}
    for flag,name in ((True,'retained'),(False,'trimmed')):
        selected=[r for r in rows if r['retained']==flag]
        by_state[name]=dict(query_copied_chars=sum(r['query_copied_chars'] for r in selected),
            query_collapsed_chars=sum(r['query_collapsed_chars'] for r in selected),
            output_chars=sum(r['pretrim'][1]-r['pretrim'][0] for r in selected),
            mixed_output_chars=sum(r['pretrim'][1]-r['pretrim'][0] for r in selected if r['kind']=='mixed'))
    require(all(total(kept)[k]+total(lost)[k]==counts(rope,root,start,stop)[k] for k in profile.FIELDS), 'Unique survival partition')
    return dict(occurrence_accounting=by_state,retained_origin_intervals=kept,
        trimmed_origin_intervals=removed,lost_all_occurrences_intervals=lost,
        unique_retained_origin_counts=total(kept),unique_lost_origin_counts=total(lost),
        input_occurrence_chars=sum(r['query_parent_counts']['chars'] for r in rows),
        duplicated_input_chars=sum(r['query_parent_counts']['chars'] for r in rows)-(stop-start),
        interpretation='Operational ancestry including full AND supports; not minimal causal influence')
