"""B6ec ordered source support of all65 saved same-endpoint groups."""
from .historical_bridge_certificate import require,Limit
from . import reduction_profile_scales as scales


def metrics(rows,source_span,target_span):
    a,b=source_span;x,y=target_span;cursor=x;target_exact=True
    for r in rows:
        u,v=r['target'];target_exact &= u==cursor and v>u;cursor=v
    target_exact &= cursor==y
    cursor=a;ordered=True;inside=[];outside=0;occurrences=0
    for r in rows:
        u,v=r['source'];require(u<v,'Nonempty row source support')
        ordered &= u==cursor and v<=b;cursor=v;occurrences+=v-u
        lo,hi=max(a,u),min(b,v)
        if lo<hi:inside.append((lo,hi));outside+=(v-u)-(hi-lo)
        else:outside+=v-u
    ordered &= cursor==b
    union=[]
    for lo,hi in sorted(inside):
        if union and lo<=union[-1][1]:union[-1][1]=max(union[-1][1],hi)
        else:union.append([lo,hi])
    missing=[];cursor=a
    for lo,hi in union:
        if cursor<lo:missing.append([cursor,lo])
        cursor=hi
    if cursor<b:missing.append([cursor,b])
    covered=sum(v-u for u,v in union)
    return dict(target_partition_exact=bool(target_exact),ordered_source_exact=bool(ordered),
                source_start_matches=bool(rows and rows[0]['source'][0]==a),
                source_end_matches=bool(rows and rows[-1]['source'][1]==b),
                missing_source_intervals=missing,missing_source_chars=(b-a)-covered,
                duplicated_source_excess=sum(v-u for u,v in inside)-covered,
                outside_source_mass=outside,source_occurrence_chars=occurrences,
                source_order_violations=sum(r['source'][0]<q['source'][1] for q,r in zip(rows,rows[1:])))


def compare(rope,r0,g,f1,source_span,target_span,guard=lambda:None):
    from . import interiteration_lineages as evolution
    source=rope.sub(r0,*source_span);pruned,_=rope.prune(source);target=g.sub(f1,*target_span)
    n=rope.nodes[pruned].chars;m=g.summaries[target].chars
    if n!=m:return dict(status='different',reason='length',P_chars=n,target_chars=m)
    other=evolution.rope_to_graph(rope,pruned,guard)
    try:proof=scales.equal_words(other.encode(128<<20),g.encode(128<<20,target),128<<20,guard)
    except ValueError as exc:
        if str(exc) not in ('Independent content lengths differ','Independent ordered content differs'):raise
        return dict(status='different',reason='ordered-content',P_chars=n,target_chars=m)
    return dict(status='equal',P_chars=n,target_chars=m,proof=proof)
