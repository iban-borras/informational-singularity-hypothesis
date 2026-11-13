"""B6t: conditional cut maps and fixed constructed one-leaf contexts."""
from . import operation_state_graph as graph
from .historical_bridge_certificate import require, differences


def delta(actual, ideal):
    require(len(actual) > 2 and actual[0] == '(' and actual[-1] == ')'
            and set(actual[1:-1]) <= set('01'), 'Expected one binary leaf')
    rows = differences(actual, ideal)
    require(rows and int('0' not in actual) == int('0' not in ideal), 'Expected differing same-AND leaves')
    return [r['offset_char'] for r in rows]


def prefix(points, cut, before, ordinal, overlap):
    require(cut > 0 and before >= 0 and ordinal >= 0 and overlap > 0, 'Invalid prefix parameters')
    drop = overlap if ordinal and before+cut > overlap else 0
    return drop, [d for d in points if d < cut and before+d >= drop]


def suffix(points, length, cut, after, ordinal, overlap):
    require(0 < cut < length and after >= 0 and ordinal >= 0 and overlap > 0, 'Invalid suffix parameters')
    drop = overlap if ordinal and length-cut+after > overlap else 0
    return drop, [d for d in points if d >= cut and d-cut >= drop]


def cut_map(points, length, overlap):
    require(overlap > length and points == sorted(set(points))
            and all(0 < d < length-1 for d in points), 'Cut map domain')
    rows = []
    for c in range(1,length):
        edges = sorted({0, overlap-c+1, *(overlap-d for d in points if d < c)})
        regions = []
        for i,a in enumerate(edges):
            b = edges[i+1]-1 if i+1 < len(edges) else None
            drop, kept = prefix(points,c,a,1,overlap)
            regions.append(dict(q_min=a,q_max=b,drop=drop,retained=kept))
        edge = overlap-(length-c)+1
        rows.append(dict(cut=c,untrimmed_prefix=[d for d in points if d<c],
            untrimmed_suffix=[d for d in points if d>=c],prefix_regions=regions,
            suffix_regions=[dict(r_min=0,r_max=edge-1,drop=0,retained=[d for d in points if d>=c]),
                            dict(r_min=edge,r_max=None,drop=overlap,retained=[])]))
    return dict(schema='b6t-conditional-cut-map-v1',leaf_chars=length,differences=points,overlap=overlap,
                scope='single same-AND leaf; regions for positive chunk ordinal; abstract context lengths',cuts=rows)


def cases(length, overlap):
    require(length == 129 and overlap > length, 'Fixed bank domain')
    result = []
    for c in range(1,length):
        for name,q in [('prefix_short',1),('prefix_edge',overlap-c+1),('prefix_long',overlap)]:
            result.append(dict(name=f'{name}-{c:03}',family=name,cut=c,q=q))
        for name in ('suffix_short','suffix_long'):
            result.append(dict(name=f'{name}-{c:03}',family=name,cut=c))
    for label,q in [('switch_before',overlap-107),('first_before',overlap-62),('first_at',overlap-61)]:
        result.append(dict(name='prefix_'+label,family='prefix_probe',cut=107,q=q))
    return result


def build(actual, case, geometry):
    outer,inner,overlap = geometry
    c, length = case['cut'],len(actual)
    require(0 < c < length and inner > overlap > length, 'Construction geometry')
    g = graph.Graph()
    def run(n):
        require(n >= 0,'Negative constructed run')
        return g.add(graph.RUN,(n,0)) if n else 0
    def leaf(n):
        require(n > 0,'Empty constructed leaf')
        return g.join([g.add(graph.OPEN),run(n),g.add(graph.CLOSE)])
    core = g.join([g.add(graph.RUN,(1,int(x))) if x in '01'
                   else g.add(graph.OPEN if x=='(' else graph.CLOSE) for x in actual])
    stride = inner-overlap
    family = case['family']
    if family in ('prefix_short','prefix_edge','prefix_long','prefix_probe'):
        q = case['q']; raw = inner-c
        require(q >= 1 and raw-q-1 > 0,'Prefix construction domain')
        prelude = g.join([leaf(raw-q-1),run(q-1)])
        start = stride+raw
        g.root = g.join([run(stride),prelude,core,run(overlap+length)])
    else:
        require(family in ('suffix_short','suffix_long'),'Unknown construction family')
        start = stride-c
        right = leaf(overlap+length) if family=='suffix_short' else run(overlap+length)
        g.root = g.join([run(start),core,right])
    require(inner < g.summaries[g.root].chars < outer,'Need one terminal outer block and a second chunk')
    return g,start


def prediction(points, length, case, overlap):
    if case['family'].startswith('prefix'):
        drop, kept = prefix(points,case['cut'],case['q'],1,overlap)
        offsets = [case['q']+d-drop for d in kept]
    else:
        r = 1 if case['family']=='suffix_short' else overlap+length
        drop, kept = suffix(points,length,case['cut'],r,1,overlap)
        offsets = [d-case['cut']-drop for d in kept]
    return dict(retained=kept,retained_offsets=offsets,drop=drop)


def check_prediction(cert, expected, start):
    kept = [r for r in cert['images'] if r['mode']=='retained-copy']
    require([r['input_char']-start for r in kept] == expected['retained']
            and [r['retained_offset'] for r in kept] == expected['retained_offsets']
            and cert['output_difference_count'] == len(kept), 'Analytical response differs')
    require(all(r['block']==0 and r['chunk']==1 for r in kept),'Unexpected retained-image chunk')
    require(all(p['block']==0 and p['chunk']==1 and p['drop']==expected['drop']
                for p in cert['partial_chunks']), 'Partial chunk trim differs')
