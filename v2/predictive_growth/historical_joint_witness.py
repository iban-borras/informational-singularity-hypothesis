"""B6dy: one input-selected occurrence, complete-context certificate under H."""
from . import path_rule_extension as census
from . import joint_content_context as literal
from . import matched_global_pair as coordinates
from . import rank_group_lineage as lineage
from .historical_bridge_certificate import require, model_text

GEOMETRY = (30_000_000_000, 500_000_000, 10_000)
CONTEXT_CAP = 1 << 20


def select(raw, vocabulary, guard=lambda: None):
    c = census.ExactCensus(vocabulary['contents'], vocabulary['paths'], guard=guard)
    fragment, initial, records = c.parse(raw)
    index = coordinates.Coordinates(c, fragment, guard)
    # The prefix3 slot is built by exact literals and all three unique-rival edges.
    predicate = lambda n: (n.rank == 7 and c.nodes[n.a].maximum == 6
                           and c.direct[n.a][27] > 0)
    stop = next(index.walk(predicate), None)
    if stop is None:
        return dict(status='inconclusive', reason='no-fixed-category', source_records=records)
    chain = []; key = c.nodes[stop['node']].a; start = stop['start']+1; slot = 27
    while True:
        index.tick(); n = c.nodes[key]
        require(c.direct[key][slot] > 0, 'Nonzero selected prefix')
        if n.tag == 2:
            if c.direct[n.a][slot] > 0:
                key = n.a
            else:
                start += index.sizes[n.a]; key = n.b
        else:
            require(n.tag == 3, 'Prefix is a group')
            chain.append(dict(start=start, stop=start+index.sizes[key], rank=n.rank))
            if slot == 0:
                break
            slot -= 9; start += 1; key = n.a
    require([row['rank'] for row in chain] == [5,4,3,2], 'All fixed unique-prefix ranks')
    stop = {k:stop[k] for k in ('start','stop','rank','chars')}
    return dict(status='selected', stop_group=stop, chain=chain, parent=chain[-2], marked=chain[-1],
                source_records=records, forest_nodes=len(c.nodes), initial=initial,
                rule='first-coordinate c0,h5; no replacement', within_cap=stop['chars'] <= CONTEXT_CAP)


def local_prediction(text, selection, vocabulary):
    origin = selection['stop_group']['start']; marked = selection['marked']; parent = selection['parent']
    m, p = marked['start']-origin, parent['start']-origin
    me, pe = marked['stop']-origin, parent['stop']-origin
    info = literal.shape(text, m)
    require(info['word'] == vocabulary['contents'][0] and info['path'] == vocabulary['paths'][5],
            'Full literal source content/context agrees with compressed selector')
    a, b = text[p+1:m], text[me:pe-1]
    pa, pb = literal.prune(a), literal.prune(b)
    s, _, t = literal.parts(vocabulary['contents'][1])
    require(set(pa+pb) <= set('01'), 'Only rank1 exterior groups')
    predicted = literal.prune(text[p:pe])
    require(predicted == '('+pa+literal.prune(info['word'])+pb+')', 'Joint factorization')
    require((predicted == vocabulary['contents'][1]) == (pa == s and pb == t), 'Exact flank equivalence')
    # These boundaries are surviving non-leaf parentheses, never inside a collapsed leaf.
    endpoints = {}
    for name, at in [('stop_open',0),('stop_close',len(text)-1),('parent_open',p),
                     ('parent_close',pe-1),('child_open',m),('child_close',me-1)]:
        endpoints[name] = dict(input_offset=at, output_offset=len(literal.prune(text[:at])), symbol=text[at])
    return dict(input_stop_word=text, input_marked_offset=m, input_parent_offset=p,
                input_parent_stop=pe, input_marked_stop=me, left_flank=a, right_flank=b,
                reduced_left=pa, reduced_right=pb, required_left=s, required_right=t,
                flank_match=pa == s and pb == t, predicted_parent_word=predicted,
                predicted_stop_word=literal.prune(text), endpoints=endpoints)


def safe_chunk(rows, start, stop):
    hits = [row for row in rows if max(start,row['input'][0]) < min(stop,row['input'][1])]
    if len(hits) != 1:
        return dict(safe=False, reason='multiple-or-missing-chunk-images', chunk_ids=[r['id'] for r in hits])
    row = hits[0]
    if not row['input'][0] <= start < stop <= row['input'][1]:
        return dict(safe=False, reason='complete-stop-crosses-cut', chunk_ids=[row['id']])
    return dict(safe=True, chunk=row)


def retained_image(row, local_start, local_stop):
    return row['drop'] <= local_start < local_stop <= row['pruned_chars']


def certify(g, output_root, rope, input_root, report, selection, prediction, vocabulary, guard=lambda: None):
    start, stop = (selection['stop_group'][k] for k in ('start','stop'))
    safe = safe_chunk(report['chunks'], start, stop)
    if not safe['safe']:
        return dict(status='inconclusive', reason=safe['reason'], cut_gate=safe)
    row = safe['chunk']; a, b = row['input']; chunk = rope.sub(input_root,a,b)
    prefix, _ = rope.prune(rope.sub(input_root,a,start))
    lo = rope.nodes[prefix].chars; hi = lo+len(prediction['predicted_stop_word'])
    if not retained_image(row,lo,hi):
        return dict(status='inconclusive', reason='complete-context-not-retained', chunk=row, pretrim=[lo,hi])
    support = lineage.support(rope,chunk,lo,hi)
    require(support['input'] == [start-a,stop-a], 'Entire context support, not merely endpoints')
    target_start = row['output'][0]+lo-row['drop']; target_stop = target_start+hi-lo
    ends = {}
    for name, item in prediction['endpoints'].items():
        guard(); source = start+item['input_offset']
        actual = lineage.forward_endpoint(rope,input_root,report,source,item['symbol'])
        require(len(actual)==1 and actual[0]['status']=='copied-retained', 'Unique retained endpoint')
        require(actual[0]['output'] == target_start+item['output_offset'], 'Independent endpoint position')
        require(actual[0]['parent_support']==[source,source+1], 'Copied singleton parenthesis')
        ends[name] = actual[0]
    actual = model_text(g,g.sub(output_root,target_start,target_stop),ceiling=CONTEXT_CAP)
    require(actual == prediction['predicted_stop_word'], 'Saved F1 whole local word equals global P')
    parent_offset = prediction['endpoints']['parent_open']['output_offset']
    info = literal.shape(actual,parent_offset)
    require(info['path'] == vocabulary['old_paths'][0], 'Full target parent context g0')
    require(info['word'] == prediction['predicted_parent_word'], 'Actual parent agrees with flank prediction')
    realized = info['word'] == vocabulary['contents'][1]
    require(realized == prediction['flank_match'], 'Frozen joint criterion')
    return dict(status='realized' if realized else 'selected-occurrence-does-not-realize', chunk=row,
                source_span=[start,stop], pretrim=[lo,hi], target_span=[target_start,target_stop],
                complete_support=support, endpoint_images=ends, output_stop_word=actual,
                output_parent_offset=parent_offset, output_parent_word=info['word'],
                output_parent_path=info['path'], complete_context_retained_once=True)
