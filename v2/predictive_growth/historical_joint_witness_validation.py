"""Independent B6dy literal/cut certificate checker; no producer imports."""
from . import joint_content_context_validation as tree


def require(ok, message):
    if not ok:
        raise ValueError(message)


def surviving_positions(word, requested):
    """Scan original leaf intervals; map only requested copied characters."""
    groups, _ = tree.parse(word)
    leaves = {g['start']:g['stop'] for g in groups if not g['children']}
    mapped = {}; original = output = 0
    while original < len(word):
        if original in leaves:
            stop = leaves[original]
            require(not any(original <= p < stop for p in requested), 'Requested endpoint was collapsed')
            original = stop
        else:
            if original in requested:
                mapped[original] = output
            original += 1
        output += 1
    require(output == len(tree.prune(word)) and set(mapped) == set(requested), 'Complete literal endpoint map')
    return mapped


def validate(vocabulary, selection, prediction, report, result):
    require(selection['status'] == 'selected' and selection['within_cap'], 'Selected bounded input')
    stop = selection['stop_group']; parent = selection['parent']; child = selection['marked']
    text = prediction['input_stop_word']; origin = stop['start']
    require(stop['stop']-origin == stop['chars'] == len(text) <= 1 << 20, 'Complete stop literal size')
    require(stop['rank'] == 7, 'Rank7 stop')
    p, pe = parent['start']-origin, parent['stop']-origin
    m, me = child['start']-origin, child['stop']-origin
    require(0 <= p < m < me < pe <= len(text), 'Parent and child nesting')
    groups, roots = tree.parse(text)
    require(roots == [0] and groups[0]['rank'] == 7, 'Whole complete-stop tree')
    lookup = {g['start']:g for g in groups}
    require(lookup[p]['stop'] == pe and lookup[m]['stop'] == me and lookup[m]['parent'] == groups.index(lookup[p]),
            'Exact immediate parent identity')
    require(parent['rank'] == lookup[p]['rank'] == 3 and child['rank'] == lookup[m]['rank'] == 2, 'Source ranks')
    marked = tree.marked(text,m)
    require(marked['content'] == vocabulary['contents'][0] and marked['path'] == vocabulary['paths'][5],
            'Fixed c0,h5 input')
    a,b = text[p+1:m],text[me:pe-1]
    pa,pb = tree.prune(a),tree.prune(b)
    require(set(pa+pb) <= set('01'), 'Only leaf siblings and direct bits')
    target = vocabulary['contents'][1]
    tg,_ = tree.parse(target); interior = tg[tg[0]['children'][0]]
    s,t = target[1:interior['start']],target[interior['stop']:-1]
    expected_parent = tree.prune(text[p:pe]); expected_word = tree.prune(text)
    require(expected_parent == '('+pa+tree.prune(marked['content'])+pb+')', 'Independent joint decomposition')
    require((expected_parent == target) == (pa == s and pb == t), 'Exact content/flank equivalence')
    expected = dict(input_marked_offset=m,input_parent_offset=p,input_parent_stop=pe,input_marked_stop=me,
                    left_flank=a,right_flank=b,reduced_left=pa,reduced_right=pb,required_left=s,required_right=t,
                    flank_match=pa==s and pb==t,predicted_parent_word=expected_parent,predicted_stop_word=expected_word)
    for key,value in expected.items():
        require(prediction[key] == value, 'Independent prediction '+key)
    positions = dict(stop_open=0,stop_close=len(text)-1,parent_open=p,parent_close=pe-1,child_open=m,child_close=me-1)
    mapped = surviving_positions(text,positions.values())
    endpoints = {name:dict(input_offset=at,output_offset=mapped[at],symbol=text[at]) for name,at in positions.items()}
    require(prediction['endpoints'] == endpoints, 'Six independently mapped endpoints')
    start,finish = origin,stop['stop']
    hits = [row for row in report['chunks'] if max(start,row['input'][0]) < min(finish,row['input'][1])]
    if len(hits) != 1:
        gate = dict(safe=False,reason='multiple-or-missing-chunk-images',chunk_ids=[r['id'] for r in hits])
    elif not hits[0]['input'][0] <= start < finish <= hits[0]['input'][1]:
        gate = dict(safe=False,reason='complete-stop-crosses-cut',chunk_ids=[hits[0]['id']])
    else:
        gate = dict(safe=True,chunk=hits[0])
    if not gate['safe']:
        require(result == dict(status='inconclusive',reason=gate['reason'],cut_gate=gate), 'Conservative cut failure')
        return dict(status='verified-inconclusive',reason=gate['reason'],input_context_verified=True)
    row = hits[0]
    require(result['chunk'] == row, 'Selected actual chunk record')
    lo,hi = result['pretrim']
    require(type(lo) is int and type(hi) is int and hi-lo == len(expected_word), 'Full P context image length')
    retained = row['drop'] <= lo < hi <= row['pruned_chars']
    if not retained:
        require(result == dict(status='inconclusive',reason='complete-context-not-retained',chunk=row,pretrim=[lo,hi]),
                'Context trim failure')
        return dict(status='verified-inconclusive',reason=result['reason'],input_context_verified=True)
    output_start = row['output'][0]+lo-row['drop']; output_stop = output_start+hi-lo
    require(row['output'][1]-row['output'][0] == row['pruned_chars']-row['drop'], 'Retained chunk length')
    require(result['source_span'] == [start,finish] and result['target_span'] == [output_start,output_stop], 'Global image coordinates')
    support = result['complete_support']
    require(support['input'] == [start-row['input'][0],finish-row['input'][0]] and support['output'] == [lo,hi],
            'Whole selected context support')
    def counts(word):
        return dict(chars=len(word),bits=sum(ch in '01' for ch in word),ones=word.count('1'))
    require(support['input_counts'] == counts(text) and support['output_counts'] == counts(expected_word), 'Independent support counts')
    leaves = [g for g in groups if not g['children']]
    W = sum(g['stop']-g['start']-2 for g in leaves)
    Z = sum(text[g['start']+1:g['stop']-1].count('1')-int('0' not in text[g['start']+1:g['stop']-1]) for g in leaves)
    for key,value in dict(L=len(leaves),W=W,Z=Z,copied_input_chars=len(expected_word)-len(leaves),collapsed_input_chars=W+2*len(leaves)).items():
        require(support[key] == value, 'Independent support coefficient '+key)
    require(set(result['endpoint_images']) == set(endpoints), 'All six endpoint identities')
    for name,item in endpoints.items():
        actual = result['endpoint_images'][name]; coordinate = start+item['input_offset']
        require(actual == dict(chunk=row['id'],source=coordinate,symbol=item['symbol'],status='copied-retained',
                               parent_support=[coordinate,coordinate+1],output=output_start+item['output_offset']),
                'Physical endpoint identity '+name)
    require(result['output_stop_word'] == expected_word, 'Complete saved output context')
    parent_offset = endpoints['parent_open']['output_offset']
    actual = tree.marked(result['output_stop_word'],parent_offset)
    require(result['output_parent_offset'] == parent_offset and actual['content'] == result['output_parent_word'] == expected_parent,
            'Reanchored parent content')
    require(actual['path'] == result['output_parent_path'] == vocabulary['old_paths'][0], 'Full parent output context g0')
    verdict = 'realized' if expected_parent == target else 'selected-occurrence-does-not-realize'
    require(result['status'] == verdict and result['complete_context_retained_once'] is True, 'Fixed joint outcome')
    return dict(status='verified',outcome=verdict,full_source_context=True,ordered_flanks=True,
                complete_target_context=True,endpoints=6,one_retained_image=True,
                independent_literal_and_support_arithmetic=True,
                compressed_source_decoder_independent=False,whole_pass_binding_checked_here=False)
