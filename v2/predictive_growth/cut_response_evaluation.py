"""B6o evaluation of supplied predictions and literal truth; no oracle access."""
from collections import defaultdict
from itertools import product

from . import cut_response_state as core


HORIZONS = 5
ROW_FIELDS = {'h', 'length_chars', 'brackets', 'events', 'schedule', 'zeros', 'bytes', 'tokens'}
TRUTH_FIELDS = {'h', 'word', 'brackets', 'events', 'schedule'}
EVENT_FIELDS = {'block', 'chunk', 'start', 'stop', 'open', 'close', 'values', 'kept'}
CATEGORIES = ('irreducibly_ambiguous', 'excess_abstract_ambiguity', 'point_identified')
SCOPE = ('Complete compatible assignments in the fixed response panel: all 16 four-bit tails '
         'in each of two fixed contexts, separately by halo and geometry. Counts are '
         'descriptive event slots, not independent replicates or a universal minimality claim.')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _natural(value):
    return type(value) is int and value >= 0


def _case(case):
    require(type(case) is dict and {'name', 'panel', 'halo', 'text', 'geometry'} <= set(case), 'Case input schema differs')
    require(type(case['name']) is str and case['name'] and type(case['panel']) is str, 'Case identity is invalid')
    require(type(case['halo']) is int and case['halo'] in (-1, 0, 1, 2), 'Case halo is invalid')
    require(type(case['text']) is str and not set(case['text']) - set('01()'), 'Case literal alphabet is invalid')
    g = case['geometry']
    require(type(g) in (list, tuple) and len(g) == 3 and all(type(x) is int for x in g)
            and g[0] >= 1 and 0 < g[2] < g[1], 'Case geometry is invalid')


def _events(events, literal, where):
    require(type(events) is list, where + ': events must be an ordered list')
    for event in events:
        require(type(event) is dict and set(event) == EVENT_FIELDS, where + ': event schema differs')
        require(all(_natural(event[k]) for k in EVENT_FIELDS - {'values', 'kept'})
                and event['stop'] > event['start'] and type(event['kept']) is bool,
                where + ': event coordinates/kept flag are invalid')
        values = event['values']
        require(type(values) is list and all(type(v) is int for v in values)
                and values in ([0], [1], [0, 1]), where + ': event values are not a canonical nonempty bit set')
        require(not literal or len(values) == 1, where + ': literal event value is not singleton')


def _row_counts(events):
    kept = [e for e in events if e['kept']]
    return dict(all=len(events), kept=len(kept),
        determined_all=sum(len(e['values']) == 1 for e in events),
        unknown_all=sum(len(e['values']) == 2 for e in events),
        determined_kept=sum(len(e['values']) == 1 for e in kept),
        unknown_kept=sum(len(e['values']) == 2 for e in kept))


def evaluate_case(case, prediction, truth):
    """Check all five states, per-run containment, geometry and local events."""
    _case(case)
    name = case['name']
    require(type(prediction) is dict and set(prediction) == {'index', 'states', 'rows'}
            and _natural(prediction['index']), name + ': prediction schema/index differs')
    states, rows = prediction['states'], prediction['rows']
    require(type(states) is list and type(rows) is list and type(truth) is list
            and len(states) == len(rows) == len(truth) == HORIZONS, name + ': expected horizons 0..4')
    initial, per_h = None, []
    for h, (encoded, row, target) in enumerate(zip(states, rows, truth)):
        where = f'{name} h={h}'
        require(type(encoded) is str, where + ': state must be hexadecimal text')
        try:
            raw = bytes.fromhex(encoded)
            state = core.decode(raw)
        except core.ResourceLimit:
            raise
        except (ValueError, TypeError) as error:
            raise ValueError(where + ': invalid encoded state: ' + str(error)) from error
        require(raw.hex() == encoded, where + ': noncanonical hexadecimal state')
        require(type(row) is dict and set(row) == ROW_FIELDS, where + ': prediction row schema differs')
        require(type(target) is dict and set(target) == TRUTH_FIELDS, where + ': literal row schema differs')
        require(type(row['h']) is int and type(target['h']) is int and row['h'] == target['h'] == h,
                where + ': horizon binding differs')
        word = target['word']
        require(type(word) is str and not set(word) - set('01()'), where + ': literal word is invalid')
        require(_natural(row['length_chars']) and row['length_chars'] == core.size(state) == len(word),
                where + ': length metadata or literal support differs')
        require(_natural(row['bytes']) and row['bytes'] == len(raw) and _natural(row['tokens'])
                and row['tokens'] == len(state), where + ': byte/token metadata differs')
        require(type(row['zeros']) is list and len(row['zeros']) == 2
                and all(_natural(v) for v in row['zeros']) and row['zeros'] == list(core.zero_bounds(state)),
                where + ': zero-bound metadata differs')
        require(row['brackets'] == core.bracket_trace(state) == target['brackets'],
                where + ': ordered bracket/origin trace differs')
        require(type(row['schedule']) is list and type(target['schedule']) is list
                and all(type(s) is list and len(s) == 8 and all(_natural(v) for v in s) for s in row['schedule'])
                and row['schedule'] == target['schedule'], where + ': dispatch schedule differs')
        pos = 0
        for index, token in enumerate(state):
            if token[0] == 'p':
                require(word[pos] == token[1], where + ': literal mask differs at a bracket')
                origin = token[2]
                require(origin < len(case['text']) and case['text'][origin] == token[1],
                        where + ': bracket origin is not an initial matching symbol')
                pos += 1
            else:
                length, low, high = token[1:]
                fragment = word[pos:pos+length]
                require(not set(fragment) - set('01'), where + f': run {index} mask differs')
                require(low <= fragment.count('0') <= high, where + f': run {index} excludes literal zero count')
                if case['halo'] == -1:
                    require(low == high and low in (0, length), where + ': lossless control contains an unknown or mixed run')
                pos += length
        _events(row['events'], False, where + ' prediction')
        _events(target['events'], True, where + ' literal')
        require(len(row['events']) == len(target['events']), where + ': local event count differs')
        for index, (event, actual) in enumerate(zip(row['events'], target['events'])):
            require({k: v for k, v in event.items() if k != 'values'} ==
                    {k: v for k, v in actual.items() if k != 'values'}, where + f': event {index} support/identity/kept differs')
            require(actual['values'][0] in event['values'], where + f': event {index} excludes literal value')
            require(case['halo'] != -1 or len(event['values']) == 1, where + f': lossless event {index} is not singleton')
        if h == 0:
            require(word == case['text'], where + ': literal initial word differs from case')
            require(not row['events'] and not row['schedule'], where + ': initial row has transition data')
            require(raw == core.encode(core.from_text(case['text'], case['halo'])),
                    where + ': initial state differs from the declared encoder/halo')
            initial = state
        per_h.append(dict(h=h, **_row_counts(row['events']), zeros_width=row['zeros'][1]-row['zeros'][0],
                          zero_bounds=row['zeros'], actual_zeros=word.count('0'), bytes=len(raw), tokens=len(state)))
    count_keys = tuple(_row_counts([]))
    counts = {k: sum(row[k] for row in per_h) for k in count_keys}
    return dict(name=name, panel=case['panel'], halo=case['halo'],
        initial_bytes=rows[0]['bytes'], initial_tokens=len(initial),
        initial_semantic_loss=any(t[0] == 'r' and 0 < t[2] == t[3] < t[1] for t in initial),
        checked_horizons=HORIZONS, counts=counts, per_h=per_h,
        informative_kept_events=counts['kept'] > 0,
        validation='exact structure and literal containment; no scientific-success inference from empty events')


def _bucket():
    return dict(events=0, **{category: 0 for category in CATEGORIES})


def _counts():
    return dict(all=_bucket(), kept=_bucket())


def response_classes(items):
    """Class-weighted precision over the complete 128-case four-bit-tail panel."""
    require(type(items) in (list, tuple) and len(items) == 128, 'Response panel must contain exactly 128 cases')
    tails = [''.join(bits) for bits in product('01', repeat=4)]
    words = {f'(111(11){tail})' + suffix: dict(tail=tail, template='single' if not suffix else 'followed')
             for tail in tails for suffix in ('', '(0)')}
    expected = {(halo, (20, 8, 4), text) for halo in (-1, 0, 1, 2) for text in words}
    seen, names, grouped = set(), set(), defaultdict(list)
    for item in items:
        require(type(item) is dict and set(item) == {'case', 'prediction', 'truth'}, 'Response item schema differs')
        case = item['case']; _case(case)
        key = case['halo'], tuple(case['geometry']), case['text']
        require(case['panel'] == 'response' and key in expected, 'Unexpected response context/tail/geometry/halo')
        require(key not in seen and case['name'] not in names, 'Duplicate response case or name')
        seen.add(key); names.add(case['name'])
        evaluate_case(case, item['prediction'], item['truth'])
        group_key = case['halo'], tuple(case['geometry']), item['prediction']['states'][0]
        grouped[group_key].append(item)
    require(seen == expected, 'Incomplete compatible response assignments')
    groups, summaries = [], {}
    for (halo, geometry, initial_hex), members in sorted(grouped.items()):
        members.sort(key=lambda item: item['case']['name'])
        first = members[0]['prediction']
        consensus = {k: v for k, v in first.items() if k != 'index'}
        for member in members[1:]:
            require({k: v for k, v in member['prediction'].items() if k != 'index'} == consensus,
                    f'Non-autonomous/different predictions within halo {halo} initial-state class')
        counts, tracesets = _counts(), []
        for h, row in enumerate(first['rows']):
            slots = []
            for index, event in enumerate(row['events']):
                values_by_member = {member['case']['name']: member['truth'][h]['events'][index]['values'] for member in members}
                literal = sorted({v for values in values_by_member.values() for v in values})
                predicted = event['values']
                require(set(literal) <= set(predicted), 'Response class literal set outside predicted set')
                category = ('irreducibly_ambiguous' if len(literal) == 2 else
                            'excess_abstract_ambiguity' if len(predicted) == 2 else 'point_identified')
                for channel in ('all', 'kept') if event['kept'] else ('all',):
                    counts[channel]['events'] += 1
                    counts[channel][category] += 1
                slots.append(dict(event_index=index, event={k: v for k, v in event.items() if k != 'values'},
                    predicted_values=predicted, literal_values=literal,
                    literal_values_by_member=values_by_member, classification=category))
            tracesets.append(dict(h=h, slots=slots))
        group = dict(id=f'halo{halo}-class{len(groups):03d}', halo=halo, geometry=list(geometry), initial_hex=initial_hex,
            members=[m['case']['name'] for m in members], compatible_assignments=len(members),
            member_inputs=[dict(name=m['case']['name'], **words[m['case']['text']]) for m in members],
            tracesets=tracesets, class_weighted=counts)
        groups.append(group)
        summary = summaries.setdefault(str(halo), dict(classes=0, cases=0, classes_with_kept_events=0,
            classes_without_kept_events=0, class_weighted=_counts(), case_weighted=_counts()))
        summary['classes'] += 1; summary['cases'] += len(members)
        summary['classes_with_kept_events' if counts['kept']['events'] else 'classes_without_kept_events'] += 1
        for channel in ('all', 'kept'):
            for key, value in counts[channel].items():
                summary['class_weighted'][channel][key] += value
                summary['case_weighted'][channel][key] += len(members)*value
    return dict(schema='b6o-complete-response-class-precision-v1', scope=SCOPE,
        weighting='class_weighted counts each initial-state class/event slot once; case_weighted multiplies by compatible assignment count',
        case_count=len(items), tail_assignments_per_template=16, templates=2, groups=groups, summary_by_halo=summaries)
