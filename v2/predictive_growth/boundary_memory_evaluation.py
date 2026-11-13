"""B6p supplied-record validation and exact marginal response diagnostics.

The support oracle is evaluation-only. Its supports and compatible class values
are never supplied to the autonomous interval-state worker.
"""
from . import boundary_support_oracle as oracle
from . import cut_response_state as core
from .boundary_memory import initial_state
from .cut_response_evaluation import EVENT_FIELDS, ROW_FIELDS, _events, _natural, require


TRUTH_FIELDS = {'h', 'word', 'brackets', 'events', 'schedule', 'bit_supports'}
CATEGORIES = ('point_identified', 'irreducibly_ambiguous', 'excess_abstract_ambiguity')


def _counts():
    return {channel: dict(events=0, **{key: 0 for key in CATEGORIES})
            for channel in ('all', 'kept')}


def _case(case):
    fields = {'name', 'panel', 'text', 'geometry', 'halo', 'horizons',
              'family_r', 'depth', 'assignment'}
    require(type(case) is dict and set(case) == fields, 'Case schema differs')
    require(all(type(case[k]) is str and case[k] for k in ('name', 'panel')),
            'Case name/panel is invalid')
    require(type(case['text']) is str and not set(case['text']) - set('01()'),
            'Case literal alphabet is invalid')
    require(type(case['halo']) is int and case['halo'] >= -1, 'Case halo is invalid')
    require(all(_natural(case[k]) for k in ('horizons', 'family_r', 'depth', 'assignment')),
            'Case numeric metadata is invalid')
    if case['horizons'] > oracle.MAX_HORIZONS:
        raise oracle.ResourceLimit('Case horizon ceiling exceeded')
    geometry = case['geometry']
    require(type(geometry) in (list, tuple) and len(geometry) == 3
            and all(type(v) is int for v in geometry)
            and geometry[0] >= 1 and 0 < geometry[2] < geometry[1], 'Case geometry is invalid')


def _brackets(value):
    return (type(value) is list and all(type(row) is list and len(row) == 3
            and _natural(row[0]) and type(row[1]) is str and row[1] in ('(', ')')
            and _natural(row[2]) for row in value))


def _supports(target, initial, original_zeros, where):
    rows, word = target['bit_supports'], target['word']
    require(type(rows) is list and all(type(row) is list and len(row) == 2
            and _natural(row[0]) and _natural(row[1]) for row in rows),
            where + ': literal bit-support schema differs')
    require([row[0] for row in rows] == [i for i, c in enumerate(word) if c in '01'],
            where + ': literal bit-support positions differ')
    for position, support in rows:
        require(support > 0 and not support & ~initial['bits'],
                where + ': literal bit support is not an initial-bit subset')
        require(int(word[position]) == int(not support & original_zeros),
                where + ': bit support excludes its literal value')
    return dict(rows)


def evaluate_case(case, prediction, truth):
    """Check every supplied horizon and classify exact marginal event precision.

    Counts are case/event-weighted, not independent statistical replicates.
    Exact attainable values concern one event, not joint attainability of rows.
    ResourceLimit propagates unchanged to the runner's resource-stop handling.
    """
    _case(case)
    name, steps = case['name'], case['horizons'] + 1
    require(type(prediction) is dict and set(prediction) == {'index', 'states', 'rows'}
            and _natural(prediction['index']), name + ': prediction schema/index differs')
    states, rows = prediction['states'], prediction['rows']
    require(type(states) is list and type(rows) is list and type(truth) is list
            and len(states) == len(rows) == len(truth) == steps,
            name + ': expected horizons 0..' + str(case['horizons']))
    initial = oracle.initial_class(case['text'], case['halo'])
    declared = core.encode(initial_state(case['text'], case['halo']))
    original_zeros = sum(1 << i for i, bit in enumerate(case['text']) if bit == '0')
    total, per_h, previous_supports = _counts(), [], {}
    for h, (encoded, row, target) in enumerate(zip(states, rows, truth)):
        where = f'{name} h={h}'
        require(type(encoded) is str, where + ': state must be hexadecimal text')
        if len(encoded) > 2 * core.MAX_BYTES:
            raise core.ResourceLimit('Encoded state character ceiling exceeded')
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
        if len(word) > oracle.MAX_CHARS:
            raise oracle.ResourceLimit('Literal row character ceiling exceeded')
        require(_natural(row['length_chars']) and row['length_chars'] == core.size(state) == len(word),
                where + ': length metadata or literal support differs')
        require(_natural(row['bytes']) and row['bytes'] == len(raw)
                and _natural(row['tokens']) and row['tokens'] == len(state),
                where + ': byte/token metadata differs')
        require(type(row['zeros']) is list and len(row['zeros']) == 2
                and all(_natural(v) for v in row['zeros'])
                and row['zeros'] == list(core.zero_bounds(state)), where + ': zero-bound metadata differs')
        require(_brackets(row['brackets']) and _brackets(target['brackets'])
                and row['brackets'] == core.bracket_trace(state) == target['brackets'],
                where + ': ordered bracket/origin trace differs')
        require(type(row['schedule']) is list and type(target['schedule']) is list
                and all(type(s) is list and len(s) == 8 and all(_natural(v) for v in s)
                        for s in row['schedule'] + target['schedule'])
                and row['schedule'] == target['schedule'], where + ': dispatch schedule differs')
        position = 0
        for index, token in enumerate(state):
            if token[0] == 'p':
                require(word[position] == token[1], where + ': literal mask differs at a bracket')
                require(token[2] < len(case['text']) and case['text'][token[2]] == token[1],
                        where + ': bracket origin is not an initial matching symbol')
                position += 1
            else:
                length, low, high = token[1:]
                fragment = word[position:position + length]
                require(not set(fragment) - set('01'), where + f': run {index} mask differs')
                require(low <= fragment.count('0') <= high,
                        where + f': run {index} excludes literal zero count')
                if case['halo'] == -1:
                    require(low == high and low in (0, length),
                            where + ': lossless control contains an unknown or mixed run')
                position += length
        supports = _supports(target, initial, original_zeros, where)
        _events(row['events'], False, where + ' prediction')
        require(type(target['events']) is list and all(type(e) is dict
                and set(e) == EVENT_FIELDS | {'support'} for e in target['events']),
                where + ': literal event schema differs')
        _events([{k: v for k, v in e.items() if k != 'support'} for e in target['events']],
                True, where + ' literal')
        require(len(row['events']) == len(target['events']), where + ': local event count differs')
        counts, diagnostics = _counts(), []
        for index, (event, actual) in enumerate(zip(row['events'], target['events'])):
            at = where + f': event {index}'
            coordinates = {k: v for k, v in event.items() if k != 'values'}
            require(coordinates == {k: v for k, v in actual.items() if k not in ('values', 'support')},
                    at + ' support/identity/kept differs')
            support = actual['support']
            require(_natural(support) and support > 0 and not support & ~initial['bits'],
                    at + ' support is not a nonempty initial-bit subset')
            expected_support = 0
            for pos in range(actual['start'] + 1, actual['stop'] - 1):
                expected_support |= previous_supports.get(pos, 0)
            require(support == expected_support, at + ' support differs from input-bit union')
            exact = oracle.class_values(support, initial)
            require(actual['values'] == [int(not support & original_zeros)],
                    at + ' support excludes literal value')
            require(actual['values'][0] in exact, at + ' exact class excludes literal value')
            require(set(exact) <= set(event['values']), at + ' prediction excludes exact class values')
            if case['halo'] == -1:
                require(event['values'] == exact == actual['values'], at + ' lossless event is not exact singleton')
            category = ('irreducibly_ambiguous' if len(exact) == 2 else
                        'excess_abstract_ambiguity' if len(event['values']) == 2 else 'point_identified')
            for channel in ('all', 'kept') if event['kept'] else ('all',):
                counts[channel]['events'] += 1
                counts[channel][category] += 1
            diagnostics.append(dict(event_index=index, **coordinates,
                predicted_values=event['values'], literal_values=actual['values'],
                exact_class_values=exact, classification=category,
                support_hex=hex(support), support_popcount=support.bit_count()))
        if h == 0:
            require(word == case['text'], where + ': literal initial word differs from case')
            require(not row['events'] and not row['schedule'], where + ': initial row has transition data')
            require(raw == declared, where + ': initial state differs from the declared encoder/halo')
            require(all(support == 1 << pos for pos, support in supports.items()),
                    where + ': initial support is not its source singleton')
        for channel in total:
            for key in total[channel]:
                total[channel][key] += counts[channel][key]
        per_h.append(dict(h=h, counts=counts, bytes=len(raw), tokens=len(state),
            zero_width=row['zeros'][1] - row['zeros'][0], zero_bounds=row['zeros'],
            actual_zeros=word.count('0'), events=diagnostics))
        previous_supports = supports
    return dict(name=name, panel=case['panel'], halo=case['halo'], family_r=case['family_r'],
        depth=case['depth'], assignment=case['assignment'], geometry=list(case['geometry']),
        horizons=case['horizons'], checked_horizons=steps, initial_bytes=rows[0]['bytes'],
        initial_tokens=rows[0]['tokens'], initial_semantic_loss=bool(initial['blocks']),
        informative_kept_events=total['kept']['events'] > 0, counts=total, per_h=per_h,
        validation='exact structure, literal containment and exact marginal class coverage; '
                   'empty targets are not informative and event counts are not independent replicates')
