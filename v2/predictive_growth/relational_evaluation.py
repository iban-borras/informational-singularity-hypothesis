"""B6v evaluation only: independent literal supports and complete tiny classes."""
from collections import Counter, defaultdict

from . import boundary_support_oracle as oracle
from . import cut_response_state as interval
from . import relational_state as relation
from .boundary_memory import initial_state

MODELS = ('interval', 'relational', 'lossless')


def require(ok, message):
    if not ok:
        raise ValueError('B6v: '+message)


def inputs(cases):
    entries = []
    for case in cases:
        initial = initial_state(case['text'], case['halo'])
        full = initial_state(case['text'], -1)
        for model in MODELS:
            packed = (interval.encode(initial) if model == 'interval' else
                      relation.encode(relation.from_interval(full if model == 'lossless' else initial)))
            entries.append(dict(model=model, encoded=packed.hex(), geometry=case['geometry'],
                                horizons=case['horizons']))
    return entries


def evaluate_case(case, records, truth):
    result = dict(name=case['name'], panel=case['panel'], models={})
    initial_inputs = inputs([case])
    for model, record in zip(MODELS, records):
        require(record['model'] == model and len(record['rows']) == len(truth), 'record schema')
        expected_input = initial_inputs[MODELS.index(model)]['encoded']
        require(record['rows'][0]['state'] == expected_input, 'initial state binding')
        initial = oracle.initial_class(case['text'], -1 if model == 'lossless' else case['halo'])
        totals = Counter()
        rows = []
        for h, (saved, actual) in enumerate(zip(record['rows'], truth)):
            require(saved['h'] == h, 'horizon order')
            core = interval if model == 'interval' else relation
            packed = bytes.fromhex(saved['state'])
            state = core.decode(packed)
            tokens = state if model == 'interval' else state['word']
            ranges = 0 if model == 'interval' else sum(1 if t[0] == 's' else len(t[1]) if t[0] == 'a' else 0 for t in tokens)
            require(saved['tokens'] == len(tokens) and saved['ranges'] == ranges, 'state cost metadata')
            bracket = core.bracket_trace(state) if model == 'interval' else core.brackets(state)
            require(saved['bytes'] == len(packed) and core.size(state) == len(actual['word']), 'state size')
            require(saved['brackets'] == bracket == actual['brackets'], 'bracket structure')
            require(saved['schedule'] == actual['schedule'], 'dispatch schedule')
            if model != 'interval':
                predicted = relation.bit_values(state)
                exact = [[pos, oracle.class_values(support, initial)] for pos, support in actual['bit_supports']]
                require(predicted == exact, 'current-bit marginal mismatch')
                totals['bit_marginals'] += len(exact)
            else:
                lo, hi = interval.zero_bounds(state)
                require(lo <= actual['word'].count('0') <= hi, 'interval zero coverage')
            require(len(saved['events']) == len(actual['events']), 'event count')
            events = []
            for event, literal in zip(saved['events'], actual['events']):
                structural = {k: v for k, v in literal.items() if k not in ('support', 'values')}
                require({k: v for k, v in event.items() if k != 'values'} == structural, 'event identity')
                exact = oracle.class_values(literal['support'], initial)
                require(literal['values'][0] in exact, 'literal membership')
                require(set(exact) <= set(event['values']), 'prediction excludes possible value')
                if model != 'interval':
                    require(event['values'] == exact, 'relational marginal is not exact')
                excess = len(exact) == 1 and len(event['values']) == 2
                category = 'excess' if excess else 'ambiguous' if len(exact) == 2 else 'determined'
                totals[category] += 1
                if event['kept']:
                    totals['kept_'+category] += 1
                events.append(dict(**event, exact=exact, literal=literal['values']))
            rows.append(dict(h=h, bytes=len(packed), tokens=saved['tokens'], ranges=saved['ranges'],
                             update_seconds=saved['update_seconds'], events=events))
        if case['panel'] in ('E', 'U', 'D'):
            events = rows[case['target_h']]['events']
            if case['panel'] == 'D':
                target = [e for e in events if e['kept'] and e['chunk'] == 3 and e['open'] == 3 and e['close'] == 13]
            else:
                target = [e for e in events if e['kept'] and e['open'] == 0 and e['close'] == len(case['text'])-1]
            require(len(target) == 1, 'unique analytical target')
            target = target[0]
            if model != 'lossless':
                wanted = [0] if case['panel'] == 'E' and model == 'relational' else [0, 1]
                require(target['values'] == wanted, 'declared target')
        result['models'][model] = dict(totals=dict(totals), rows=rows,
            initial_bytes=rows[0]['bytes'], peak_bytes=max(r['bytes'] for r in rows),
            final_bytes=rows[-1]['bytes'], update_seconds=sum(r['update_seconds'] for r in rows))
    return result


def complete_classes(cases, records, truths):
    groups = defaultdict(list)
    for i, case in enumerate(cases):
        if case['panel'] == 'exhaustive':
            key = (case['template'], case['halo'], tuple(case['geometry']), records[3*i+1]['rows'][0]['state'])
            groups[key].append(i)
    result = []
    for key, members in groups.items():
        # All 2^k literal assignments are in the fixed template bank. Encoding
        # defines the partition, so every one of these classes is complete.
        first = records[3*members[0]+1]['rows']
        for i in members:
            rows = records[3*i+1]['rows']
            require([{k:v for k,v in r.items() if k != 'update_seconds'} for r in rows] ==
                    [{k:v for k,v in r.items() if k != 'update_seconds'} for r in first], 'same-class predictions')
        bit_checks = event_checks = 0
        for h, row in enumerate(first):
            state = relation.decode(bytes.fromhex(row['state']))
            words = [truths[i][h]['word'] for i in members]
            expected = [[pos, sorted({int(w[pos]) for w in words})]
                        for pos, c in enumerate(words[0]) if c in '01']
            require(relation.bit_values(state) == expected, 'exhaustive bit union')
            bit_checks += len(expected)
            for e, event in enumerate(row['events']):
                values = sorted({truths[i][h]['events'][e]['values'][0] for i in members})
                require(event['values'] == values, 'exhaustive event union')
                event_checks += 1
        result.append(dict(template=key[0], halo=key[1], geometry=list(key[2]),
                           members=len(members), bit_checks=bit_checks, event_checks=event_checks))
    return result


def summarize(cases, results):
    panels = []
    for panel in dict.fromkeys(c['panel'] for c in cases):
        selected = [r for r in results if r['panel'] == panel]
        for model in MODELS:
            values = [r['models'][model] for r in selected]
            totals = Counter()
            for v in values:
                totals.update(v['totals'])
            panels.append(dict(panel=panel, model=model, cases=len(values), **dict(totals),
                initial_bytes=sum(v['initial_bytes'] for v in values),
                sum_case_peak_bytes=sum(v['peak_bytes'] for v in values),
                maximum_state_bytes=max(v['peak_bytes'] for v in values),
                final_bytes=sum(v['final_bytes'] for v in values),
                update_seconds=sum(v['update_seconds'] for v in values)))
    return panels
