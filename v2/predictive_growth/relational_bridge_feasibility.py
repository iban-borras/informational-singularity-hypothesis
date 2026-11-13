"""B6w fixed implementation-domain diagnostic; never opens historical payloads."""
import re

from . import cut_response_state as interval
from . import relational_state as rel

GEOMETRY = (30_000_000_000, 500_000_000, 10_000)


def require(ok, message):
    if not ok:
        raise ValueError('B6w: '+message)


def literal_p(text):
    return re.sub(r'\([01]+\)', lambda m: str(int('0' not in m[0])), text)


def literal_state(text):
    return rel.from_interval(interval.from_text(text, halo=-1))


def text_of(state):
    require(all(t[0] in ('p', 'k') for t in state['word']), 'literal state required')
    return ''.join(t[1] if t[0] == 'p' else str(t[1])*t[2] for t in state['word'])


def schedule_for(n, following):
    return [[0, n, n, 0, n, 0, 0, following]] if n else []


def diagnose(guard=lambda: None):
    require(rel.MAX_CHARS == 4096, 'B6v character cap changed')
    require(rel.MAX_CHARS < GEOMETRY[1] < GEOMETRY[0], 'single-fragment premise')
    fixtures = [('empty', ''), ('bare', '01'), ('leaf', '(01)'),
                ('nested', '((01)11)'), ('unbalanced', ')(01)('),
                ('max-run', '1'*4096), ('max-depth', '('*2047+'01'+')'*2047)]
    rows = []
    for name, original in fixtures:
        current, state = original, literal_state(original)
        for h in range(1, 4):
            guard()
            expected = literal_p(current)
            state, events, schedule = rel.hybrid(rel.decode(rel.encode(state)), GEOMETRY, guard)
            require(text_of(state) == expected, f'{name} H differs from literal P at {h}')
            require(schedule == schedule_for(len(current), len(expected)), f'{name} schedule')
            require(all(e['kept'] for e in events), f'{name} unexpected trim')
            rows.append(dict(case=name, h=h, input_chars=len(current), output_chars=len(expected),
                             schedule=schedule, events=len(events), equals_literal_P=True))
            current = expected

    members = [f'(({a}){b})' for a in ('01', '10') for b in ('01', '10')]
    encodings = [rel.encode(rel.from_interval(interval.from_text(t, 0))) for t in members]
    require(len(set(encodings)) == 1, 'reduced-class initial equivalence')
    state, class_rows = rel.decode(encodings[0]), []
    for h in range(1, 4):
        guard()
        before = len(members[0])
        members = [literal_p(t) for t in members]
        state, _, schedule = rel.hybrid(rel.decode(rel.encode(state)), GEOMETRY, guard)
        masks = {''.join(c if c in '()' else 'b' for c in t) for t in members}
        require(len(masks) == 1, 'assignment-independent literal structure')
        expected = [[p, sorted({int(t[p]) for t in members})]
                    for p, c in enumerate(members[0]) if c in '01']
        require(rel.bit_values(state) == expected, 'reduced-class marginal union')
        require([[p, c] for p, c, _ in rel.brackets(state)] ==
                [[p, c] for p, c in enumerate(members[0]) if c in '()'], 'reduced-class mask')
        require(schedule == schedule_for(before, len(members[0])), 'reduced-class schedule')
        class_rows.append(dict(h=h, members=members, bit_marginals=expected, schedule=schedule))

    # This countercontrol must exercise a real cut, rather than only confirming H=P.
    toy = (64, 3, 1)
    initial = literal_state('(01)')
    cut, _, schedule = rel.hybrid(initial, toy, guard)
    require(text_of(cut) == '(01)' and literal_p('(01)') == '0', 'cut countercontrol')
    shifted = literal_state('(01)')
    for t in shifted['word']:
        if t[0] == 'p':
            t[2] += 1_000_000_000_000
    shifted_cut, _, shifted_schedule = rel.hybrid(shifted, toy, guard)
    require(text_of(shifted_cut) == text_of(cut) and schedule == shifted_schedule,
            'bracket labels unexpectedly alter phase')
    rejected = []
    for n in (4097, 500_000_000):
        guard()
        try:
            rel.encode(dict(blocks=[], word=[['k', 1, n]]))
        except rel.ResourceLimit as exc:
            rejected.append(dict(represented_chars=n, raw_tokens=1, error=str(exc)))
        else:
            raise ValueError('B6w: oversized symbolic run was admitted')
    return dict(schema='b6w-domain-diagnostic-v1', geometry=GEOMETRY,
                represented_character_cap=rel.MAX_CHARS, literal_rows=rows,
                reduced_class_rows=class_rows,
                countercontrol=dict(input='(01)', geometry=toy, H=text_of(cut), P='0',
                                    schedule=schedule, shifted_labels_same_schedule=True),
                rejected_runs=rejected,
                gate='unchanged-B6v-cannot-exercise-historical-cuts',
                historical_utility='not-evaluated', new_historical_targets=0)
