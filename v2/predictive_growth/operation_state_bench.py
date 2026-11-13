"""Synthetic-only operation-state witnesses and a fixed bounded capability matrix."""
from dataclasses import asdict
import hashlib
import re

from . import operation_state as op
from .organisation_oracle import hybrid, labelled_source


BUDGETS = (16 * 1024, 64 * 1024, 256 * 1024)
MODELS = (('D', -1), ('J', -1), *(('L', d) for d in (0, 1, 2, 4, 8)))
REPEATS = (1, 32, 1024)
HORIZON = 4
DISPATCH = ((251, 53, 7), (307, 71, 7))
TEMPLATES = (
    ('empty', ''), ('binary-mixed', '0011'), ('all-ones', '1' * 64),
    ('all-zeros', '0' * 64), ('terminal-mixed', '(0011)'),
    ('nested-mixed', '((01)11)'), ('sibling-runs', '((00)(11))'),
    ('empty-groups', '(()())'), ('broken-syntax', ')((01)0('),
    ('boundary-runs', '(0)1(11)0'), ('asymmetric', '((00)11)((01)01)'),
    ('deep', '(' * 12 + '01' + ')' * 12),
)


def model_name(kind, depth):
    return kind if kind != 'L' else f'L{depth}'


def cases():
    return [dict(name=f'{name}-r{n}', template=text, repeats=n)
            for name, text in TEMPLATES for n in REPEATS]


def configuration():
    return dict(schema_version=1, domain='bounded-synthetic-words-only',
                source_cases=cases(), models=[list(x) for x in MODELS],
                budgets=list(BUDGETS), recursive_untrimmed_passes=HORIZON,
                historical_dispatches=[list(x) for x in DISPATCH],
                no_HSI_reads=True, no_empirical_model_selection=True,
                acceptance='Every claimed exact update equals the direct oracle; unresolved and budget-exceeded are valid capability outcomes; mandatory collision witnesses hold')


def direct_pass(text):
    return re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', text)


def direct_summary(text):
    depth, levels = 0, [0]
    for ch in text:
        depth += (ch == '(') - (ch == ')')
        levels.append(depth)
    parens = [x for x in text if x in '()']
    head, tail = re.match('[01]*', text)[0], re.search('[01]*$', text)[0]
    return dict(chars=len(text), bits=text.count('0') + text.count('1'), ones=text.count('1'),
                delta=depth, low=min(levels), high=max(levels), head=len(head),
                head_ones=head.count('1'), tail=len(tail), tail_ones=tail.count('1'),
                first=parens[0] if parens else '', last=parens[-1] if parens else '')


def check_exact(state, expected):
    if asdict(op.summary(state)) != expected:
        raise AssertionError('Reduced state claimed an exact update contradicted by direct oracle')


def collision_witnesses():
    out = []
    for name, kind, a, b, horizon in (
            ('D-pruning', 'D', '(00)1', '0(01)', 1),
            ('J-pruning', 'J', '((00)11)', '((01)01)', 1),
            ('J-two-pass', 'J', '((00)(11))', '(00)((11))', 2)):
        left, right = op.encode(op.from_text(a, kind)), op.encode(op.from_text(b, kind))
        assert left == right
        x, y = a, b
        for _ in range(horizon):
            x, y = direct_pass(x), direct_pass(y)
        assert direct_summary(x) != direct_summary(y)
        out.append(dict(name=name, source=[a, b], horizon=horizon,
                        same_serialized_state=True, state_hex=left.hex(),
                        future=[x, y], different_future_summary=True,
                        domain='synthetic grammar, not certified B-orbit collision'))
    for depth in (0, 1, 2, 4, 8):
        a, b = op.from_text('01', depth=depth), op.from_text('10', depth=depth)
        assert op.encode(a) == op.encode(b)
        assert op.slice_chars(a, 0, 1).state is None
        out.append(dict(name=f'L{depth}-mixed-run-slice', source=['01', '10'],
                        structural_slice=[0, 1], same_serialized_state=True,
                        state_hex=op.encode(a).hex(), future=['0', '1'],
                        decoder_status='unresolved', different_future_summary=True,
                        domain='synthetic grammar, not certified B-orbit collision'))
    # More structure resolves the named one-step J ambiguity, not arbitrary cuts.
    a, b = (op.from_text(x, depth=1) for x in ('((00)11)', '((01)01)'))
    assert op.encode(a) != op.encode(b)
    for text, state in zip(('((00)11)', '((01)01)'), (a, b)):
        result = op.prune(state)
        assert result.state is not None
        check_exact(result.state, direct_summary(direct_pass(text)))
    return dict(collision_cases=out, count=len(out), L1_resolves_named_J_witness=True,
                general_B_orbit_closure_proved=False)


def run_case(case):
    text = case['template'] * case['repeats']
    expected, current = [], text
    for _ in range(HORIZON):
        current = direct_pass(current)
        expected.append(direct_summary(current))
    legacy = [direct_summary(''.join(x[0] for x in hybrid(labelled_source(text, 'synthetic'), *p)))
              for p in DISPATCH]
    blobs, rows = {}, []
    for kind, depth in MODELS:
        name = model_name(kind, depth)
        payload = op.encode(op.from_text(text, kind, depth))
        blobs[name] = payload
        for budget in BUDGETS:
            row = dict(case=case['name'], model=name, budget_bytes=budget,
                       actual_bytes=len(payload), fits=len(payload) <= budget,
                       state_sha256=hashlib.sha256(payload).hexdigest().upper(),
                       recursion=[], dispatch=[])
            rows.append(row)
            if not row['fits']:
                row['status'] = 'budget-exceeded'
                continue
            state = op.decode(payload, budget)
            if op.counts(state) != (text.count('0') + text.count('1'), text.count('1')):
                raise AssertionError('Serialized source counts differ')
            current = state
            for step, truth in enumerate(expected, 1):
                result = op.prune(current)
                entry = dict(step=step, status=result.status, reason=result.reason)
                row['recursion'].append(entry)
                if result.state is None:
                    break
                check_exact(result.state, truth)
                encoded = op.encode(result.state)
                entry.update(actual_bytes=len(encoded), bits=truth['bits'], ones=truth['ones'])
                if len(encoded) > budget:
                    entry['status'] = 'budget-exceeded'
                    break
                current = op.decode(encoded, budget)
            for parameters, truth in zip(DISPATCH, legacy):
                result = op.hybrid(state, *parameters)
                entry = dict(parameters=list(parameters), status=result.status, reason=result.reason)
                if result.state is not None:
                    check_exact(result.state, truth)
                    size = len(op.encode(result.state))
                    entry.update(actual_bytes=size, bits=truth['bits'], ones=truth['ones'])
                    if size > budget:
                        entry['status'] = 'budget-exceeded'
                row['dispatch'].append(entry)
            row['status'] = 'capabilities-reported'
    return dict(case=case, structural_chars=len(text), source_summary=direct_summary(text),
                source_sha256=hashlib.sha256(text.encode('ascii')).hexdigest().upper(), rows=rows), blobs


def summarize(results, witnesses):
    rows = [row for case in results for row in case['rows']]
    counts = []
    for kind, depth in MODELS:
        model = model_name(kind, depth)
        for budget in BUDGETS:
            group = [r for r in rows if (r['model'], r['budget_bytes']) == (model, budget)]
            counts.append(dict(model=model, budget_bytes=budget, cases=len(group),
                               source_fits=sum(r['fits'] for r in group),
                               four_passes_exact=sum(len(r['recursion']) == HORIZON and
                                                    all(x['status'] == 'exact-state-update' for x in r['recursion'])
                                                    for r in group),
                               dispatches_exact=sum(x['status'] == 'exact-state-update' for r in group for x in r['dispatch']),
                               dispatches_unresolved=sum(x['status'] == 'unresolved' for r in group for x in r['dispatch'])))
    return dict(outcome='synthetic-operation-state-capabilities-measured', cases=len(results),
                rows=len(rows), models=len(MODELS), collision_witnesses=witnesses['count'],
                capability_matrix=counts, HSI_reads=0, HSI_prediction_claim=False,
                retrospective_grammar_fixtures_not_statistical_validation=True,
                budget_note='Matched ceilings, not equal actual state size or optimally spent budgets')
