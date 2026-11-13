"""Fixed 2,055-case B6n bank and small directed literal checks; no HSI reads."""
from .fixed_policy_bank import literal
from . import core_response_oracle as oracle
from . import ordered_provenance_oracle as historical_oracle


POLICY = (2, 2, 2, 2)
SINGLE_TEMPLATES = ('A', '(A)')
PAIR_TEMPLATES = ('(AB)', '(A)((B))', '((A)1B)',
                  *(f'({run}A)(B{run})' for run in ('', '1', '11', '0', '01', '10')))


def _case(name, template, types, words):
    return dict(name=name, template=template,
                types={hole: list(key) for hole, key in types.items()},
                cores={hole: words[key] for hole, key in types.items()},
                heights={hole: key[0]-key[1]+1 for hole, key in types.items()})


def build_cases():
    """Return the entire preregistered Cartesian panel, without evaluating it."""
    words = literal(4, POLICY)
    keys, out = sorted(words), []
    for index, template in enumerate(SINGLE_TEMPLATES):
        for n, j in keys:
            out.append(_case(f's{index}-n{n}-j{j}', template, {'A': (n, j)}, words))
    for index, template in enumerate(PAIR_TEMPLATES):
        for a in keys:
            for b in keys:
                name = f'p{index}-a{a[0]}-{a[1]}-b{b[0]}-{b[1]}'
                out.append(_case(name, template, {'A': a, 'B': b}, words))
    return out


def directed_cases():
    """Separate witnesses/controls; these never replace any principal-panel row."""
    words = literal(1, (2,))
    rows = [
        ('active-order', '(A)((B))', {'A': (0, 0), 'B': (1, 0)}),
        ('active-swap', '(A)((B))', {'A': (1, 0), 'B': (0, 0)}),
        ('clock-short', '(A)', {'A': (0, 0)}),
        ('clock-long', '(A)', {'A': (1, 1)}),
        ('all-ones', '(111)', {}),
        ('run-fusion', '(1A11B1)', {'A': (0, 0), 'B': (1, 1)}),
        ('flat-order', '(A)(B)', {'A': (0, 0), 'B': (1, 0)}),
        ('flat-swap', '(A)(B)', {'A': (1, 0), 'B': (0, 0)}),
        ('empty-forest', '', {}),
        ('bits-only', '11001', {}),
    ]
    return [_case(name, template, types, words) for name, template, types in rows]


def directed_checks():
    """Check literal witnesses independently of the new response-state code.

    A check failure is a fixture/oracle discrepancy, not an N1 verdict.
    The H witness uses the existing character-slicing oracle, never clocks.
    Returned details are JSON-compatible and contain no generated HSI input.
    """
    def require(condition, label):
        if not condition:
            raise ValueError('Directed literal check differs: '+label)

    cases = {case['name']: case for case in directed_cases()}
    traces = {name: oracle.trace(case['template'], case['cores'], 8, include_words=True)
              for name, case in cases.items()}
    active = {}
    for name, expected in (('active-order', [2, 4, 3]), ('active-swap', [3, 3, 2])):
        times = {event['id']: row['h'] for row in traces[name] for event in row['events']}
        require([times[index] for index in range(3)] == expected, name+' collapse times')
        active[name] = dict(collapse_times=expected, alive_h3=traces[name][3]['alive'],
                            word_h3=traces[name][3]['word'])
    require(active['active-order']['word_h3'] == '0(0)', 'active-order h3')
    require(active['active-swap']['word_h3'] == '00', 'active-swap h3')

    short, long = cases['clock-short'], cases['clock-long']
    require(short['heights'] == long['heights'] == {'A': 1}, 'collision clock')
    collision = [oracle.render(case['template'], case['cores']) for case in (short, long)]
    require(collision == ['((0))', '((0010100))'], 'collision words')
    require(oracle.trace(short['template'], short['cores']) == oracle.trace(long['template'], long['cores']),
            'collision context trace')
    geometry, histories = (20, 6, 1), []
    for text in collision:
        tokens = historical_oracle.source(text, 'b6n-directed')
        history = [text]
        for step in (1, 2):
            tokens, _ = historical_oracle.hybrid(tokens, geometry, f'H{step}')
            history.append(''.join(token['symbol'] for token in tokens))
        histories.append(history)
    require(histories == [['((0))', '(0)', '0'], ['((0010100))']*3], 'H counterexample')

    require(traces['all-ones'][1]['events'] == [dict(id=0, value=1)], 'all-ones value')
    require(traces['run-fusion'][1]['word'] == '(101101)', 'run fusion h1')
    require(traces['run-fusion'][2]['events'] == [dict(id=0, value=0)], 'run fusion value')
    counts = [[len(row['alive']) for row in traces[name]] for name in ('flat-order', 'flat-swap')]
    require(counts[0] == counts[1], 'flat additive counts')
    require(traces['flat-order'][-1]['word'] == traces['flat-swap'][-1]['word'] == '00', 'flat terminal word')
    require(all(not row['alive'] and not row['events'] for name in ('empty-forest', 'bits-only')
                for row in traces[name]), 'empty context controls')
    rejected = []
    for template in ('()', '(())', '(A())', '(', ')', 'A)'):
        cores = short['cores'] if 'A' in template else {}
        try:
            oracle.trace(template, cores, 1)
        except ValueError:
            rejected.append(template)
        else:
            raise AssertionError('Invalid domain accepted: '+template)
    return dict(passed=True, active=active, collision=dict(words=collision, heights=short['heights']),
                historical=dict(geometry=list(geometry), traces=histories),
                flat_alive_counts=counts, rejected_contexts=rejected,
                all_ones_value=1, run_fusion_value=0)
