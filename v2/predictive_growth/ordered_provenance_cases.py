"""Frozen synthetic specifications only; shared by two independent interpreters."""
import random


def registry():
    def case(name, text='', steps=(), expression=None, **extra):
        return dict(name=name, sources=[dict(name='S', origin='synthetic/S', text=text,
                    char_base=0, bit_base=0)], expression=expression or ['source', 'S'],
                    steps=list(steps), required=extra.pop('required', True), **extra)

    p = lambda label: dict(op='prune', label=label)
    h = lambda label, geometry=(31, 13, 3): dict(op='hybrid', label=label, geometry=list(geometry))
    cases = [
        case('identity', '(01)111)0('),
        case('equal-content-distinct-origins', '(01)(11)', [p('P1')],
             expression=['concat', ['source', 'S'], ['source', 'T']]),
        case('repeated-same-source', '(01)11', [p('P1')],
             expression=['concat', ['source', 'S'], ['source', 'S']]),
        case('nested-collapse-parents', '(((01)(111))1)((11))', [p('P1'), p('P2'), p('P3')]),
        case('explicit-unknown', '(01)11', [dict(op='unknown', reason='synthetic-unattributed'), p('P1')]),
        case('empty-source'),
        case('orphan-parentheses', ')00((01)1('*7, [h('H1'), h('H2')]),
        case('cross-origin-interface', '01', [p('P1')], expression=['concat',
             ['literal', '(', 'wrapper'], ['source', 'S'], ['literal', ')', 'wrapper'],
             ['source', 'T']]),
        case('input-overlap-output-trim', '((01)(111))001(11111)0'*4, [h('H1'), h('H2')]),
        case('retained-frame-interface', '((01)(111))01'*3,
             [dict(op='append_hybrid', label='H1', geometry=[37, 17, 4]), p('P2')]),
    ]
    cases[1]['sources'].append(dict(name='T', origin='synthetic/T', text='(01)(11)', char_base=0, bit_base=0))
    cases[7]['sources'].append(dict(name='T', origin='synthetic/T', text='(111)0', char_base=2**32+9, bit_base=2**32+7))
    for seed in range(1, 11):
        rng = random.Random(20261017+seed)
        text = ''.join(rng.choices('01()', weights=(4, 4, 1, 1), k=192))
        cases.append(case(f'composed-seed{seed}', text, [h('H1'), p('P2'), h('H3')]))
    for size in (256, 1024, 4096, 16384):
        for number, pattern in enumerate(('((01)(111))0', ')001((11)0')):
            text = (pattern*((size+len(pattern)-1)//len(pattern)))[:size]
            cases.append(case(f'profile-{size}-{number}', text, [p('P1'), h('H2', (97, 31, 5)), p('P3')],
                              required=False, profile_chars=size))
    for prefix in (2**31-3, 2**31+3, 2**32-3, 2**32+3):
        c = case(f'large-coordinate-{prefix}', steps=[p('P1')],
                 query=[prefix, prefix+4], analytic_prefix=prefix)
        c['sources'][0].pop('text')
        c['sources'][0]['segments'] = [['0', prefix], ['(', 1], ['1', 2], [')', 1], ['0', 2], ['1', 1]]
        cases.append(c)
    return cases
