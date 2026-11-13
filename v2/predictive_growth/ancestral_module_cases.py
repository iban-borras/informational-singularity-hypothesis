"""Fixed small synthetic inputs for B6h; no paths, random draws or HSI data."""


def registry():
    def case(name, modules, geometry, expected='capability-only', separators=None):
        return dict(name=name, modules=list(modules), geometry=list(geometry), expected=expected,
                    separators=separators if separators is not None else ['']*(len(modules)+1))
    return [
        case('witness', ['(00)', '(00)', '(11)', '(11)'], (16, 8, 4), 'active'),
        case('flat-identical', ['(01)']*4, (16, 8, 4), 'flat'),
        case('nested', ['((00))', '((01))', '((10))', '((11))'], (19, 9, 3)),
        case('duplicate-nested', ['((01))', '((01))', '((10))', '((10))'], (17, 8, 3)),
        case('separators-partial', ['(00)', '(11)', '(01)', '(10)'], (13, 7, 2),
             separators=['1', '(', '0', ')', '01']),
        case('bit-overlap-drop', ['00110', '11000', '00101', '10110'], (13, 7, 2)),
        case('split-classes', ['(00)', '(11)', '((00))', '((11))'], (17, 9, 2)),
        case('singleton-classes', ['(0)', '(00)', '((0))', '(0(0))'], (11, 6, 2), 'immobile'),
        case('empty-groups', ['(0)()', '(1)()'], (9, 6, 2)),
    ]
