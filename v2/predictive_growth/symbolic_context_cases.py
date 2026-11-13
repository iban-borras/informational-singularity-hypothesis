"""Fixed B6y constructors; excluded from autonomous prediction workers."""
from . import symbolic_context as sym

GEOMETRIES = ((30_000_000_000, 500_000_000, 10_000), (960, 16, 4), (1440, 24, 8))
MODES = ('paired', 'copied', 'independent')
CASES = tuple((f'{i}-{mode}', geometry, mode)
              for i, geometry in enumerate(GEOMETRIES) for mode in MODES)


def text_node(g, text):
    return g.join([g.bit(int(c)) if c in '01' else g.add(sym.OPEN if c == '(' else sym.CLOSE) for c in text])


def repeat(g, node, count):
    parts = []
    while count:
        if count & 1:
            parts.append(node)
        count >>= 1
        if count:
            node = g.cat(node, node)
    return g.join(parts)


def initial(geometry, mode):
    sym.require(mode in MODES, 'fixed relation mode')
    R, M, O = geometry
    g = sym.Graph([(2, 1)]*(2 if mode == 'independent' else 1))
    a = g.add(sym.EXPR, ((0, 0, 1),))
    b = a if mode == 'copied' else g.add(sym.EXPR, ((1, 0, 1),) if mode == 'independent' else ((0, 1, 2),))
    prefix = g.join([g.bit(1), repeat(g, text_node(g, '(01)'), R//4-1)])
    tail = g.join([text_node(g, '(('), g.add(sym.RUN, (1, M-O-3)), text_node(g, ')'),
                   g.add(sym.RUN, (1, O-1)), a, b, text_node(g, ')')])
    g.root = g.cat(prefix, tail)
    return dict(state=g.encode().hex(), geometry=list(geometry))
