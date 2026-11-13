"""Fixed B6x constructors; never imported by an autonomous worker."""
from . import operation_state_graph as graph
from .compressed_context import MAX_BYTES

CASES = (
    ('historical-geometry-constructed', (30_000_000_000, 500_000_000, 10_000)),
    ('literal-16-4', (960, 16, 4)),
    ('literal-16-8', (960, 16, 8)),
    ('literal-20-3', (1200, 20, 3)),
    ('literal-24-8', (1440, 24, 8)),
)


def text_node(g, text):
    return g.join([g.add(graph.RUN, (1, int(c))) if c in '01' else
                   g.add(graph.OPEN if c == '(' else graph.CLOSE) for c in text])


def initial(geometry):
    g = graph.Graph()
    power, n, pieces = text_node(g, '(01)'), geometry[0]//4+2, []
    while n:
        if n & 1:
            pieces.append(power)
        n >>= 1
        if n:
            power = g.cat(power, power)
    g.root = g.join([text_node(g, '1'), g.join(pieces), text_node(g, '((01))')])
    return dict(state=g.encode(MAX_BYTES).hex(), geometry=list(geometry))
