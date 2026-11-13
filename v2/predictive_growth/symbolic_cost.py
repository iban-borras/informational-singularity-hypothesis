"""B6z fixed cost cases and state accounting; no predictor changes."""
from collections import Counter

from . import symbolic_context as sym
from .symbolic_context_cases import repeat, text_node

MAIN = (30_000_000_000, 500_000_000, 10_000)
SMALL = (4096, 256, 16)


def cases():
    out = []
    for scale, geometry, sizes, copies in (
            ('main', MAIN, (4, 8, 16, 32, 64), (1, 2, 4, 8)),
            ('small', SMALL, (4, 8), (1, 2))):
        for n in sizes:
            for k in copies:
                for order in ('contiguous', 'scattered'):
                    out.append(dict(name=f'{scale}-n{n}-k{k}-{order}', scale=scale,
                                    geometry=list(geometry), n=n, k=k, order=order,
                                    kind='uncertain', q=n//2*k))
        if scale == 'main':
            for n in (4, 64):
                out.append(dict(name=f'main-full-n{n}', scale=scale, geometry=list(geometry),
                                n=n, k=1, order='full', kind='uncertain', q=n))
        for q in sorted({c['q'] for c in out if c['scale'] == scale}):
            for value in (0, 1):
                out.append(dict(name=f'{scale}-known{value}-q{q}', scale=scale, geometry=list(geometry),
                                n=0, k=1, order='known', kind='known', q=q, value=value))
    return out


CASES = cases()


def selected(case):
    n = case['n']
    return list(range(n)) if case['order'] == 'full' else list(
        range(n//2)) if case['order'] == 'contiguous' else list(range(0, n, 2))


def initial(case):
    R, M, O = case['geometry']
    n, q = case['n'], case['q']
    g = sym.Graph([(n, n//2)] if n else [])
    if case['kind'] == 'known':
        content = g.add(sym.RUN, (case['value'], q))
    else:
        sequence = g.join([g.add(sym.EXPR, ((0, i, i+1),)) for i in selected(case)])
        content = repeat(g, sequence, case['k'])
    prefix = g.join([g.bit(1), repeat(g, text_node(g, '(01)'), R//4-1)])
    tail = g.join([text_node(g, '(('), g.add(sym.RUN, (1, M-O-3)), text_node(g, ')'),
                   g.add(sym.RUN, (1, O-1)), content, text_node(g, ')')])
    g.root = g.cat(prefix, tail)
    return dict(state=g.encode().hex(), geometry=case['geometry'][:])


def measure(context):
    payload = bytes.fromhex(context['state'])
    g = sym.decode(payload)
    order, uses = g.order(), Counter({g.root: 1})
    expressions, active = [], set()
    for i in reversed(order):
        tag, value = g.nodes[i]
        if tag == sym.CONCAT:
            for child in value:
                uses[child] += uses[i]
        elif tag == sym.EXPR:
            support = {(b, j) for b, a, z in value for j in range(a, z)}
            active |= support
            expressions.append(dict(ranges=[list(r) for r in value], support_size=len(support), physical_uses=uses[i]))
    expressions.sort(key=lambda e: e['ranges'])
    return dict(state_bytes=len(payload), envelope_bytes=len(sym.wire(context)), nodes=len(order),
                represented_chars=g.summaries[g.root].chars, represented_bits=g.summaries[g.root].bits,
                logical_variables=sum(n for n, _ in g.blocks), active_variables=len(active),
                constraint_blocks=len(g.blocks), constraint_table_value_bytes=len(sym.wire(g.blocks)),
                unknown_expression_nodes=len(expressions), distinct_word_expressions=len(expressions),
                serialized_support_ranges=sum(len(e['ranges']) for e in expressions),
                physical_unknown_positions=sum(e['physical_uses'] for e in expressions),
                expressions=expressions)


def append(out, atom, count):
    if not count:
        return
    if out and out[-1][0] == atom:
        out[-1][1] += count
    else:
        out.append([atom, count])
    sym.require(len(out) <= 4096, 'symbolic output RLE ceiling')


def atomic_runs(g):
    """Exact expressions, not marginal '?' symbols; bounded full-word view."""
    memo = {}
    for i in g.order():
        tag, data = g.nodes[i]
        out = []
        if tag == sym.CONCAT:
            for atom, count in memo[data[0]]+memo[data[1]]:
                append(out, atom, count)
        elif tag == sym.RUN:
            out = [[str(data[0]), data[1]]]
        elif tag == sym.EXPR:
            out = [[data, 1]]
        elif tag in (sym.OPEN, sym.CLOSE):
            out = [['(' if tag == sym.OPEN else ')', 1]]
        memo[i] = out
    return memo[g.root]
