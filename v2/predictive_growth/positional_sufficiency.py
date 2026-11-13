"""B6fn Cartesian vocabulary envelope and exact weighted binary completion count."""
import re
from collections import Counter


def analyse(cert, guard=lambda: None):
    guard()
    assert len(cert['source']) <= 1 << 20, 'Literal source cap'
    rows = list(re.finditer('[01]+', cert['source']))
    envelopes = {}
    for row in rows:
        for offset, bit in enumerate(row[0]):
            envelopes.setdefault((len(row[0]), offset), set()).add(int(bit))
    domains = {}; weights = Counter()
    for row in rows:
        for offset, position in enumerate(range(row.start(), row.end())):
            origin = cert['root'][position]
            domains[origin] = domains.get(origin, {0, 1}) & envelopes[len(row[0]), offset]
            weights[origin] += 1
    assert all(domains.values())
    free = sorted(o for o, bits in domains.items() if len(bits) == 2)
    fixed = {o: next(iter(bits)) for o, bits in domains.items() if len(bits) == 1}
    fixed_ones = sum(weights[o]*bit for o, bit in fixed.items())
    target = cert['source'].count('1'); residual = target-fixed_ones
    assert 0 <= residual <= sum(weights[o] for o in free)
    assert len(free) <= 1024 and (len(free)+1)*(residual+1) <= 1000000, 'Coefficient allocation cap'
    guard()
    # Suffix coefficient table, truncated only above the nonnegative target.
    suffix = [[0]*(residual+1) for _ in range(len(free)+1)]
    suffix[-1][0] = 1
    for index in range(len(free)-1, -1, -1):
        guard(); weight = weights[free[index]]
        for value in range(residual+1):
            suffix[index][value] = suffix[index+1][value]
            if value >= weight:
                suffix[index][value] += suffix[index+1][value-weight]
    count = suffix[0][residual]
    assert count > 0

    def word(values):
        return ''.join(str(values[t]) if type(t) is int else t for t in cert['root'])

    sk_witnesses = []
    for rank in range(min(2, 1 << len(free))):
        values = fixed.copy()
        values.update((o, (rank >> (len(free)-1-i)) & 1) for i, o in enumerate(free))
        sk_witnesses.append(word(values))
    skt_witnesses = []
    for rank in range(min(2, count)):
        values = fixed.copy(); remain = residual
        for index, origin in enumerate(free):
            guard(); zeros = suffix[index+1][remain]
            if rank < zeros:
                values[origin] = 0
            else:
                rank -= zeros; values[origin] = 1; remain -= weights[origin]
                assert remain >= 0
        assert remain == 0 and rank == 0
        skt_witnesses.append(word(values))
    return dict(envelopes=[dict(length=l, offset=j, bits=sorted(bits)) for (l, j), bits in sorted(envelopes.items())],
                origins=[dict(origin=o, weight=weights[o], bits=sorted(domains[o])) for o in sorted(domains)],
                free_origins=len(free), fixed_ones=fixed_ones, target_ones=target, residual_ones=residual,
                SK_words=1 << len(free), SKT_words=count, SK_witnesses=sk_witnesses,
                SKT_witnesses=skt_witnesses, coefficient_cells=(len(free)+1)*(residual+1))
