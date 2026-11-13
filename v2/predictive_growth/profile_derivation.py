"""B6ee: predictions from the accumulation recurrence; bounded literal controls."""
from collections import Counter
import re

POLICIES = ((1, True), (0, True), (2, True), (1, False))
RESERVED = (4, 5, 6, 7, 8)
COMPRESSED = (9, 13, 17, 21)


def fib(n):
    if n < 0:
        raise ValueError('Negative Fibonacci index')
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a+b
    return a


def diagonal(n, q=1, decay=True):
    if n < 0 or q not in (0, 1, 2) or (not decay and q != 1):
        raise ValueError('Outside declared family')
    if not decay:
        return [2**d for d in range(n)]
    out = [1, q+2]
    while len(out) < n:
        out.append((q+2)*out[-1]-q*out[-2])
    return out[:n]


def predicted(n, q=1, decay=True):
    b = diagonal(n, q, decay)
    snapshot = {str(r): b[n-r] for r in range(1, n+1)}
    frames = []
    for t in range(n+2):
        row = {str(r): b[n-r-t] for r in range(1, n-t+1)}
        if t <= n:
            row[str(n+1-t)] = 1
        frames.append(row)
    return dict(n=n, q=q, decay=decay, snapshot=snapshot, frames=frames)


def prune_literal(word, reducer='and'):
    if reducer not in ('and', 'xor'):
        raise ValueError('Unknown reducer')
    def leaf(match):
        bits = match.group()[1:-1]
        return str(int('0' not in bits) if reducer == 'and' else bits.count('1') % 2)
    return re.sub(r'\([01]+\)', leaf, word)


def literal_source(n, q=1, decay=True, reducer='and', guard=lambda: None):
    """Construct from words only; never consult predictions or rank recurrence."""
    if not 0 <= n <= 8 or (q, decay) not in POLICIES:
        raise ValueError('Literal case outside fixed small domain')
    word = ''
    for _ in range(n):
        guard()
        base = word+'0'
        frame = '('+base+')1'
        parts = [base]*q
        if decay:
            while True:
                parts.append(frame)
                after = prune_literal(frame, reducer)
                if after == frame:
                    break
                frame = after
        else:
            parts.append(frame)
        word = ''.join(parts)
        if len(word) > 2 << 20:
            raise ValueError('2MiB literal ceiling')
    return word, '('+word+'0)1'


def block_profile(blocks, root, guard=lambda: None):
    """Propagate physical weights over existing nodes; no Fibonacci counts."""
    weights = [0]*len(blocks.nodes)
    weights[root] = 1
    out = Counter()
    for i in range(root, -1, -1):
        if i % 1024 == 0:
            guard()
        w = weights[i]
        if not w:
            continue
        node = blocks.nodes[i]
        if node.kind == 'wrap':
            out[str(node.height)] += w
        for child in node.children:
            if child >= i:
                raise ValueError('Non-topological block graph')
            weights[child] += w
    return dict(out)


def compare(actual, expected):
    if actual != expected:
        raise ValueError(f'Profile mismatch: actual={actual}, expected={expected}')


def prediction_bank():
    return dict(literal=[predicted(n, q, decay) for n in RESERVED for q, decay in POLICIES],
                compressed=[predicted(n) for n in COMPRESSED],
                historical=dict(n=21, t=1, profile=predicted(21)['frames'][1],
                                total=fib(41), maximum=21, recurrence_failure=dict(rank=19, residual=1)),
                exposure='Operationally reserved in B6ee, not asserted unseen in project history; historical n21/t1 exposed')
