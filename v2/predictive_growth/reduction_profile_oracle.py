"""Bounded structural rank census. Standard library only, no reduction engine."""
from collections import defaultdict


def census(text):
    if len(text) > 200000 or set(text)-set('01()'):
        raise ValueError('Structural oracle requires bounded literal words')
    # Frames: direct bits, direct ones, children, max child rank, child ones, blocked.
    stack, by_rank = [], defaultdict(lambda: dict(L=0, W=0, Z=0))
    blocked = unmatched_close = matched = 0
    for char in text:
        if char == '(':
            stack.append([0, 0, 0, 0, 0, False])
        elif char == ')':
            if not stack:
                unmatched_close += 1
                continue
            d, o, children, height, child_ones, invalid = stack.pop()
            matched += 1
            m, q = d+children, o+child_ones
            rank = height+1 if m and not invalid else None
            value = int(q == m) if rank else None
            if rank:
                row = by_rank[rank]
                row['L'] += 1
                row['W'] += m
                row['Z'] += q-value
            else:
                blocked += 1
            if stack:
                parent = stack[-1]
                parent[2] += 1
                parent[3] = max(parent[3], rank or 0)
                parent[4] += value or 0
                parent[5] |= rank is None
        elif stack:
            stack[-1][0] += 1
            stack[-1][1] += int(char)
    initial = dict(chars=len(text), bits=text.count('0')+text.count('1'), ones=text.count('1'))
    rows = [dict(rank=r, **by_rank[r]) for r in sorted(by_rank)]
    terminal = dict(chars=initial['chars']-sum(r['W']+r['L'] for r in rows),
        bits=initial['bits']-sum(r['W']-r['L'] for r in rows),
        ones=initial['ones']-sum(r['Z'] for r in rows))
    return dict(initial=initial, ranks=rows, terminal=terminal,
        syntax=dict(matched_groups=matched, blocked_groups=blocked,
                    unmatched_open=len(stack), unmatched_close=unmatched_close))
