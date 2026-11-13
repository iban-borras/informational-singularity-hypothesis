"""B6du checker: sibling descent and bottom-up totals, shared exact parser."""
from collections import Counter
import heapq

from .compressed_chains import Limit, require


def measure(c, fragment):
    """Reconstruct local paths without the producer's prefix/rival summaries."""
    nc, np = len(c.contents), len(c.paths)
    p0, w0 = nc * np, nc * np + np
    r0, e0 = w0 + nc, w0 + nc + 3
    width = e0 + 1
    zero = (0,) * width
    word_ids = {word: i for i, word in enumerate(c.contents)}
    path_ids = {tuple(map(tuple, path)): i for i, path in enumerate(c.paths)}
    child_cache, prefix_cache = {}, {}
    work = cache_entries = 0

    def tick():
        nonlocal work
        work += 1
        if work > c.work_limit:
            raise Limit('Independent sibling-descent work ceiling')
        if work % 1024 == 0:
            c.guard()

    def children(content):
        """Distinct immediate group IDs with physical sibling multiplicities."""
        nonlocal cache_entries
        if content in child_cache:
            return child_cache[content]
        pending = {content: 1}
        queue = [-content]
        out = Counter()
        while queue:
            tick()
            node = -heapq.heappop(queue)
            count = pending.pop(node)
            n = c.nodes[node]
            if n.tag == 3:
                out[node] += count
            elif n.tag == 2:
                for child in (n.a, n.b):
                    if child not in pending:
                        pending[child] = 0
                        heapq.heappush(queue, -child)
                    pending[child] += count
        cache_entries += len(out)
        if cache_entries > c.context_limit:
            raise Limit('Independent sibling-cache ceiling')
        child_cache[content] = out
        return out

    def eligible(node):
        n = c.nodes[node]
        f = c.nodes[n.a]
        return n.rank == 2 and n.bottom == 1 and f.children == 1 and f.q == 0 and n.value == 0

    def prefix(node):
        if node in prefix_cache:
            return prefix_cache[node]
        tick()
        n = c.nodes[node]
        result = None
        if n.rank == 2:
            if eligible(node):
                result = word_ids.get(c.words[node]), ()
        elif n.rank in (3, 4):
            siblings = children(n.a)
            maximum = max((c.nodes[j].rank for j in siblings), default=0)
            highest = [(j, count) for j, count in siblings.items() if c.nodes[j].rank == maximum]
            if maximum == n.rank - 1 and len(highest) == 1 and highest[0][1] == 1:
                child = highest[0][0]
                rival = max((c.nodes[j].rank for j in siblings if j != child), default=0)
                lower = prefix(child)
                if lower is not None:
                    content, steps = lower
                    result = content, steps + ((maximum, n.rank, rival, True),)
        prefix_cache[node] = result
        return result

    def local(node):
        n = c.nodes[node]
        out = [0] * width
        if n.rank == 2:
            out[r0:r0 + 3] = [1, n.W, n.Z]
            out[e0] = int(eligible(node))
            literal = word_ids.get(c.words[node])
            if literal is not None:
                require(eligible(node), 'Fixed literal belongs to declared source class')
                out[w0 + literal] = 1
        if n.rank in (4, 5, 6):
            siblings = children(n.a)
            ranks = Counter()
            for child, count in siblings.items():
                ranks[c.nodes[child].rank] += count
            for child, count in siblings.items():
                tick()
                rank = c.nodes[child].rank
                if rank not in (2, 3, 4):
                    continue
                # Exclude exactly one selected occurrence; identical siblings remain.
                rival = max((r for r, copies in ranks.items()
                             if r != rank or copies > 1), default=0)
                if rival <= rank:
                    continue
                lower = prefix(child)
                if lower is None:
                    continue
                literal, steps = lower
                path = steps + ((rank, n.rank, rival, False),)
                category = path_ids.get(path)
                if category is None:
                    continue
                out[p0 + category] += count
                if literal is not None:
                    out[category * nc + literal] += count
        return tuple(out)

    def plus(left, right):
        if left is zero:
            return right
        if right is zero:
            return left
        return tuple(a + b for a, b in zip(left, right))

    totals = []
    c.notify('checker bottom-up forest', 0, len(c.nodes))
    for node, n in enumerate(c.nodes):
        if node % 1024 == 0:
            c.guard()
        if node % 4096 == 0:
            c.notify('checker bottom-up forest', node, len(c.nodes))
        if n.tag == 2:
            value = plus(totals[n.a], totals[n.b])
        elif n.tag == 3:
            value = plus(totals[n.a], local(node))
        else:
            value = zero
        totals.append(value)
    c.notify('checker bottom-up forest', len(c.nodes), len(c.nodes))

    sequences = [zero]

    def seq_value(index):
        return totals[-index - 1] if index < 0 else sequences[index]

    c.notify('checker bottom-up boundaries', 0, len(c.seq) - 1)
    for index in range(1, len(c.seq)):
        if index % 1024 == 0:
            c.guard()
        if index % 4096 == 0:
            c.notify('checker bottom-up boundaries', index, len(c.seq) - 1)
        a, b, _ = c.seq[index]
        sequences.append(plus(seq_value(a), seq_value(b)))
    close, center, opens = fragment
    result = plus(plus(seq_value(close), totals[center]), seq_value(opens))
    c.notify('checker bottom-up boundaries', len(c.seq) - 1, len(c.seq) - 1)
    return dict(table=[list(result[i * nc:(i + 1) * nc]) for i in range(np)],
                path_counts=list(result[p0:w0]), content_counts=list(result[w0:r0]),
                rank2=dict(zip(('L', 'W', 'Z'), result[r0:e0])), eligible_rank2=result[e0])
