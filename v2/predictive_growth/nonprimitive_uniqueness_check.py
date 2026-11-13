"""B6fb independent bounded checker using structural pruning and token traversal."""
from collections import Counter

from .block_probe import Blocks
from .bit_run_uniqueness_check import automatoncensus


def _build(bits, guard):
    graph = Blocks()
    snapshots, frames, stages = [graph.empty], [], []
    for terminal in bits:
        guard()
        base = graph.concat(snapshots[-1], graph.zero)
        frame = graph.concat(graph.wrap(base), graph.one)
        frames.append(frame)
        current, projected = frame, []
        while True:
            guard()
            projected.append(current)
            following = graph.prune(current)
            if following == current:
                break
            current = following
        stages.append(projected)
        pieces = [base, *projected]
        if terminal == '1':
            pieces.append(graph.zero)
        snapshots.append(graph.concat(*pieces))
        if len(graph.nodes) > 10000:
            raise ValueError('B6fb checker graph cap')
    return graph, snapshots, frames, stages


def _catalog(bits):
    words = {'0', '1', '01'}
    for k in range(2, len(bits)+1):
        words.update(('10'*k, '10'*k+'0'))
    for n in range(2, len(bits)+1):
        word = '0'
        for k in range(2, n+1):
            word += '0'+'10'*k+('0' if bits[k-2] == '1' else '')
        words.add(word)
    return words


def verify_schedule(bits, rows, guard=lambda: None):
    """Check every complete frame/projection; no producer imports or payload I/O."""
    if len(bits) != 6 or set(bits)-{'0', '1'}:
        raise ValueError('B6fb checker requires a six-bit append schedule')
    expected_order = [(n, j) for n in range(1, 7) for j in range(n+1)]
    if [(row['n'], row['j']) for row in rows] != expected_order:
        raise AssertionError('B6fb checker frame/projection coverage')
    graph, _, _, stages = _build(bits, guard)
    allowed, pooled = _catalog(bits), set()
    nonprimitive = set()
    for row in rows:
        guard()
        n, j = row['n'], row['j']
        if len(stages[n-1]) != n+1:
            raise AssertionError('B6fb checker projection rank')
        root = stages[n-1][j]
        if graph.nodes[root].chars != row['chars']:
            raise AssertionError('B6fb checker root length')
        actual = automatoncensus(graph, root, guard)
        expected = Counter()
        for run in row['runs']:
            key = run['left'], run['word'], run['right']
            if key in expected or type(run['count']) is not int or run['count'] <= 0:
                raise AssertionError('B6fb checker duplicate or invalid run record')
            expected[key] = run['count']
        if expected != actual:
            raise AssertionError('B6fb checker exact run/flank/multiplicity mismatch')
        for left, word, right in actual:
            if word not in allowed:
                raise AssertionError('B6fb checker catalog closure failure')
            pooled.add(word)
            if (left, right) != ('(', ')'):
                nonprimitive.add(word)
    by_margins = {}
    for word in pooled:
        margin = len(word), word.count('1')
        if margin in by_margins and by_margins[margin] != word:
            raise AssertionError('B6fb checker fixed-schedule pooled collision')
        by_margins[margin] = word
    return dict(status='passed', cases=len(rows), exact_word_count=len(pooled),
                nonprimitive_word_count=len(nonprimitive))


def verify_scope_controls(guard=lambda: None):
    """Independently certify two failures of broader, expressly excluded claims."""
    graph, snapshots, frames, _ = _build('010000', guard)
    naked = graph.expand(graph.prune(snapshots[1]))
    boundary = '10100'
    census = automatoncensus(graph, frames[2], guard)
    if naked != '00101' or not any(w == boundary and (a, z) != ('(', ')')
                                   for a, w, z in census):
        raise AssertionError('B6fb naked snapshot scope witness')
    words = []
    for bits in ('100000', '010000'):
        graph, snapshots, frames, _ = _build(bits, guard)
        root = snapshots[2]
        for _ in range(2):
            root = graph.prune(root)
        word = graph.expand(root)+'0'
        census = automatoncensus(graph, frames[4], guard)
        if not any(w == word and (a, z) != ('(', ')') for a, w, z in census):
            raise AssertionError('B6fb cross-schedule nonprimitive witness')
        words.append(word)
    if words[0] == words[1] or [(len(w), w.count('1')) for w in words] != [(14, 5)]*2:
        raise AssertionError('B6fb cross-schedule equal-margin distinction')
    if (len(naked), naked.count('1')) != (len(boundary), boundary.count('1')):
        raise AssertionError('B6fb naked snapshot equal-margin distinction')
    return dict(status='passed', naked_snapshot_words=[naked, boundary],
                naked_snapshot_margins=[5, 2], cross_schedule_words=words,
                cross_schedule_margins=[14, 5])
