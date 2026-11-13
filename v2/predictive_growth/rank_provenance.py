"""B6ax: exact surviving-parenthesis coordinates through global P, not H ancestry."""
import re

from .historical_bridge_certificate import require


def crossing(rope, node):
    a, b = rope.nodes[node.left], rope.nodes[node.right]
    return a.last == '(' and b.first == ')' and a.tail+b.head > 0


def leaf_counts(rope, root, guard=lambda: None):
    """Memoized DAG counts retain occurrence multiplicity at every concatenation."""
    counts = {}
    todo = [(root, False)]
    while todo:
        key, ready = todo.pop()
        if key in counts:
            continue
        n = rope.nodes[key]
        if n.chars <= 1:
            counts[key] = 0
        elif ready:
            counts[key] = counts[n.left]+counts[n.right]+int(crossing(rope, n))
        else:
            todo.extend(((key, True), (n.right, False), (n.left, False)))
        if len(counts) % 4096 == 0:
            guard()
    return counts


def leaves(rope, root, expected, guard=lambda: None):
    counts = leaf_counts(rope, root, guard)
    require(counts[root] == expected, 'All eligible occurrences accounted for')
    todo, rows = [(root, 0)], []
    while todo:
        key, offset = todo.pop()
        if not counts[key]:
            continue
        n = rope.nodes[key]
        a, b = rope.nodes[n.left], rope.nodes[n.right]
        todo.extend(((n.left, offset), (n.right, offset+a.chars)))
        if crossing(rope, n):
            w, ones = a.tail+b.head, a.tail_ones+b.head_ones
            bit = int(ones == w)
            rows.append(dict(start=offset+a.chars-a.tail-1,
                stop=offset+a.chars+b.head+1, W=w, Z=ones-bit, ones=ones, result_bit=bit))
            require(len(rows) <= expected, 'Occurrence enumeration ceiling')
        if len(todo) % 256 == 0:
            guard()
    rows.sort(key=lambda r:r['start'])
    require(len(rows) == expected and all(a['stop'] <= b['start'] for a,b in zip(rows,rows[1:])),
            'Distinct nonoverlapping leaves of one pass')
    return rows


def symbol(rope, root, position):
    require(0 <= position < rope.nodes[root].chars, 'Symbol coordinate in domain')
    while rope.nodes[root].chars > 1:
        n = rope.nodes[root]; cut = rope.nodes[n.left].chars
        if position < cut:
            root = n.left
        else:
            root, position = n.right, position-cut
    return rope.nodes[root].symbol


def inverse_parenthesis(rope, root, position, expected):
    """Map one surviving output parenthesis to its unique input coordinate."""
    require(expected in '()' and len(expected) == 1, 'Parenthesis query only')
    output, _ = rope.prune(root)
    require(symbol(rope, output, position) == expected, 'Output parenthesis binding')
    offset = 0
    while rope.nodes[root].chars > 1:
        n = rope.nodes[root]
        a, b = rope.nodes[n.left], rope.nodes[n.right]
        pa, _ = rope.prune(n.left)
        cut = rope.nodes[pa].chars
        if crossing(rope, n):
            cut -= a.tail+1
            require(position != cut, 'Collapsed bit cannot be a surviving parenthesis')
            if position > cut:
                # Skip AND, restore the removed prefix of the right output.
                position += b.head-cut
                root, offset = n.right, offset+a.chars
                continue
        if position < cut:
            root = n.left
        else:
            root, position, offset = n.right, position-cut, offset+a.chars
    require(rope.nodes[root].symbol == expected and position == 0, 'Input parenthesis binding')
    return offset


def locate(rope, roots, rank, leaf, guard=lambda: None):
    require(1 <= rank < len(roots), 'Retained input/output roots for target rank')
    start, stop = leaf['start'], leaf['stop']
    text = rope.expand(rope.sub(roots[rank-1], start, stop), limit=65536)
    require(re.fullmatch(r'\([01]+\)', text) is not None, 'Bounded literal leaf')
    ones = text.count('1'); bit = int('0' not in text)
    require((len(text)-2, ones, ones-bit, bit) ==
            (leaf['W'], leaf['ones'], leaf['Z'], leaf['result_bit']), 'Literal leaf coefficients')
    path = []
    for i in range(rank-1, 0, -1):
        guard()
        left = inverse_parenthesis(rope, roots[i-1], start, '(')
        right = inverse_parenthesis(rope, roots[i-1], stop-1, ')')+1
        require(left < right, 'Preserved endpoint order')
        path.append(dict(pass_number=i, output_start=start, output_stop=stop,
                         input_start=left, input_stop=right))
        start, stop = left, right
    require(symbol(rope, roots[0], start) == '(' and symbol(rope, roots[0], stop-1) == ')',
            'Original endpoint symbols')
    return dict(rank=rank, leaf=leaf, original_start=start, original_stop=stop,
                inverse_path=path, literal_leaf=text)


def classify(start, stop, stages):
    require(0 <= start < stop <= stages[-1]['stop'], 'Interval inside stage partition')
    end = 0
    for row in stages:
        require(row['start'] == end and row['stop'] > end and row['chars'] == row['stop']-end,
                'Contiguous positive stage partition')
        end = row['stop']
    intersections = [dict(stage=s['stage'], start=max(start,s['start']), stop=min(stop,s['stop']),
                          chars=min(stop,s['stop'])-max(start,s['start']))
                     for s in stages if max(start,s['start']) < min(stop,s['stop'])]
    joins = [s['start'] for s in stages[1:] if start < s['start'] < stop]
    require(sum(s['chars'] for s in intersections) == stop-start, 'Complete interval coverage')
    return dict(kind='within-stage' if len(intersections)==1 else 'crosses-stage-join',
                intersections=intersections, interior_joins=joins)


def inclusion(rows):
    """Nearest selected ancestor; no claim that the selected tail is the full tree."""
    result = []
    intervals = [(r['id'], r['original_start'], r['original_stop']) for r in rows]
    require(len({(a,b) for _,a,b in intervals}) == len(rows), 'Unique original occurrences')
    for key,a,b in intervals:
        parents = []
        for other,c,d in intervals:
            if key == other:
                continue
            require(b <= c or d <= a or (a < c and d < b) or (c < a and b < d),
                    'Matched group intervals must be laminar')
            if c < a and b < d:
                parents.append((d-c,other))
        result.append(dict(id=key,parent=min(parents)[1] if parents else None,
                           selected_ancestor_count=len(parents)))
    return result


def graph_boundary_check(graph, start, stop):
    """Different representation verifies original symbols and matched interior."""
    left = graph.summaries[graph.sub(graph.root,start,start+1)]
    right = graph.summaries[graph.sub(graph.root,stop-1,stop)]
    middle = graph.summaries[graph.sub(graph.root,start+1,stop-1)]
    require(left.chars == right.chars == 1 and left.delta == 1 and right.delta == -1,
            'Graph original opening and closing')
    require(middle.delta == 0 and middle.low >= 0, 'Graph original matched interior')
    return dict(open_delta=left.delta, close_delta=right.delta, interior_delta=middle.delta,
                interior_low=middle.low, interior_chars=middle.chars,
                interior_bits=middle.bits, interior_ones=middle.ones)
