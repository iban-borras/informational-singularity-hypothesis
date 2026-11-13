"""B6fi independent event reconstruction and exhaustive circuit-domain checker."""
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import product


def _need(condition, message):
    if not condition:
        raise AssertionError('B6fi checker: '+message)


def _check_certificate(actual, expected):
    _need(actual == expected, 'event/copy certificate mismatch')


def _pass(tokens, nodes, guard):
    """Find all pre-pass primitive groups with a stack, then replace together."""
    stack, spans = [], []
    for pos, token in enumerate(tokens):
        guard()
        if token == '(':
            stack.append(pos)
        elif token == ')':
            _need(bool(stack), 'unmatched closing parenthesis')
            start = stack.pop()
            children = tokens[start+1:pos]
            if children and all(type(x) is int for x in children):
                spans.append((start, pos+1, children))
    _need(not stack, 'unmatched opening parenthesis')
    following, offset = [], 0
    for start, stop, children in sorted(spans):
        following.extend(tokens[offset:start])
        following.append(len(nodes))
        nodes.append(dict(op='and', inputs=children,
                          value=int(all(nodes[x]['value'] for x in children))))
        offset = stop
    following.extend(tokens[offset:])
    return following


def _reconstruct(guard):
    nodes, frames, stages, snapshots, roots = [], [], [], [[]], []

    def birth(label, value):
        index = len(nodes)
        nodes.append(dict(op='birth', label=label, value=value))
        roots.append(index)
        return index

    for n in range(1, 5):
        guard()
        base = snapshots[-1]+[birth(f'n{n}:base', 0)]
        frame = ['(']+base+[')', birth(f'n{n}:suffix', 1)]
        frames.append(frame)
        if n == 4:
            break
        projected, current = [], frame
        while True:
            guard()
            projected.append(current)
            following = _pass(current, nodes, guard)
            if following == current:
                break
            current = following
        stages.append(projected)
        snapshot = list(base)
        for projected_frame in projected:
            snapshot.extend(projected_frame)
        snapshot.append(birth(f'n{n}:terminal', 0))
        snapshots.append(snapshot)
    root = frames[-1]
    source = ''.join(str(nodes[x]['value']) if type(x) is int else x for x in root)
    positions = defaultdict(list)
    for pos, token in enumerate(root):
        if type(token) is int:
            positions[token].append(pos)
    return dict(nodes=nodes, frames=frames, stages=stages, snapshots=snapshots,
                root=root, source=source, roots=roots,
                copy_classes=[dict(origin=x, positions=positions[x])
                              for x in sorted(positions)])


def _inventory(word):
    runs, buffer = Counter(), []
    for char in word+'(':
        if char in '01':
            buffer.append(char)
        elif buffer:
            text = ''.join(buffer)
            runs[len(text), text] += 1
            buffer.clear()
    return [dict(length=length, word=text, count=count)
            for (length, text), count in sorted(runs.items())]


def _render(certificate, values, guard):
    """Recursive evaluation from root occurrences, with per-assignment memoization."""
    nodes = certificate['nodes']
    memo = dict(zip(certificate['roots'], values))

    def value(index):
        guard()
        if index not in memo:
            node = nodes[index]
            _need(node['op'] == 'and', 'unassigned birth')
            memo[index] = int(all(value(child) for child in node['inputs']))
        return memo[index]

    return ''.join(str(value(token)) if type(token) is int else token
                   for token in certificate['root'])


def verify(source, result, guard=lambda: None):
    """Rebuild every event and independently enumerate the complete leaf cube."""
    expected = _reconstruct(guard)
    _need(expected['source'] == source, 'saved source identity')
    _check_certificate(result['certificate'], expected)
    roots = expected['roots']
    _need(len(roots) <= 16, 'leaf ceiling')
    reachable = set()

    def visit(index):
        if index in reachable:
            return
        reachable.add(index)
        node = expected['nodes'][index]
        if node['op'] == 'and':
            for child in node['inputs']:
                _need(child < index, 'non-topological dependency')
                visit(child)

    for token in expected['root']:
        if type(token) is int:
            visit(token)
    _need({x for x in reachable if expected['nodes'][x]['op'] == 'birth'} == set(roots),
          'unused or missing birth variable')
    original = tuple(expected['nodes'][x]['value'] for x in roots)
    _need(_render(expected, original, guard) == source, 'observed circuit replay')
    inventory = _inventory(source)
    admissible = []
    count = 0
    for values in product((0, 1), repeat=len(roots)):
        guard()
        count += 1
        word = _render(expected, values, guard)
        if _inventory(word) == inventory:
            admissible.append(dict(assignment_bits=''.join(map(str, values)), word=word))
    distinct = sorted({row['word'] for row in admissible})
    observed = ''.join(map(str, original))
    _need(any(row['assignment_bits'] == observed and row['word'] == source
              for row in admissible), 'observed assignment outside domain')
    search = dict(assignments_examined=count, root_count=len(roots),
                  admissible=admissible, distinct_words=distinct,
                  observed_assignment=observed, inventory=inventory,
                  status='mobile' if len(distinct) > 1 else 'blocked')
    _need(result['search'] == search, 'complete assignment/inventory mismatch')
    return dict(status='passed', assignments_examined=count,
                admissible_assignments=len(admissible), distinct_sources=len(distinct),
                source_chars=len(source), copy_classes=len(expected['copy_classes']))


def fixture_checks():
    """Small event fixtures; no F4 census or historical source access."""
    nodes = [dict(op='birth', label='a', value=0),
             dict(op='birth', label='b', value=0)]
    first = _pass(['(', 0, ')', 1, 0], nodes, lambda: None)
    _need(first == [2, 1, 0] and nodes[2]['inputs'] == [0],
          'copied survivors or transformed-output identity')
    _need(nodes[0]['label'] != nodes[1]['label'], 'equal births merged')
    certificate = dict(nodes=nodes, roots=[0, 1], root=first)
    _need(_render(certificate, (1, 0), lambda: None) == '101', 'AND recomputation')
    _need(_inventory('(0)(1)001') == [dict(length=1, word='0', count=1),
          dict(length=1, word='1', count=1), dict(length=3, word='001', count=1)],
          'literal inventory parser')
    nested = [dict(op='birth', label='a', value=0)]
    _need(_pass(['(', '(', 0, ')', ')'], nested, lambda: None) == ['(', 1, ')'],
          'simultaneous primitive-depth pruning')
    expected = dict(nodes=nodes, root=first,
                    copy_classes=[dict(origin=0, positions=[2]),
                                  dict(origin=1, positions=[1]),
                                  dict(origin=2, positions=[0])])
    dependency, copies = deepcopy(expected), deepcopy(expected)
    dependency['nodes'][2]['inputs'] = [1]
    copies['copy_classes'][0]['positions'] = [1]
    for altered in (dependency, copies):
        try:
            _check_certificate(altered, expected)
        except AssertionError:
            pass
        else:
            raise AssertionError('B6fi checker accepted a corrupted synthetic certificate')
    return dict(status='passed', fixtures=6)
