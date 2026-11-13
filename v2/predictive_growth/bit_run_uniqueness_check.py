"""B6ez independent left-to-right automaton; no producer import or payload I/O."""
from collections import Counter
from itertools import product


def classify(word):
    """Recover parameters from margins, then verify their prescribed letters."""
    if word in ('0', '1'):
        return dict(family='singleton', parameter=int(word))
    length, ones = len(word), word.count('1')
    delta = length-2*ones
    if ones >= 1 and delta in (0, 1):
        expected = all(char == ('1' if i % 2 == 0 else '0')
                       for i, char in enumerate(word[:2*ones]))
        if expected and (delta == 0 or word[-1] == '0'):
            return dict(family='A' if delta == 0 else 'B', parameter=ones)
    if delta >= 3 and delta % 2 == 1:
        m = (delta+1)//2
        if length != m*m+3*m-3 or ones != m*(m+1)//2-1 or word[0] != '0':
            return None
        cursor = 1
        for k in range(2, m+1):
            if word[cursor] != '0' or word[cursor+2*k+1] != '0':
                return None
            for offset in range(2*k):
                if word[cursor+1+offset] != ('1' if offset % 2 == 0 else '0'):
                    return None
            cursor += 2*k+2
        if cursor == length:
            return dict(family='C', parameter=m)
    return None


def verify_diagnostic(counter, diagnostic):
    words = Counter()
    for (left, word, right), count in counter.items():
        if left != '(' or right != ')':
            words[word] += count
    margins = sorted({(len(word), word.count('1')) for word in words})
    classes = []
    for length, ones in margins:
        matching = sorted(word for word in words
                          if len(word) == length and word.count('1') == ones)
        classes.append(dict(length=length, ones=ones,
                            words=[dict(word=word, count=words[word], catalog=classify(word))
                                   for word in matching]))
    expected = dict(physical_nonprimitive_runs=sum(words.values()),
                    distinct_nonprimitive_words=len(words), classes=classes,
                    catalog_misses=sorted(word for word in words if classify(word) is None),
                    collisions=[row for row in classes if len(row['words']) > 1])
    if diagnostic != expected:
        raise AssertionError('Independent diagnostic mismatch')


def literal_census(text):
    """Scan complete text, delaying classification until its right flank arrives."""
    counts = Counter()
    left, pending = '#', ''
    for token in text+'#':
        if token in '01':
            pending += token
        else:
            if pending:
                counts[left, pending, token] += 1
            left, pending = token, ''
    return counts


def automatoncensus(graph, root, guard=lambda: None):
    """Memoize a node's actual token traversal for each incoming automaton state."""
    if len(graph.nodes) > 100000:
        raise ValueError('Checker node cap')
    memo = {}
    active = set()

    def token(state, char):
        left, pending = state
        if char in '01':
            word = pending+char
            if len(word) > 16384:
                raise ValueError('Checker pending run cap')
            return (left, word), Counter()
        return (char, ''), Counter({(left, pending, char): 1}) if pending else Counter()

    def visit(index, state):
        key = index, state
        if key in memo:
            return memo[key]
        if key in active:
            raise ValueError('Checker graph cycle')
        if len(memo)+len(active) >= 100000:
            raise ValueError('Checker automaton state cap')
        guard()
        active.add(key)
        node = graph.nodes[index]
        counts = Counter()
        if node.kind in ('0', '1'):
            state, counts = token(state, node.kind)
        elif node.kind in ('wrap', 'concat'):
            if node.kind == 'wrap':
                state, emitted = token(state, '(')
                counts.update(emitted)
            for child in node.children:
                if not 0 <= child < index:
                    raise ValueError('Checker non-topological child')
                state, emitted = visit(child, state)
                counts.update(emitted)
                if len(counts) > 10000:
                    raise ValueError('Checker distinct run cap')
            if node.kind == 'wrap':
                state, emitted = token(state, ')')
                counts.update(emitted)
        else:
            raise ValueError('Checker unknown node type')
        if len(counts) > 10000:
            raise ValueError('Checker distinct run cap')
        active.remove(key)
        memo[key] = state, counts
        return state, counts

    state, cached = visit(root, ('#', ''))
    counts = cached.copy()
    _, last = token(state, '#')
    counts.update(last)
    if len(counts) > 10000:
        raise ValueError('Checker distinct run cap')
    guard()
    return counts


def literal_source(depth, guard=lambda: None):
    """Independent small recurrence including the historical terminal zero."""
    import re
    if not 0 <= depth <= 8:
        raise ValueError('Checker literal depth cap')
    snapshot = ''
    for _ in range(depth):
        guard()
        base = snapshot+'0'
        frame = '('+base+')1'
        frame_size = len(frame)
        pieces = [base]
        while True:
            guard()
            pieces.append(frame)
            following = re.sub(r'\([01]+\)',
                               lambda match: '0' if '0' in match[0] else '1', frame)
            if following == frame or len(following) == 1:
                break
            frame = following
        if frame_size <= 100000000:
            pieces.append('0')
        snapshot = ''.join(pieces)
        if len(snapshot) > 2 << 20:
            raise ValueError('Checker literal byte cap')
    return '('+snapshot+'0)1'


census = automatoncensus


def fixtures():
    from .block_probe import Blocks

    def graph_from_literal(text):
        graph = Blocks()
        stack = [[]]
        for char in text:
            if char == '(':
                stack.append([])
            elif char == ')':
                child = graph.concat(*stack.pop())
                stack[-1].append(graph.wrap(child))
            else:
                stack[-1].append(graph.bit(int(char)))
        if len(stack) != 1:
            raise ValueError('Unbalanced checker fixture')
        return graph, graph.concat(*stack[0])

    cases = 0
    atoms = ('0', '1', '(0)', '(1)', '(01)', '((0))')
    for length in range(4):
        for parts in product(atoms, repeat=length):
            text = ''.join(parts)
            graph, root = graph_from_literal(text)
            if automatoncensus(graph, root) != literal_census(text):
                raise AssertionError('Checker literal/automaton mismatch')
            cases += 1
    # A repeated node receives different pending prefixes in the same traversal.
    graph = Blocks()
    shared = graph.concat(graph.one, graph.zero)
    root = graph.concat(graph.wrap(graph.zero), shared, graph.wrap(graph.one),
                        graph.one, shared, graph.wrap(graph.zero))
    expected = literal_census('(0)10(1)110(0)')
    if automatoncensus(graph, root) != expected:
        raise AssertionError('Checker contextual alias fixture')
    return dict(status='passed', literal_cases=cases, contextual_alias_cases=1)
