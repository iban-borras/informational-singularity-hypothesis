"""B6fa internal checker: independently replay policy and exact birth witnesses."""
from collections import Counter
from .block_probe import Blocks
from .bit_run_uniqueness_check import automatoncensus, literal_census, verify_diagnostic


def prefix(graph, root, size, start=0):
    """Read only the requested character prefix, without expanding a large node."""
    if size < 0 or size > 16384 or start < 0 or start+size > graph.nodes[root].chars:
        raise ValueError('Checker prefix cap')
    out, stack = [], [root]
    while stack and len(out) < size:
        item = stack.pop()
        width = 1 if isinstance(item, str) else graph.nodes[item].chars
        if start >= width:
            start -= width
            continue
        if isinstance(item, str):
            out.append(item)
            continue
        node = graph.nodes[item]
        if node.kind in ('0', '1'):
            out.append(node.kind)
        elif node.kind == 'wrap':
            stack.extend((')', node.children[0], '('))
        else:
            stack.extend(reversed(node.children))
    return ''.join(out)


def advance(graph, root, steps):
    for _ in range(steps):
        root = graph.prune(root)
    return root


def fixtures():
    graph = Blocks()
    shared = graph.concat(graph.zero, graph.one)
    root = graph.concat(graph.wrap(shared), graph.one, graph.wrap(shared), shared)
    text = '(01)1(01)01'
    cases = 0
    for start in range(len(text)+1):
        for stop in range(start, len(text)+1):
            if prefix(graph, root, stop-start, start) != text[start:stop]:
                raise AssertionError('Checker bounded cursor fixture')
            cases += 1
    return dict(status='passed', bounded_cursor_cases=cases)


def check_arm(policy, depth_rows, genealogy_rows, supplied_schedule, guard=lambda: None):
    """Return independent proof witnesses after checking every supplied census."""
    if policy not in ('factual', 'always'):
        raise ValueError('Checker policy')
    if [row['depth'] for row in depth_rows] != list(range(22)):
        raise ValueError('Checker fixed depth set')
    graph = Blocks()
    snapshots, frames, terminals, schedule, stage_lists = [graph.empty], [], [], [], []
    literal_snapshot = ''
    for depth in range(22):
        guard()
        base = graph.concat(snapshots[-1], graph.zero)
        frame = graph.concat(graph.wrap(base), graph.one)
        frames.append(frame)
        row = depth_rows[depth]
        if row['frame_chars'] != graph.nodes[frame].chars:
            raise AssertionError('Checker root size')
        actual = automatoncensus(graph, frame, guard)
        expected = Counter({(r['left'], r['word'], r['right']): r['count']
                            for r in row['runs']})
        if len(expected) != len(row['runs']) or actual != expected:
            raise AssertionError('Checker census')
        verify_diagnostic(actual, row['diagnostic'])
        if depth <= 8:
            import re
            literal_frame = '('+literal_snapshot+'0)1'
            if literal_census(literal_frame) != actual:
                raise AssertionError('Checker literal root')
            if depth < 8:
                pieces = [literal_snapshot+'0']
                current_text = literal_frame
                while True:
                    pieces.append(current_text)
                    following_text = re.sub(r'\([01]+\)',
                                            lambda m: '0' if '0' in m[0] else '1', current_text)
                    if following_text == current_text or len(following_text) == 1:
                        break
                    current_text = following_text
                if policy == 'always' or len(literal_frame) <= 100000000:
                    pieces.append('0')
                literal_snapshot = ''.join(pieces)
                if len(literal_snapshot) > 2 << 20:
                    raise ValueError('Checker literal cap')
        if depth == 21:
            break
        add_zero = policy == 'always' or graph.nodes[frame].chars <= 100000000
        schedule.append(dict(step=depth+1, initial_chars=graph.nodes[frame].chars,
                             append_zero=add_zero))
        terminals.append('0' if add_zero else '')
        stored = [base]
        current = frame
        while True:
            guard()
            stored.append(current)
            nxt = graph.prune(current)
            if nxt == current or graph.nodes[nxt].chars == 1:
                break
            current = nxt
        stage_lists.append(stored[1:].copy())
        if add_zero:
            stored.append(graph.zero)
        snapshots.append(graph.concat(*stored))
    if schedule != supplied_schedule:
        raise AssertionError('Checker policy schedule')
    if [row['n'] for row in genealogy_rows] != [18, 19, 20]:
        raise AssertionError('Checker fixed genealogy set')
    witnesses = []
    # Derive R_n from its source projection, independently of the proposed fit.
    for n in (18, 19, 20):
        guard()
        projected = advance(graph, snapshots[n-1], n-1)
        if graph.nodes[projected].height != 0:
            raise AssertionError('Checker projection must be all bits')
        word = graph.expand(projected, limit=16384)+'0'
        recursive = '0'
        for k in range(2, n+1):
            recursive += '0'+'10'*k+terminals[k-2]
        if word != recursive:
            raise AssertionError('Checker R recurrence')
        primitive = advance(graph, frames[n-1], n-1)
        if graph.expand(primitive, limit=16384) != '('+word+')1':
            raise AssertionError('Checker primitive source')
        stage = advance(graph, frames[n], n-1)
        expected_prefix = '('+word+'('
        if prefix(graph, stage, len(expected_prefix)) != expected_prefix:
            raise AssertionError('Checker nonprimitive birth seam')
        if stage not in graph.nodes[snapshots[n+1]].children:
            raise AssertionError('Checker stage not stored in next snapshot')
        birth_row = depth_rows[n+1]
        matching = [r for r in birth_row['runs']
                    if r['word'] == word and (r['left'], r['right']) == ('(', '(')]
        if not matching:
            raise AssertionError('Checker birth witness missing from full census')
        start = (2+graph.nodes[snapshots[n]].chars+1
                 +sum(graph.nodes[i].chars for i in stage_lists[n][:n-1]))
        if prefix(graph, frames[n+1], len(expected_prefix), start-1) != expected_prefix:
            raise AssertionError('Checker global source coordinate')
        counts = [sum(r['count'] for r in row['runs']
                      if r['word'] == word and (r['left'], r['right']) != ('(', ')'))
                  for row in depth_rows]
        first = next((d for d, count in enumerate(counts) if count), None)
        expected_witness = dict(n=n, word=word, length=len(word), ones=word.count('1'),
                                base_reduced=word, primitive_stage='('+word+')1',
                                nonprimitive_prefix=expected_prefix,
                                stored_snapshot_step=n+1, stored_pass=n-1,
                                root_depth=n+1, span=[start, start+len(word)],
                                flanks=['(', '('], counts_by_depth=counts,
                                first_nonprimitive_depth=first)
        if genealogy_rows[n-18] != expected_witness:
            raise AssertionError('Checker complete genealogy record')
        witnesses.append(expected_witness)
    if policy == 'factual' and [r['step'] for r in schedule if not r['append_zero']] != list(range(17, 22)):
        raise AssertionError('Checker historical policy transition')
    return dict(policy=policy, depth_count=22, literal_depths=list(range(9)),
                schedule=schedule, witnesses=witnesses,
                status='passed', independence='Separate replay and automaton; shared Blocks')
