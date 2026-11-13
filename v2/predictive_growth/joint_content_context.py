"""B6dx: literal synthetic sections of simultaneous P, without historical counts."""
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def prune(word):
    return re.sub(r'\(([01]+)\)', lambda m: '0' if '0' in m[1] else '1', word)


def lift(word, copies=1):
    require(copies in (1, 2), 'Fixed two sections')
    return re.sub('[01]', lambda m: '(' + m[0] * copies + ')', word)


def shape(word, marked_start):
    """Literal stack, bottom-up height and upward marked path."""
    groups = {}; stack = []
    for pos, ch in enumerate(word):
        if ch == '(':
            groups[pos] = dict(start=pos, parent=stack[-1] if stack else None,
                               children=[], bits=0)
            if stack:
                groups[stack[-1]]['children'].append(pos)
            stack.append(pos)
        elif ch == ')':
            require(bool(stack), 'Balanced close')
            g = groups[stack.pop()]
            require(g['bits'] or g['children'], 'Nonempty groups')
            g['stop'] = pos + 1
            g['rank'] = 1 + max((groups[c]['rank'] for c in g['children']), default=0)
        else:
            require(ch in '01' and bool(stack), 'Bits in finite tree')
            groups[stack[-1]]['bits'] += 1
    require(not stack and marked_start in groups, 'Closed marked tree')
    marked = groups[marked_start]; path = []; g = marked
    while g['parent'] is not None:
        p = groups[g['parent']]
        rival = max((groups[c]['rank'] for c in p['children'] if c != g['start']), default=0)
        unique = g['rank'] > rival
        path.append([g['rank'], p['rank'], rival, unique])
        if not unique:
            break
        g = p
    parent = groups[marked['parent']] if marked['parent'] is not None else None
    return dict(word=word[marked_start:marked['stop']], rank=marked['rank'], path=path,
                parent_word=word[parent['start']:parent['stop']] if parent else None)


def parts(word):
    m = re.fullmatch(r'\(([01]+)\(([01]+)\)([01]+)\)', word)
    require(m is not None and m[1] == m[2], 'Fixed repeated-prefix literal')
    return m[1], m[2], m[3]


def transform(path):
    return [[2, 3, 1, True]] + [[a+1, b+1, c+1, u] for a, b, c, u in path]


def surround(word, start, path, copies=None):
    for child, parent, rival, unique in path:
        require(rival > 0, 'Positive rivals only')
        sibling = '(' * rival + '0' + ')' * rival
        if copies is not None:
            sibling = lift(sibling, copies)
        word = '(' + word + sibling + ')'
        start += 1
    return word, start


def build(vocabulary, guard=lambda: None):
    contents = vocabulary['contents']; paths = vocabulary['old_paths']
    require(len(contents) == len(set(contents)) == 8 and len(paths) == 5, 'Fixed domain')
    parsed = [parts(w) for w in contents]
    links = []
    for i, word in enumerate(contents):
        expected = '(' + parsed[i][0] + '0' + parsed[i][2] + ')'
        require(prune(word) == expected, 'Exact AND leaf reduction')
        matches = [j for j, (_, inner, _) in enumerate(parsed) if expected == '(' + inner + ')']
        require(matches == ([i+1] if i < 7 else []), 'Forced saved-vocabulary shift')
        require(expected != '(' + parsed[i][1] + ')', 'Same-content parent obstruction')
        links.append(dict(content_index=i, reduced_word=expected, matching_inner_indices=matches))
    rows = []
    for i in range(7):
        s, _, t = parsed[i+1]
        for g, path in enumerate(paths):
            guard()
            source, source_start = surround(contents[i+1], 0, path)
            require(shape(source, source_start)['path'] == path, 'Source path')
            cases = []
            for copies in (1, 2):
                q = '(' + lift(s, copies) + contents[i] + lift(t, copies) + ')'
                word, start = surround(q, 1+len(lift(s, copies)), path, copies)
                info = shape(word, start)
                require(prune(word) == source, 'Exact whole-tree section')
                require(info['word'] == contents[i] and info['path'] == transform(path), 'Joint lift')
                require(prune(info['parent_word']) == contents[i+1], 'Parent is next content')
                cases.append(dict(kind=f'lift{copies}', word=word, marked_start=start))
            require(cases[0]['word'] != cases[1]['word'], 'Two distinct preimages')
            q = '(' + lift(s) + contents[i] + lift(t) + ')'
            require(q[2] == '0', 'Fixed exterior zero')
            q = q[:2] + '1' + q[3:]
            word, start = surround(q, 1+len(lift(s)), path, 1)
            info = shape(word, start)
            require(info['word'] == contents[i] and info['path'] == transform(path), 'Same reduced descriptor')
            require(prune(info['parent_word']) != contents[i+1], 'Exterior changes parent content')
            cases.append(dict(kind='exterior_mutation', word=word, marked_start=start))
            q = '(' + s + contents[i] + t + ')'
            word, start = surround(q, 1+len(s), path, 1)
            info = shape(word, start)
            require(prune(word) == source and info['path'][0] == [2,3,0,True], 'Missing exterior rivals')
            require(info['path'][1:] == transform(path)[1:], 'Remaining path fixed')
            cases.append(dict(kind='no_exterior_lift', word=word, marked_start=start))
            rows.append(dict(content_index=i, source_content_index=i+1, path_index=g,
                             source_word=source, source_start=source_start, cases=cases))
    return dict(schema='hsi-joint-content-context-v1', links=links, fixtures=rows,
                historical_counts_read=0, historical_sources_parsed=0,
                prior_B6dv_verdict='does-not-pass-prespecified-criterion')
