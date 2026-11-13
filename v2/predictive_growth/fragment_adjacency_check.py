"""B6fd separate direct-output scanner for retained fragment certificates."""

import hashlib
from collections import defaultdict


def reconstructed_runs(record):
    """Scan final text first, then recover each bit's exact retained chunk index."""
    positions = []
    for chunk in record['chunks']:
        for local in range(chunk['drop'], len(chunk['tokens'])):
            positions.append((chunk['id'], local, chunk['tokens'][local]))
    word = ''.join(token['value'] for _, _, token in positions)
    if word != record['actual']:
        raise AssertionError('Retained token/output reconciliation failed')
    runs = []
    cursor = 0
    while cursor < len(word):
        if word[cursor] not in '01':
            cursor += 1
            continue
        end = cursor + 1
        while end < len(word) and word[end] in '01':
            end += 1
        left = word[cursor-1] if cursor else '#'
        right = word[end] if end < len(word) else '#'
        pieces = []
        p = cursor
        while p < end:
            cid, first, _ = positions[p]
            q = p+1
            while q < end and positions[q][0] == cid:
                q += 1
            indices = [entry[1] for entry in positions[p:q]]
            if indices != list(range(first, first+q-p)):
                raise AssertionError('Retained chunk index discontinuity')
            pieces.append(dict(chunk=cid, local=[first, first+q-p],
                               word=word[p:q], images=[entry[2] for entry in positions[p:q]]))
            p = q
        runs.append(dict(span=[cursor, end], word=word[cursor:end], left=left,
                         right=right, primitive=(left, right) == ('(', ')'), pieces=pieces))
        cursor = end
    return runs


def verify(record, analysis):
    runs = reconstructed_runs(record)
    if analysis['runs'] != runs:
        raise AssertionError('Independent retained-fragment decomposition mismatch')
    groups = defaultdict(set)
    for run in runs:
        if not run['primitive']:
            groups[(len(run['word']), run['word'].count('1'))].add(run['word'])
    depth = minimum = 0
    for char in record['actual']:
        depth += (char == '(')-(char == ')')
        minimum = min(depth, minimum)
    summary = dict(runs=len(runs), nonprimitive_runs=sum(not r['primitive'] for r in runs),
                   seam_runs=sum(len(r['pieces']) > 1 for r in runs),
                   seam_nonprimitive_runs=sum(len(r['pieces']) > 1 and not r['primitive'] for r in runs),
                   collision_classes=sum(len(words) > 1 for words in groups.values()),
                   balanced=depth == 0 and minimum >= 0,
                   word_sha256=hashlib.sha256(record['actual'].encode()).hexdigest().upper())
    if analysis['summary'] != summary:
        raise AssertionError('Independent retained-fragment summary mismatch')
    return dict(status='passed', runs=len(runs))


def fixtures(analyze):
    """Artificial chunk outputs only; not canonical source/geometry cases."""
    def make(parts):
        chunks, offset = [], 0
        for text, drop in parts:
            identity = len(chunks)
            tokens = [dict(value=char, kind='copy', source=[offset+i, offset+i+1], chunk=identity)
                      for i, char in enumerate(text)]
            chunks.append(dict(id=identity, drop=drop, tokens=tokens))
            offset += len(text)
        return dict(chunks=chunks, actual=''.join(''.join(t['value'] for t in c['tokens'][c['drop']:])
                                               for c in chunks))
    cases = [make([('0', 0), ('', 0), ('1', 0), ('0', 0)]),
             make([('(', 0), ('0', 0), ('', 0), ('1', 0), (')', 0)]),
             make([('x0', 1), ('x1(', 1), ('0', 0), (')1', 0)]),
             make([('(0)0', 0), ('1(0)1', 0), ('0(0)', 0)])]
    for record in cases:
        verify(record, analyze(record))
    if reconstructed_runs(cases[0])[0]['word'] != '010':
        raise AssertionError('All-bit/empty-chunk fixture failed')
    if not reconstructed_runs(cases[1])[0]['primitive']:
        raise AssertionError('Cross-chunk flanks fixture failed')
    if analyze(cases[3])['summary']['collision_classes'] != 1:
        raise AssertionError('Collision positive fixture failed')
    return dict(status='passed', checks=len(cases))


def verify_selection(record, certificate):
    groups = defaultdict(dict)
    for run in reconstructed_runs(record):
        if not run['primitive']:
            groups[(len(run['word']), run['word'].count('1'))].setdefault(run['word'], run)
    candidates = [key for key, values in groups.items() if len(values) > 1]
    expected = None
    if candidates:
        length, ones = min(candidates)
        words = groups[(length, ones)]
        depth = minimum = 0
        for char in record['actual']:
            depth += (char == '(')-(char == ')')
            minimum = min(minimum, depth)
        expected = dict(length=length, ones=ones, runs=[words[w] for w in sorted(words)[:2]],
                        balanced=depth == 0 and minimum >= 0)
    if certificate != expected:
        raise AssertionError('Independent selected-collision certificate mismatch')
