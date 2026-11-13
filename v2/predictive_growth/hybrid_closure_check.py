"""B6fc separate scanner/replay checker, authored by the internal auditor."""
from collections import defaultdict

from .nonprimitive_uniqueness_check import _build
from .historical_rope import Rope, legacy_hybrid_pass


def construct_sources(guard=lambda: None):
    graph, _, frames, _ = _build('111111', guard)
    return {n: graph.expand(frames[n-1]) for n in (4, 5, 6)}


def _scan(source, start, stop, chunk):
    """One simultaneous primitive-leaf pass, without regular expressions."""
    output = []
    pos = start
    while pos < stop:
        end = pos+1
        if source[pos] == '(':
            while end < stop and source[end] in '01':
                end += 1
            if end > pos+1 and end < stop and source[end] == ')':
                output.append(dict(value='0' if '0' in source[pos+1:end] else '1',
                                   kind='and', source=[pos, end+1], chunk=chunk))
                pos = end+1
                continue
        output.append(dict(value=source[pos], kind='copy',
                           source=[pos, pos+1], chunk=chunk))
        pos += 1
    return output


def _outer_stops(source, outer):
    start = 0
    while start < len(source):
        read_stop = min(start+outer, len(source))
        stop = read_stop
        if read_stop-start == outer:
            depth, last = 0, 0
            for pos in range(start, read_stop):
                depth += (source[pos] == '(')-(source[pos] == ')')
                if depth == 0:
                    last = pos+1-start
            stop = start+(last or outer)
        yield start, read_stop, stop
        start = stop


def _runs(text):
    output = []
    pos = 0
    while pos < len(text):
        if text[pos] not in '01':
            pos += 1
            continue
        end = pos+1
        while end < len(text) and text[end] in '01':
            end += 1
        left = text[pos-1] if pos else '#'
        right = text[end] if end < len(text) else '#'
        output.append(dict(span=[pos, end], word=text[pos:end], left=left, right=right,
                           primitive=(left, right) == ('(', ')')))
        pos = end
    return output


def _groups(runs):
    groups = defaultdict(lambda: defaultdict(list))
    for run in runs:
        if run['primitive']:
            continue
        word = run['word']
        groups[(len(word), word.count('1'))][word].append(run['span'])
    return [dict(length=length, ones=ones,
                 words=[dict(word=word, spans=spans) for word, spans in sorted(words.items())])
            for (length, ones), words in sorted(groups.items()) if len(words) > 1]


def _replay(source, geometry, guard):
    outer, inner, overlap = (geometry[k] for k in ('outer', 'inner', 'overlap'))
    if not (outer > 0 and 0 < overlap < inner):
        raise AssertionError('Invalid fixed H geometry')
    blocks, chunks, kept, untrimmed = [], [], [], []
    for block_index, (start, read_stop, stop) in enumerate(_outer_stops(source, outer)):
        guard()
        blocks.append(dict(start=start, read_stop=read_stop, stop=stop))
        cursor, ordinal, previous_stop = start, 0, None
        while cursor < stop:
            end = min(cursor+inner, stop)
            identity = len(chunks)
            raw = _scan(source, cursor, end, identity)
            drop = overlap if ordinal > 0 and len(raw) > overlap else 0
            overlap_chars = 0 if previous_stop is None else len(_scan(source, cursor, previous_stop, -1))
            chunks.append(dict(id=identity, start=cursor, stop=end, ordinal=ordinal, drop=drop,
                               block=block_index, tokens=raw, transformed_overlap_chars=overlap_chars))
            untrimmed.extend(raw)
            kept.extend(raw[drop:])
            previous_stop = end
            cursor = end-overlap if end < stop else end
            ordinal += 1
    return blocks, chunks, kept, untrimmed


def _oracle(source, geometry, guard):
    guard()
    rope = Rope(max_nodes=200000, max_seconds=60, rss_limit=4*1024**3)
    root = rope.text(source)
    output, _, _ = legacy_hybrid_pass(rope, root, ram_chars=geometry['outer'],
                                    max_chunk=geometry['inner'], overlap=geometry['overlap'])
    guard()
    return rope.expand(output)


def _describe(text):
    runs = _runs(text)
    depths = [0]
    for char in text:
        depths.append(depths[-1]+(char == '(')-(char == ')'))
    return dict(runs=runs, collisions=_groups(runs),
                balance=dict(final=depths[-1], minimum=min(depths),
                             balanced=depths[-1] == 0 and min(depths) >= 0))


def verify_case(source, geometry, record, guard=lambda: None):
    blocks, chunks, kept, raw = _replay(source, geometry, guard)
    full = _scan(source, 0, len(source), -1)
    global_word = ''.join(t['value'] for t in full)
    actual = ''.join(t['value'] for t in kept)
    no_trim = ''.join(t['value'] for t in raw)
    leaves = [t['source'] for t in full if t['kind'] == 'and']
    boundaries = sorted({p for c in chunks for p in (c['start'], c['stop'])})
    unsafe = [dict(position=p, leaf=[start, stop]) for p in boundaries
              for start, stop in leaves if start < p < stop]
    mismatches = [c['id'] for c in chunks if c['drop'] != c['transformed_overlap_chars']]
    positions = {(tuple(t['source']), t['kind'], t['value']): i for i, t in enumerate(full)}
    indices = [positions.get((tuple(t['source']), t['kind'], t['value'])) for t in kept]
    joins, size = [], 0
    for chunk in chunks:
        length = len(chunk['tokens'])-chunk['drop']
        if size and length:
            joins.append(size)
        size += length
    protected = not unsafe and not mismatches
    descriptions = [_describe(text) for text in (actual, no_trim, global_word)]
    expected = dict(geometry=geometry, blocks=blocks, chunks=chunks,
                    unsafe_boundaries=unsafe, trim_mismatch_chunks=mismatches,
                    global_P=global_word, actual=actual, no_trim=no_trim,
                    actual_description=descriptions[0], no_trim_description=descriptions[1],
                    global_description=descriptions[2], joins=joins, global_indices=indices,
                    protected=protected, same_word_as_global_P=actual == global_word)
    if expected != record:
        differing = sorted(k for k in set(expected) | set(record) if expected.get(k) != record.get(k))
        raise AssertionError('Independent H trace mismatch: '+', '.join(differing))
    if _oracle(source, geometry, guard) != actual:
        raise AssertionError('Historical Rope H implementation mismatch')
    if _describe(source)['collisions'] or descriptions[2]['collisions']:
        raise AssertionError('Canonical global-P source negative control failed')
    if protected and (actual != global_word or indices != list(range(len(full)))):
        raise AssertionError('Protected-cut theorem control failed')
    return dict(status='passed', collisions=len(descriptions[0]['collisions']), protected=protected)


def verify_witness(record, witness):
    collisions = record['actual_description']['collisions']
    if not collisions:
        if witness is not None:
            raise AssertionError('Invented witness')
        return
    group = collisions[0]
    tokens = [token for chunk in record['chunks'] for token in chunk['tokens'][chunk['drop']:]]
    runs = []
    for entry in group['words'][:2]:
        start, stop = entry['spans'][0]
        run = next(r for r in record['actual_description']['runs'] if r['span'] == [start, stop])
        if run['primitive'] or len(run['word']) != group['length'] or run['word'].count('1') != group['ones']:
            raise AssertionError('Witness maximality or margins failed')
        runs.append(dict(**run, images=tokens[start:stop],
                         crossed_joins=[p for p in record['joins'] if start < p < stop],
                         adjacent_joins=[p for p in record['joins'] if start-1 <= p <= stop+1],
                         positions_without_global_P_image=[p for p in range(start, stop) if record['global_indices'][p] is None]))
    raw_words = {r['word'] for r in record['no_trim_description']['runs'] if not r['primitive']}
    expected = dict(length=group['length'], ones=group['ones'], runs=runs,
                    both_words_nonprimitive_without_trim=all(r['word'] in raw_words for r in runs),
                    output_balance=record['actual_description']['balance'])
    if runs[0]['word'] == runs[1]['word'] or expected != witness:
        raise AssertionError('Selected witness trace mismatch')
