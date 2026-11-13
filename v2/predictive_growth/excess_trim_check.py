"""B6ff internal auditor's independent fixed-identity ablation checker."""
from collections import defaultdict


def describe(text):
    """Direct maximal-run census, keeping repeated occurrences distinct."""
    runs, classes = [], defaultdict(lambda: defaultdict(list))
    pos = 0
    while pos < len(text):
        if text[pos] not in '01':
            pos += 1
            continue
        end = pos + 1
        while end < len(text) and text[end] in '01':
            end += 1
        word = text[pos:end]
        left = text[pos-1] if pos else '#'
        right = text[end] if end < len(text) else '#'
        primitive = left == '(' and right == ')'
        runs.append(dict(span=[pos, end], word=word, left=left, right=right,
                         primitive=primitive))
        if not primitive:
            classes[len(word), word.count('1')][word].append([pos, end])
        pos = end
    collisions = [dict(length=length, ones=ones,
                       words=[dict(word=word, spans=spans)
                              for word, spans in sorted(words.items())])
                  for (length, ones), words in sorted(classes.items())
                  if len(words) > 1]
    depth = minimum = 0
    for char in text:
        if char not in '01()':
            raise AssertionError('Unexpected alphabet')
        depth += (char == '(') - (char == ')')
        minimum = min(depth, minimum)
    return dict(runs=runs, collisions=collisions,
                balance=dict(final=depth, minimum=minimum,
                             balanced=depth == 0 and minimum >= 0))


def selected_status(tokens, indices, selected, word):
    output = ''.join(tokens[p]['value'] for p in indices)
    mapped = [indices.index(p) for p in selected]
    first, stop = mapped[0], mapped[-1] + 1
    left = output[first-1] if first else '#'
    right = output[stop] if stop < len(output) else '#'
    adjacent = all(y == x+1 for x, y in zip(mapped, mapped[1:]))
    maximal = left not in '01' and right not in '01'
    primitive = left == '(' and right == ')'
    return dict(mapped_positions=mapped, span=[first, stop], hull=output[first:stop],
                left=left, right=right, contiguous=adjacent, maximal=maximal,
                primitive=primitive, persists=adjacent and output[first:stop] == word
                and maximal and not primitive)


def bind_saved(source, record, baseline, guard=lambda: None):
    """Validate saved tokens without regenerating H or any ablation output."""
    from .hybrid_closure_check import _scan
    from .nonprimitive_uniqueness_check import _build
    graph, _, frames, _ = _build('1111', guard)
    assert graph.expand(frames[3]) == source and len(source) == 124
    assert record['geometry'] == dict(outer=125, inner=19, overlap=12)
    assert record['blocks'] == [dict(start=0, read_stop=124, stop=124)]
    raw, kept, deleted = [], [], []
    cursor = 0
    for ordinal, chunk in enumerate(record['chunks']):
        guard()
        assert chunk['id'] == ordinal == chunk['ordinal']
        assert chunk['block'] == 0 and chunk['start'] == cursor
        assert chunk['stop'] == min(cursor + 19, len(source))
        assert chunk['tokens'] == _scan(source, cursor, chunk['stop'], ordinal)
        assert chunk['drop'] == (12 if ordinal and len(chunk['tokens']) > 12 else 0)
        source_cursor = cursor
        for local, token in enumerate(chunk['tokens']):
            assert token['source'][0] == source_cursor
            source_cursor = token['source'][1]
            pos = len(raw)
            raw.append(dict(raw_position=pos, local=local, **token))
            (deleted if local < chunk['drop'] else kept).append(pos)
        assert source_cursor == chunk['stop']
        cursor = chunk['stop'] - 12 if chunk['stop'] < len(source) else chunk['stop']
    assert cursor == len(source)
    assert len(raw) == 234 and len(kept) == 126 and len(deleted) == 108
    assert raw == baseline['raw_tokens']
    assert kept == baseline['retained_raw_positions']
    assert deleted == baseline['deleted_raw_positions']
    assert ''.join(token['value'] for token in raw) == record['no_trim']
    assert ''.join(raw[p]['value'] for p in kept) == record['actual']
    assert describe(record['actual']) == record['actual_description']
    assert describe(record['no_trim']) == record['no_trim_description']
    # Partition the deleted prefix into reduced overlap images and external copies.
    first, second = record['chunks'][:2]
    overlap = [second['start'], first['stop']]
    assert overlap == [7, 19]
    images = _scan(source, *overlap, 1)
    assert len(images) == 10 and images == second['tokens'][:10]
    assert [{k: v for k, v in t.items() if k != 'chunk'} for t in images] == [
        {k: v for k, v in t.items() if k != 'chunk'} for t in first['tokens'][-10:]]
    assert second['transformed_overlap_chars'] == 10 and second['drop'] == 12
    for raw_id, local, span, value in [(25, 10, [19, 20], '0'), (26, 11, [20, 21], ')')]:
        assert raw[raw_id] == dict(raw_position=raw_id, local=local, chunk=1,
                                   source=span, value=value, kind='copy')
        assert raw_id in deleted
    selected = baseline['selected']['runs']
    assert [r['word'] for r in selected] == ['0010101', '1010100']
    assert [r['span'] for r in selected] == [[9, 16], [67, 74]]
    for run, occurrence in zip(selected, baseline['occurrences']):
        assert occurrence['run'] == run
        assert occurrence['raw_positions'] == kept[slice(*run['span'])]
    assert len(baseline['occurrences']) == 2
    return raw, kept, deleted


def verify(source, record, baseline, certificate, guard=lambda: None):
    raw, kept, old_deleted = bind_saved(source, record, baseline, guard)
    guard()
    # Complement construction is independent of the producer's set union.
    deleted = [p for p in old_deleted if p not in (25, 26)]
    indices = [p for p in range(len(raw)) if p not in deleted]
    assert len(deleted) == 106 and len(indices) == 128
    assert [p for p in indices if p not in kept] == [25, 26]
    assert set(range(15, 25)).issubset(deleted)
    word = ''.join(raw[p]['value'] for p in indices)
    direct_indices, offset = [], 0
    for chunk in record['chunks']:
        drop = 10 if chunk['id'] == 1 else chunk['drop']
        direct_indices.extend(range(offset + drop, offset + len(chunk['tokens'])))
        offset += len(chunk['tokens'])
    assert direct_indices == indices
    direct_word = ''.join(token['value'] for chunk in record['chunks']
                          for token in chunk['tokens'][10 if chunk['id'] == 1 else chunk['drop']:])
    assert direct_word == word
    baseline_description = describe(record['actual'])
    corrected_description = describe(word)
    assert corrected_description['balance']['final'] == baseline_description['balance']['final'] - 1
    occurrences = baseline['occurrences']
    expected = dict(restored_tokens=[raw[25], raw[26]], retained_raw_positions=indices,
                    deleted_raw_positions=deleted,
                    change=dict(chunk=1, drop_before=12, drop_after=10,
                                source_overlap=[7, 19], external_source=[19, 21]),
                    baseline_word=record['actual'], corrected_word=word,
                    baseline_description=baseline_description,
                    corrected_description=corrected_description,
                    baseline_selected_status=[selected_status(raw, kept, x['raw_positions'], x['run']['word'])
                                              for x in occurrences],
                    corrected_selected_status=[selected_status(raw, indices, x['raw_positions'], x['run']['word'])
                                               for x in occurrences])
    if expected != certificate:
        keys = sorted(key for key in expected.keys() | certificate.keys()
                      if expected.get(key) != certificate.get(key))
        raise AssertionError('Independent external-trim certificate mismatch: ' + ', '.join(keys))
    return dict(status='passed', raw_tokens=len(raw), retained_tokens=len(indices),
                deleted_tokens=len(deleted), restored_tokens=2,
                collision_classes=len(corrected_description['collisions']),
                balance=corrected_description['balance'])


def fixtures(insert):
    """Artificial identities only; no source, geometry or canonical ablation."""
    raw = [dict(value=char) for char in '(001)1(10)']
    kept = [0, 1, 2, 5, 6, 7, 8, 9]
    restored = [3, 4]
    indices, word = insert(raw, kept, restored)
    assert indices == list(range(10)) and word == '(001)1(10)'
    assert [p for p in indices if p not in kept] == restored
    assert selected_status(raw, kept, [1, 2, 5], '001')['contiguous']
    assert not selected_status(raw, indices, [1, 2, 5], '001')['contiguous']
    for invalid in ([2], [99], [-1]):
        try:
            insert(raw, kept, invalid)
        except (AssertionError, ValueError):
            pass
        else:
            raise AssertionError('Artificial invalid restored identity accepted')
    scan = describe('(01)01(10(01)')
    assert scan['balance'] == dict(final=1, minimum=0, balanced=False)
    assert len(scan['collisions']) == 1
    assert [x['word'] for x in scan['collisions'][0]['words']] == ['01', '10']
    return dict(status='passed', checks=7, canonical_cases=0)
