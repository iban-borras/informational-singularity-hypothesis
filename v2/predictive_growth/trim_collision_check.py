"""Separate B6fe identity, deletion, and restoration certificate checker."""
from . import hybrid_closure_check as hcheck, fragment_adjacency_check as fcheck


def _status(tokens, indices, selected, word):
    output = ''.join(tokens[p]['value'] for p in indices)
    locations = [indices.index(p) for p in selected]
    first, stop = min(locations), max(locations)+1
    left = '#' if first == 0 else output[first-1]
    right = '#' if stop == len(output) else output[stop]
    adjacent = all(b == a+1 for a, b in zip(locations, locations[1:]))
    maximal = left not in '01' and right not in '01'
    primitive = left == '(' and right == ')'
    return dict(mapped_positions=locations, span=[first, stop], hull=output[first:stop],
                left=left, right=right, contiguous=adjacent, maximal=maximal,
                primitive=primitive, persists=adjacent and output[first:stop] == word
                and maximal and not primitive)


def verify(record, certificate, guard=lambda: None):
    guard()
    fcheck.verify(record, certificate['actual_analysis'])
    fcheck.verify_selection(record, certificate['selected'])
    selected = certificate['selected']
    if selected is None or not selected['balanced']:
        raise AssertionError('Required balanced selected collision absent')
    tokens, retained, removed = [], [], []
    identities = set()
    for chunk in record['chunks']:
        guard()
        for local in range(len(chunk['tokens'])):
            token = chunk['tokens'][local]
            if token['chunk'] != chunk['id'] or (chunk['id'], local) in identities:
                raise AssertionError('Token identity is not unique and reconciled')
            identities.add((chunk['id'], local))
            position = len(tokens)
            tokens.append(dict(raw_position=position, local=local, **token))
            (removed if local < chunk['drop'] else retained).append(position)
    if len(tokens) > 304 or len(record['chunks']) > 16:
        raise AssertionError('Fixed geometry token bounds exceeded')
    rawtext = ''.join(token['value'] for token in tokens)
    if rawtext != record['no_trim'] or ''.join(tokens[p]['value'] for p in retained) != record['actual']:
        raise AssertionError('Both output embeddings must match')
    raw_description = hcheck._describe(rawtext)
    if raw_description['collisions']:
        raise AssertionError('Required raw collision-free baseline failed')
    occurrences, found_gaps = [], {}
    for run in selected['runs']:
        guard()
        start, stop = run['span']
        selected_raw = retained[start:stop]
        adjacencies, edges = [], []
        for right in range(start, stop+1):
            lo = retained[right-1] if right > 0 else -1
            hi = retained[right] if right < len(retained) else len(tokens)
            span = [lo+1, hi]
            adjacencies.append(dict(actual_pair=[right-1, right], raw_pair=[lo, hi], gap_span=span))
            if span[0] != span[1]:
                if any(p not in removed for p in range(*span)):
                    raise AssertionError('Gap includes a retained token')
                edges.append(span)
                text = rawtext[span[0]:span[1]]
                found_gaps[tuple(span)] = dict(raw_span=span, actual_boundary=right, text=text,
                    kind='bits-only' if all(c in '01' for c in text) else 'contains-parentheses',
                    tokens=tokens[span[0]:span[1]])
        touched = []
        for raw_run in raw_description['runs']:
            if set(range(*raw_run['span'])).intersection(selected_raw):
                touched.append(raw_run)
        occurrences.append(dict(run=run, raw_positions=selected_raw, adjacencies=adjacencies,
            deleted_gap_spans=edges, raw_runs_touched=touched,
            no_trim_status=_status(tokens, list(range(len(tokens))), selected_raw, run['word'])))
    gaps = [found_gaps[key] for key in sorted(found_gaps)]
    restorations = []
    for step in range(len(gaps)+1):
        guard()
        chosen = [step] if step < len(gaps) else list(range(len(gaps)))
        restore = set()
        for index in chosen:
            restore.update(range(*gaps[index]['raw_span']))
        indices = [p for p in range(len(tokens)) if p in retained or p in restore]
        word = ''.join(tokens[p]['value'] for p in indices)
        description = hcheck._describe(word)
        restorations.append(dict(name=f'gap_{step}' if step < len(gaps) else 'all_selected_gaps',
            gaps=chosen, restored_positions=sorted(restore), word=word,
            collisions=description['collisions'], balance=description['balance'],
            selected_status=[_status(tokens, indices, item['raw_positions'], item['run']['word'])
                             for item in occurrences]))
    expected = dict(raw_tokens=tokens, retained_raw_positions=retained, deleted_raw_positions=removed,
        actual_analysis=certificate['actual_analysis'], selected=selected,
        no_trim_description=raw_description, occurrences=occurrences, gaps=gaps, restorations=restorations)
    if expected != certificate:
        keys = [key for key in expected if expected[key] != certificate.get(key)]
        raise AssertionError('Independent deletion certificate mismatch: '+', '.join(keys))
    return dict(status='passed', raw_tokens=len(tokens), gaps=len(gaps), restorations=len(restorations))


def fixtures(build):
    """Artificial token chains only: no canonical F4 reconstruction."""
    chunks = []
    offset = 0
    for word, drop in [('(0)0', 0), ('(1)1(0)10(0)', 3)]:
        identity = len(chunks)
        tokens = [dict(value=char, kind='copy', source=[offset+i, offset+i+1], chunk=identity)
                  for i, char in enumerate(word)]
        chunks.append(dict(id=identity, drop=drop, tokens=tokens))
        offset += len(word)
    record = dict(chunks=chunks, actual='(0)01(0)10(0)', no_trim='(0)0(1)1(0)10(0)')
    certificate = build(record)
    verify(record, certificate)
    if len(certificate['gaps']) != 1 or certificate['gaps'][0]['text'] != '(1)':
        raise AssertionError('Artificial deletion fixture gap mismatch')
    if certificate['restorations'][0]['selected_status'][0]['persists']:
        raise AssertionError('Restored separator did not break selected token-chain persistence')
    import copy
    malformed = copy.deepcopy(certificate)
    malformed['raw_tokens'][0]['source'] = [999, 1000]
    try:
        verify(record, malformed)
    except AssertionError:
        pass
    else:
        raise AssertionError('Altered provenance escaped checking')
    return dict(status='passed', checks=2, canonical_cases=0)
