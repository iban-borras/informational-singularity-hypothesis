"""B6ei fixed spatial support search; no assignment score or genealogy inference."""
from collections import Counter
import hashlib

WIDTH = 16384
STRATA = 16
MAX_CHARS = 1024
MIN_BITS = 8


def plan(depth, chars, source_sha, width=WIDTH, strata=STRATA):
    rows = []
    for i in range(strata):
        a, z = i*chars//strata, (i+1)*chars//strata
        if z-a < width:
            raise ValueError('Stratum too short; no replacement')
        seed = f'B6ei-v1:{depth}:{i}:{source_sha}'
        offset = int.from_bytes(hashlib.sha256(seed.encode('ascii')).digest(), 'big') % (z-a-width+1)
        rows.append(dict(depth=depth, stratum=i, start=a+offset, stop=a+offset+width))
    return rows


def scan(text, guard=lambda: None):
    """All locally complete groups; rank zero propagates through empty children."""
    stack = []; groups = []; coverage = Counter(); bits = ones = 0
    for i, char in enumerate(text):
        if i % 4096 == 0:
            guard()
        if char in '01':
            bits += 1; ones += char == '1'
            if stack:
                stack[-1]['nonempty'] = True
        elif char == '(':
            stack.append(dict(start=i, bits=bits, ones=ones, maximum=0, blocked=False, nonempty=False))
        elif char == ')':
            if not stack:
                coverage['left_boundary_closings'] += 1
                continue
            frame = stack.pop(); coverage['complete_groups'] += 1
            rank = frame['maximum']+1 if frame['nonempty'] and not frame['blocked'] else 0
            if rank > 64:
                raise ValueError('Rank ceiling64')
            if stack:
                stack[-1]['nonempty'] = True
                stack[-1]['blocked'] |= rank == 0
                stack[-1]['maximum'] = max(stack[-1]['maximum'], rank)
            n = i+1-frame['start']; b = bits-frame['bits']; o = ones-frame['ones']
            reason = 'blocked-rank0' if rank == 0 else 'rank1' if rank == 1 else 'over1024chars' if n > MAX_CHARS else 'under8bits' if b < MIN_BITS else 'admitted'
            coverage[reason] += 1
            if reason == 'admitted':
                groups.append(dict(start=frame['start'], stop=i+1, rank=rank, bits=b, ones=o,
                                   word=text[frame['start']:i+1]))
        else:
            raise ValueError('Invalid source alphabet')
    coverage['right_boundary_opens'] = len(stack)
    return dict(groups=groups, coverage=dict(coverage),
                enclosing_groups_without_delimiters_unobservable=True)


def region(start, stop, n):
    for name, offset in [('copy1', 0), ('copy2', n+2)]:
        if offset <= start < stop <= offset+n:
            return dict(region=name, predecessor_interval=[start-offset, stop-offset])
    return dict(region='outside-or-crossing-direct-copies', predecessor_interval=None)


def summarize(windows):
    types = {}; records = []; seen = set(); duplicates = 0
    for window in windows:
        for g in window['scan']['groups']:
            key = window['depth'], window['start']+g['start'], window['start']+g['stop']
            if key in seen:
                duplicates += 1
                continue
            seen.add(key)
            word = g['word']
            if word not in types:
                types[word] = dict(word=word, mask=word.translate(str.maketrans('01','bb')),
                                   rank=g['rank'], bits=g['bits'], ones=g['ones'])
            records.append((key, word))
    ordered = sorted(types)
    ids = {w:i for i,w in enumerate(ordered)}
    classes = {}
    for w in ordered:
        classes.setdefault(types[w]['mask'], []).append(ids[w])
    class_rows = [dict(mask=m, type_ids=v) for m,v in sorted(classes.items())]
    by_depth = {}
    for depth in [22,23,24]:
        local = {w for key,w in records if key[0] == depth}
        buckets = {}
        for w in local:
            t = types[w]; buckets.setdefault(t['mask'], []).append(w)
        by_depth[str(depth)] = dict(occurrences=sum(key[0]==depth for key,w in records), distinct_words=len(local),
            mask_classes=len(buckets), nontrivial_classes=sum(len(v)>1 for v in buckets.values()),
            equal_ones_nontrivial_classes=sum(any(n>1 for n in Counter(types[w]['ones'] for w in v).values()) for v in buckets.values()))
    return dict(types=[dict(id=ids[w], **types[w]) for w in ordered], classes=class_rows,
        occurrences=[dict(depth=k[0], start=k[1], stop=k[2], type_id=ids[w]) for k,w in records],
        duplicate_coordinates=duplicates, by_depth=by_depth,
        nontrivial_classes=sum(len(r['type_ids'])>1 for r in class_rows),
        equal_ones_nontrivial_classes=sum(any(n>1 for n in Counter(types[ordered[i]]['ones'] for i in r['type_ids']).values()) for r in class_rows),
        compatible_historical_cohort_certified=False, repeated_text_is_not_ancestry=True)
