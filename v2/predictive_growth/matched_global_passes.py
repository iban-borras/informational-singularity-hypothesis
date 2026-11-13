"""B6at: complete-group swaps, first-pass certificates and two global P passes."""
import hashlib
import re

from . import first_divergence as trace
from .historical_bridge_certificate import require

FIELDS = ('chars', 'bits', 'ones')
LEAF = re.compile(r'\([01]+\)')


def digest(text):
    return hashlib.sha256(text.encode('ascii')).hexdigest().upper()


def counts(text):
    return dict(chars=len(text), bits=sum(c in '01' for c in text), ones=text.count('1'))


def literal_prune(text):
    return LEAF.sub(lambda m: str(int('0' not in m[0])), text)


def groups(text):
    """Linear parser: complete matched pairs and finite reduction rank, or None."""
    require(not set(text)-set('01()'), 'Alphabet')
    stack, result = [], []
    for pos, char in enumerate(text):
        if char == '(':
            stack.append([pos, 0, False, False])
        elif char == ')' and stack:
            start, child_rank, nonempty, blocked = stack.pop()
            rank = child_rank+1 if nonempty and not blocked else None
            result.append(dict(start=start, stop=pos+1, rank=rank))
            if stack:
                stack[-1][2] = True
                stack[-1][3] |= rank is None
                stack[-1][1] = max(stack[-1][1], rank or 0)
        elif char in '01' and stack:
            stack[-1][2] = True
    return sorted(result, key=lambda r: (r['start'], r['stop']))


def select(e, root, width=65536, count=8, max_group=8192):
    """Fixed mid-stratum windows; first rank-1/rank-2 groups, no P2 query."""
    size = e.summary(root).chars
    require(count == 8 and size >= count*width, 'Eight disjoint selection windows')
    windows = []
    for i in range(count):
        start = (2*i+1)*size//(2*count)-width//2
        text = e.text(e.sub(root, start, start+width), width)
        eligible = [g for g in groups(text) if g['stop']-g['start'] <= max_group]
        selected = {}
        for rank in (1, 2):
            item = next((g for g in eligible if g['rank'] == rank), None)
            if item:
                a, b = item['start'], item['stop']
                selected[str(rank)] = dict(start=start+a, stop=start+b, rank=rank,
                    sha256=digest(text[a:b]), text=text[a:b])
        windows.append(dict(id=i, start=start, stop=start+width,
                            sha256=digest(text), selected=selected))
    pairs, missing = [], []
    for i in range(4):
        for family, rank in (('mixed', '2'), ('rank1', '1')):
            a, b = windows[2*i]['selected'].get('1'), windows[2*i+1]['selected'].get(rank)
            if a is None or b is None:
                missing.append(dict(pair=i, family=family))
            else:
                pairs.append(dict(label=f'{family}{i}', family=family, left=a, right=b))
    return dict(status='feasible' if not missing else 'infeasible', windows=windows,
                pairs=pairs, missing=missing, selection_uses_P2=False)


def splice(e, root, pair):
    a, b = pair['left']['start'], pair['left']['stop']
    c, d = pair['right']['start'], pair['right']['stop']
    require(0 <= a < b <= c < d <= e.summary(root).chars, 'Disjoint ordered groups')
    for item in (pair['left'], pair['right']):
        text = e.text(e.sub(root, item['start'], item['stop']), 8192)
        require(digest(text) == item['sha256'] and text == item['text'], 'Group identity')
        whole = next((g for g in groups(text) if g['start'] == 0 and g['stop'] == len(text)), None)
        require(whole is not None and whole['rank'] == item['rank'] and whole['rank'] in (1, 2),
                'Complete nonempty group rank')
    return e.store.join([e.sub(root, 0, a), e.sub(root, c, d), e.sub(root, b, c),
                         e.sub(root, a, b), e.sub(root, d, e.summary(root).chars)])


def anatomy(before, after):
    c, d = before['chars']-after['chars'], before['bits']-after['bits']
    require((c-d) % 2 == 0 and c >= d >= 0, 'Integral leaf anatomy')
    leaves, operands = (c-d)//2, (c+d)//2
    require(operands >= leaves >= 0, 'Nonempty leaves')
    return dict(leaves=leaves, operands=operands)


def certify(e, root, selection, guard=lambda: None):
    require(selection['status'] == 'feasible' and len(selection['pairs']) == 8, 'Fixed complete cohort')
    base1 = e.prune(root)
    baseline = dict(input=e.counts(root), first=e.counts(base1),
                    delta=e.summary(root).delta, low=e.summary(root).low)
    baseline['anatomy'] = anatomy(baseline['input'], baseline['first'])
    roots, records = {'baseline': (root, base1)}, []
    for pair in selection['pairs']:
        guard()
        control = splice(e, root, pair)
        first = e.prune(control)
        record = dict(label=pair['label'], family=pair['family'], input=e.counts(control),
            first=e.counts(first), delta=e.summary(control).delta, low=e.summary(control).low)
        record['anatomy'] = anatomy(record['input'], record['first'])
        require(all(record[k] == baseline[k] for k in baseline), 'First-pass matching certificate')
        roots[pair['label']] = (control, first)
        records.append(record)
    return roots, dict(status='certified', baseline=baseline, controls=records)


def second(e, roots, certificate, guard=lambda: None):
    rows = []
    for label, (_, first) in roots.items():
        guard()
        after = e.prune(first)
        rows.append(dict(label=label, first=e.counts(first), second=e.counts(after),
                         anatomy=anatomy(e.counts(first), e.counts(after))))
    baseline = rows[0]
    require(baseline['label'] == 'baseline', 'Baseline first')
    for row in rows:
        require(row['first'] == certificate['baseline']['first'], 'Bound first-pass counts')
        row['delta_second'] = {k: row['second'][k]-baseline['second'][k] for k in FIELDS}
        row['delta_anatomy'] = {k: row['anatomy'][k]-baseline['anatomy'][k] for k in row['anatomy']}
        if row['label'].startswith('rank1'):
            require(row['delta_second']['chars'] == row['delta_second']['bits'] == 0,
                    'Rank-1 structural negative control')
    return rows


def generic_bank():
    """Fixed non-HSI witnesses; not a calibrated null distribution for the source."""
    rows = []
    for m in range(8):
        for bit in ('0', '1'):
            leaf, branch = f'({bit})', f'(({bit}{bit}){bit})'
            original = '('+bit*m+leaf+')'+branch
            swapped = '('+bit*m+branch+')'+leaf
            first = [literal_prune(t) for t in (original, swapped)]
            after = [literal_prune(t) for t in first]
            require(counts(original) == counts(swapped) and counts(first[0]) == counts(first[1]),
                    'Generic matched witness')
            rows.append(dict(direct_bits=m, bit=bit, original=original, swapped=swapped,
                first=first, second=after,
                delta_second={k: counts(after[1])[k]-counts(after[0])[k] for k in FIELDS}))
    return rows
