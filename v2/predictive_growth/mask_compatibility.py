"""B6eh necessary fixed-mask gate; no historical scoring or lineage inference."""
import hashlib


def classify(words, guard=lambda: None):
    if not isinstance(words, list) or not 0 < len(words) <= 2048:
        raise ValueError('Nonempty bounded list required')
    groups = {}
    for word in words:
        guard()
        if not isinstance(word, str) or not 0 < len(word) <= 1 << 20:
            raise ValueError('Invalid word size/type')
        depth = 0
        for i, char in enumerate(word):
            if char not in '01()':
                raise ValueError('Invalid alphabet')
            depth += (char == '(') - (char == ')')
            if depth < 0 or (depth == 0 and i < len(word)-1):
                raise ValueError('Not one complete group')
        if depth or word[0] != '(' or word[-1] != ')' or not any(c in '01' for c in word):
            raise ValueError('Invalid complete group')
        mask = word.translate(str.maketrans('01', 'bb'))
        groups.setdefault(mask, set()).add(word)
    rows = []
    for mask, members in sorted(groups.items()):
        rows.append(dict(mask=mask, members=[dict(word=w, sha256=hashlib.sha256(w.encode()).hexdigest().upper()) for w in sorted(members)]))
    movable = sum(len(row['members']) > 1 for row in rows)
    return dict(input_entries=len(words), distinct_words=len(set(words)), mask_classes=len(rows),
                nontrivial_classes=movable, classes=rows,
                gate='necessary-condition-present' if movable else 'no-content-mobility-within-pool',
                historical_domain_certified=False)
