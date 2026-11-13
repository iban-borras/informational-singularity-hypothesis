"""Literal B6 checks: standard library only, no executor/model imports."""
from collections import Counter
from math import log2


def learn_rules(sequence):
    current = list(sequence)
    expansions = [(i,) for i in range(72)]
    rules = []
    for _ in range(128):
        options = []
        for left, right in set(zip(current, current[1:])):
            i, count = 0, 0
            while i+1 < len(current):
                if current[i:i+2] == [left, right]:
                    count += 1
                    i += 2
                else:
                    i += 1
            word = expansions[left]+expansions[right]
            if count >= 4 and len(word) <= 128:
                options.append((-count, word, left, right))
        if not options:
            break
        _, word, left, right = min(options)
        result, i = [], 0
        while i < len(current):
            if current[i:i+2] == [left, right]:
                result.append(72+len(rules))
                i += 2
            else:
                result.append(current[i])
                i += 1
        current = result
        rules.append([left, right])
        expansions.append(word)
    return rules


def continuation_counts(sequence, word):
    word = list(word)
    out = [0]*72
    for i in range(len(word), len(sequence)):
        if list(sequence[i-len(word):i]) == word:
            out[sequence[i]] += 1
    return out


def probabilities(model, prefix, ablation=False):
    uni = model['unigram']
    q0 = [(n+.5)/(sum(uni)+36) for n in uni]
    if not prefix:
        return (q0, q0.copy(), q0.copy(), q0.copy()) if ablation else (q0, q0.copy(), q0.copy())
    row = model['transitions'][prefix[-1]]
    q1 = [(n+.5)/(sum(row)+36) for n in row]
    matches = [c for c in model['contexts'] if len(c['word']) <= len(prefix)
               and list(prefix[-len(c['word']):]) == c['word']]
    if not matches:
        return (q0, q1, q1.copy(), q1.copy()) if ablation else (q0, q1, q1.copy())
    context = max(matches, key=lambda c: len(c['word']))
    counts = context['counts']
    qg = [(n+8*p)/(sum(counts)+8) for n, p in zip(counts, q1)]
    if ablation:
        mass, total = sum(counts), sum(row)
        if mass < 4 or total < mass or any(n > r for n, r in zip(counts, row)):
            raise ValueError('Invalid context continuation counts')
        qa = [(mass*r/total+8*p)/(mass+8) for r, p in zip(row, q1)]
        return q0, q1, qg, qa
    return q0, q1, qg


def losses(model, sequence, ablation=False):
    prefix, out = [], []
    for a in sequence:
        out.append([-log2(q[a]) for q in probabilities(model, prefix, ablation)])
        prefix.append(a)
    return out


def check_inventory(original, changed, q):
    stop = len(original)//q*q
    if len(original) != len(changed) or list(original[stop:]) != list(changed[stop:]):
        raise AssertionError('Reference tail or length changed')
    for start in range(0, stop, 64*q):
        end = min(start+64*q, stop)
        before = Counter(tuple(original[i:i+q]) for i in range(start, end, q))
        after = Counter(tuple(changed[i:i+q]) for i in range(start, end, q))
        if before != after:
            raise AssertionError('Reference changed a slot-stratum package inventory')
