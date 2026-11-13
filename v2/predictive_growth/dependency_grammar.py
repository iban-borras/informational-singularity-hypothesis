"""B6 bounded pair grammar, frozen causal predictors, and package references."""
from collections import deque
import hashlib
import json
import math
import random

import numpy as np
from numba import njit


ALPHABET, MAX_RULES, MAX_EXPANSION = 72, 128, 128
BUDGETS, QS = (64 << 10, 256 << 10), (1, 4, 16, 64)
ALPHA, BACKOFF, WARMUP = .5, 8., 128


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def tokens(sequence):
    a = np.asarray(sequence)
    if a.ndim != 1 or (a.size and a.dtype.kind not in 'iu'):
        raise ValueError('Expected a one-dimensional integer terminal sequence')
    if a.size and (a.min() < 0 or a.max() >= ALPHABET):
        raise ValueError('Terminal outside the fixed 0..71 alphabet')
    if len(a) > 1 << 22:
        raise RuntimeError('Explicit token ceiling; no silent expansion')
    return np.ascontiguousarray(a, dtype=np.int64)


@njit(cache=True)
def _self_pairs(sequence, size):
    counts = np.zeros(size, dtype=np.int64)
    i = 0
    while i < len(sequence):
        j = i+1
        while j < len(sequence) and sequence[j] == sequence[i]:
            j += 1
        counts[sequence[i]] += (j-i)//2
        i = j
    return counts


@njit(cache=True)
def _replace(sequence, left, right, code):
    out = np.empty(len(sequence), dtype=np.int64)
    i, used = 0, 0
    while i < len(sequence):
        if i+1 < len(sequence) and sequence[i] == left and sequence[i+1] == right:
            out[used] = code
            i += 2
        else:
            out[used] = sequence[i]
            i += 1
        used += 1
    return out[:used].copy()


def learn_rules(sequence, guard=lambda: None):
    current = tokens(sequence)
    expansions = [bytes([i]) for i in range(ALPHABET)]
    rules = []
    for _ in range(MAX_RULES):
        guard()
        if len(current) < 2:
            break
        base = ALPHABET+MAX_RULES
        pairs, counts = np.unique(current[:-1]*base+current[1:], return_counts=True)
        self_counts = _self_pairs(current, base)
        candidates = []
        for pair, count in zip(pairs, counts):
            left, right = divmod(int(pair), base)
            count = int(self_counts[left]) if left == right else int(count)
            word = expansions[left]+expansions[right]
            if count >= 4 and len(word) <= MAX_EXPANSION:
                candidates.append((-count, word, left, right))
        if not candidates:
            break
        _, word, left, right = min(candidates)
        current = _replace(current, left, right, ALPHABET+len(rules))
        rules.append([left, right])
        expansions.append(word)
    return rules, expansions[ALPHABET:]


def recognizer(words):
    edges, fail, terminal = [{}], [0], [-1]
    for index, word in enumerate(words):
        state = 0
        for a in word:
            if a not in edges[state]:
                edges[state][a] = len(edges)
                edges.append({})
                fail.append(0)
                terminal.append(-1)
            state = edges[state][a]
        if terminal[state] != -1:
            raise ValueError('Duplicate exact context')
        terminal[state] = index
    best = terminal.copy()
    queue = deque(edges[0].values())
    while queue:
        state = queue.popleft()
        if best[state] < 0:
            best[state] = best[fail[state]]
        for a, child in edges[state].items():
            fallback = fail[state]
            while fallback and a not in edges[fallback]:
                fallback = fail[fallback]
            fail[child] = edges[fallback].get(a, 0)
            queue.append(child)
    return [dict(edges=[list(pair) for pair in sorted(e.items())],
                 fail=fail[i], terminal=terminal[i], best=best[i])
            for i, e in enumerate(edges)]


def dense_recognizer(rows):
    goto = np.full((len(rows), ALPHABET), -1, dtype=np.int64)
    fail = np.array([r['fail'] for r in rows], dtype=np.int64)
    terminal = np.array([r['terminal'] for r in rows], dtype=np.int64)
    best = np.array([r['best'] for r in rows], dtype=np.int64)
    for i, row in enumerate(rows):
        for a, child in row['edges']:
            goto[i, a] = child
    queue = deque([0])
    while queue:
        state = queue.popleft()
        for a in range(ALPHABET):
            child = goto[state, a]
            if child < 0:
                goto[state, a] = goto[fail[state], a] if state else 0
            else:
                queue.append(int(child))
    return goto, fail, terminal, best


@njit(cache=True)
def _count(sequence, goto, fail, terminal, context_count):
    uni = np.zeros(ALPHABET, dtype=np.int64)
    transitions = np.zeros((ALPHABET, ALPHABET), dtype=np.int64)
    contexts = np.zeros((context_count, ALPHABET), dtype=np.int64)
    state = 0
    for i in range(len(sequence)):
        a = sequence[i]
        uni[a] += 1
        if i:
            transitions[sequence[i-1], a] += 1
        match = state
        while match:
            index = terminal[match]
            if index >= 0:
                contexts[index, a] += 1
            match = fail[match]
        state = goto[state, a]
    return uni, transitions, contexts


def fit(sequence, budget=BUDGETS[0], guard=lambda: None):
    sequence = tokens(sequence)
    if budget not in BUDGETS:
        raise ValueError('Use a declared retained-state budget')
    rules, expansions = learn_rules(sequence, guard)
    words = sorted({word[:n] for word in expansions for n in range(2, len(word)+1)})
    rows = recognizer(words)
    goto, fail, terminal, _ = dense_recognizer(rows)
    guard()
    uni, transitions, counts = _count(sequence, goto, fail, terminal, len(words))
    model = dict(schema_version=1, alphabet=ALPHABET, alpha=ALPHA, backoff=BACKOFF,
                 max_expansion=MAX_EXPANSION, warmup=WARMUP, budget_bytes=budget,
                 training_tokens=len(sequence), rules=rules, contexts=[],
                 unigram=uni.tolist(), transitions=transitions.tolist(), recognizer=recognizer([]))
    if len(canonical(model)) > budget:
        raise RuntimeError('Baseline and rules exceed retained-state budget')
    order = sorted((i for i in range(len(words)) if counts[i].sum() >= 4),
                   key=lambda i: (-int(counts[i].sum())*(len(words[i])-1), -len(words[i]), words[i]))
    for i in order:
        guard()
        entry = dict(word=list(words[i]), counts=counts[i].tolist())
        trial = dict(model, contexts=model['contexts']+[entry])
        trial['recognizer'] = recognizer([c['word'] for c in trial['contexts']])
        if len(canonical(trial)) <= budget:
            model = trial
    return model


def validate_model(model):
    fixed = dict(schema_version=1, alphabet=ALPHABET, alpha=ALPHA, backoff=BACKOFF,
                 max_expansion=MAX_EXPANSION, warmup=WARMUP)
    if any(model.get(k) != v for k, v in fixed.items()) or model.get('budget_bytes') not in BUDGETS:
        raise ValueError('Model schema/parameters differ')
    if len(canonical(model)) > model['budget_bytes']:
        raise ValueError('Retained model exceeds its budget')
    expansions = [bytes([i]) for i in range(ALPHABET)]
    if len(model['rules']) > MAX_RULES:
        raise ValueError('Rule ceiling exceeded')
    for rule in model['rules']:
        if len(rule) != 2 or any(type(i) is not int or not 0 <= i < len(expansions) for i in rule):
            raise ValueError('Invalid/cyclic rule')
        word = expansions[rule[0]]+expansions[rule[1]]
        if len(word) > MAX_EXPANSION:
            raise ValueError('Rule expansion ceiling exceeded')
        expansions.append(word)
    allowed = {w[:i] for w in expansions[ALPHABET:] for i in range(2, len(w)+1)}
    words = [tuple(c['word']) for c in model['contexts']]
    if len(set(words)) != len(words) or any(bytes(w) not in allowed for w in words):
        raise ValueError('Context is not a distinct rule prefix')
    if model['recognizer'] != recognizer(words):
        raise ValueError('Recognizer differs from exact context content')
    tables = [model['unigram'], *model['transitions'], *[c['counts'] for c in model['contexts']]]
    if len(model['transitions']) != ALPHABET or any(
            len(row) != ALPHABET or any(type(n) is not int or n < 0 for n in row) for row in tables):
        raise ValueError('Malformed nonnegative integer counts')
    if sum(model['unigram']) != model['training_tokens']:
        raise ValueError('Training count differs')


def compile_model(model):
    validate_model(model)
    uni = np.array(model['unigram'], dtype=np.float64)
    transition = np.array(model['transitions'], dtype=np.float64)
    q0 = (uni+ALPHA)/(uni.sum()+ALPHABET*ALPHA)
    q1 = (transition+ALPHA)/(transition.sum(axis=1)[:, None]+ALPHABET*ALPHA)
    qg = np.empty((len(model['contexts']), ALPHABET), dtype=np.float64)
    for i, context in enumerate(model['contexts']):
        counts = np.array(context['counts'], dtype=np.float64)
        qg[i] = (counts+BACKOFF*q1[context['word'][-1]])/(counts.sum()+BACKOFF)
    goto, _, _, best = dense_recognizer(model['recognizer'])
    return q0, q1, qg, goto, best


def compile_ablation(model):
    """Derived QA tables; the retained learner/model is unchanged."""
    validate_model(model)
    transition = np.array(model['transitions'], dtype=np.float64)
    q1 = (transition+ALPHA)/(transition.sum(axis=1)[:, None]+ALPHABET*ALPHA)
    qa = np.empty((len(model['contexts']), ALPHABET), dtype=np.float64)
    for i, context in enumerate(model['contexts']):
        counts = np.array(context['counts'], dtype=np.float64)
        row = transition[context['word'][-1]]
        mass, total = counts.sum(), row.sum()
        if mass < 4 or total < mass or np.any(counts > row):
            raise ValueError('Context counts cannot be a subset of the first-order row')
        qa[i] = (mass*(row/total)+BACKOFF*q1[context['word'][-1]])/(mass+BACKOFF)
    return qa


@njit(cache=True)
def _losses(sequence, q0, q1, qg, goto, best, qa=None):
    losses = np.empty((len(sequence), 3 if qa is None else 4), dtype=np.float64)
    state = 0
    for i in range(len(sequence)):
        a = sequence[i]
        base = q0[a] if i == 0 else q1[sequence[i-1], a]
        index = best[state]
        extended = qg[index, a] if index >= 0 else base
        losses[i, 0] = -math.log2(q0[a])
        losses[i, 1] = -math.log2(base)
        losses[i, 2] = -math.log2(extended)
        if qa is not None:
            ablated = qa[index, a] if index >= 0 else base
            losses[i, 3] = -math.log2(ablated)
        state = goto[state, a]
    return losses


def loss_trace(sequence, compiled, qa=None):
    return _losses(tokens(sequence), *compiled, qa)


def score(sequence, compiled, q, qa=None):
    if q not in QS:
        raise ValueError('Undeclared package size')
    sequence = tokens(sequence)
    positions = np.arange(q, len(sequence)//q*q, q, dtype=np.int64)
    positions = positions[positions >= WARMUP]
    if not len(positions):
        result = dict(status='no-scored-boundaries', n=0, losses=None, loss_sums=None, gain=None,
                      tail_tokens=len(sequence) % q)
    else:
        losses = loss_trace(sequence, compiled, qa)[positions]
        means = losses.mean(axis=0).tolist()
        result = dict(status='scored', n=len(positions), losses=means, loss_sums=losses.sum(axis=0).tolist(),
                      gain=means[1]-means[2], tail_tokens=len(sequence) % q)
    if qa is not None:
        means = result['losses']
        result.update(smoothing_gain=means[1]-means[3] if means else None,
                      context_gain=means[3]-means[2] if means else None)
    return result


def arrange(sequence, q, namespace, seed):
    if q not in QS or not 1 <= seed <= 31:
        raise ValueError('Undeclared reference size/seed')
    sequence = tokens(sequence)
    count = len(sequence)//q
    order = list(range(count))
    material = canonical(['B6-package-slots-v1', namespace, q, seed])
    rng = random.Random(int.from_bytes(hashlib.sha256(material).digest(), 'big'))
    for first in range(0, count, 64):
        for i in range(min(first+64, count)-1, first, -1):
            j = rng.randrange(first, i+1)
            order[i], order[j] = order[j], order[i]
    if not count:
        return sequence.copy()
    out = sequence.copy()
    out[:count*q] = sequence[:count*q].reshape(count, q)[order].reshape(-1)
    return out


def reference(sequence, compiled, q, namespace, seeds=range(1, 32), qa=None):
    sequence = tokens(sequence)
    original = score(sequence, compiled, q, qa)
    words = [tuple(sequence[i:i+q]) for i in range(0, len(sequence)-q+1, q)]
    movable = any(len(set(words[i:i+64])) > 1 for i in range(0, len(words), 64))
    rows, distinct = [], set()
    for seed in seeds:
        changed = arrange(sequence, q, namespace, seed)
        distinct.add(changed.tobytes())
        rows.append(dict(seed=seed, **score(changed, compiled, q, qa)))
    gains = sorted(r['gain'] for r in rows if r['gain'] is not None)
    result = dict(original=original, movable=movable, distinct_arrangements=len(distinct),
                  reference_gain_min=min(gains) if gains else None,
                  reference_gain_median=float(np.median(gains)) if gains else None,
                  reference_gain_max=max(gains) if gains else None, arrangements=rows)
    if qa is not None:
        for name in ('smoothing_gain', 'context_gain'):
            values = [r[name] for r in rows if r[name] is not None]
            for suffix, fn in (('min', min), ('median', np.median), ('max', max)):
                result[f'reference_{name}_{suffix}'] = float(fn(values)) if values else None
    return result
