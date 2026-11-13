"""B6b exact observed-history counts and byte-bounded finite-memory predictors."""
import math

import numpy as np
from numba import njit

from . import dependency_grammar as grammar


ORDERS = (1, 2, 3, 4, 8, 16, 32)
MODELS = tuple('F'+str(k) for k in ORDERS)+('S32',)
FIELDS = ('schema_version', 'alphabet', 'alpha', 'backoff', 'max_expansion',
          'warmup', 'unigram', 'transitions', 'contexts', 'recognizer')


@njit(cache=True)
def _base_counts(a):
    uni = np.zeros(72, np.int64)
    transition = np.zeros((72, 72), np.int64)
    for i in range(len(a)):
        uni[a[i]] += 1
        if i:
            transition[a[i-1], a[i]] += 1
    return uni, transition


@njit(cache=True)
def _group(records, counts, k):
    starts = np.empty(len(records)+1, np.int64)
    mass = np.empty(len(records), np.int64)
    used, i = 0, 0
    while i < len(records):
        starts[used] = i
        total, j = counts[i], i+1
        while j < len(records):
            same = True
            for c in range(k):
                if records[j, c] != records[i, c]:
                    same = False
                    break
            if not same:
                break
            total += counts[j]
            j += 1
        mass[used] = total
        used += 1
        i = j
    starts[used] = len(records)
    return starts[:used+1], mass[:used]


def candidates(sequence, lengths=range(2, 33), guard=lambda: None):
    """Sparse following counts; exact byte keys, no 72**k table or hash equality."""
    a = grammar.tokens(sequence).astype(np.uint8)
    result = []
    for k in lengths:
        guard()
        if not 2 <= k <= 32:
            raise ValueError('Candidate order outside 2..32')
        if len(a) <= k:
            continue
        windows = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(a, k+1))
        keys, counts = np.unique(windows.view('V'+str(k+1)).ravel(), return_counts=True)
        records = keys.view(np.uint8).reshape(-1, k+1)
        starts, masses = _group(records, counts.astype(np.int64), k)
        for group in np.flatnonzero(masses >= 4):
            lo, hi = int(starts[group]), int(starts[group+1])
            result.append(dict(word=records[lo, :k].tolist(), mass=int(masses[group]),
                following=[[int(records[j, k]), int(counts[j])] for j in range(lo, hi)]))
    return result


def base(sequence):
    a = grammar.tokens(sequence)
    uni, transitions = _base_counts(a)
    return dict(schema_version=1, alphabet=72, alpha=.5, backoff=8.,
        max_expansion=128, warmup=128, unigram=uni.tolist(),
        transitions=transitions.tolist(), contexts=[], recognizer=grammar.recognizer([]))


def export_grammar(model):
    grammar.validate_model(model)
    state = {k: model[k] for k in FIELDS}
    validate(state)
    return state


def validate(state):
    fixed = dict(schema_version=1, alphabet=72, alpha=.5, backoff=8.,
                 max_expansion=128, warmup=128)
    if set(state) != set(FIELDS) or any(state[k] != v for k, v in fixed.items()):
        raise ValueError('Prediction-state schema/parameters differ')
    words = []
    for row in state['contexts']:
        w = row['word']
        if (set(row) != {'word', 'counts'} or not 2 <= len(w) <= 128
                or any(type(a) is not int or not 0 <= a < 72 for a in w)):
            raise ValueError('Invalid exact context')
        words.append(bytes(w))
    tables = [state['unigram'], *state['transitions'], *[r['counts'] for r in state['contexts']]]
    if (len(state['transitions']) != 72 or len(set(words)) != len(words)
            or any(len(r) != 72 or any(type(n) is not int or n < 0 for n in r) for r in tables)
            or state['recognizer'] != grammar.recognizer(words)):
        raise ValueError('Prediction counts/recognizer differ')
    return state


class _TrieBound:
    """Lower bound on serialized trie cost; every integer needs at least one byte."""
    def __init__(self):
        self.ids, self.degrees = {b'': 0}, [0]
        self.node_bytes = len(grammar.canonical(dict(best=0, edges=[], fail=0, terminal=0)))-1
        self.edges_bytes = 0

    def trial(self, word):
        added, edges, degrees = {}, [], {}
        for i, symbol in enumerate(word):
            prefix, child = word[:i], word[:i+1]
            if child in self.ids or child in added:
                continue
            parent = self.ids[prefix] if prefix in self.ids else added[prefix]
            index = len(self.ids)+len(added)
            added[child] = index
            degree = degrees.get(parent, self.degrees[parent] if parent < len(self.degrees) else 0)
            edges.append(len(grammar.canonical([symbol, index]))-1+int(degree > 0))
            degrees[parent] = degree+1
        nodes = len(self.ids)+len(added)
        lower = 2+nodes*self.node_bytes+nodes-1+self.edges_bytes+sum(edges)
        return lower, (added, degrees, sum(edges))

    def accept(self, update):
        added, degrees, extra = update
        self.ids.update(added)
        self.degrees.extend([0]*len(added))
        for parent, degree in degrees.items():
            self.degrees[parent] = degree
        self.edges_bytes += extra


def fit(sequence, pool, name, budget, guard=lambda: None):
    if name not in MODELS or budget not in grammar.BUDGETS:
        raise ValueError('Undeclared family/budget')
    state = base(sequence)
    if len(grammar.canonical(state)) > budget:
        raise RuntimeError('Baseline exceeds retained-state budget')
    if name == 'F1':
        return state, []
    k = 32 if name == 'S32' else int(name[1:])
    selected = [i for i, c in enumerate(pool) if name == 'S32' or len(c['word']) == k]
    selected.sort(key=lambda i: (-pool[i]['mass']*(len(pool[i]['word'])-1 if name == 'S32' else 1),
                                -len(pool[i]['word']) if name == 'S32' else 0, pool[i]['word']))
    bare = dict(state, recognizer=[])
    body_size, context_count = len(grammar.canonical(bare)), 0
    trie, ledger = _TrieBound(), []
    for serial, i in enumerate(selected):
        if serial % 64 == 0:
            guard()
        c = pool[i]
        counts = [0]*72
        for a, count in c['following']:
            counts[a] = count
        entry = dict(word=c['word'], counts=counts)
        entry_bytes = len(grammar.canonical(entry))-1+int(context_count > 0)
        minimum, update = trie.trial(bytes(c['word']))
        lower = body_size+entry_bytes+minimum-2
        actual, accepted = None, False
        if lower <= budget:
            rows = state['contexts']+[entry]
            trial = dict(state, contexts=rows, recognizer=grammar.recognizer([r['word'] for r in rows]))
            actual = len(grammar.canonical(trial))
            if lower > actual:
                raise AssertionError('Trie cost bound is not conservative')
            if actual <= budget:
                state, accepted = trial, True
                body_size += entry_bytes
                context_count += 1
                trie.accept(update)
        ledger.append(dict(candidate=i, retained=accepted, minimum_bytes=lower, trial_bytes=actual))
    validate(state)
    return state, ledger


def compile_state(state):
    validate(state)
    uni = np.asarray(state['unigram'], np.float64)
    transition = np.asarray(state['transitions'], np.float64)
    q0 = (uni+.5)/(uni.sum()+36)
    q1 = (transition+.5)/(transition.sum(axis=1)[:, None]+36)
    qg = np.empty((len(state['contexts']), 72), np.float64)
    for i, c in enumerate(state['contexts']):
        counts = np.asarray(c['counts'], np.float64)
        qg[i] = (counts+8*q1[c['word'][-1]])/(counts.sum()+8)
    goto, _, _, best = grammar.dense_recognizer(state['recognizer'])
    return q0, q1, qg, goto, best


@njit(cache=True)
def _trace(a, q0, q1, qg, goto, best, lengths):
    losses = np.empty(len(a), np.float64)
    used = np.zeros(len(a), np.int16)
    state = 0
    for i in range(len(a)):
        cid = best[state]
        p = q0[a[i]] if i == 0 else q1[a[i-1], a[i]]
        if cid >= 0:
            p = qg[cid, a[i]]
            used[i] = lengths[cid]
        losses[i] = -math.log2(p)
        state = goto[state, a[i]]
    return losses, used


def trace(state, sequence):
    a = grammar.tokens(sequence)
    compiled = compile_state(state)
    lengths = np.asarray([len(c['word']) for c in state['contexts']], np.int16)
    return _trace(a, *compiled, lengths)


def frozen_trace(state, sequence):
    """Reproduce all four old channels from the prediction-relevant MG state."""
    compiled = compile_state(state)
    table = np.asarray(state['transitions'], np.float64)
    qa = np.empty((len(state['contexts']), 72), np.float64)
    for i, c in enumerate(state['contexts']):
        mass, last = sum(c['counts']), c['word'][-1]
        row = table[last]
        if mass < 4 or row.sum() < mass or np.any(np.asarray(c['counts']) > row):
            raise ValueError('Context is not a subset of its first-order row')
        qa[i] = (mass*(row/row.sum())+8*compiled[1][last])/(mass+8)
    return grammar._losses(grammar.tokens(sequence), *compiled, qa)


def literal_trace(state, sequence):
    """Slow independent suffix and probability oracle for the new state format."""
    words = {tuple(c['word']): c['counts'] for c in state['contexts']}
    uni, table = state['unigram'], state['transitions']
    out, lengths = [], []
    for i, a in enumerate(sequence):
        p = (uni[a]+.5)/(sum(uni)+36) if not i else (table[sequence[i-1]][a]+.5)/(sum(table[sequence[i-1]])+36)
        hit = ()
        for n in range(2, min(i, 128)+1):
            w = tuple(sequence[i-n:i])
            if w in words:
                hit = w
        if hit:
            counts = words[hit]
            p = (counts[a]+8*p)/(sum(counts)+8)
        out.append(-math.log2(p))
        lengths.append(len(hit))
    return np.asarray(out), np.asarray(lengths, np.int16)


def positions(n, q):
    if q not in grammar.QS:
        raise ValueError('Undeclared q')
    return np.arange(128, n//q*q, q, dtype=np.int64)
