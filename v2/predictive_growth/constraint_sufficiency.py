"""B6fm retrospective sufficiency tiers; exact arithmetic, sound incomplete closure."""
import itertools
import math
import re
from collections import Counter


def slots(cert):
    return [dict(start=m.start(), stop=m.end(), observed=m[0],
                 origins=cert['root'][m.start():m.end()])
            for m in re.finditer('[01]+', cert['source'])]


def supports(rows, domains):
    allowed = {}
    for row, domain in zip(rows, domains):
        for j, origin in enumerate(row['origins']):
            allowed[origin] = allowed.get(origin, {0, 1}) & {int(w[j]) for w in domain}
    assert all(allowed.values())
    return allowed


def coherent(origins, word):
    assignment = {}
    for origin, bit in zip(origins, word):
        if origin in assignment and assignment[origin] != bit:
            return False
        assignment[origin] = bit
    return True


def propagate(cert, total, guard=lambda: None):
    rows = slots(cert)
    vocabulary = sorted({r['observed'] for r in rows})
    domains = [sorted(w for w in vocabulary if len(w) == len(r['observed'])
                      and coherent(r['origins'], w)) for r in rows]
    initial = [list(d) for d in domains]
    weights = Counter(o for r in rows for o in r['origins'])
    target = cert['source'].count('1')
    actions = []

    def remove(index, words, rule, **extra):
        if words:
            domains[index] = [w for w in domains[index] if w not in words]
            assert rows[index]['observed'] in domains[index]
            actions.append(dict(slot=index, removed=sorted(words), rule=rule, **extra))

    rounds = 0
    while True:
        guard(); rounds += 1; before = len(actions)
        allowed = supports(rows, domains)
        for i, (row, domain) in enumerate(zip(rows, domains)):
            remove(i, [w for w in domain if any(int(b) not in allowed[o]
                                              for o, b in zip(row['origins'], w))], 'copy')
        if total:
            for origin in sorted(weights):
                guard()
                allowed = supports(rows, domains)
                for bit in sorted(allowed[origin]):
                    low = weights[origin]*bit + sum(weights[o]*min(v) for o, v in allowed.items() if o != origin)
                    high = weights[origin]*bit + sum(weights[o]*max(v) for o, v in allowed.items() if o != origin)
                    if low <= target <= high:
                        continue
                    for i, (row, domain) in enumerate(zip(rows, domains)):
                        remove(i, [w for w in domain if any(o == origin and int(b) == bit
                                                           for o, b in zip(row['origins'], w))],
                               'total', origin=origin, bit=bit)
        if before == len(actions):
            break
        assert rounds <= sum(map(len, initial)) + 2
    allowed = supports(rows, domains)
    return dict(model='VKT' if total else 'VK', target_ones=target if total else None,
                initial_domains=initial, final_domains=domains, actions=actions, rounds=rounds,
                origin_domains=[dict(origin=o, weight=weights[o], bits=sorted(v)) for o, v in sorted(allowed.items())],
                status='singleton' if all(len(d) == 1 for d in domains) else 'incomplete')


def complete(cert, proof, guard=lambda: None, cap=16):
    rows = slots(cert); origins = proof['origin_domains']
    free = [r['origin'] for r in origins if len(r['bits']) == 2]
    fixed = {r['origin']: r['bits'][0] for r in origins if len(r['bits']) == 1}
    if proof['status'] == 'singleton':
        return dict(status='unique-by-propagation', free_origins=len(free), tested=0,
                    compatible_words=1, witnesses=[cert['source']])
    if len(free) > cap:
        return dict(status='unresolved-cap', free_origins=len(free), tested=0,
                    compatible_words=None, witnesses=[])
    count = 0; witnesses = []; tested = 0
    for values in itertools.product((0, 1), repeat=len(free)):
        if tested % 128 == 0: guard()
        tested += 1; assignment = dict(fixed)
        assignment.update(zip(free, values))
        if proof['model'] == 'VKT' and sum(r['weight']*assignment[r['origin']] for r in origins) != proof['target_ones']:
            continue
        words = [''.join(str(assignment[o]) for o in r['origins']) for r in rows]
        if any(w not in d for w, d in zip(words, proof['final_domains'])):
            continue
        word = ''.join(str(assignment[t]) if type(t) is int else t for t in cert['root'])
        count += 1
        if len(witnesses) < 2: witnesses.append(word)
    assert count >= 1
    return dict(status='unique-by-enumeration' if count == 1 else 'nonunique-exact',
                free_origins=len(free), tested=tested, compatible_words=count, witnesses=witnesses)


def analyse(cert, guard=lambda: None):
    rows = slots(cert); counts = Counter(r['observed'] for r in rows)
    lengths = Counter(len(r['observed']) for r in rows)
    v_count = math.prod(sum(len(w) == len(r['observed']) for w in counts) for r in rows)
    m_count = 1
    for length, n in lengths.items():
        numerator = math.factorial(n)
        denominator = math.prod(math.factorial(c) for w, c in counts.items() if len(w) == length)
        m_count *= numerator // denominator
    models = []
    for total in (False, True):
        proof = propagate(cert, total, guard)
        models.append(dict(proof=proof, outcome=complete(cert, proof, guard)))
    return dict(runs=len(rows), V_words=v_count, VM_words=m_count, models=models)
