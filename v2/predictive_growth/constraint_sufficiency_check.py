"""B6fm internal checker: replay necessary deletions and independent finite census."""
from collections import Counter, defaultdict
from math import factorial, prod


def need(condition, message):
    if not condition:
        raise AssertionError('B6fm checker: '+message)


def structure(cert):
    source, root = cert['source'], cert['root']
    need(len(source) == len(root), 'source/root length')
    rows, start = [], None
    for index, char in enumerate(source+'('):
        if char in '01':
            need(type(root[index]) is int, 'bit origin')
            if start is None:
                start = index
        else:
            if index < len(source):
                need(char in '()' and root[index] == char, 'fixed mask')
            if start is not None:
                rows.append((start, index))
                start = None
    observed = [source[a:b] for a, b in rows]
    vocab = defaultdict(set)
    for word in observed:
        vocab[len(word)].add(word)
    maps, weights, observed_bits = [], Counter(), {}
    for (a, b), original in zip(rows, observed):
        options = {}
        for offset, bit in enumerate(original, a):
            origin = root[offset]
            need(origin not in observed_bits or observed_bits[origin] == int(bit), 'observed copy membership')
            observed_bits[origin] = int(bit)
            weights[origin] += 1
        for word in vocab[b-a]:
            assignment = {}
            for origin, bit in zip(root[a:b], word):
                if origin in assignment and assignment[origin] != int(bit):
                    break
                assignment[origin] = int(bit)
            else:
                options[word] = assignment
        maps.append(options)
    return rows, observed, vocab, maps, weights


def verify(cert, result, guard=lambda: None):
    rows, observed, vocab, maps, weights = structure(cert)
    counts = Counter(observed)
    expected_v = prod(len(vocab[b-a]) for a, b in rows)
    expected_m = prod(factorial(sum(c for w, c in counts.items() if len(w) == length))
                      // prod(factorial(c) for w, c in counts.items() if len(w) == length)
                      for length in vocab)
    need(result['runs'] == len(rows) and result['V_words'] == expected_v
         and result['VM_words'] == expected_m, 'unrestricted vocabulary/inventory counts')
    need(len(result['models']) == 2, 'fixed two models')
    summaries = []
    for expected_model, record in zip(('VK', 'VKT'), result['models']):
        guard()
        proof, outcome = record['proof'], record['outcome']
        need(proof['model'] == expected_model, 'tier identity')
        target = cert['source'].count('1')
        need(proof['target_ones'] == (target if expected_model == 'VKT' else None), 'target ones')
        domains = [set(options) for options in maps]
        need(proof['initial_domains'] == [sorted(d) for d in domains], 'full initial donor domains')

        def supports():
            allowed = {o: {0, 1} for o in weights}
            for index, domain in enumerate(domains):
                need(domain and observed[index] in domain, 'observed member preserved')
                for origin in maps[index][observed[index]]:
                    allowed[origin].intersection_update(maps[index][word][origin] for word in domain)
            need(all(allowed.values()), 'nonempty origin supports')
            return allowed

        supports()
        for action in proof['actions']:
            guard()
            slot, removed = action['slot'], action['removed']
            need(type(slot) is int and 0 <= slot < len(rows), 'deletion slot')
            need(removed and removed == sorted(set(removed)) and set(removed) <= domains[slot], 'deletion list')
            allowed = supports()
            if action['rule'] == 'copy':
                need(set(action) == {'slot', 'removed', 'rule'}, 'copy schema')
                need(all(any(bit not in allowed[origin] for origin, bit in maps[slot][word].items())
                         for word in removed), 'copy deletion justification')
            else:
                need(action['rule'] == 'total' and expected_model == 'VKT', 'permitted total rule')
                need(set(action) == {'slot', 'removed', 'rule', 'origin', 'bit'}, 'total schema')
                origin, bit = action['origin'], action['bit']
                need(type(origin) is int and origin in weights and type(bit) is int and bit in (0, 1), 'total assignment')
                minimum = sum(weights[o]*(bit if o == origin else min(allowed[o])) for o in weights)
                maximum = sum(weights[o]*(bit if o == origin else max(allowed[o])) for o in weights)
                need(target < minimum or target > maximum, 'total interval contradiction')
                need(all(maps[slot][word].get(origin) == bit for word in removed), 'total removed matching bit')
            domains[slot].difference_update(removed)
            supports()
        allowed = supports()
        need(proof['final_domains'] == [sorted(d) for d in domains], 'final transcript')
        need(proof['origin_domains'] == [dict(origin=o, weight=weights[o], bits=sorted(allowed[o]))
                                        for o in sorted(weights)], 'final weighted supports')
        need(type(proof['rounds']) is int and 1 <= proof['rounds'] <= sum(map(len, proof['initial_domains']))+2,
             'round bound')
        singleton = all(len(d) == 1 for d in domains)
        need(proof['status'] == ('singleton' if singleton else 'incomplete'), 'closure conclusion')
        free = [o for o in sorted(weights) if len(allowed[o]) > 1]
        fixed = {o: next(iter(bits)) for o, bits in allowed.items() if len(bits) == 1}
        if singleton:
            need(not free and all(next(iter(d)) == original for d, original in zip(domains, observed)), 'singleton known member')
            expected = dict(status='unique-by-propagation', free_origins=0, tested=0,
                            compatible_words=1, witnesses=[cert['source']])
        elif len(free) > 16:
            expected = dict(status='unresolved-cap', free_origins=len(free), tested=0,
                            compatible_words=None, witnesses=[])
        else:
            count, witnesses = 0, []
            for number in range(1 << len(free)):
                if number % 128 == 0:
                    guard()
                values = fixed.copy()
                values.update((origin, (number >> (len(free)-1-index)) & 1)
                              for index, origin in enumerate(free))
                if expected_model == 'VKT' and sum(weights[o]*values[o] for o in weights) != target:
                    continue
                # Check original vocabulary, not just producer-reduced domains.
                words = [''.join(str(values[o]) for o in cert['root'][a:b]) for a, b in rows]
                if any(word not in vocab[b-a] for word, (a, b) in zip(words, rows)):
                    continue
                need(all(word in domain for word, domain in zip(words, domains)), 'proof discarded a valid completion')
                count += 1
                if len(witnesses) < 2:
                    witnesses.append(''.join(str(values[t]) if type(t) is int else t for t in cert['root']))
            need(count >= 1, 'known member in finite census')
            expected = dict(status='unique-by-enumeration' if count == 1 else 'nonunique-exact',
                            free_origins=len(free), tested=1 << len(free), compatible_words=count, witnesses=witnesses)
        need(outcome == expected, 'complete outcome and witnesses')
        summaries.append(dict(model=expected_model, status=expected['status'], actions=len(proof['actions']),
                              compatible_words=expected['compatible_words']))
    return dict(status='passed', runs=len(rows), models=summaries)


def fixture_checks(producer, guard=lambda: None):
    """Synthetic oracle and corruption fixtures; no saved HSI inputs."""
    from copy import deepcopy
    from random import Random

    def cert(source, origins):
        stream = iter(origins)
        return dict(source=source, root=[next(stream) if char in '01' else char for char in source])

    fixtures = [
        cert('(0)(1)', [0, 1]),
        cert('(00)(01)', [0, 0, 1, 2]),
        cert('(0)(0)(1)', [0, 0, 1]),
        cert('(00)(11)', [0, 0, 1, 1]),
        cert('(0)'*16+'(1)', list(range(17))),
        cert('(0)(0)(1)(1)(0)', [0, 0, 1, 1, 2]),
    ]
    results = []
    for example in fixtures:
        guard()
        result = producer.analyse(example, guard)
        verify(example, result, guard)
        results.append(result)
    need(results[0]['models'][0]['outcome']['compatible_words'] == 4, 'independent binary donors')
    need(results[0]['models'][1]['outcome']['compatible_words'] == 2, 'total permits swap')
    need(results[1]['models'][0]['outcome']['compatible_words'] == 2, 'internal repeated origin')
    need(results[2]['models'][1]['outcome']['compatible_words'] == 1, 'occurrence weights distinguish origins')
    need(results[3]['models'][1]['outcome']['compatible_words'] == 2, 'weighted total remains nonunique')
    need(all(m['outcome']['status'] == 'unresolved-cap' for m in results[4]['models']), 'cap is unresolved')
    gap_proof = results[5]['models'][1]['proof']
    need(gap_proof['status'] == 'incomplete' and gap_proof['origin_domains'][2]['bits'] == [0, 1]
         and results[5]['models'][1]['outcome']['compatible_words'] == 2,
         'interval feasibility does not imply weighted feasibility')

    corruptions = []
    bad = deepcopy(results[0]); bad['models'][0]['proof']['actions'] = [dict(rule='copy', slot=0, removed=['1'])]
    corruptions.append((fixtures[0], bad))
    bad = deepcopy(results[0]); bad['models'][1]['proof']['target_ones'] = 0
    corruptions.append((fixtures[0], bad))
    bad = deepcopy(results[0]); bad['models'][0]['outcome']['witnesses'] = ['(0)(0)', '(0)(0)']
    corruptions.append((fixtures[0], bad))
    bad = deepcopy(results[2]); bad['models'][1]['proof']['origin_domains'][0]['weight'] = 1
    corruptions.append((fixtures[2], bad))
    bad = deepcopy(results[4]); bad['models'][0]['outcome']['status'] = 'nonunique-exact'
    corruptions.append((fixtures[4], bad))
    bad = deepcopy(results[0]); bad['models'][1]['proof']['actions'] = [dict(rule='total', slot=0, removed=['1'], origin=0, bit=1)]
    corruptions.append((fixtures[0], bad))
    for example, bad in corruptions:
        try:
            verify(example, bad, guard)
        except AssertionError:
            pass
        else:
            raise AssertionError('B6fm checker accepted synthetic corruption')
    random = Random(20261113)
    for trial in range(48):
        guard()
        assignments = {i: random.randrange(2) for i in range(5)}
        origin_runs = [[random.randrange(5) for _ in range(random.randrange(1, 5))]
                       for _ in range(random.randrange(1, 6))]
        source = ''.join('('+''.join(str(assignments[o]) for o in run)+')' for run in origin_runs)
        example = cert(source, [o for run in origin_runs for o in run])
        result = producer.analyse(example, guard)
        verify(example, result, guard)
        # Tiny full cube starts before any deletion and uses direct strings only.
        origins = sorted({o for run in origin_runs for o in run})
        donor_words = {''.join(str(assignments[o]) for o in run) for run in origin_runs}
        cube_counts = [0, 0]
        for number in range(1 << len(origins)):
            values = {origin: (number >> index) & 1 for index, origin in enumerate(origins)}
            words = [''.join(str(values[o]) for o in run) for run in origin_runs]
            if all(word in donor_words for word in words):
                cube_counts[0] += 1
                cube_counts[1] += sum(word.count('1') for word in words) == source.count('1')
        need([m['outcome']['compatible_words'] for m in result['models']] == cube_counts,
             'seeded full cube disagreement at trial '+str(trial))
    return dict(status='passed', valid_fixtures=len(fixtures), rejected_corruptions=len(corruptions),
                seeded_full_cube_cases=48, seed=20261113)
