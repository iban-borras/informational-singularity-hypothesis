"""B6fk internal independent reconstruction and necessary-constraint verifier."""
from collections import Counter, defaultdict
from math import factorial, prod

from .copy_inventory_check import _pass, _render
from .post_h_inventory_check import _slots, _inventory, _certificate, _relaxed
from .hybrid_closure_check import _replay


def need(condition, message):
    if not condition:
        raise AssertionError('B6fk checker: '+message)


def reconstruct(n, guard=lambda: None):
    need(type(n) is int and 1 <= n <= 6, 'bounded frame depth')
    nodes, frames, stages, snapshots, roots = [], [], [], [[]], []

    def birth(label, value):
        index = len(nodes)
        nodes.append(dict(op='birth', label=label, value=value))
        roots.append(index)
        return index

    for depth in range(1, n+1):
        guard()
        base = snapshots[-1]+[birth(f'n{depth}:base', 0)]
        frame = ['(']+base+[')', birth(f'n{depth}:suffix', 1)]
        frames.append(frame)
        if depth == n:
            break
        projected, current = [], frame
        while True:
            projected.append(current)
            following = _pass(current, nodes, guard)
            if following == current:
                break
            current = following
        stages.append(projected)
        snapshots.append(base+[token for stage in projected for token in stage]
                         +[birth(f'n{depth}:terminal', 0)])
    root = frames[-1]
    positions = defaultdict(list)
    for position, token in enumerate(root):
        if type(token) is int:
            positions[token].append(position)
    return dict(nodes=nodes, frames=frames, stages=stages, snapshots=snapshots,
                roots=roots, root=root,
                source=''.join(str(nodes[t]['value']) if type(t) is int else t for t in root),
                copy_classes=[dict(origin=i, positions=positions[i]) for i in sorted(positions)])


def reconstruct_post(n, source, trace, guard=lambda: None):
    parent = reconstruct(n, guard)
    need(parent['source'] == source, 'saved source identity')
    blocks, chunks, kept, raw = _replay(source, trace['geometry'], guard)
    need(blocks == trace['blocks'] and chunks == trace['chunks'], 'saved H replay')
    retained, raw_tokens = [], []
    for chunk in chunks:
        for local, token in enumerate(chunk['tokens']):
            position = len(raw_tokens)
            raw_tokens.append(dict(raw_position=position, local=local, **token))
            if local >= chunk['drop']:
                retained.append(position)
    trim = dict(raw_tokens=raw_tokens, retained_raw_positions=retained,
                deleted_raw_positions=sorted(set(range(len(raw_tokens)))-set(retained)))
    return _certificate(parent, trace, trim, guard)


def cost(cert):
    counts = defaultdict(Counter)
    for start, stop in _slots(cert['source']):
        counts[stop-start][cert['source'][start:stop]] += 1
    total = prod(factorial(sum(group.values())) // prod(factorial(v) for v in group.values())
                 for group in counts.values())
    maximum = max((sum(group.values()) for group in counts.values()), default=0)
    return dict(total=total, maximum=maximum, births=len(cert['roots']))


def support_domains(cert, guard=lambda: None):
    """Arc/cardinality closure; uses per-slot origin maps, no producer helpers."""
    source, root = cert['source'], cert['root']
    slots = _slots(source)
    observed = [source[a:b] for a, b in slots]
    target = Counter(observed)
    donors = defaultdict(set)
    for word in observed:
        donors[len(word)].add(word)
    domains = [set(donors[b-a]) for a, b in slots]
    initial = [sorted(domain) for domain in domains]
    mappings = []
    for (start, stop), domain in zip(slots, domains):
        options = {}
        for word in domain:
            assignment = {}
            for origin, bit in zip(root[start:stop], word):
                need(type(origin) is int, 'bit slot with missing origin')
                if origin in assignment and assignment[origin] != bit:
                    break
                assignment[origin] = bit
            else:
                options[word] = assignment
        mappings.append(options)
    limit = sum(map(len, domains))+2*len(cert['copy_classes'])+1
    for iteration in range(limit):
        guard()
        before = [set(domain) for domain in domains]
        allowed = {row['origin']: set('01') for row in cert['copy_classes']}
        for index, domain in enumerate(domains):
            domain.intersection_update(mappings[index])
            need(domain and observed[index] in domain, 'internal copy removed observed word')
            for origin in mappings[index][observed[index]]:
                allowed[origin].intersection_update(mappings[index][word][origin] for word in domain)
        for index, domain in enumerate(domains):
            domain.intersection_update(word for word in list(domain)
                                       if all(bit in allowed[origin]
                                              for origin, bit in mappings[index][word].items()))
        for word, count in sorted(target.items()):
            possible = [i for i, domain in enumerate(domains) if word in domain]
            forced = [i for i in possible if len(domains[i]) == 1]
            need(len(forced) <= count <= len(possible), 'inconsistent inventory capacities')
            if len(forced) == count:
                for index in set(possible)-set(forced):
                    domains[index].remove(word)
            if len(possible) == count:
                for index in possible:
                    domains[index].intersection_update([word])
        for index, domain in enumerate(domains):
            need(domain and observed[index] in domain, 'propagation lost observed member')
        if domains == before:
            break
    else:
        raise AssertionError('B6fk checker: monotone closure bound')
    # Recompute final origin supports after the last cardinality reduction.
    allowed = {row['origin']: set('01') for row in cert['copy_classes']}
    for index, domain in enumerate(domains):
        for origin in mappings[index][observed[index]]:
            allowed[origin].intersection_update(mappings[index][word][origin] for word in domain)
    if all(len(domain) == 1 for domain in domains):
        need(Counter(next(iter(domain)) for domain in domains) == target, 'singleton inventory')
        need(all(len(values) == 1 for values in allowed.values()), 'singleton copy coherence')
    return dict(slots=slots, initial=initial, final=[sorted(domain) for domain in domains],
                allowed={origin: sorted(values) for origin, values in sorted(allowed.items())},
                singleton=all(len(domain) == 1 for domain in domains))


def verify_propagation(cert, proof, guard=lambda: None):
    source, root = cert['source'], cert['root']
    slots = [dict(start=a, stop=b, observed=source[a:b], origins=root[a:b])
             for a, b in _slots(source)]
    need(proof['slots'] == slots, 'proof run slots')
    target = Counter(slot['observed'] for slot in slots)
    need(proof['inventory'] == [dict(word=w, count=c) for w, c in sorted(target.items())],
         'proof exact literal inventory')
    mappings, domains = [], []
    for slot in slots:
        assignments = {}
        for word in target:
            if len(word) != slot['stop']-slot['start']:
                continue
            assignment = {}
            for origin, bit in zip(slot['origins'], word):
                need(type(origin) is int, 'run origin type')
                if origin in assignment and assignment[origin] != bit:
                    break
                assignment[origin] = bit
            else:
                assignments[word] = assignment
        mappings.append(assignments)
        domains.append(set(assignments))
    need(proof['initial_domains'] == [sorted(domain) for domain in domains], 'initial full donor domains')

    def intact():
        for slot, domain in zip(slots, domains):
            need(domain and slot['observed'] in domain, 'observed member removed')

    intact()
    for action in proof['actions']:
        guard()
        index = action['slot']
        need(type(index) is int and 0 <= index < len(domains), 'action slot')
        removed = action['removed']
        need(removed and removed == sorted(set(removed)) and set(removed) <= domains[index],
             'action removed-word list')
        rule = action['rule']
        if rule == 'copy':
            need(set(action) == {'rule', 'slot', 'removed'}, 'copy action schema')
            supports = {}
            for slot_index, domain in enumerate(domains):
                for origin in slots[slot_index]['origins']:
                    local = {mappings[slot_index][word][origin] for word in domain}
                    supports[origin] = supports.get(origin, set('01')) & local
            for word in removed:
                need(any(bit not in supports[origin]
                         for origin, bit in mappings[index][word].items()), 'unsound copy deletion')
        elif rule in ('saturated', 'required'):
            need(set(action) == {'rule', 'slot', 'removed', 'word'}, 'count action schema')
            word = action['word']
            need(word in target, 'unknown inventory word')
            possible = [i for i, domain in enumerate(domains) if word in domain]
            forced = [i for i in possible if domains[i] == {word}]
            need(len(forced) <= target[word] <= len(possible), 'invalid pre-action capacities')
            if rule == 'saturated':
                need(len(forced) == target[word] and domains[index] != {word}
                     and removed == [word], 'unsound saturation deletion')
            else:
                need(len(possible) == target[word] and word in domains[index]
                     and word not in removed, 'unsound required-word deletion')
        else:
            raise AssertionError('B6fk checker: unknown proof rule')
        domains[index].difference_update(removed)
        intact()
    need(proof['final_domains'] == [sorted(domain) for domain in domains], 'final domain transcript')
    need(type(proof['rounds']) is int and 1 <= proof['rounds'] <= sum(map(len, proof['initial_domains']))+2,
         'round metadata bound')
    singleton = all(len(domain) == 1 for domain in domains)
    need(proof['status'] == ('singleton' if singleton else 'incomplete'), 'proof conclusion')
    if singleton:
        assignment = {}
        words = [next(iter(domain)) for domain in domains]
        need(Counter(words) == target, 'singleton exact multiplicities')
        for index, word in enumerate(words):
            for origin, bit in mappings[index][word].items():
                need(origin not in assignment or assignment[origin] == bit, 'singleton direct-copy agreement')
                assignment[origin] = bit
        need(words == [slot['observed'] for slot in slots], 'singleton differs from known member')
    return dict(status='passed', actions=len(proof['actions']), slots=len(slots),
                conclusion=proof['status'], final_domain_sizes=list(map(len, domains)))


def fixture_checks():
    mobile = dict(source='(0)(1)', root=['(', 0, ')', '(', 1, ')'],
                  copy_classes=[dict(origin=0, positions=[1]), dict(origin=1, positions=[4])])
    proof = dict(slots=[dict(start=1, stop=2, observed='0', origins=[0]),
                       dict(start=4, stop=5, observed='1', origins=[1])],
                 inventory=[dict(word='0', count=1), dict(word='1', count=1)],
                 initial_domains=[['0', '1'], ['0', '1']], actions=[],
                 final_domains=[['0', '1'], ['0', '1']], rounds=1, status='incomplete')
    verify_propagation(mobile, proof)
    from copy import deepcopy
    for action in (dict(rule='copy', slot=0, removed=['1']),
                   dict(rule='saturated', slot=0, removed=['1'], word='1'),
                   dict(rule='required', slot=0, removed=['1'], word='0')):
        broken = deepcopy(proof)
        broken['actions'] = [action]
        broken['final_domains'][0] = ['0']
        try:
            verify_propagation(mobile, broken)
        except AssertionError:
            pass
        else:
            raise AssertionError('B6fk checker accepted unsupported synthetic deletion')
    repeated = dict(source='(00)(01)', root=['(', 0, 0, ')', '(', 1, 2, ')'],
                    copy_classes=[dict(origin=0, positions=[1, 2]), dict(origin=1, positions=[5]),
                                  dict(origin=2, positions=[6])])
    need(support_domains(repeated)['singleton'], 'internal copy plus capacity closure')
    need(not support_domains(mobile)['singleton'], 'mobile family not forced')
    return dict(status='passed', fixtures=6)
