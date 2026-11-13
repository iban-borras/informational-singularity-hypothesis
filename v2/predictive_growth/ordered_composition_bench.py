"""Fixed synthetic B5 cases. No filesystem access, HSI imports or source readers."""
from collections import Counter
from dataclasses import asdict
from itertools import product
import random

from . import operation_state_graph as graph
from . import ordered_composition as core
from . import ordered_composition_oracle as oracle


def verify_word(text, cuts, horizons=(1, 2, 3, 4), guard=lambda: None):
    t = core.Trace(guard=guard)
    original = t.from_text(text)
    coupled, literal = original, oracle.labelled(text)
    points = [0, *sorted(set(cuts)), len(text)]
    pieces = [t.sub(original, a, b) for a, b in zip(points, points[1:])]
    literals = [literal[a:b] for a, b in zip(points, points[1:])]
    for h in range(1, max(horizons)+1):
        coupled, literal = t.prune(coupled, h), oracle.prune(literal, h)
        pieces = [t.prune(p, h) for p in pieces]
        literals = [oracle.prune(p, h) for p in literals]
        if h not in horizons:
            continue
        actual, separate = t.units(coupled), t.units(t.join(pieces))
        if actual != literal or separate != [u for piece in literals for u in piece]:
            raise AssertionError(f'Literal ancestry mismatch: {text[:80]!r}, h={h}, cuts={cuts}')
        events = t.events(coupled, cuts)
        if events != oracle.events(text, h, cuts):
            raise AssertionError('Collapse forest/cross-cut event mismatch')
        if oracle.disagreement(actual, separate) != oracle.merge((e.start, e.stop) for e in events):
            raise AssertionError('Barrier footprint lemma failed')
        guard()
    return len(t.nodes)


def exhaustive(length, guard=lambda: None):
    words = cases = comparisons = peak = 0
    for letters in product('01()', repeat=length):
        text = ''.join(letters)
        t = core.Trace(guard=guard)
        source = t.from_text(text)
        coupled, literal = source, oracle.labelled(text)
        full, units = {}, {}
        for h in range(1, 5):
            coupled, literal = t.prune(coupled, h), oracle.prune(literal, h)
            full[h], units[h] = coupled, t.units(coupled)
            if units[h] != literal:
                raise AssertionError('Coupled explicit ancestry mismatch')
        initial = oracle.labelled(text)
        for mask in range(1 << max(0, length-1)):
            cuts = [i for i in range(1, length) if mask & (1 << (i-1))]
            points = [0, *cuts, length]
            parts = [t.sub(source, a, b) for a, b in zip(points, points[1:])]
            literals = [initial[a:b] for a, b in zip(points, points[1:])]
            for h in range(1, 5):
                parts = [t.prune(p, h) for p in parts]
                literals = [oracle.prune(p, h) for p in literals]
                separated = t.units(t.join(parts))
                if separated != [u for piece in literals for u in piece]:
                    raise AssertionError(f'Separated ancestry mismatch: {text}, mask={mask}, h={h}')
                events = t.events(full[h], cuts)
                if events != oracle.events(text, h, cuts):
                    raise AssertionError(f'Forest mismatch: {text}, mask={mask}, h={h}')
                if oracle.disagreement(units[h], separated) != oracle.merge((e.start, e.stop) for e in events):
                    raise AssertionError(f'Footprint mismatch: {text}, mask={mask}, h={h}')
                comparisons += 1
            cases += 1
        words += 1
        peak = max(peak, len(t.nodes))
        if words % 16 == 0:
            guard()
    return dict(words=words, partitions=cases, comparisons=comparisons, peak_trace_nodes=peak)


def targeted(guard=lambda: None):
    tree = '(01)'
    for _ in range(7):
        tree = '('+tree+tree+')'
    words = ['', '()', '(()1)', ')((01)', '(01)(11)', '((01)(11))',
             '('*40+'1'+')'*40, '('+'1'*8192+')', tree,
             '(01)(01)(01)', '01(10)()((1))', '((0101))((1010))']
    peak = 0
    for text in words:
        cuts = sorted({c for c in (1, len(text)//3, len(text)//2, len(text)-1) if 0 < c < len(text)})
        peak = max(peak, verify_word(text, cuts, (1, 2, 4, 8, 16, 32), guard))
    # Same content, alternative CONCAT associations and independent origins.
    text = '((01)(11))((01)(11))'
    expected = oracle.run(text, 4)
    for style in ('balanced', 'left', 'right'):
        t = core.Trace(guard=guard)
        atoms = [t.literal(c) for c in text]
        root = t.join(atoms)
        if style == 'left':
            root = 0
            for a in atoms:
                root = t.cat(root, a)
        if style == 'right':
            root = 0
            for a in reversed(atoms):
                root = t.cat(a, root)
        if t.units(t.advance(root, 4)) != expected:
            raise AssertionError('CONCAT shape changed ancestry')
    try:
        core.Trace(node_limit=2).from_text('(01)')
    except RuntimeError:
        pass
    else:
        raise AssertionError('Node resource failure did not stop')
    bad = graph.Graph()
    bad.root = bad.add(graph.RUN, (2, 1))
    try:
        core.Trace().from_graph(bad)
    except ValueError:
        pass
    else:
        raise AssertionError('Ambiguous count-only input was accepted')
    return dict(words=len(words), horizons=[1, 2, 4, 8, 16, 32],
                reassociations=3, peak_trace_nodes=peak, resource_and_opacity_stops=True)


def reference_means(guard=lambda: None):
    cases = permutations = 0
    for m in range(2, 9):
        label_sets = [[0]*m, [i % 2 for i in range(m)], list(range(m)), [i//2 for i in range(m)]]
        strata_sets = [None, list(range(m)), [i//max(1, m//2) for i in range(m)],
                       [i % 3 for i in range(m)]]
        for labels, strata in product(label_sets, strata_sets):
            exact, count = oracle.enumerated_pair_mean(labels, strata)
            mean = core.PairMean(labels, strata)
            for a, b in product(set(labels), repeat=2):
                if abs(mean.at(a, b)-float(exact.get((a, b), 0))) > 1e-12:
                    raise AssertionError('Analytic pair mean disagrees with instance enumeration')
            observed = Counter(zip(labels, labels[1:]))
            direct = 0.5*sum(abs(observed[p]/(m-1)-float(exact.get(p, 0)))
                             for p in set(exact) | set(observed))
            if abs(mean.score(labels)-direct) > 1e-12:
                raise AssertionError('Sparse TV disagrees with dense literal TV')
            for seed in (1, 7, 31):
                arranged = core.arrange(labels, 'reference-correctness', seed, strata)
                if Counter(arranged) != Counter(labels):
                    raise AssertionError('Reference inventory changed')
                if strata is not None:
                    for g in set(strata):
                        before = Counter(a for a, s in zip(labels, strata) if s == g)
                        after = Counter(a for a, s in zip(arranged, strata) if s == g)
                        if before != after:
                            raise AssertionError('Reference stratum changed')
            cases += 1
            permutations += count
            guard()
    return dict(cases=cases, enumerated_instance_arrangements=permutations, tolerance=1e-12)


def macro_arrangement(name):
    if name == 'grouped':
        return [i for i in range(8) for _ in range(8)]
    if name == 'cyclic':
        return list(range(8))*8
    if name != 'debruijn':
        raise ValueError('Unknown planted arrangement')
    # Lexicographic outgoing edges on the complete directed eight-symbol graph.
    used, stack, tour = [0]*8, [0], []
    while stack:
        v = stack[-1]
        if used[v] < 8:
            w = used[v]
            used[v] += 1
            stack.append(w)
        else:
            tour.append(stack.pop())
    return list(reversed(tour))[:-1]


def tile_types():
    result = {}
    for rank, run, value in product(range(1, 5), (8, 16), (0, 1)):
        key = core.token(core.Event(0, run+2*rank, 0, run, rank, value), 32)
        padding = '0'*((32-run)//2)
        result.setdefault(key, padding+'('*rank+str(value)*run+')'*rank+padding)
    return sorted(result.items())[:8]


def planted(q, arrangement, guard=lambda: None):
    order, types = macro_arrangement(arrangement), tile_types()
    text = ''.join(types[i][1]*q for i in order)
    t = core.Trace(guard=guard)
    root = t.from_text(text)
    cuts = [t.bit_cut(root, 16+32*j, 'right') for j in range(64*q)]
    out = t.advance(root, 4)
    events = t.events(out, cuts)
    tokens = [core.token(e, 32) for e in events]
    if tokens != [types[i][0] for i in order for _ in range(q)]:
        raise AssertionError('Planted dependency alphabet mismatch')
    if t.units(out) != oracle.run(text, 4):
        raise AssertionError('Planted literal output mismatch')
    package = core.packages(tokens, q)
    if package['labels'] != order or package['retained_types'] != 8:
        raise AssertionError('Higher-word dictionary mismatch')
    strata = [events[i*q].bit_start//(16*32) for i in range(64)]
    references = {name: core.reference_report(package, f'planted|{q}|{arrangement}|{name}', s)
                  for name, s in (('Rq', None), ('Rq-env', strata))}
    pairs = Counter(zip(order, order[1:]))
    return dict(q=q, arrangement=arrangement, original_chars=len(text),
                original_bits=32*64*q, original_ones=text.count('1'), events=len(events),
                event_inventory=sorted((list(k), v*q) for k, v in Counter(types[i][0] for i in order).items()),
                pairs=[[a, b, n] for (a, b), n in sorted(pairs.items())],
                package=package, references=references, trace_nodes=len(t.nodes))


def historical(guard=lambda: None):
    words = ['(010101)', '((01)(1))001(1111)01', '((((0101', '()1)(01)11',
             '(0)'*9, '(111111)'*5, '001101001011', '((01))'*6]
    geometries = [(31, 13, 2), (12, 7, 2), (7, 4, 1), (4, 3, 2)]
    cases = changes = trim_differences = duplicate_occurrences = reset_artifacts = 0
    for text, geometry in product(words, geometries):
        t = core.Trace(guard=guard)
        root = t.from_text(text)
        if core.dispatch(t, root, *geometry) != oracle.dispatch(text, *geometry):
            raise AssertionError('H dispatch differs from literal schedule')
        cuts = list(range(1, len(text), 3))
        for barriers in ([], cuts, [1]):
            coupled, separated, ledger = core.hybrid(t, root, geometry, barriers)
            if coupled != oracle.hybrid(text, geometry) or separated != oracle.hybrid(text, geometry, barriers):
                raise AssertionError('Phase-locked H ancestry/value mismatch')
            if not barriers and coupled != separated:
                raise AssertionError('Zero-barrier H identity failed')
            changes += coupled != separated
            trim_differences += sum(r['coupled_dropped_original_chars'] !=
                                    r['separated_dropped_original_chars'] for r in ledger)
            support = [u.start for _, u in coupled]
            duplicate_occurrences += len(support) != len(set(support))
            if barriers:
                points = [0, *barriers, len(text)]
                reset = ''.join(u.symbol for a, b in zip(points, points[1:])
                                for _, u in oracle.hybrid(text[a:b], geometry))
                reset_artifacts += reset != ''.join(u.symbol for _, u in separated)
            cases += 1
            guard()
    if not changes or not trim_differences or not duplicate_occurrences or not reset_artifacts:
        raise AssertionError('H controls did not activate all intended confounds')
    return dict(cases=cases, changed=changes, trim_support_differences=trim_differences,
                duplicated_occurrence_cases=duplicate_occurrences, phase_reset_artifact_cases=reset_artifacts)


def resources(power, family, guard=lambda: None):
    t = core.Trace(guard=guard)
    if family == 'long-leaf':
        source = t.join([t.literal('('), t.literal('1', 1 << power), t.literal(')')])
    elif family == 'repeated-nested':
        source = t.from_text('((01)(11))')
        for _ in range(power-2):
            source = t.cat(source, source)
    else:
        raise ValueError('Unknown fixed compressed family')
    n = t.nodes[source]
    cuts = sorted({1+(n.source_chars-2)*j//4095 for j in range(4096)})
    result = []
    root = source
    for h in range(1, 33):
        root = t.prune(root, h)
        if h in (1, 2, 4, 8, 16, 32):
            events = t.events(root, cuts)
            if family == 'long-leaf' and (len(events) != 1 or events[0].rank != 1):
                raise AssertionError('A long leaf acquired a fictitious high rank')
            if any(e.stop-e.start > 10 for e in events) and family == 'repeated-nested':
                raise AssertionError('Independent copied tiles acquired enclosing parents')
            result.append(dict(h=h, events=len(events), output=asdict(t.nodes[root].summary),
                               event_digest_input=[list(e) for e in events]))
        guard()
    try:
        t.units(source)
    except ValueError:
        expansion_stopped = True
    else:
        raise AssertionError('Huge source explicit expansion was permitted')
    return dict(power=power, family=family, expanded_bits=n.source_bits,
                expanded_chars=n.source_chars, queries=len(cuts), trace_nodes=len(t.nodes),
                explicit_expansion_stopped=expansion_stopped, horizons=result)


def execute_case(case, guard=lambda: None):
    kind = case['kind']
    if kind == 'exhaustive':
        return exhaustive(case['length'], guard)
    if kind == 'targeted':
        return targeted(guard)
    if kind == 'reference-means':
        return reference_means(guard)
    if kind == 'planted':
        return planted(case['q'], case['arrangement'], guard)
    if kind == 'historical':
        return historical(guard)
    if kind == 'resources':
        return resources(case['power'], case['family'], guard)
    if kind == 'low-sharing':
        rng = random.Random(1907)
        text = ''.join(rng.choice('01()') for _ in range(20_000))
        return dict(chars=len(text), trace_nodes=verify_word(text, [5000, 10000, 15000], guard=guard))
    raise ValueError('Case not in the synthetic registry')


def registry():
    return ([dict(kind='exhaustive', length=n) for n in range(7)] +
            [dict(kind=k) for k in ('targeted', 'reference-means', 'historical', 'low-sharing')] +
            [dict(kind='planted', q=q, arrangement=a) for q, a in
             product((1, 4, 16, 64), ('grouped', 'cyclic', 'debruijn'))] +
            [dict(kind='resources', power=p, family=f) for p, f in
             product((20, 28, 36), ('long-leaf', 'repeated-nested'))])
