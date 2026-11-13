"""B6dv checker: sibling descent and bottom-up totals, shared exact parser."""
from collections import Counter
from fractions import Fraction
import heapq

from .compressed_chains import Limit, require


def measure(c, fragment):
    """Reconstruct local paths without the producer's prefix/rival summaries."""
    nc, np = len(c.contents), len(c.paths)
    prefix_ranks = {step[1] for path in c.paths for step in path[:-1]}
    stop_ranks = {path[-1][1] for path in c.paths}
    candidate_ranks = {path[-1][0] for path in c.paths}
    p0, w0 = nc * np, nc * np + np
    r0, e0 = w0 + nc, w0 + nc + 3
    width = e0 + 1
    zero = (0,) * width
    word_ids = {word: i for i, word in enumerate(c.contents)}
    path_ids = {tuple(map(tuple, path)): i for i, path in enumerate(c.paths)}
    child_cache, prefix_cache = {}, {}
    work = cache_entries = 0

    def tick():
        nonlocal work
        work += 1
        if work > c.work_limit:
            raise Limit('Independent sibling-descent work ceiling')
        if work % 1024 == 0:
            c.guard()

    def children(content):
        """Distinct immediate group IDs with physical sibling multiplicities."""
        nonlocal cache_entries
        if content in child_cache:
            return child_cache[content]
        pending = {content: 1}
        queue = [-content]
        out = Counter()
        while queue:
            tick()
            node = -heapq.heappop(queue)
            count = pending.pop(node)
            n = c.nodes[node]
            if n.tag == 3:
                out[node] += count
            elif n.tag == 2:
                for child in (n.a, n.b):
                    if child not in pending:
                        pending[child] = 0
                        heapq.heappush(queue, -child)
                    pending[child] += count
        cache_entries += len(out)
        if cache_entries > c.context_limit:
            raise Limit('Independent sibling-cache ceiling')
        child_cache[content] = out
        return out

    def eligible(node):
        n = c.nodes[node]
        f = c.nodes[n.a]
        return n.rank == 2 and n.bottom == 1 and f.children == 1 and f.q == 0 and n.value == 0

    def prefix(node):
        if node in prefix_cache:
            return prefix_cache[node]
        tick()
        n = c.nodes[node]
        result = None
        if n.rank == 2:
            if eligible(node):
                result = word_ids.get(c.words[node]), ()
        elif n.rank in prefix_ranks:
            siblings = children(n.a)
            maximum = max((c.nodes[j].rank for j in siblings), default=0)
            highest = [(j, count) for j, count in siblings.items() if c.nodes[j].rank == maximum]
            if maximum == n.rank - 1 and len(highest) == 1 and highest[0][1] == 1:
                child = highest[0][0]
                rival = max((c.nodes[j].rank for j in siblings if j != child), default=0)
                lower = prefix(child)
                if lower is not None:
                    content, steps = lower
                    result = content, steps + ((maximum, n.rank, rival, True),)
        prefix_cache[node] = result
        return result

    def local(node):
        n = c.nodes[node]
        out = [0] * width
        if n.rank == 2:
            out[r0:r0 + 3] = [1, n.W, n.Z]
            out[e0] = int(eligible(node))
            literal = word_ids.get(c.words[node])
            if literal is not None:
                require(eligible(node), 'Fixed literal belongs to declared source class')
                out[w0 + literal] = 1
        if n.rank in stop_ranks:
            siblings = children(n.a)
            ranks = Counter()
            for child, count in siblings.items():
                ranks[c.nodes[child].rank] += count
            for child, count in siblings.items():
                tick()
                rank = c.nodes[child].rank
                if rank not in candidate_ranks:
                    continue
                # Exclude exactly one selected occurrence; identical siblings remain.
                rival = max((r for r, copies in ranks.items()
                             if r != rank or copies > 1), default=0)
                if rival <= rank:
                    continue
                lower = prefix(child)
                if lower is None:
                    continue
                literal, steps = lower
                path = steps + ((rank, n.rank, rival, False),)
                category = path_ids.get(path)
                if category is None:
                    continue
                out[p0 + category] += count
                if literal is not None:
                    out[category * nc + literal] += count
        return tuple(out)

    def plus(left, right):
        if left is zero:
            return right
        if right is zero:
            return left
        return tuple(a + b for a, b in zip(left, right))

    totals = []
    c.notify('checker bottom-up forest', 0, len(c.nodes))
    for node, n in enumerate(c.nodes):
        if node % 1024 == 0:
            c.guard()
        if node % 4096 == 0:
            c.notify('checker bottom-up forest', node, len(c.nodes))
        if n.tag == 2:
            value = plus(totals[n.a], totals[n.b])
        elif n.tag == 3:
            value = plus(totals[n.a], local(node))
        else:
            value = zero
        totals.append(value)
    c.notify('checker bottom-up forest', len(c.nodes), len(c.nodes))

    sequences = [zero]

    def seq_value(index):
        return totals[-index - 1] if index < 0 else sequences[index]

    c.notify('checker bottom-up boundaries', 0, len(c.seq) - 1)
    for index in range(1, len(c.seq)):
        if index % 1024 == 0:
            c.guard()
        if index % 4096 == 0:
            c.notify('checker bottom-up boundaries', index, len(c.seq) - 1)
        a, b, _ = c.seq[index]
        sequences.append(plus(seq_value(a), seq_value(b)))
    close, center, opens = fragment
    result = plus(plus(seq_value(close), totals[center]), seq_value(opens))
    c.notify('checker bottom-up boundaries', len(c.seq) - 1, len(c.seq) - 1)
    return dict(table=[list(result[i * nc:(i + 1) * nc]) for i in range(np)],
                path_counts=list(result[p0:w0]), content_counts=list(result[w0:r0]),
                rank2=dict(zip(('L', 'W', 'Z'), result[r0:e0])), eligible_rank2=result[e0])


def validate_evaluation(predictions, counts, result):
    """Reconstruct frozen prediction arithmetic without calling the evaluator."""
    def rational(x):
        return dict(numerator=x.numerator, denominator=x.denominator)

    require(len(predictions['cases']) == len(result['cases']) == 4, 'Four complete evaluation cases')
    signs = Counter(negative=0, zero=0, positive=0)
    passes = 0
    for case, saved in zip(predictions['cases'], result['cases']):
        for key in ('id', 'source_depth', 'target_depth', 'source_path', 'target_path'):
            require(case[key] == saved[key], 'Evaluation case identity')
        source, target, path = case['source_depth'], case['target_depth'], case['target_path']
        predicted = case['prediction']
        observed = counts[target]['table'][path]
        copied = [value * 2 for value in counts[source]['table'][path]]
        require(len(predicted) == len(observed) == len(copied) == 8 and all(value > 0 for value in predicted), 'Eight positive frozen predictions')
        differences = [observed[i] - predicted[i] for i in range(8)]
        distance = sum(abs(value) for value in differences)
        copy_distance = sum(abs(observed[i] - copied[i]) for i in range(8))
        denominator = sum(predicted)
        relative = Fraction(distance, denominator)
        small = relative <= Fraction(1, 10000)
        better = distance < copy_distance
        sign_counts = Counter(negative=sum(value < 0 for value in differences), zero=differences.count(0), positive=sum(value > 0 for value in differences))
        signs.update(sign_counts); passes += int(small and better)
        expected = dict(prediction=predicted, observed=observed, copy_prediction=copied, delta=differences,
                        source_total=denominator, L1_error=distance, copy_L1_error=copy_distance,
                        relative_L1=rational(relative), copy_relative_L1_same_denominator=rational(Fraction(copy_distance, denominator)),
                        precision_pass=small, strictly_beats_copy=better, primary_pass=small and better,
                        **sign_counts, direction_pass=sign_counts['positive'] == 0,
                        individual_relative_errors=[rational(Fraction(abs(differences[i]), predicted[i])) for i in range(8)],
                        zero_observed_cells=observed.count(0))
        cp = case['class_prediction']; actual_class = counts[target]['path_counts'][path]
        expected['class_diagnostic'] = dict(prediction=cp, observed=actual_class, delta=actual_class-cp,
                                           relative_absolute_difference=rational(Fraction(abs(actual_class-cp), cp)))
        for key, value in expected.items():
            require(saved[key] == value, 'Reconstructed evaluation field ' + key)
    expected_verdict = 'passes-four-prespecified-cases' if passes == 4 else 'does-not-pass-prespecified-criterion'
    direction = 'all32-nonpositive' if signs['positive'] == 0 else 'nonpositive-direction-does-not-hold'
    require(result['primary_verdict'] == expected_verdict and result['primary_pass_count'] == passes, 'Reconstructed primary verdict')
    require(result['directional_verdict'] == direction and result['direction_counts'] == dict(signs), 'Reconstructed separate directional verdict')
    require(sum(signs.values()) == 32 and result['new_cases'] == 4 and result['new_literal_differences'] == 32, 'Complete new literal domain')
    require(result['threshold_changed'] is False and result['independent_historical_validation'] is False and result['global_S_computed'] is False, 'Evaluation scope flags')
    return dict(status='reconstructed', cases=4, literal_differences=32, shared_evaluator=False)
