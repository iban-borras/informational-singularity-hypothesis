"""Independent small-array oracle; no imports from the executor or R0 kernel."""
from collections import Counter
from fractions import Fraction


def expand(recipe, bits, limit=300000):
    if not bits or set(bits)-{'0', '1'}:
        raise ValueError('Non-binary synthetic source')
    if set(recipe) != {'root', 'nodes'}:
        raise ValueError('Recipe schema')
    nodes, seen, stack = recipe['nodes'], {}, set()

    def walk(name):
        if name in stack:
            raise ValueError('Cycle')
        if name in seen:
            return seen[name]
        stack.add(name)
        node = nodes[name]
        op = node['op']
        if op == 'copy':
            if set(node) != {'op', 'start', 'stop'}:
                raise ValueError('Copy fields')
            a, b = node['start'], node['stop']
            if type(a) is not int or type(b) is not int or not 0 <= a < b <= len(bits):
                raise ValueError('Copy range')
            result = list(range(a, b))
        elif op == 'literal':
            if set(node) != {'op', 'bits'} or not node['bits'] or set(node['bits'])-{'0', '1'}:
                raise ValueError('Literal')
            result = [-1 if c == '0' else -2 for c in node['bits']]
        elif op == 'concat':
            if set(node) != {'op', 'children'} or not node['children']:
                raise ValueError('Concat')
            result = []
            for child in node['children']:
                part = walk(child)
                if len(result)+len(part) > limit:
                    raise ValueError('Oracle expansion limit')
                result.extend(part)
        elif op == 'repeat':
            if set(node) != {'op', 'child', 'count'} or type(node['count']) is not int or node['count'] < 1:
                raise ValueError('Repeat')
            part = walk(node['child'])
            if len(part)*node['count'] > limit:
                raise ValueError('Oracle expansion limit')
            result = part*node['count']
        else:
            raise ValueError('Unsupported operation')
        if len(result) > limit:
            raise ValueError('Oracle expansion limit')
        stack.remove(name)
        seen[name] = result
        return result

    origins = walk(recipe['root'])
    if set(seen) != set(nodes) or sum(len(n['bits']) for n in nodes.values() if n['op'] == 'literal') > 64:
        raise ValueError('Unreachable node or literal budget')
    output = [int(bits[p]) if p >= 0 else int(p == -2) for p in origins]
    return origins, output


def partition(bits, boundaries):
    if (len(boundaries) < 2 or any(type(v) is not int for v in boundaries)
            or boundaries[0] != 0 or boundaries[-1] != len(bits)
            or any(x >= y for x, y in zip(boundaries, boundaries[1:]))):
        raise ValueError('Invalid partition')
    return [bits[a:b].count('1') for a, b in zip(boundaries, boundaries[1:])]


def evaluate(bits, boundaries, origins, start, stop):
    counts = partition(bits, boundaries)
    if type(start) is not int or type(stop) is not int or not 0 <= start < stop <= len(origins):
        raise ValueError('Query range')
    selected = origins[start:stop]
    multiplicities = Counter(p for p in selected if p >= 0)
    ones = sum(int(bits[p]) if p >= 0 else int(p == -2) for p in selected)
    literal = selected.count(-2)
    prediction, low, high = Fraction(literal), literal, literal
    for left, right, count in zip(boundaries, boundaries[1:], counts):
        weights = sorted(multiplicities[p] for p in range(left, right))
        low += sum(weights[:count])
        high += sum(weights[len(weights)-count:]) if count else 0
        prediction += Fraction(sum(weights)*count, right-left)
    return ones, prediction, low, high


def classification(rows, density):
    length = sum(row[0] for row in rows)
    if not length:
        return {'domain_status': 'target-support-not-derivable'}
    errors = [abs(Fraction(row[1])-row[2]) for row in rows]
    e = sum(errors, Fraction(0))/length
    eb = sum((max(p-l, u-p) for _, _, p, l, u in rows), Fraction(0))/length
    constant_loss = sum((abs(Fraction(o)-n*density) for n, o, *_ in rows), Fraction(0))/length
    return dict(domain_status='derivable',
                identification_status=('exact' if all(l == u for _, _, _, l, u in rows)
                                       else 'bounded-within-budget' if eb <= Fraction(1, 64)
                                       else 'insufficient-at-budget'),
                prediction_status='within-budget' if e <= Fraction(1, 64) else 'outside-budget',
                target_status='constant' if all(Fraction(o, n) == Fraction(rows[0][1], rows[0][0])
                                                for n, o, *_ in rows) else 'resolved-nonconstant',
                loss=[e.numerator, e.denominator], error_bound=[eb.numerator, eb.denominator],
                global_baseline_loss=[constant_loss.numerator, constant_loss.denominator],
                max_density_error=str(max(err/row[0] for err, row in zip(errors, rows))),
                baseline_status='advantage' if e < constant_loss else 'tie' if e == constant_loss
                else 'disadvantage')


def _queries(case, size):
    mode = case['mode']
    if mode == 'all-intervals':
        return [(a, b) for a in range(size) for b in range(a+1, size+1)]
    if mode == 'query':
        return [tuple(case['query'])]
    if mode == 'reject':
        return []
    offset = case.get('profile_start', 0)
    if size-offset < 256:
        return []
    cuts = [offset+((size-offset)*j)//16 for j in range(17)]
    return [(cuts[j], cuts[j+1]) for j in range(16)]


def verify_job(folder):
    """Recompute saved records independently, including empirical class extrema."""
    import csv
    from pathlib import Path
    from .runtime import digest, read
    folder = Path(folder)
    case, summary = read(folder/'case.json'), read(folder/'summary.json')
    if any(summary.get(k) != case.get(k) for k in ('case_id', 'mode', 'duplicate_of', 'evaluation_role')):
        raise AssertionError('Summary identity mismatch')
    bounds = case['boundaries']
    recipe_id, partition_id = digest(case['recipe']), digest(bounds)
    tiny = case['kind'] == 'exhaustive'
    words = [format(i, '08b') for i in range(256)] if tiny else [case['bits']]
    try:
        partition(words[0], bounds)
        origins, _ = expand(case['recipe'], words[0])
    except (ValueError, KeyError, TypeError):
        if case['mode'] != 'reject' or summary['domain_status'] != 'recipe-domain-not-derivable':
            raise AssertionError('Rejection mismatch')
        origins = None
    else:
        if case['mode'] == 'reject' or len(origins) != case['output_length']:
            raise AssertionError('Invalid recipe accepted or output length wrong')
    queries = _queries(case, len(origins)) if origins is not None else []
    if queries and summary['domain_status'] != 'derivable':
        raise AssertionError('Derivable case mislabeled')
    expected_sources = [dict(word_id=i, counts=partition(bits, bounds)) for i, bits in enumerate(words)] if queries else []
    if read(folder/'source_summaries.json') != expected_sources:
        raise AssertionError('Source summary mismatch')
    if not queries and summary.get('prediction_status') != 'not-evaluated':
        raise AssertionError('Unevaluable case not labeled')
    if origins is not None and not queries and summary['domain_status'] != 'target-support-not-derivable':
        raise AssertionError('Missing support not reported')
    probes = read(folder/'short_algebraic_probes.json')
    expected_probes = 0
    if origins is not None and not queries:
        expected_probes = len(origins)*(len(origins)+1)//2
        index = 0
        for a in range(len(origins)):
            for b in range(a+1, len(origins)+1):
                o, p, lo, hi = evaluate(words[0], bounds, origins, a, b)
                if index >= len(probes) or probes[index] != [a, b, o, p.numerator, p.denominator, lo, hi]:
                    raise AssertionError('Short algebraic probe mismatch')
                index += 1
    if len(probes) != expected_probes:
        raise AssertionError('Short probe inventory mismatch')

    # Independent enumeration of every word in each count class, not the interval formula.
    extrema = {}
    if tiny:
        for bits in words:
            key = tuple(partition(bits, bounds))
            _, out = expand(case['recipe'], bits)
            prefix = [0]
            for x in out:
                prefix.append(prefix[-1]+x)
            values = [prefix[b]-prefix[a] for a, b in queries]
            if key not in extrema:
                extrema[key] = [values[:], values[:]]
            else:
                lo, hi = extrema[key]
                for j, value in enumerate(values):
                    lo[j], hi[j] = min(lo[j], value), max(hi[j], value)

    cache, checked, class_checks = {}, 0, 0
    with (folder/'predictions.csv').open(encoding='utf-8', newline='') as stream:
        records = iter(csv.DictReader(stream))
        for word_id, bits in enumerate(words if queries else []):
            key = tuple(partition(bits, bounds))
            _, out = expand(case['recipe'], bits)
            prefix = [0]
            for x in out:
                prefix.append(prefix[-1]+x)
            if key not in cache:
                cache[key] = [evaluate(bits, bounds, origins, a, b)[1:] for a, b in queries]
            numeric, saved_rows = [], []
            for j, (a, b) in enumerate(queries):
                row = next(records, None)
                if row is None:
                    raise AssertionError('Missing prediction row')
                if row['recipe_id'] != recipe_id or row['partition_id'] != partition_id:
                    raise AssertionError('Recipe/partition identity mismatch')
                if row['case_id'] != case['case_id'] or [int(row[k]) for k in ('word_id', 'target_id', 'start', 'stop')] != [word_id, j, a, b]:
                    raise AssertionError('Prediction identity/order mismatch')
                p, lo, hi = cache[key][j]
                observed = prefix[b]-prefix[a]
                loss = abs(Fraction(observed)-p)
                expected = [observed, p.numerator, p.denominator, lo, hi, loss.numerator, loss.denominator]
                names = ('ones_observed', 'pred_num', 'pred_den', 'lower_ones', 'upper_ones', 'loss_num', 'loss_den')
                if [int(row[k]) for k in names] != expected:
                    raise AssertionError(f'Numerical mismatch: {case["case_id"]}/{word_id}/{j}')
                radius = max(p-lo, hi-p)/Fraction(b-a)
                label = 'exact' if lo == hi else 'bounded-within-budget' if radius <= Fraction(1, 64) else 'insufficient-at-budget'
                predicted = 'within-budget' if loss/Fraction(b-a) <= Fraction(1, 64) else 'outside-budget'
                if row['domain_status'] != 'derivable' or row['identification_status'] != label or row['prediction_status'] != predicted:
                    raise AssertionError('Row classification mismatch')
                if tiny:
                    if [lo, hi] != [extrema[key][0][j], extrema[key][1][j]]:
                        raise AssertionError('Exhaustively attained extrema disagree')
                    class_checks += 1
                numeric.append((b-a, observed, p, lo, hi))
                saved_rows.append(row)
                checked += 1
            if case['mode'] == 'profile':
                result = classification(numeric, Fraction(bits.count('1'), len(bits)))
                if result != summary.get('profile') or any(row['target_status'] != result['target_status'] for row in saved_rows):
                    raise AssertionError('Profile classification mismatch')
                n, k = len(bits), len(queries)
                cuts = [j*n//k for j in range(k+1)]
                if all(p in bounds for p in cuts):
                    parent = [Fraction(bits[cuts[j]:cuts[j+1]].count('1'), cuts[j+1]-cuts[j]) for j in range(k)]
                    error = sum((abs(Fraction(o)-width*p) for (width, o, *_), p in zip(numeric, parent)), Fraction(0))/sum(r[0] for r in numeric)
                    expected = [error.numerator, error.denominator]
                else:
                    expected = 'not-available-at-source-resolution'
                if summary.get('persistence_baseline') != expected:
                    raise AssertionError('Persistence baseline mismatch')
            elif any(row['target_status'] != 'not-a-profile' for row in saved_rows):
                raise AssertionError('Algebraic queries mislabeled as profiles')
        if next(records, None) is not None or checked != summary['rows']:
            raise AssertionError('Unexpected prediction inventory')
    return dict(case_id=case['case_id'], status='verified', rows=checked,
                attained_extrema_checks=class_checks, short_algebraic_checks=expected_probes)


def verify_acceptance(run, checks):
    """Bank-level acceptance, independent of the case-construction module."""
    from pathlib import Path
    from .runtime import read
    run = Path(run)
    ids = {f'E-p{p}-r{r}' for p in range(4) for r in range(4)}
    ids.update(['F1-zero', 'F1-one', 'F2-periodic', 'F3-ramp', 'F4-left', 'F4-right',
                'F5-overlap-1', 'F5-overlap-2', 'F6-phase', 'F10-short', 'F10-duplicate'])
    ids.update(f'F7-hierarchy-{i}' for i in range(5))
    ids.update(f'F8-{x}' for x in ('concat', 'repeat', 'nested'))
    ids.update(f'F9-{x}' for x in ('partition', 'range', 'cycle', 'literal', 'collapse'))
    ids.update(f'R-N{n}' for n in (1024, 16384, 65536))
    if len(checks) != len(ids) or {v['case_id'] for v in checks} != ids or any(v['status'] != 'verified' for v in checks):
        raise AssertionError('Case inventory mismatch')
    if sum(v['attained_extrema_checks'] for v in checks) != 661504:
        raise AssertionError('Incomplete exhaustive coverage')
    summaries = {name: read(run/name/'summary.json') for name in ids}
    for name in ('F1-zero', 'F1-one', 'F2-periodic', 'F3-ramp'):
        if summaries[name]['profile']['identification_status'] != 'exact':
            raise AssertionError('Expected exact profile')
    for name in ('F1-zero', 'F1-one'):
        if summaries[name]['profile']['target_status'] != 'constant':
            raise AssertionError('Constant target hidden')
    if summaries['F3-ramp']['profile']['target_status'] != 'resolved-nonconstant' or summaries['F3-ramp']['profile']['baseline_status'] != 'advantage':
        raise AssertionError('F3 target/baseline mismatch')
    for name in ('F8-concat', 'F8-repeat', 'F8-nested', 'F10-duplicate'):
        if summaries[name]['profile'] != summaries['F3-ramp']['profile']:
            raise AssertionError('Equivalent construction changed profile')
    if summaries['F10-duplicate']['evaluation_role'] != 'declared-duplicate':
        raise AssertionError('Duplicate not disclosed')
    short_probes = sum(c['short_algebraic_checks'] for c in checks)
    domains = Counter(s['domain_status'] for s in summaries.values())
    if domains['recipe-domain-not-derivable'] != 5 or domains['target-support-not-derivable'] != 4:
        raise AssertionError('Failure fixtures missing')
    return dict(status='verified', cases=len(ids), rows=sum(v['rows'] for v in checks),
                attained_extrema_checks=661504, short_oracle_probes=short_probes,
                domains=dict(domains), synthetic_only=True, hsi_forecast_established=False)
