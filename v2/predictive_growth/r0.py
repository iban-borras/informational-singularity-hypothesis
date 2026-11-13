"""R0 interval arithmetic. The predictor receives counts, never source bits."""
from collections import Counter, defaultdict
from fractions import Fraction


class DomainError(ValueError):
    pass


def integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise DomainError('Expected a bounded nonnegative integer')
    return value


class Recipe:
    def __init__(self, payload, source_length):
        self.n = integer(source_length, 1)
        if set(payload) != {'root', 'nodes'} or not isinstance(payload['nodes'], dict):
            raise DomainError('Invalid recipe schema')
        self.nodes, self.root = payload['nodes'], payload['root']
        self.lengths, active = {}, set()

        def visit(key):
            if not isinstance(key, str) or key not in self.nodes:
                raise DomainError('Missing node')
            if key in active:
                raise DomainError('Cyclic recipe')
            if key in self.lengths:
                return self.lengths[key]
            active.add(key)
            node = self.nodes[key]
            op = node.get('op')
            if op == 'copy' and set(node) == {'op', 'start', 'stop'}:
                a, b = integer(node['start']), integer(node['stop'])
                if not 0 <= a < b <= self.n:
                    raise DomainError('Copy outside source')
                length = b-a
            elif op == 'literal' and set(node) == {'op', 'bits'}:
                bits = node['bits']
                if not isinstance(bits, str) or not bits or set(bits)-{'0', '1'}:
                    raise DomainError('Invalid literal')
                length = len(bits)
            elif op == 'concat' and set(node) == {'op', 'children'}:
                if not isinstance(node['children'], list) or not node['children']:
                    raise DomainError('Empty concatenation')
                length = sum(visit(k) for k in node['children'])
            elif op == 'repeat' and set(node) == {'op', 'child', 'count'}:
                length = visit(node['child'])*integer(node['count'], 1)
            else:
                raise DomainError('Unsupported operation or fields')
            active.remove(key)
            self.lengths[key] = length
            return length

        self.length = visit(self.root)
        if set(self.lengths) != set(self.nodes):
            raise DomainError('Unreachable recipe node')
        if sum(len(v['bits']) for v in self.nodes.values() if v['op'] == 'literal') > 64:
            raise DomainError('Literal budget exceeded')

    def plan(self, boundaries, start, stop):
        bounds = tuple(boundaries)
        if (len(bounds) < 2 or any(type(x) is not int for x in bounds)
                or bounds[0] != 0 or bounds[-1] != self.n
                or any(b <= a for a, b in zip(bounds, bounds[1:]))):
            raise DomainError('Partition must cover the source exactly')
        integer(start)
        integer(stop)
        if not 0 <= start < stop <= self.length:
            raise DomainError('Query outside output')
        events = defaultdict(int)
        literal_ones = literal_length = 0

        def emit(key, a, b, multiplicity):
            nonlocal literal_ones, literal_length
            node = self.nodes[key]
            if node['op'] == 'copy':
                events[node['start']+a] += multiplicity
                events[node['start']+b] -= multiplicity
            elif node['op'] == 'literal':
                literal_ones += multiplicity*node['bits'][a:b].count('1')
                literal_length += multiplicity*(b-a)
            elif node['op'] == 'concat':
                offset = 0
                for child in node['children']:
                    end = offset+self.lengths[child]
                    lo, hi = max(a, offset), min(b, end)
                    if lo < hi:
                        emit(child, lo-offset, hi-offset, multiplicity)
                    offset = end
            else:
                child = node['child']
                width = self.lengths[child]
                # Partial ends plus a single multiplied visit for all full copies.
                if a % width:
                    end = min(b, a+width-a % width)
                    emit(child, a % width, a % width+end-a, multiplicity)
                    a = end
                full = (b-a)//width
                if full:
                    emit(child, 0, width, multiplicity*full)
                    a += full*width
                if a < b:
                    emit(child, 0, b-a, multiplicity)

        emit(self.root, start, stop, 1)
        points = sorted(set(events) | set(bounds))
        histograms = [Counter() for _ in bounds[1:]]
        weight = cell = 0
        for a, b in zip(points, points[1:]):
            weight += events[a]
            while a >= bounds[cell+1]:
                cell += 1
            if weight < 0:
                raise ArithmeticError('Negative copy weight')
            histograms[cell][weight] += b-a
        mass = sum(w*c for hist in histograms for w, c in hist.items())
        if mass+literal_length != stop-start:
            raise ArithmeticError('Recipe mass conservation failed')
        return Plan(tuple(b-a for a, b in zip(bounds, bounds[1:])),
                    tuple(tuple(sorted(h.items())) for h in histograms), literal_ones)


class Plan:
    def __init__(self, lengths, histograms, literal_ones):
        self.lengths, self.histograms, self.literal_ones = lengths, histograms, literal_ones

    def predict(self, counts):
        if len(counts) != len(self.lengths):
            raise DomainError('Count vector length mismatch')
        point = Fraction(self.literal_ones)
        lower = upper = self.literal_ones
        for count, length, hist in zip(counts, self.lengths, self.histograms):
            integer(count)
            if count > length:
                raise DomainError('Count exceeds cell length')
            point += Fraction(count*sum(w*n for w, n in hist), length)
            for ordered, side in ((hist, 'lower'), (reversed(hist), 'upper')):
                left, total = count, 0
                for weight, number in ordered:
                    take = min(left, number)
                    total += take*weight
                    left -= take
                    if not left:
                        break
                if side == 'lower':
                    lower += total
                else:
                    upper += total
        return point, lower, upper


def score(rows, source_density, tau=Fraction(1, 64)):
    """Rows are (length, observed count, predicted count, lower, upper)."""
    if not rows:
        return {'domain_status': 'target-support-not-derivable'}
    size = sum(r[0] for r in rows)
    loss = sum(abs(obs-pred) for _, obs, pred, _, _ in rows)/size
    bound = sum(max(pred-lo, hi-pred) for _, _, pred, lo, hi in rows)/size
    global_loss = sum(abs(obs-width*source_density) for width, obs, _, _, _ in rows)/size
    exact = all(lo == hi for _, _, _, lo, hi in rows)
    return dict(domain_status='derivable',
                identification_status='exact' if exact else 'bounded-within-budget'
                if bound <= tau else 'insufficient-at-budget',
                prediction_status='within-budget' if loss <= tau else 'outside-budget',
                target_status='constant' if len({Fraction(obs, width) for width, obs, *_ in rows}) == 1
                else 'resolved-nonconstant',
                loss=[loss.numerator, loss.denominator],
                error_bound=[bound.numerator, bound.denominator],
                global_baseline_loss=[global_loss.numerator, global_loss.denominator],
                max_density_error=max(abs(obs-pred)/width for width, obs, pred, _, _ in rows).__str__(),
                baseline_status='advantage' if loss < global_loss else 'tie' if loss == global_loss
                else 'disadvantage')
