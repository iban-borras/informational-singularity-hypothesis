"""Reduced-state predictor. Deliberately has no filesystem/target reader."""
import numpy as np
from numba import njit

from .spec import MODELS, EPSILON, TAU, domains, partition


@njit(cache=True)
def _integrate(edges, left, right, queries):
    result = np.zeros(len(queries)-1, dtype=np.float64)
    cell = 0
    for j in range(len(result)):
        a, b = queries[j], queries[j+1]
        while cell+1 < len(left) and edges[cell+1] <= a:
            cell += 1
        i = cell
        while i < len(left) and edges[i] < b:
            lo, hi = max(a, edges[i]), min(b, edges[i+1])
            if hi > lo:
                slope = (right[i]-left[i])/(edges[i+1]-edges[i])
                # Local trapezoids avoid subtracting two huge cumulative masses.
                result[j] += (hi-lo)*(left[i]+slope*((lo+hi)/2-edges[i]))
            i += 1
        result[j] /= b-a
    return result


def integrate(curve, queries):
    edges, left, right = [np.asarray(x, dtype=np.float64) for x in curve]
    q = np.asarray(queries, dtype=np.float64)
    if (len(edges) != len(left)+1 or len(left) != len(right)
            or np.any(np.diff(edges) <= 0) or np.any(np.diff(q) <= 0)
            or q[0] < edges[0] or q[-1] > edges[-1]
            or not all(np.isfinite(x).all() for x in (edges, left, right, q))
            or np.any(left < 0) or np.any(right < 0)
            or np.any(left > 1) or np.any(right > 1)):
        raise ValueError('Invalid curve or out-of-domain integration')
    result = _integrate(edges, left, right, q)
    if np.any(result < -2e-10) or np.any(result > 1+2e-10):
        raise ArithmeticError('Integrated density outside numeric bounds')
    return np.clip(result, 0, 1)


def fit(source, target, widths):
    x, y, w = (np.asarray(v, dtype=np.float64) for v in (source, target, widths))
    if x.shape != y.shape or x.shape != w.shape or np.any(w <= 0):
        raise ValueError('Fit requires homologous cells')
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    var = float(np.average((x-mx)**2, weights=w))
    cov = float(np.average((x-mx)*(y-my), weights=w))
    raw = 0. if var == 0 else cov/var
    b = float(np.clip(raw, -2, 2))
    a = float(my-b*mx)
    return dict(a=a, b=b, b_unclipped=raw, variance=var, covariance=cov,
                degenerate=var == 0, coefficient_clipped=raw != b,
                fit_clipped_fraction=float(np.average(((a+b*x)<0) | ((a+b*x)>1), weights=w)))


def compose(n, total, values, model, coefficients):
    """Piecewise-linear curve before pooling; copies and literals explicit."""
    z = np.asarray(values, dtype=np.float64)
    if model not in MODELS or z.ndim != 1 or not len(z):
        raise ValueError('Unknown model or empty source')
    src = np.asarray(partition(0, n, len(z)), dtype=np.float64)
    if not np.isfinite(z).all() or np.any(z < 0) or np.any(z > 1):
        raise ValueError('Invalid density state')
    tail_start = domains(n, total)['T'][0]
    tail = total-tail_start
    edges, left, right = [0.], [], []

    def append(bounds, a, b=None):
        if abs(bounds[0]-edges[-1]) > 1e-5:
            raise ValueError('Noncontiguous composition')
        edges.extend(bounds[1:])
        left.extend(a)
        right.extend(a if b is None else b)

    append(src, z)
    append([n, n+1], [0.])
    append(src+n+1, z)
    append([2*n+1, 2*n+2, 2*n+3], [0., 1.])
    clipped_fraction = 0.
    if model == 'global':
        append([tail_start, total], [float(np.average(z, weights=np.diff(src)))])
    elif model in ('scale0', 'scale2'):
        values = z.copy()
        if model == 'scale2':
            values = coefficients['a']+coefficients['b']*z
            clipped_fraction = float(np.average((values < 0) | (values > 1), weights=np.diff(src)))
            values = np.clip(values, 0, 1)
        bounds = tail_start+src*(tail/n)
        bounds[0], bounds[-1] = tail_start, total
        append(bounds, values)
    elif model == 'drift':
        q = (src[:-1]+src[1:])/(2*n)
        line = fit_unbounded_line(q, z, np.diff(src))
        cuts = [0., 1.]
        if line[1] != 0:
            cuts += [(level-line[0])/line[1] for level in (0., 1.)
                     if 0 < (level-line[0])/line[1] < 1]
        cuts = np.array(sorted(set(cuts)))
        heights = np.clip(line[0]+line[1]*cuts, 0, 1)
        bounds = tail_start+tail*cuts
        bounds[-1] = total
        append(bounds, heights[:-1], heights[1:])
    else:
        # Periodic continuation of C, not a claim about historical genealogy.
        period_edges = np.concatenate(([0., 1.], src[1:]+1, [n+2., n+3.]))
        period_values = np.concatenate(([0.], z, [0., 1.]))
        pos = tail_start
        while pos < total:
            length = min(n+3, total-pos)
            keep = period_edges[period_edges < length]
            bounds = np.concatenate((keep, [float(length)]))
            append(pos+bounds, period_values[:len(bounds)-1])
            pos += length
    curve = (np.asarray(edges), np.asarray(left), np.asarray(right))
    return curve, clipped_fraction


def fit_unbounded_line(x, y, weights):
    mx, my = np.average(x, weights=weights), np.average(y, weights=weights)
    var = np.average((x-mx)**2, weights=weights)
    b = 0. if var == 0 else np.average((x-mx)*(y-my), weights=weights)/var
    return float(my-b*mx), float(b)


def forecast(seed_length, seed_profiles, future_lengths, coefficients):
    """Only the seed and known lengths enter; no held-out observations."""
    rows = []
    for k, initial in seed_profiles.items():
        k = int(k)
        if len(initial) != k:
            raise ValueError('Seed profile length differs from its information budget K')
        for name in MODELS:
            state, n = np.asarray(initial, dtype=np.float64), seed_length
            for horizon, total in enumerate(future_lengths, 1):
                curve, clipped = compose(n, total, state, name, coefficients)
                values = {support: integrate(curve, partition(a, b, k)).tolist()
                          for support, (a, b) in domains(n, total, seed_length).items()}
                rows.append(dict(k=k, model=name, horizon=horizon, parent_length=n,
                                 total=total, clipped_fraction=clipped, profiles=values))
                state, n = np.asarray(values['full']), total
    return rows


def metrics(observed, predicted, widths):
    y, p, w = (np.asarray(x, dtype=np.float64) for x in (observed, predicted, widths))
    order = np.argsort(y, kind='stable')
    median = y[order[np.searchsorted(np.cumsum(w[order]), w.sum()/2)]]
    activity = float(np.average(abs(y-median), weights=w))
    error = float(np.average(abs(y-p), weights=w))
    supported = len(y) >= 16 and w.sum() >= 256 and np.all(w > 0)
    return dict(error=error, activity=activity, max_error=float(max(abs(y-p))),
                signed_error=float(np.average(p-y, weights=w)),
                observed_tv=float(abs(np.diff(y)).sum()), predicted_tv=float(abs(np.diff(p)).sum()),
                supported=bool(supported), active=activity >= EPSILON,
                informative=bool(supported and activity >= EPSILON and error <= min(TAU, activity/2)))


def copy_bounds(n, counts, start, stop):
    """Exact integer extrema for P||0||P||0||1 from source cell counts."""
    bounds = partition(0, n, len(counts))
    lo = hi = 0
    for offset in (0, n+1):
        a, b = max(0, start-offset), min(n, stop-offset)
        if a >= b:
            continue
        first = max(0, int(np.searchsorted(bounds, a, side='right'))-1)
        last = min(len(counts), int(np.searchsorted(bounds, b, side='left')))
        for i in range(first, last):
            width = min(b, bounds[i+1])-max(a, bounds[i])
            length, count = bounds[i+1]-bounds[i], int(counts[i])
            lo += max(0, count-(length-width))
            hi += min(count, width)
    # For P or C separately each source point occurs at most once. Queries
    # spanning both copies need joint weight extrema and are deliberately banned.
    if start < n and stop > n+1:
        raise ValueError('Bounds require P or C, not a joint two-copy query')
    literal = int(start <= 2*n+2 < stop)
    return lo+literal, hi+literal
