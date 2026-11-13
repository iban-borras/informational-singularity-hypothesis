"""Retrospective signed error accounting, not a new predictive model."""

from math import fsum, isfinite


TOLERANCE = 1e-12
FACTORS = (1, 2, 4, 8, 16, 32)
TERMS = ('encoding', 'selection', 'transformation')


def integer(value, lower=0):
    if type(value) is not int or value < lower:
        raise ValueError('Expected an exact nonnegative integer')
    return value


def density(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError('Expected a finite numeric density')
    if not isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Expected a finite density in [0,1]')
    return float(value)


def close(a, b, message):
    if not isfinite(a) or not isfinite(b) or abs(a - b) > TOLERANCE:
        raise ValueError(message)


def validate_means(records, indices, source_length, cell_bits):
    """Allow an incomplete checkpoint, never a duplicate or foreign support."""
    integer(source_length, 1)
    integer(cell_bits, 1)
    allowed = set(indices)
    out = {}
    for row in records:
        index = integer(row['cell'])
        start, stop, ones = (integer(row[key]) for key in ('start', 'stop', 'ones'))
        if (index not in allowed or index in out or start != index * cell_bits
                or stop != min(source_length, start + cell_bits)
                or not start < stop or ones > stop - start):
            raise ValueError('Invalid, duplicate or foreign exact source-cell support')
        out[index] = (stop - start, ones)
    return out


def account_cell(plan, mass, observed_ones, estimated, exact, prediction, cell_bits):
    """Keep the exact-cell reference separate from frozen-state predictions."""
    integer(cell_bits, 1)
    observed_ones = integer(observed_ones)
    sizes = {key: integer(mass[key]) for key in ('copied', 'transformed', 'literal', 'unknown')}
    counts = {key: integer(mass[key + '_ones']) for key in ('copied', 'transformed', 'literal')}
    if (sizes['unknown'] or sum(sizes.values()) != cell_bits
            or any(counts[key] > sizes[key] for key in counts)
            or sum(counts.values()) != observed_ones):
        raise ValueError('Target mass/one-count conservation failed')
    indices = [integer(index) for index, _ in plan['source_cells']]
    if len(set(indices)) != len(indices):
        raise ValueError('Duplicate source cell in transport plan')
    if sum(integer(bits, 1) for _, bits in plan['source_cells']) != sizes['copied']:
        raise ValueError('Source transport mass differs from copied mass')
    copied_terms, exact_terms, differences = [], [], []
    for index, bits in plan['source_cells']:
        length, ones = exact[index]
        if integer(ones) > integer(length, 1):
            raise ValueError('Exact source count exceeds support')
        estimate = density(estimated[index])
        truth = ones / length
        copied_terms.append(bits * estimate)
        exact_terms.append(bits * truth)
        differences.append(bits * (estimate - truth))
    copied_estimate = fsum(copied_terms) / cell_bits
    copied_reference = fsum(exact_terms) / cell_bits
    other_bits = sizes['transformed'] + sizes['literal']
    other_ones = counts['transformed'] + counts['literal']
    point = density(prediction['predicted_density'])
    lo, hi = (density(prediction[key]) for key in ('lower_density', 'upper_density'))
    observation = observed_ones / cell_bits
    if not lo <= point <= hi or not lo <= observation <= hi:
        raise ValueError('Frozen interval does not cover point or observation')
    close(point, copied_estimate + 0.5 * other_bits / cell_bits,
          'Frozen prediction differs from serialized state and plan')
    encoding = fsum(differences) / cell_bits
    selection = copied_reference - counts['copied'] / cell_bits
    transformation = (0.5 * other_bits - other_ones) / cell_bits
    error = point - observation
    residual = fsum((encoding, selection, transformation)) - error
    close(residual, 0, 'Three-term error identity failed')
    cancellation = fsum(map(abs, (encoding, selection, transformation))) - abs(error)
    if cancellation < -TOLERANCE:
        raise ValueError('Triangle-inequality cancellation failed')
    return dict(window=integer(plan['window']), cell=integer(plan['cell']),
                target_start=integer(plan['target_start']), cell_bits=cell_bits,
                observed_ones=observed_ones, copied_ones=counts['copied'],
                noncopied_ones=other_ones, copied_bits=sizes['copied'], noncopied_bits=other_bits,
                observed_density=observation, predicted_density=point,
                lower_density=lo, upper_density=hi, bound_width=hi - lo,
                exact_cell_copied_density=copied_reference,
                encoding=encoding, selection=selection, transformation=transformation,
                signed_error=error, cancellation=max(0.0, cancellation), identity_residual=residual)


def coarsen(rows, factor):
    """Average signed quantities FIRST; magnitude attribution is not additive."""
    integer(factor, 1)
    if not rows or len(rows) % factor:
        raise ValueError('Coarsening must cover complete nonempty cells')
    keys = (*TERMS, 'signed_error', 'predicted_density', 'observed_density', 'bound_width')
    out = []
    for start in range(0, len(rows), factor):
        block = rows[start:start + factor]
        value = {key: fsum(row[key] for row in block) / factor for key in keys}
        value['identity_residual'] = fsum(value[key] for key in TERMS) - value['signed_error']
        close(value['identity_residual'], 0, 'Coarse error identity failed')
        value['cancellation'] = max(0.0, fsum(abs(value[key]) for key in TERMS) - abs(value['signed_error']))
        out.append(value)
    return out


def groups(rows):
    out = {}
    for row in rows:
        key = row['model'], row['budget_bytes'], row['window']
        out.setdefault(key, []).append(row)
    for group in out.values():
        group.sort(key=lambda row: row['cell'])
        if [row['cell'] for row in group] != list(range(len(group))):
            raise ValueError('Missing or duplicated target cell')
        width = group[0]['cell_bits']
        start = group[0]['target_start']
        if any(row['cell_bits'] != width or row['target_start'] != start + i * width
               for i, row in enumerate(group)):
            raise ValueError('Noncontiguous target support')
    return out


def scale_accounting(rows, factors=FACTORS):
    out = []
    for (model, budget, window), group in sorted(groups(rows).items()):
        for factor in factors:
            coarse = coarsen(group, factor)
            n = len(coarse)
            record = dict(model=model, budget_bytes=budget, window=window,
                          cell_bits=group[0]['cell_bits'] * factor, cells=n)
            for key in (*TERMS, 'signed_error'):
                record[key + '_mean'] = fsum(row[key] for row in coarse) / n
                record[key + '_mean_abs'] = fsum(abs(row[key]) for row in coarse) / n
            record.update(mean_absolute_error=record['signed_error_mean_abs'],
                          cancellation_mean=fsum(row['cancellation'] for row in coarse) / n,
                          max_identity_residual=max(abs(row['identity_residual']) for row in coarse),
                          bound_width_mean=fsum(row['bound_width'] for row in coarse) / n)
            out.append(record)
    return out


def paired_comparisons(rows, factors=FACTORS):
    data = groups(rows)
    keys = {(budget, window) for _, budget, window in data}
    if set(data) != {(model, b, w) for b, w in keys for model in ('M_A', 'M_D')}:
        raise ValueError('Paired comparison requires M_A and M_D on the same panel')
    out = []
    for budget, window in sorted(keys):
        a, d = data['M_A', budget, window], data['M_D', budget, window]
        if len(a) != len(d) or any(
                (x['target_start'], x['cell_bits'], x['observed_ones']) !=
                (y['target_start'], y['cell_bits'], y['observed_ones']) for x, y in zip(a, d)):
            raise ValueError('Paired models use different targets')
        for factor in factors:
            aa, dd = coarsen(a, factor), coarsen(d, factor)
            checks, changes, prediction_deltas = [], [], []
            for x, y in zip(aa, dd):
                checks.extend((x['selection'] - y['selection'],
                               x['transformation'] - y['transformation'],
                               (x['predicted_density'] - y['predicted_density']) -
                               (x['encoding'] - y['encoding'])))
                changes.append(abs(x['signed_error']) - abs(y['signed_error']))
                prediction_deltas.append(x['predicted_density'] - y['predicted_density'])
            discrepancy = max(map(abs, checks))
            close(discrepancy, 0, 'Paired shared-term identity failed')
            out.append(dict(budget_bytes=budget, window=window,
                            cell_bits=a[0]['cell_bits'] * factor, cells=len(aa),
                            adaptive_minus_uniform_mae=fsum(changes) / len(aa),
                            mean_absolute_paired_loss_change=fsum(map(abs, changes)) / len(aa),
                            mean_signed_prediction_change=fsum(prediction_deltas) / len(aa),
                            adaptive_lower_loss_cells=sum(x < -TOLERANCE for x in changes),
                            adaptive_higher_loss_cells=sum(x > TOLERANCE for x in changes),
                            tied_loss_cells=sum(abs(x) <= TOLERANCE for x in changes),
                            max_shared_term_discrepancy=discrepancy))
    return out
