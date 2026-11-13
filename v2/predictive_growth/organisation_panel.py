"""Strict adapters and multiscale density diagnostics for archived B24 cells."""
import hashlib
import json
from pathlib import Path
import csv
from statistics import median


CELL_BITS = 1 << 20
SCALES = (1, 2, 4, 8, 16, 32)


def subset_one_bounds(length, ones, selected):
    """Sharp count bounds for one selected subset, not a joint multi-output bound."""
    if (any(type(x) is not int for x in (length, ones, selected))
            or not 0 <= ones <= length or not 0 <= selected <= length):
        raise ValueError('Invalid integer source-cell support')
    return max(0, ones - (length - selected)), min(ones, selected)


def collapse_one_bounds(length, lower_ones, upper_ones):
    """AND of a nonempty binary run given an identified one-count interval."""
    if (any(type(x) is not int for x in (length, lower_ones, upper_ones))
            or not 1 <= length or not 0 <= lower_ones <= upper_ones <= length):
        raise ValueError('Invalid collapse count interval')
    if lower_ones == length:
        return 1, 1
    if upper_ones < length:
        return 0, 0
    return 0, 1


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def load_saved_panel(counts_path, predictions_path, history_path):
    paths = [Path(counts_path), Path(predictions_path), Path(history_path)]
    for path in paths:
        if path.name not in ('fine_counts.json', 'predictions_before_payload.json',
                             'predictions_before_log.json') or path.stat().st_size > 16 * 1024**2:
            raise ValueError(f'Unexpected or oversized saved input: {path}')
    counts, predictions, history = [json.loads(path.read_text(encoding='utf-8')) for path in paths]
    history24 = next(row for row in history if row['depth'] == 24)
    if (counts['observable_bits'] != history24['observable']
            or counts['compressed_sha256'] != predictions['source_sha256']):
        raise ValueError('Archived source identities or support lengths disagree')
    windows = predictions['windows']
    vectors = counts['counts']
    if len(windows) != 6 or len(vectors) != 6:
        raise ValueError('Expected the six registered B24 windows')
    panel = []
    for index, (window, vector) in enumerate(zip(windows, vectors)):
        start, stop = window['start'], window['stop']
        if (window['window'] != index or not isinstance(start, int) or not isinstance(stop, int)
                or stop - start != 256 * CELL_BITS or stop > counts['observable_bits']
                or len(vector) != 256 or any(type(value) is not int or not 0 <= value <= CELL_BITS
                                              for value in vector)):
            raise ValueError(f'Invalid saved window {index}')
        if index and start < panel[-1]['stop']:
            raise ValueError('Saved windows overlap')
        panel.append(dict(id=f'B24-fine-{index}', variant='B', depth=24,
                          reference_depth=23, start=start, stop=stop, cell_bits=CELL_BITS,
                          counts=vector, target_role='retrospective-evaluation',
                          evidence_origin='payload-count',
                          independent_measurement=True, copy_group='B-ancestry'))
    return dict(schema_version=1, panel=panel,
                input_identities={path.name: digest(path) for path in paths},
                source_sha256=counts['compressed_sha256'],
                observable_bits=counts['observable_bits'])


def inventory_growth(run_dir):
    """Index exact archived profile supports, without opening any snapshot payload."""
    run = Path(run_dir)
    manifest = run / 'manifest.json'
    if not manifest.is_file() or manifest.stat().st_size > 16 * 1024**2:
        raise ValueError('Missing or oversized archived growth manifest')
    rows = []
    for depth in range(19, 25):
        path = run / f'B{depth}' / 'result.json'
        if not path.is_file() or path.stat().st_size > 16 * 1024**2:
            rows.append(dict(depth=depth, status='unavailable', reason='missing-or-oversized-result'))
            continue
        record = json.loads(path.read_text(encoding='utf-8'))
        profiles = []
        for label, entry in sorted(record['profiles'].items()):
            start, stop, counts = entry['start'], entry['stop'], entry['counts']
            if (type(start) is not int or type(stop) is not int or not 0 <= start < stop
                    or not isinstance(counts, list) or not counts):
                raise ValueError(f'Invalid B{depth}/{label} support')
            edges = [start + i * (stop - start) // len(counts) for i in range(len(counts) + 1)]
            if any(type(value) is not int or not 0 <= value <= edges[i + 1] - edges[i]
                   for i, value in enumerate(counts)):
                raise ValueError(f'Invalid B{depth}/{label} counts')
            profiles.append(dict(label=label, start=start, stop=stop, cells=len(counts),
                                 cell_edges_rule='start+floor(i*(stop-start)/cells)',
                                 ones=sum(counts), evidence_origin='archived-payload-count',
                                 result_field=f'profiles.{label}.counts',
                                 exact_rebin_requires_matching_edges=True))
        rows.append(dict(depth=depth, status='available', source_sha256=record['compressed_sha256'],
                         result_path=str(path.resolve()), result_sha256=digest(path),
                         profiles=profiles))
    return dict(run_dir=str(run.resolve()), manifest_sha256=digest(manifest),
                depths=rows, snapshot_payload_reads=0,
                note='Support inventory only; cross-depth bins are not interchangeable or independent replicates')


def aggregate(counts, factor):
    if factor not in SCALES or len(counts) % factor:
        raise ValueError('Unsupported rebinning; only exact adjacent sums allowed')
    return [sum(counts[i:i + factor]) for i in range(0, len(counts), factor)]


def dyadic_variance(counts, cell_bits):
    if not counts or len(counts) & (len(counts) - 1):
        raise ValueError('Dyadic diagnostic requires power-of-two cell count')
    widths = [cell_bits] * len(counts)
    means = [value / cell_bits for value in counts]
    energy = {}
    total_width = sum(widths)
    while len(means) > 1:
        parent_means = []
        parent_widths = []
        value = 0.0
        for i in range(0, len(means), 2):
            left, right = widths[i], widths[i + 1]
            value += (left * right / ((left + right) * total_width)) * (means[i] - means[i + 1]) ** 2
            parent_means.append((left * means[i] + right * means[i + 1]) / (left + right))
            parent_widths.append(left + right)
        energy[str(parent_widths[0])] = value
        means, widths = parent_means, parent_widths
    return energy


def diagnostics(panel):
    output = []
    for window in panel['panel']:
        counts = window['counts']
        mean = sum(counts) / (len(counts) * CELL_BITS)
        variance = sum((value / CELL_BITS - mean) ** 2 for value in counts) / len(counts)
        energies = dyadic_variance(counts, CELL_BITS)
        if abs(sum(energies.values()) - variance) > 1e-14:
            raise AssertionError('Weighted dyadic energy fails variance identity')
        output.append(dict(id=window['id'], mean_density=mean, variance=variance,
                           weighted_haar_variance_contribution=energies,
                           exact_aggregate_ones={str(CELL_BITS * factor): aggregate(counts, factor)
                                                 for factor in SCALES},
                           copy_coverage='not-computed',
                           claim='retrospective observed field; no causal inference from energy alone'))
    return output


def decomposition(panel, coverage_path):
    """Exact retrospective additive decomposition; never a future forecast."""
    path = Path(coverage_path)
    manifest_path = path.parent / 'manifest.json'
    if path.name != 'coverage.csv' or not manifest_path.is_file():
        raise ValueError('Expected a completed trace coverage.csv with its manifest')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['stage'] != 'trace' or manifest['artifacts'].get('coverage.csv') != digest(path):
        raise ValueError('Coverage identity differs from its completed trace manifest')
    with path.open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 6 * 256:
        raise ValueError('Decomposition requires all six complete windows')
    output = []
    for window in panel['panel']:
        subset = [row for row in rows if row['window'] == window['id']]
        if len(subset) != 256:
            raise ValueError(f'Missing coverage cells for {window["id"]}')
        subset.sort(key=lambda row: int(row['cell']))
        copied, transformed, literal = [], [], []
        mass = dict(copied=0, transformed=0, literal=0)
        for index, (row, observed) in enumerate(zip(subset, window['counts'])):
            if (int(row['cell']) != index or int(row['start']) != window['start'] + index * CELL_BITS
                    or int(row['stop']) != window['start'] + (index + 1) * CELL_BITS
                    or int(row['ones']) != observed or int(row['unknown']) != 0):
                raise ValueError('Coverage support, observation or certification differs from saved panel')
            values = {name: int(row[name]) for name in mass}
            if sum(values.values()) != CELL_BITS:
                raise ValueError('Causal class mass does not partition cell')
            for name, value in values.items():
                mass[name] += value
            cp = int(row['copied_ones'])
            li = int(row['literal_ones'])
            tr = int(row['transformed_ones'])
            if cp + li + tr != observed:
                raise ValueError('Independent causal and observed one-counts disagree')
            if not 0 <= cp <= values['copied'] or not 0 <= li <= values['literal'] or not 0 <= tr <= values['transformed']:
                raise ValueError('Copied/literal ones do not admit observed transformed remainder')
            copied.append(cp)
            literal.append(li)
            transformed.append(tr)
        components = {'copied': copied, 'transformed': transformed, 'literal': literal}
        variances = {name: dyadic_variance(vector, CELL_BITS) for name, vector in components.items()}
        observed_energy = dyadic_variance(window['counts'], CELL_BITS)
        widths = sorted(observed_energy, key=int)
        cross = {width: observed_energy[width] - sum(variances[name][width] for name in components)
                 for width in widths}
        mean = {name: sum(vector) / (256 * CELL_BITS) for name, vector in components.items()}
        survival = [int(row['copied']) / CELL_BITS for row in subset]
        retained = [cp / int(row['copied']) if int(row['copied']) else None
                    for cp, row in zip(copied, subset)]
        if all(value is not None for value in retained):
            fbar = sum(survival) / len(survival)
            dbar = sum(copied) / sum(int(row['copied']) for row in subset)
            observed = [value / CELL_BITS for value in window['counts']]
            baseline = median(observed)
            factor_probe = dict(status='available-retrospective-only',
                                survival_fraction_range=[min(survival), max(survival)],
                                retained_one_density_range=[min(retained), max(retained)],
                                constant_density=dbar,
                                constant_survival_fraction=fbar,
                                constant_profile_mae=sum(abs(y - baseline) for y in observed) / 256,
                                survival_only_mae=sum(abs(y - f * dbar)
                                                      for y, f in zip(observed, survival)) / 256,
                                retained_density_only_mae=sum(abs(y - fbar * d)
                                                              for y, d in zip(observed, retained)) / 256,
                                caveat='Both factors are learned from the same observed window; not predictions')
        else:
            factor_probe = dict(status='unavailable-zero-copied-cell')
        output.append(dict(id=window['id'], output_mass=mass,
                           mean_density_components=mean, observed_energy=observed_energy,
                           component_energy=variances, covariance_cross_term=cross,
                           transformed_ones=sum(transformed), copied_ones=sum(copied),
                           factor_probe=factor_probe,
                           note='Exact retrospective identity; independent colored and saved one-counts match. This is not a predictor.'))
    return output
