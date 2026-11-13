"""Retrospective B23 source-state prediction with a separately priced B24 plan."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from statistics import median
import time

import psutil

from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.historical_rope import Rope, legacy_hybrid_pass
from v2.predictive_growth.organisation_panel import digest
from v2.predictive_growth.organisation_prediction import (
    BUDGETS, CELL_BITS, adaptive_state, decode_state, predict_cell,
    sanitize_plan_cell, uniform_state,
)


REPO = Path(__file__).resolve().parent
GRID_SHA256 = '4DA14467570FF19A557C3641A9E49BF299BDE37DEBA790ECF1A88F1D3CA900FC'
GRID = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\organisation_transport\B24_full_grid_20260924')
PROFILE = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\b_growth_forecast\production_20260919\B23\result.json')
HISTORY = REPO / 'results/hsi_v2/growth_blocks/historical_reconstruction_20260921_v2/predictions_before_log.json'
COUNTS = REPO / 'results/hsi_v2/compact_lineage/prepare_20260923/fine_counts.json'
PLAN = REPO.parent / 'docs/HSI_v2_B_Organisation_Conditional_Prediction_Plan_v0.1.md'
CODE = [Path(__file__), REPO / 'v2/predictive_growth/organisation_prediction.py',
        REPO / 'v2/predictive_growth/historical_first_pass.py',
        REPO / 'v2/predictive_growth/historical_rope.py',
        REPO / 'v2/predictive_growth/historical_hybrid.py',
        REPO / 'v2/predictive_growth/block_probe.py',
        REPO / 'v2/predictive_growth/organisation_panel.py']
FIELDS = ('model', 'budget_bytes', 'window', 'cell', 'target_start',
          'predicted_density', 'lower_density', 'upper_density', 'unresolved_fraction')


def write_json(path, data):
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def source_b23():
    """Stop at B23; never construct or count the B24 evaluation target."""
    rope = Rope(max_nodes=1_000_000, max_seconds=1800, rss_limit=8 * 1024**3)
    graph, initial_frame = frame_after_prefix(21)
    frame = rope.import_blocks(graph, initial_frame)
    base = rope.sub(frame, 1, rope.nodes[frame].chars - 2)
    for depth in (22, 23):
        pieces = [base]
        for number in range(1, 101):
            rope.guard()
            pieces.append(frame)
            following, changed, _ = legacy_hybrid_pass(rope, frame)
            if not changed or rope.nodes[following].chars <= 1:
                terminal = following
                break
            frame = following
        else:
            raise RuntimeError(f'B{depth} historical pass ceiling reached')
        snapshot = rope.join(pieces)
        print(f'[source] B@{depth}: {rope.nodes[snapshot].bits:,} observable bits; '
              f'{len(rope.nodes):,} symbolic nodes', flush=True)
        if depth == 23:
            return rope, snapshot
        terminal_node = rope.nodes[terminal]
        state = rope.literals[str(int(terminal_node.ones == terminal_node.bits))]
        base = rope.cat(snapshot, state)
        frame = rope.join([rope.literals['('], base, rope.literals[')'], rope.literals['1']])
    raise AssertionError('B23 construction did not finish')


def load_plan(grid):
    path = grid / 'manifest.json'
    if digest(path) != GRID_SHA256:
        raise ValueError('The archived full-grid manifest identity differs')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('stage') != 'full-address-transport-grid' or manifest.get('status') != 'certified':
        raise ValueError('The archived address grid is not certified')
    identity = grid / 'grid_identity.json'
    if digest(identity) != manifest['artifacts']['grid_identity.json']:
        raise ValueError('Grid identity file differs from the manifest')
    record = json.loads(identity.read_text(encoding='utf-8'))
    if (record['source_depth'], record['target_depth'], record['cell_bits'], record['windows']) != (23, 24, CELL_BITS, 6):
        raise ValueError('Grid source, target or geometry differs')
    rows = []
    for window in range(6):
        for cell in range(256):
            stem = f'w{window}/cell{cell:03d}'
            cell_manifest = grid / stem / 'cell_manifest.json'
            summary = grid / stem / 'summary.json'
            if digest(cell_manifest) != manifest['artifacts'].get(f'{stem}/cell_manifest.json'):
                raise ValueError(f'Grid cell-manifest hash differs: {stem}')
            nested = json.loads(cell_manifest.read_text(encoding='utf-8'))
            if digest(summary) != nested['artifacts'].get('summary.json'):
                raise ValueError(f'Grid cell-summary hash differs: {stem}')
            row = sanitize_plan_cell(json.loads(summary.read_text(encoding='utf-8')),
                                     window, cell)
            if cell and row['target_start'] != rows[-1]['target_start'] + CELL_BITS:
                raise ValueError(f'Noncontiguous target cells in window {window}')
            rows.append(row)
        print(f'[plan] {window + 1}/6 registered windows sanitized; '
              'retrospective one-counts discarded', flush=True)
    return rows


def source_counter(rope, root):
    prefixes = {0: 0, rope.nodes[root].bits: rope.nodes[root].ones}

    def prefix(stop):
        if stop not in prefixes:
            prefixes[stop] = rope.prefix_ones(root, stop)
        return prefixes[stop]

    return lambda start, stop: prefix(stop) - prefix(start)


def predict(rows, states, run):
    path = run / 'predictions.csv'
    temporary = path.with_name(path.name + '.partial')
    with temporary.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for model, budget, payload in states:
            length, segments = decode_state(payload)
            cache = {}
            ends = [stop for _, stop, _ in segments]
            for row in rows:
                result = predict_cell(length, segments, row, cache, ends)
                writer.writerow(dict(model=model, budget_bytes=budget, window=row['window'],
                                     cell=row['cell'], target_start=row['target_start'],
                                     **{key: result[key] for key in FIELDS[5:]}))
            print(f'[predict] {model} / {budget // 1024} KiB: {len(rows):,} cells; '
                  f'{len(payload):,} state bytes; {len(cache):,} source cells queried', flush=True)
    temporary.replace(path)
    return path


def prepare(args):
    started = time.monotonic()
    run = args.run_dir.resolve()
    if run.exists():
        raise ValueError('Use a new prediction directory; existing runs are immutable')
    print('[start] Conditional B23->B24 source-state comparison; no snapshot payload reads', flush=True)
    print('       Exact future plan is a separately priced retrospective oracle, not autonomy', flush=True)
    rows = load_plan(args.grid_dir)
    archive_files = [path for path in args.grid_dir.rglob('*') if path.is_file()]
    archive_bytes = sum(path.stat().st_size for path in archive_files)
    rope, root = source_b23()
    archived = next(row for row in json.loads(HISTORY.read_text(encoding='utf-8'))
                    if row['depth'] == 23)
    node = rope.nodes[root]
    if (node.bits, node.ones) != (archived['observable'], archived['ones']):
        raise ValueError('Symbolic B23 source does not match archived source metadata')
    profile = json.loads(args.source_profile.read_text(encoding='utf-8'))
    full = profile['profiles']['full']
    if (full['start'], full['stop'], sum(full['counts'])) != (0, node.bits, node.ones):
        raise ValueError('Symbolic B23 source differs from the audited B23 full profile')
    count_ones = source_counter(rope, root)
    run.mkdir(parents=True)
    write_json(run / 'plan.json', rows)
    states = []
    state_info = []
    peak_rss = psutil.Process().memory_info().rss
    for model, constructor in (('M_D', uniform_state), ('M_A', adaptive_state)):
        for budget in BUDGETS:
            start = time.monotonic()
            payload = constructor(node.bits, count_ones, budget)
            path = run / f'{model}_{budget // 1024}KiB.bin'
            path.write_bytes(payload)
            _, segments = decode_state(payload)
            states.append((model, budget, payload))
            state_info.append(dict(model=model, budget_bytes=budget, actual_bytes=len(payload),
                                   segments=len(segments), file=path.name,
                                   sha256=digest(path), encode_seconds=time.monotonic() - start))
            rss = psutil.Process().memory_info().rss / 1024**2
            peak_rss = max(peak_rss, int(rss * 1024**2))
            print(f'[encode] {model} {budget // 1024} KiB: {len(segments):,} source segments; '
                  f'{rss:.0f} MiB RAM; {time.monotonic() - started:.1f} s elapsed', flush=True)
    predictions = predict(rows, states, run)
    plan = run / 'plan.json'
    write_json(run / 'summary.json', dict(schema_version=1, role='retrospective-conditional-prediction',
        source_depth=23, target_depth=24, source_observable_bits=node.bits,
        source_ones=node.ones, source_compressed_sha256=profile['compressed_sha256'],
        state_info=state_info,
        sampled_peak_parent_rss_bytes=max(peak_rss, rope.peak_rss),
        plan_rows=len(rows), sanitized_plan_bytes=plan.stat().st_size,
        external_grid_archive_files=len(archive_files),
        external_grid_archive_bytes=archive_bytes,
        external_exact_grid_manifest_sha256=GRID_SHA256,
        external_grid_construction_hours=60.36,
        prediction_sha256=digest(predictions),
        snapshot_payload_reads=0, target_one_counts_used_by_predictor=0,
        warning='M_A is adaptive density, not lineage M_L; exact target-derived plan is extra side information'))
    artifacts = {path.name: digest(path) for path in run.iterdir() if path.is_file()}
    write_json(run / 'manifest.json', dict(schema_version=1, stage='prepare',
        created_utc=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(), elapsed_seconds=time.monotonic() - started,
        sampled_parent_rss_bytes=psutil.Process().memory_info().rss,
        inputs=dict(grid_manifest=GRID_SHA256, source_history=digest(HISTORY),
                    source_profile=digest(args.source_profile), plan=digest(PLAN)),
        code={str(path.relative_to(REPO)): digest(path) for path in CODE},
        artifacts=artifacts))
    print(f'[completed] Predictions frozen; {len(rows):,} target cells x {len(states)} states; '
          f'{time.monotonic() - started:.1f} s', flush=True)
    print('Output:', run)
    print('Manifest SHA-256:', digest(run / 'manifest.json'))
    print('STOP: evaluate with a separate command; do not tune states after opening answers', flush=True)


def score_rows(predictions, counts):
    """Score only after a complete immutable prediction panel exists."""
    by_group = {}
    for row in predictions:
        key = row['model'], int(row['budget_bytes']), int(row['window'])
        by_group.setdefault(key, []).append(row)
    expected = {(model, budget, window) for model in ('M_D', 'M_A')
                for budget in BUDGETS for window in range(6)}
    if set(by_group) != expected:
        raise ValueError('Prediction panel has missing or extra model/budget/window groups')
    out = []
    for (model, budget, window), rows in sorted(by_group.items()):
        if len(rows) != 256 or [int(row['cell']) for row in rows] != list(range(256)):
            raise ValueError('Prediction cells are missing, duplicated or out of order')
        actual = counts[window]
        for factor in (1, 2, 4, 8, 16, 32):
            obs = [sum(actual[i:i + factor]) / (factor * CELL_BITS)
                   for i in range(0, 256, factor)]
            pred = [sum(float(row['predicted_density']) for row in rows[i:i + factor]) / factor
                    for i in range(0, 256, factor)]
            lo = [sum(float(row['lower_density']) for row in rows[i:i + factor]) / factor
                  for i in range(0, 256, factor)]
            hi = [sum(float(row['upper_density']) for row in rows[i:i + factor]) / factor
                  for i in range(0, 256, factor)]
            if any(not 0 <= a <= b <= 1 for a, b in zip(lo, hi)) or any(
                    not a <= y <= b for a, y, b in zip(lo, obs, hi)):
                raise ValueError('Observed count escapes a claimed identification bound')
            error = sum(abs(a - b) for a, b in zip(obs, pred)) / len(obs)
            constant = median(obs)
            baseline = sum(abs(a - constant) for a in obs) / len(obs)
            out.append(dict(model=model, budget_bytes=budget, window=window,
                            cell_bits=factor * CELL_BITS, mean_absolute_error=error,
                            best_constant_error=baseline,
                            shape_skill=(None if baseline == 0 else 1 - error / baseline),
                            observed_variation=max(obs) - min(obs),
                            predicted_variation=max(pred) - min(pred),
                            maximum_absolute_error=max(abs(a - b) for a, b in zip(obs, pred)),
                            signed_bias=sum(b - a for a, b in zip(obs, pred)) / len(obs),
                            bound_coverage=len(obs), cells=len(obs)))
    return out


def evaluate(args):
    started = time.monotonic()
    run = args.run_dir.resolve()
    if run.exists():
        raise ValueError('Use a new evaluation directory; frozen predictions stay immutable')
    source = args.prepare_manifest.resolve()
    manifest = json.loads(source.read_text(encoding='utf-8'))
    if manifest.get('stage') != 'prepare' or manifest['inputs']['grid_manifest'] != GRID_SHA256:
        raise ValueError('Expected completed predictions for the certified grid')
    root = source.parent
    for name, expected in manifest['artifacts'].items():
        if digest(root / name) != expected:
            raise ValueError(f'Frozen prediction artifact differs: {name}')
    with (root / 'predictions.csv').open(newline='', encoding='utf-8') as stream:
        predictions = list(csv.DictReader(stream))
    observed = json.loads(COUNTS.read_text(encoding='utf-8'))
    identity = json.loads((args.grid_dir / 'grid_identity.json').read_text(encoding='utf-8'))
    if digest(COUNTS) != identity['inputs']['fine_counts.json']:
        raise ValueError('Observed B24 panel identity differs from the exact grid')
    scores = score_rows(predictions, observed['counts'])
    run.mkdir(parents=True)
    write_json(run / 'scores.json', scores)
    outcomes = []
    for window in range(6):
        d = next(row for row in scores if row['model'] == 'M_D' and row['budget_bytes'] == 64 << 10
                 and row['window'] == window and row['cell_bits'] == CELL_BITS)
        a = next(row for row in scores if row['model'] == 'M_A' and row['budget_bytes'] == 64 << 10
                 and row['window'] == window and row['cell_bits'] == CELL_BITS)
        improved = (d['best_constant_error'] > 0 and a['mean_absolute_error'] <= 0.9 * d['mean_absolute_error']
                    and a['shape_skill'] is not None and a['shape_skill'] >= 0.1)
        outcomes.append(dict(window=window, adaptive_density_improved=improved,
                             reference_error=d['mean_absolute_error'],
                             adaptive_error=a['mean_absolute_error'],
                             adaptive_shape_skill=a['shape_skill']))
    status = ('all-six-improved' if all(row['adaptive_density_improved'] for row in outcomes)
              else 'mixed' if any(row['adaptive_density_improved'] for row in outcomes)
              else 'non-improving')
    write_json(run / 'summary.json', dict(schema_version=1, outcome=status,
        scope='retrospective conditional M_D versus adaptive-density M_A; not M_L or autonomous',
        windows=outcomes, scores=len(scores), target_origin='saved-payload-count',
        no_significance_claim=True, prediction_manifest_sha256=digest(source),
        observed_counts_sha256=digest(COUNTS)))
    report = ['# B@23 -> B@24 conditional density readout', '',
              f'Outcome: `{status}`. Retrospective comparison with the exact B@24 operation plan '
              'supplied to both models. M_A is adaptive density, not a lineage-aware M_L or '
              'an autonomous forecast. No p-value or fractality claim.', '',
              '| Window | M_D 64 KiB error | M_A 64 KiB error | M_A shape skill | Improved |',
              '| --- | ---: | ---: | ---: | --- |']
    for row in outcomes:
        skill = 'unavailable' if row['adaptive_shape_skill'] is None else f'{row["adaptive_shape_skill"]:.6f}'
        report.append(f'| {row["window"]} | {row["reference_error"]:.8f} | '
                      f'{row["adaptive_error"]:.8f} | {skill} | '
                      f'{"yes" if row["adaptive_density_improved"] else "no"} |')
    report += ['', 'All 216 model/budget/window/scale rows, variation, bounds, bias and '
               'maximum errors are in `scores.json`. State bytes and the separate 60.36 h '
               'exact-plan construction cost are recorded in the prepare summary.']
    (run / 'report.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    write_json(run / 'manifest.json', dict(schema_version=1, stage='evaluate',
        created_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.monotonic() - started,
        inputs=dict(prepare_manifest=digest(source), fine_counts=digest(COUNTS)),
        code={str(path.relative_to(REPO)): digest(path) for path in CODE},
        artifacts={path.name: digest(path) for path in run.iterdir() if path.is_file()}))
    print(f'[completed] {len(scores)} rows; conditional adaptive-density outcome: {status}', flush=True)
    print('Output:', run)
    print('Manifest SHA-256:', digest(run / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'evaluate'), required=True)
    parser.add_argument('--grid-dir', type=Path, default=GRID)
    parser.add_argument('--source-profile', type=Path, default=PROFILE)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--prepare-manifest', type=Path)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(f'Plan: {args.stage}; output {args.run_dir.resolve()}; --execute required')
        return 0
    if args.stage == 'prepare':
        if args.prepare_manifest:
            parser.error('--prepare-manifest belongs to evaluate only')
        prepare(args)
    else:
        if not args.prepare_manifest:
            parser.error('evaluate requires --prepare-manifest')
        evaluate(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
