"""Locate frozen conditional-prediction errors without repeating B24 tracing."""

import argparse
import csv
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import time

from hsi_v2_b_organisation_prediction import (
    CODE as SOURCE_CODE, COUNTS, GRID, GRID_SHA256, HISTORY, PROFILE,
    source_b23, source_counter,
)
from v2.predictive_growth.organisation_error_accounting import (
    TOLERANCE, account_cell, close, paired_comparisons, scale_accounting, validate_means,
)
from v2.predictive_growth.organisation_prediction import (
    BUDGETS, CELL_BITS, decode_state, predict_cell, sanitize_plan_cell, source_cell_estimate,
)
from v2.predictive_growth.runtime import Budget, atomic, check_manifest, digest, lock, read, sha


REPO = Path(__file__).resolve().parent
PREPARE = Path(r'D:\Iban\Projectes\HSI\results\hsi_v2\organisation_prediction\B23_B24_prepare_20260927\manifest.json')
PREPARE_SHA = '3A9F39FCF1C43FAD62F6F88D186D4EEB72F4427CC4B12E82C918820AA202F19B'
COUNTS_SHA = 'C2949CFBB32D7C3990F9F88C456BDA166FEEDF83318AA9D16BAC0BC50C0135D1'
PLAN = REPO.parent / 'docs/HSI_v2_B_Operation_State_Closure_Programme_v0.1.md'
CODE = list(dict.fromkeys([Path(__file__), *SOURCE_CODE,
    REPO / 'v2/predictive_growth/organisation_error_accounting.py',
    REPO / 'v2/predictive_growth/runtime.py']))


def artifact(root, manifest, name):
    path = (root / name).resolve()
    if root.resolve() not in path.parents or sha(path) != manifest['artifacts'].get(name):
        raise ValueError(f'Artifact path or identity differs: {name}')
    return path


def load_inputs(prepare_path, grid, counts_path):
    if sha(prepare_path) != PREPARE_SHA or sha(grid / 'manifest.json') != GRID_SHA256:
        raise ValueError('Expected the pinned completed prepare/grid manifests')
    if sha(counts_path) != COUNTS_SHA:
        raise ValueError('Saved fine-count identity differs')
    prepared, transport = read(prepare_path), read(grid / 'manifest.json')
    if prepared.get('stage') != 'prepare' or prepared['inputs']['grid_manifest'] != GRID_SHA256:
        raise ValueError('Wrong prediction stage or grid link')
    if transport.get('status') != 'certified' or transport.get('stage') != 'full-address-transport-grid':
        raise ValueError('Expected certified address transport')
    root = prepare_path.parent
    for name in prepared['artifacts']:
        artifact(root, prepared, name)
    summary = read(root / 'summary.json')
    plan = read(root / 'plan.json')
    observed = read(counts_path)
    grid_identity = read(artifact(grid, transport, 'grid_identity.json'))
    if (grid_identity['source_depth'], grid_identity['target_depth'],
            grid_identity['cell_bits'], grid_identity['windows']) != (23, 24, CELL_BITS, 6):
        raise ValueError('Grid geometry differs')
    if grid_identity['inputs']['fine_counts.json'] != COUNTS_SHA:
        raise ValueError('Grid refers to other observations')
    if (summary['source_depth'], summary['target_depth'], len(plan)) != (23, 24, 1536):
        raise ValueError('Wrong prediction domain')
    if len(observed['counts']) != 6 or any(len(row) != 256 for row in observed['counts']):
        raise ValueError('Incomplete saved count panel')
    masses = []
    for window in range(6):
        for cell in range(256):
            stem = f'w{window}/cell{cell:03d}'
            nested = read(artifact(grid, transport, stem + '/cell_manifest.json'))
            raw = read(artifact(grid / stem, nested, 'summary.json'))
            clean = json.loads(json.dumps(sanitize_plan_cell(raw, window, cell)))
            pos = window * 256 + cell
            if clean != plan[pos]:
                raise ValueError(f'Frozen plan disagrees with certified grid: {stem}')
            if cell and clean['target_start'] != plan[pos - 1]['target_start'] + CELL_BITS:
                raise ValueError('Noncontiguous target cells')
            truth = observed['counts'][window][cell]
            if type(truth) is not int or not 0 <= truth <= CELL_BITS:
                raise ValueError('Invalid integer target count')
            if raw['saved_cell_ones'] != truth or raw.get('symbolic_ones', truth) != truth:
                raise ValueError('Certified transport and saved observations disagree')
            masses.append(raw['mass'])
        print(f'[inputs] {window + 1}/6 windows checked; saved summaries only, no leaf retracing', flush=True)
    states = []
    seen = set()
    for info in summary['state_info']:
        key = info['model'], info['budget_bytes']
        if key in seen:
            raise ValueError('Duplicate frozen state')
        seen.add(key)
        path = artifact(root, prepared, info['file'])
        payload = path.read_bytes()
        length, segments = decode_state(payload)
        if (length != summary['source_observable_bits'] or len(payload) != info['actual_bytes']
                or len(payload) > info['budget_bytes'] or sha(path) != info['sha256']):
            raise ValueError('Frozen source state identity/length differs')
        states.append((key[0], key[1], segments))
    if seen != {(model, budget) for model in ('M_D', 'M_A') for budget in BUDGETS}:
        raise ValueError('Expected all six frozen source states')
    predictions = {}
    with (root / 'predictions.csv').open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = row['model'], int(row['budget_bytes']), int(row['window']), int(row['cell'])
            if key in predictions:
                raise ValueError('Duplicate frozen prediction')
            predictions[key] = row
    expected = {(m, b, w, c) for m, b in seen for w in range(6) for c in range(256)}
    if set(predictions) != expected:
        raise ValueError('Incomplete frozen prediction panel')
    return dict(prepared=prepared, summary=summary, plan=plan, masses=masses,
                observed=observed['counts'], states=states, predictions=predictions)


def checkpoint_read(path, identity, indices, length):
    if not path.exists():
        return [], {}
    checkpoint = read(path)
    payload = checkpoint['payload']
    if checkpoint['identity_sha256'] != digest(identity) or checkpoint['payload_sha256'] != digest(payload):
        raise ValueError('Source-mean checkpoint identity or content changed')
    validate_means(payload['records'], indices, length, CELL_BITS)
    return payload['records'], payload['cost']


def checkpoint_write(path, identity, records, cost):
    payload = dict(records=records, cost=cost)
    atomic(path, dict(identity_sha256=digest(identity), payload_sha256=digest(payload), payload=payload))


def query_means(run, identity, data, budget):
    indices = sorted({index for row in data['plan'] for index, _ in row['source_cells']})
    length = data['summary']['source_observable_bits']
    path = run / 'source_means.json'
    records, cost = checkpoint_read(path, identity, indices, length)
    done = validate_means(records, indices, length, CELL_BITS)
    print(f'[resume] {len(done):,}/{len(indices):,} source means verified; interrupted query restarts', flush=True)
    if len(done) == len(indices):
        return done, cost
    started = time.monotonic()
    print('[source] Rebuilding the compact B23 symbolic source; no B24 or raw snapshot construction', flush=True)
    rope, root = source_b23()
    node = rope.nodes[root]
    if (node.bits, node.ones) != (length, data['summary']['source_ones']):
        raise ValueError('Symbolic source differs from frozen source identity')
    count = source_counter(rope, root)
    cost = dict(symbolic_builds=cost.get('symbolic_builds', 0) + 1,
                build_seconds=cost.get('build_seconds', 0) + time.monotonic() - started,
                query_seconds=cost.get('query_seconds', 0),
                peak_symbolic_nodes=max(cost.get('peak_symbolic_nodes', 0), len(rope.nodes)),
                sampled_peak_rss_bytes=max(cost.get('sampled_peak_rss_bytes', 0), rope.peak_rss))
    checkpoint_write(path, identity, records, cost)
    start = tick = time.monotonic()
    completed_this_session = 0
    total_this_session = len(indices) - len(done)
    for index in indices:
        if index in done:
            continue
        a, b = index * CELL_BITS, min(length, (index + 1) * CELL_BITS)
        if a >= b:
            raise ValueError('Source reference outside domain')
        ones = count(a, b)
        if type(ones) is not int or not 0 <= ones <= b - a:
            raise ValueError('Source oracle returned invalid integer count')
        records.append(dict(cell=index, start=a, stop=b, ones=ones))
        completed_this_session += 1
        if completed_this_session % 64 == 0:
            rope.guard()
            budget.show('source means this session', completed_this_session,
                        total_this_session, 1, start)
        if completed_this_session % 256 == 0 or completed_this_session == total_this_session:
            now = time.monotonic()
            cost['query_seconds'] += now - tick
            tick = now
            cost['sampled_peak_rss_bytes'] = max(cost['sampled_peak_rss_bytes'], budget.sample(), rope.peak_rss)
            checkpoint_write(path, identity, sorted(records, key=lambda row: row['cell']), cost)
    budget.show('source means this session', completed_this_session, total_this_session, 0, start, True)
    return validate_means(records, indices, length, CELL_BITS), cost


def make_accounting(data, exact, budget):
    rows = []
    length = data['summary']['source_observable_bits']
    start = time.monotonic()
    budget.show('frozen states', 0, len(data['states']), 1, start, True)
    for number, (model, size, segments) in enumerate(data['states'], 1):
        ends = [stop for _, stop, _ in segments]
        estimates = {index: source_cell_estimate(length, segments, ends, index)[0] for index in exact}
        predicted_cache = {}
        for plan, mass in zip(data['plan'], data['masses']):
            key = model, size, plan['window'], plan['cell']
            archived = data['predictions'][key]
            if int(archived['target_start']) != plan['target_start']:
                raise ValueError('Frozen prediction uses a different target support')
            frozen = {name: float(archived[name]) for name in
                      ('predicted_density', 'lower_density', 'upper_density', 'unresolved_fraction')}
            recomputed = predict_cell(length, segments, plan, predicted_cache, ends)
            for name in frozen:
                close(frozen[name], recomputed[name], 'Frozen predictor field could not be reproduced')
            result = account_cell(plan, mass, data['observed'][plan['window']][plan['cell']],
                                  estimates, exact, frozen, CELL_BITS)
            rows.append(dict(model=model, budget_bytes=size, **result))
        budget.show('frozen states', number, len(data['states']), int(number < len(data['states'])), start, True)
    return rows


def run(args):
    started = time.monotonic()
    output = args.run_dir.resolve()
    print('[start] Retrospective E/S/T accounting; frozen models unchanged; one shared symbolic source', flush=True)
    print('Output:', output)
    print('Resume:', subprocess.list2cmdline([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]]), flush=True)
    print('Limits: one worker, 8 GiB sampled RSS; no snapshot payload reads or new transport grid', flush=True)
    data = load_inputs(args.prepare_manifest.resolve(), args.grid_dir.resolve(), args.counts.resolve())
    # Reuse the source identity checks of the frozen prepare, not a new approval round.
    for path, name in ((HISTORY, 'source_history'), (PROFILE, 'source_profile')):
        if sha(path) != data['prepared']['inputs'][name]:
            raise ValueError(f'Archived source provenance differs: {name}')
    identity = dict(schema_version=1, role='retrospective-error-accounting',
                    inputs=dict(prepare_manifest=PREPARE_SHA, grid_manifest=GRID_SHA256,
                                fine_counts=COUNTS_SHA, source_history=sha(HISTORY), source_profile=sha(PROFILE)),
                    code={str(path.relative_to(REPO)): sha(path) for path in CODE},
                    design_sha256=sha(PLAN), tolerance=TOLERANCE, source_depth=23, target_depth=24,
                    source_origin='B23:base-occurrence', cell_bits=CELL_BITS)
    with lock(output):
        if (output / 'manifest.json').exists():
            manifest = check_manifest(output)
            if manifest.get('identity_sha256') != digest(identity):
                raise ValueError('Completed run has different inputs/config/code; use a new directory')
            print('[completed] Existing immutable accounting verified; nothing repeated', flush=True)
            print('Manifest SHA-256:', sha(output / 'manifest.json'))
            return
        if output.exists():
            if not (output / 'identity.json').exists() or read(output / 'identity.json') != identity:
                raise ValueError('Incomplete run identity changed; preserve it and use a new directory')
            allowed = {'identity.json', 'source_means.json', 'events.jsonl', 'progress.json',
                       'cell_accounting.csv', 'scale_accounting.json', 'paired_comparisons.json',
                       'summary.json', 'report.md'}
            if any(not path.is_file() or (path.name not in allowed and not path.name.endswith('.partial'))
                   for path in output.iterdir()):
                raise ValueError('Unexpected file in incomplete run')
        else:
            output.mkdir(parents=True)
            atomic(output / 'identity.json', identity)
        budget = Budget(output, seconds=3600, rss_limit=8 * 2**30)
        try:
            exact, cost = query_means(output, identity, data, budget)
            rows = make_accounting(data, exact, budget)
            scales, pairs = scale_accounting(rows), paired_comparisons(rows)
            if (len(rows), len(scales), len(pairs)) != (9216, 216, 108):
                raise ValueError('Incomplete final accounting panel')
            stream = io.StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            atomic(output / 'cell_accounting.csv', stream.getvalue().encode('utf-8'))
            atomic(output / 'scale_accounting.json', scales)
            atomic(output / 'paired_comparisons.json', pairs)
            summary = dict(outcome='retrospective-error-accounting-completed', cells=len(rows),
                           scales=len(scales), pairs=len(pairs), unique_source_cells=len(exact),
                           max_identity_residual=max(abs(row['identity_residual']) for row in rows),
                           vacuous_individual_bounds=sum(row['bound_width'] == 1 for row in rows),
                           source_diagnostic_cost=cost, exact_mean_artifact_bytes=(output / 'source_means.json').stat().st_size,
                           snapshot_payload_reads=0, new_transport_queries=0,
                           source_means_are_extra_information=True, no_scientific_winner_classification=True)
            atomic(output / 'summary.json', summary)
            report = ('# Conditional error accounting\n\n'
                      'Retrospective diagnostic, not a new predictor or a reclassification of the frozen outcome.\n\n'
                      f'{len(rows):,} fine rows, {len(scales)} scale rows, {len(pairs)} paired comparisons.\n'
                      f'{len(exact):,} exact source-cell means are extra diagnostic information, outside the old state budget.\n\n'
                      'E + S + T = signed prediction error. Absolute components do not allocate shares of MAE. '
                      'S is selection relative to whole-source-cell means, not proof explicit addresses are the only remedy. '
                      'The common T term cancels from signed model differences, not from nonlinear loss comparisons.\n\n'
                      'All prior targets are exposed. No p-values, autonomous prediction, physical or fractal claim. '
                      'An interval [0,1] is vacuous; coverage of it is not predictive evidence. '
                      'Inspect all six windows and budgets; do not select a successor by a pooled winning error component.\n')
            atomic(output / 'report.md', report.encode('utf-8'))
            budget.show('completed', len(rows), len(rows), 0, budget.started, True)
            atomic(output / 'progress.json', dict(read(output / 'progress.json'), status='completed'))
            # Orphaned atomic temporary files are preserved, not silently removed.
            artifacts = {path.name: sha(path) for path in output.iterdir() if path.is_file()}
            atomic(output / 'manifest.json', dict(schema_version=1, stage='error-accounting', status='completed',
                   identity_sha256=digest(identity), created_utc=datetime.now(timezone.utc).isoformat(),
                   python=platform.python_version(), platform=platform.platform(), argv=sys.argv,
                   elapsed_seconds=time.monotonic() - started, sampled_peak_rss_bytes=budget.peak,
                   artifacts=artifacts))
        except BaseException as exc:
            atomic(output / 'progress.json', dict(status='stopped', error=repr(exc), elapsed_seconds=budget.elapsed))
            print(f'[stopped] {exc}\nKeep {output}; resolve the cause, then repeat the same command.', flush=True)
            raise
    print('Outcome:', summary['outcome'])
    print('Manifest SHA-256:', sha(output / 'manifest.json'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--prepare-manifest', type=Path, default=PREPARE)
    parser.add_argument('--grid-dir', type=Path, default=GRID)
    parser.add_argument('--counts', type=Path, default=COUNTS)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print('Plan: all six frozen states; 1536 cells; exact referenced B23 means; E/S/T accounting.')
        print('No new HSI data read. No output written. --execute required after bounded code review.')
        return 0
    run(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
