"""Exact, resumable B24->B23 address transport for all registered fine cells."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import psutil

from hsi_v2_b_organisation_dynamics import COUNTS, HISTORY, PREDICTIONS
from hsi_v2_b_organisation_transport import pilot
from hsi_v2_b_organisation_transport_cell import check_tile, write_json
from v2.predictive_growth.organisation_panel import CELL_BITS, digest, load_saved_panel


REPO = Path(__file__).resolve().parent
CODE = (Path(__file__), REPO / 'hsi_v2_b_organisation_transport.py',
        REPO / 'hsi_v2_b_organisation_transport_cell.py',
        REPO / 'hsi_v2_b_organisation_dynamics.py',
        REPO / 'hsi_v2_b_historical_reconstruction.py',
        REPO / 'v2/predictive_growth/historical_rope.py',
        REPO / 'v2/predictive_growth/organisation_trace.py',
        REPO / 'v2/predictive_growth/organisation_panel.py')
CEILINGS = ('Trace view ceiling reached',
            'Compact diagnostic resource ceiling reached',
            'Compact diagnostic time ceiling reached')


def tile_name(offset, bits):
    return f'tile_{offset:07d}_{bits:07d}.json'


def planned_tiles(finished, initial_bits):
    """Reconstruct the binary split tree from immutable certified leaf tiles."""
    spans = sorted((offset, offset + bits) for offset, bits in finished)
    if any(a < 0 or b > CELL_BITS or a >= b for a, b in spans) or any(
            spans[i][1] > spans[i + 1][0] for i in range(len(spans) - 1)):
        raise ValueError('Saved transport tiles overlap or exceed the fine cell')
    pending = []

    def visit(offset, bits):
        if (offset, bits) in finished:
            return
        descendants = [(a, b) for a, b in spans if offset <= a and b <= offset + bits]
        if not descendants:
            pending.append((offset, bits))
            return
        if bits < 2 or bits % 2:
            raise ValueError('Saved tile is not a descendant of the split tree')
        half = bits // 2
        visit(offset, half)
        visit(offset + half, half)

    for offset in range(0, CELL_BITS, initial_bits):
        visit(offset, initial_bits)
    if sum(bits for _, bits in pending) + sum(bits for _, bits in finished) != CELL_BITS:
        raise ValueError('Saved tile set does not fit the full fine cell')
    return pending


def summarize(rows, window, cell):
    """Independently recheck every leaf before granting full-cell status."""
    mass = defaultdict(int)
    sources = defaultdict(int)
    cursor = 0
    for (offset, bits), row in sorted(rows.items()):
        if offset != cursor:
            raise ValueError('Certified leaves overlap or omit a target interval')
        check_tile(row, window, cell, offset, bits)
        cursor += bits
        for key, value in row['trace']['mass'].items():
            mass[key] += value
        for part in row['trace']['source_cells']:
            sources[part['origin'], part['cell']] += part['bits']
    if (cursor != CELL_BITS or mass['unknown'] != 0
            or sum(mass[key] for key in ('copied', 'transformed', 'literal')) != CELL_BITS
            or sum(mass[key] for key in ('copied_ones', 'transformed_ones', 'literal_ones'))
            != window['counts'][cell]
            or sum(sources.values()) != mass['copied']):
        raise ValueError('Cell does not reconcile with saved B24 one-count and causal mass')
    return dict(schema_version=1, status='certified', window=window['id'], cell=cell,
                target_bits=[window['start'] + cell * CELL_BITS,
                             window['start'] + (cell + 1) * CELL_BITS],
                saved_cell_ones=window['counts'][cell], mass=dict(mass),
                source_cells=[dict(origin=origin, cell=source_cell, bits=bits)
                              for (origin, source_cell), bits in sorted(sources.items())],
                leaf_tiles=len(rows), snapshot_payload_reads=0,
                note='Retrospective exact address oracle; not a budgeted predictor')


def worker_tile(window_id, cell, offset, bits, max_visits):
    return pilot(window_id, cell, bits, max_visits, offset=offset, verbose=False)


def split_tile(offset, bits, minimum):
    if bits % 2 or bits // 2 < minimum:
        raise RuntimeError(f'Unresolved tile at [{offset}, {offset + bits}); split floor reached')
    half = bits // 2
    return (offset, half), (offset + half, half)


def resource_sample():
    parent = psutil.Process()
    rss, workers = 0, 0
    for process in (parent, *parent.children(recursive=True)):
        try:
            rss += process.memory_info().rss
            workers += process.pid != parent.pid
        except psutil.Error:
            pass
    return rss, workers


def verified_artifacts(run, manifest):
    return all((run / name).is_file() and digest(run / name) == expected
               for name, expected in manifest['artifacts'].items())


def load_tiles(run, window, cell):
    rows = {}
    for path in run.glob('tile_*.json'):
        parts = path.stem.split('_')
        if len(parts) != 3 or not all(part.isdecimal() for part in parts[1:]):
            raise ValueError(f'Unexpected tile checkpoint: {path}')
        offset, bits = int(parts[1]), int(parts[2])
        if path.name != tile_name(offset, bits):
            raise ValueError(f'Noncanonical tile checkpoint name: {path}')
        row = json.loads(path.read_text(encoding='utf-8'))
        check_tile(row, window, cell, offset, bits)
        rows[offset, bits] = row
    return rows


def run_cell(run, window, cell, args, grid_identity_sha256, progress):
    run.mkdir(parents=True, exist_ok=True)
    manifest_path = run / 'cell_manifest.json'
    rows = load_tiles(run, window, cell)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        expected_names = {'summary.json', *(tile_name(offset, bits) for offset, bits in rows)}
        summary = summarize(rows, window, cell)
        if (manifest.get('status') != 'certified'
                or manifest.get('grid_identity_sha256') != grid_identity_sha256
                or set(manifest.get('artifacts', {})) != expected_names
                or not verified_artifacts(run, manifest)
                or json.loads((run / 'summary.json').read_text(encoding='utf-8')) != summary):
            raise RuntimeError(f'Completed cell manifest differs: {run}')
        return summary
    pending = deque(planned_tiles(rows, args.tile_bits))
    with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
        active = {}
        last_log = 0.0
        while pending or active:
            while pending and len(active) < args.workers:
                offset, bits = pending.popleft()
                future = pool.submit(worker_tile, int(window['id'].split('-')[-1]), cell,
                                     offset, bits, args.max_visits)
                active[future] = offset, bits
            done, _ = wait(active, timeout=15, return_when=FIRST_COMPLETED)
            for future in done:
                offset, bits = active.pop(future)
                try:
                    row = future.result()
                except RuntimeError as error:
                    if not any(str(error).startswith(reason) for reason in CEILINGS):
                        raise
                    row = None
                if row is None or row['status'] == 'bounded-partial':
                    left, right = split_tile(offset, bits, args.min_tile_bits)
                    pending.appendleft(right)
                    pending.appendleft(left)
                    print(f'[split] {window["id"]}/{cell} tile {offset:,}+{bits:,} '
                          f'-> two {left[1]:,}-bit tiles', flush=True)
                    continue
                check_tile(row, window, cell, offset, bits)
                write_json(run / tile_name(offset, bits), row)
                rows[offset, bits] = row
            now = time.monotonic()
            if done and (now - last_log >= 15 or not pending and not active):
                rss, workers = resource_sample()
                progress(window, cell, sum(bits for _, bits in rows), len(rows),
                         len(pending) + len(active), rss, workers)
                last_log = now
            elif not done and now - last_log >= 15:
                rss, workers = resource_sample()
                progress(window, cell, sum(bits for _, bits in rows), len(rows),
                         len(pending) + len(active), rss, workers)
                last_log = now
    summary = summarize(rows, window, cell)
    write_json(run / 'summary.json', summary)
    artifacts = {tile_name(offset, bits): digest(run / tile_name(offset, bits))
                 for offset, bits in sorted(rows)}
    artifacts['summary.json'] = digest(run / 'summary.json')
    write_json(manifest_path, dict(schema_version=1, status='certified',
                                   stage='segmented-address-transport-cell',
                                   grid_identity_sha256=grid_identity_sha256,
                                   artifacts=artifacts))
    return summary


def write_csv(path, summaries):
    fields = ('window', 'cell', 'saved_cell_ones', 'copied', 'transformed', 'literal',
              'copied_ones', 'transformed_ones', 'literal_ones', 'source_cells', 'leaf_tiles')
    temporary = path.with_suffix('.csv.partial')
    with temporary.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            writer.writerow(dict(window=row['window'], cell=row['cell'],
                                 saved_cell_ones=row['saved_cell_ones'],
                                 copied=row['mass']['copied'], transformed=row['mass']['transformed'],
                                 literal=row['mass']['literal'], copied_ones=row['mass']['copied_ones'],
                                 transformed_ones=row['mass']['transformed_ones'],
                                 literal_ones=row['mass']['literal_ones'],
                                 source_cells=len(row['source_cells']), leaf_tiles=row['leaf_tiles']))
    temporary.replace(path)


def execute(args):
    started = time.monotonic()
    panel = load_saved_panel(COUNTS, PREDICTIONS, HISTORY)
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    identity = dict(schema_version=1, stage='full-address-transport-grid',
                    windows=6, cells_per_window=256, cell_bits=CELL_BITS,
                    initial_tile_bits=args.tile_bits, min_tile_bits=args.min_tile_bits,
                    max_visits=args.max_visits, workers=args.workers,
                    source_depth=23, target_depth=24,
                    code={str(path.relative_to(REPO)): digest(path) for path in CODE},
                    inputs=panel['input_identities'], snapshot_payload_reads=0)
    identity_path = run / 'grid_identity.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding='utf-8')) != identity:
            raise RuntimeError('Grid identity changed; preserve run and do not mix code or inputs')
    else:
        if any(run.iterdir()):
            raise RuntimeError('Nonempty grid directory has no identity; preserve it')
        write_json(identity_path, identity)
    manifest_path = run / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        expected_names = {'grid_identity.json', 'cells.csv', *(
            f'w{window_id}/cell{cell:03d}/cell_manifest.json'
            for window_id in range(6) for cell in range(256))}
        if (manifest.get('status') != 'certified'
                or set(manifest.get('artifacts', {})) != expected_names
                or not verified_artifacts(run, manifest)):
            raise RuntimeError('Completed grid manifest differs; preserve it')
        grid_sha = digest(identity_path)
        for window_id, window in enumerate(panel['panel']):
            for cell in range(256):
                run_cell(run / f'w{window_id}' / f'cell{cell:03d}', window, cell,
                         args, grid_sha, lambda *_: None)
        print('[completed] Existing certified grid; no jobs repeated')
        print('Manifest SHA-256:', digest(manifest_path))
        return
    grid_sha = digest(identity_path)
    summaries = []
    resumed_cells = sum((run / f'w{window_id}' / f'cell{cell:03d}' / 'cell_manifest.json').is_file()
                        for window_id in range(6) for cell in range(256))
    new_cells = 0
    new_seconds = 0.0
    print('[start] Exact B@24->B@23 transport; six windows x 256 fine cells', flush=True)
    print(f'Limits: {args.workers} workers, 4 GiB per worker; tile {args.tile_bits:,} bits '
          f'(split floor {args.min_tile_bits:,}); no snapshot payload reads', flush=True)
    print('Output:', run, flush=True)
    print(f'[resume] {resumed_cells}/1536 completed cell manifests found; '
          'each will be rechecked before reuse', flush=True)
    for window_id, window in enumerate(panel['panel']):
        for cell in range(256):
            index = window_id * 256 + cell
            cell_run = run / f'w{window_id}' / f'cell{cell:03d}'
            already_complete = (cell_run / 'cell_manifest.json').is_file()

            def progress(_window, _cell, bits_done, leaves, pending, rss, workers):
                elapsed = time.monotonic() - started
                eta = (new_seconds / new_cells * (1536 - index) / 3600) if new_cells else None
                eta_text = f'{eta:.1f} h tentative' if eta is not None else 'unavailable until first cell'
                print(f'[transport] {index}/1536 cells | B24 w{window_id} c{cell:03d} '
                      f'{bits_done:,}/{CELL_BITS:,} bits ({leaves} leaves; {pending} pending) | '
                      f'elapsed {elapsed / 3600:.2f} h | ETA {eta_text} | '
                      f'RAM {rss / 1024**2:.0f} MiB sampled | workers {workers}', flush=True)

            cell_started = time.monotonic()
            summary = run_cell(cell_run, window, cell, args, grid_sha, progress)
            if not already_complete:
                new_cells += 1
                new_seconds += time.monotonic() - cell_started
            summaries.append(summary)
            elapsed = time.monotonic() - started
            eta = (new_seconds / new_cells * (1536 - index - 1) / 3600) if new_cells else None
            eta_text = f'~{eta:.1f} h tentative' if eta is not None else 'unavailable'
            print(f'[cell] {index + 1}/1536 certified | B24 w{window_id} c{cell:03d} | '
                  f'{summary["leaf_tiles"]} leaves | elapsed {elapsed / 3600:.2f} h | '
                  f'ETA {eta_text}', flush=True)
    write_csv(run / 'cells.csv', summaries)
    artifacts = {'grid_identity.json': digest(identity_path),
                 'cells.csv': digest(run / 'cells.csv')}
    for window_id in range(6):
        for cell in range(256):
            relative = f'w{window_id}/cell{cell:03d}/cell_manifest.json'
            artifacts[relative] = digest(run / relative)
    write_json(manifest_path, dict(schema_version=1, status='certified',
                                   stage='full-address-transport-grid',
                                   created_utc=datetime.now(timezone.utc).isoformat(),
                                   elapsed_seconds=time.monotonic() - started,
                                   cells=1536, snapshot_payload_reads=0,
                                   artifacts=artifacts))
    print(f'[completed] 1536/1536 certified cells | {len(artifacts)} manifest artifacts | '
          f'{(time.monotonic() - started) / 3600:.2f} h', flush=True)
    print('Manifest SHA-256:', digest(manifest_path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--tile-bits', type=int, default=1 << 16)
    parser.add_argument('--min-tile-bits', type=int, default=1 << 12)
    parser.add_argument('--max-visits', type=int, default=6_000_000)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if (args.tile_bits < 1 or CELL_BITS % args.tile_bits or args.tile_bits & (args.tile_bits - 1)
            or args.min_tile_bits < 1 or args.tile_bits % args.min_tile_bits
            or args.min_tile_bits & (args.min_tile_bits - 1) or args.max_visits < 1):
        parser.error('Tile widths must be powers of two dividing the fine cell; visits positive')
    if not args.execute:
        print(f'Plan: 1,536 certified cells, {CELL_BITS // args.tile_bits:,} initial tiles/cell, '
              f'up to {args.workers} workers. Add --execute.')
        return 0
    try:
        execute(args)
    except Exception as error:
        print(f'[stopped] {type(error).__name__}: {error}', flush=True)
        print(f'Keep {args.run_dir}. Completed cell and tile checkpoints are reusable; '
              'resolve the cause before repeating the same command.', flush=True)
        raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
