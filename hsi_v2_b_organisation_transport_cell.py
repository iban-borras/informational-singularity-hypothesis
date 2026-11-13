"""Resumable, exact B24->B23 address transport for one complete fine cell."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import psutil

from hsi_v2_b_organisation_dynamics import COUNTS, HISTORY, PREDICTIONS
from hsi_v2_b_organisation_transport import pilot
from v2.predictive_growth.organisation_panel import CELL_BITS, digest, load_saved_panel


REPO = Path(__file__).resolve().parent
CODE = (Path(__file__), REPO / 'hsi_v2_b_organisation_transport.py',
        REPO / 'hsi_v2_b_historical_reconstruction.py',
        REPO / 'v2/predictive_growth/historical_rope.py',
        REPO / 'v2/predictive_growth/organisation_trace.py',
        REPO / 'v2/predictive_growth/organisation_panel.py')


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + '.partial')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def tile_offsets(tile_bits):
    if tile_bits < 1 or CELL_BITS % tile_bits:
        raise ValueError('Tile width must divide the one-megabit cell')
    return range(0, CELL_BITS, tile_bits)


def check_tile(row, window, cell, offset, tile_bits):
    expected_start = window['start'] + cell * CELL_BITS + offset
    mass = row['trace']['mass']
    if (row['status'] != 'certified' or row['window'] != window['id'] or row['cell'] != cell
            or row['target_bits'] != [expected_start, expected_start + tile_bits]
            or row['source_cell_bits'] != CELL_BITS or mass['unknown'] != 0
            or sum(mass[k] for k in ('copied', 'transformed', 'literal')) != tile_bits
            or sum(mass[k] for k in ('copied_ones', 'transformed_ones', 'literal_ones')) != row['symbolic_ones']
            or sum(part['bits'] for part in row['trace']['source_cells']) != mass['copied']):
        raise ValueError(f'Invalid or incomplete transport tile at offset {offset}')


def summarize_tiles(rows, window, cell, tile_bits):
    mass = defaultdict(int)
    sources = defaultdict(int)
    for offset, row in sorted(rows.items()):
        check_tile(row, window, cell, offset, tile_bits)
        for key, value in row['trace']['mass'].items():
            mass[key] += value
        for part in row['trace']['source_cells']:
            sources[part['origin'], part['cell']] += part['bits']
    if sorted(rows) != list(tile_offsets(tile_bits)):
        raise ValueError('Transport tiles do not partition the full fine cell')
    if (sum(mass[key] for key in ('copied', 'transformed', 'literal')) != CELL_BITS
            or sum(mass[key] for key in ('copied_ones', 'transformed_ones', 'literal_ones'))
            != window['counts'][cell]
            or sum(sources.values()) != mass['copied']):
        raise ValueError('Full-cell transport disagrees with saved B24 observation')
    return dict(schema_version=1, status='certified', window=window['id'], cell=cell,
                target_bits=[window['start'] + cell * CELL_BITS,
                             window['start'] + (cell + 1) * CELL_BITS],
                saved_cell_ones=window['counts'][cell], mass=dict(mass),
                source_cells=[dict(origin=origin, cell=source_cell, bits=bits)
                              for (origin, source_cell), bits in sorted(sources.items())],
                tiles=len(rows), tile_bits=tile_bits, snapshot_payload_reads=0,
                claim='Certified copied addresses; collapse mass has no affine point preimage')


def run_tile(window, cell, tile_bits, visits, offset):
    return offset, pilot(window, cell, tile_bits, visits, offset=offset, verbose=False)


def execute(args):
    started = time.monotonic()
    panel = load_saved_panel(COUNTS, PREDICTIONS, HISTORY)
    window = panel['panel'][args.window]
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    identity = dict(schema_version=1, stage='segmented-address-transport-cell',
                    window=args.window, cell=args.cell, tile_bits=args.tile_bits,
                    max_visits=args.max_visits,
                    code={str(path.relative_to(REPO)): digest(path) for path in CODE},
                    inputs=panel['input_identities'], snapshot_payload_reads=0)
    identity_path = run / 'identity.json'
    manifest_path = run / 'manifest.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text(encoding='utf-8')) != identity:
            raise RuntimeError('Run identity changed; preserve this directory and choose a new one')
    else:
        if any(run.iterdir()):
            raise RuntimeError('Nonempty run directory has no identity; do not overwrite it')
        write_json(identity_path, identity)
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        expected_names = {'identity.json', 'summary.json', *(
            f'tile_{offset:07d}.json' for offset in tile_offsets(args.tile_bits))}
        if (manifest.get('status') != 'certified'
                or set(manifest.get('artifacts', {})) != expected_names or any(
                not (run / name).is_file() or digest(run / name) != expected
                for name, expected in manifest.get('artifacts', {}).items())):
            raise RuntimeError('Completed manifest or artifacts differ; preserve the run')
        print('[completed] Existing certified manifest; no jobs repeated or files rewritten')
        print('Manifest SHA-256:', digest(manifest_path))
        return
    offsets = list(tile_offsets(args.tile_bits))
    rows = {}
    for offset in offsets:
        path = run / f'tile_{offset:07d}.json'
        if path.exists():
            row = json.loads(path.read_text(encoding='utf-8'))
            check_tile(row, window, args.cell, offset, args.tile_bits)
            rows[offset] = row
    pending = [offset for offset in offsets if offset not in rows]
    print(f'[start] B@24 window {args.window} cell {args.cell}; {len(rows)}/{len(offsets)} '
          f'certified tiles; {args.workers} workers; no snapshot payload reads', flush=True)
    print('Output:', run, flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=1) as pool:
            futures = {pool.submit(run_tile, args.window, args.cell, args.tile_bits,
                                   args.max_visits, offset): offset for offset in pending}
            for future in as_completed(futures):
                offset, row = future.result()
                check_tile(row, window, args.cell, offset, args.tile_bits)
                write_json(run / f'tile_{offset:07d}.json', row)
                rows[offset] = row
                elapsed = time.monotonic() - started
                rate = (len(rows) - (len(offsets) - len(pending))) / max(elapsed, 1)
                remaining = (len(offsets) - len(rows)) / rate if rate else None
                processes = [psutil.Process(), *psutil.Process().children(recursive=True)]
                active = 0
                aggregate_rss = 0
                for process in processes:
                    try:
                        aggregate_rss += process.memory_info().rss
                        active += process.pid != processes[0].pid
                    except psutil.NoSuchProcess:
                        pass
                print(f'[transport] {len(rows)}/{len(offsets)} tiles | elapsed {elapsed / 60:.1f} min | '
                      f'ETA {remaining / 60:.1f} min | {rate * 60:.1f} tiles/min | '
                      f'RAM {aggregate_rss / 1024**2:.0f} MiB sampled | workers {active} | '
                      f'last {row["trace"]["visits"]:,} visits', flush=True)
    summary = summarize_tiles(rows, window, args.cell, args.tile_bits)
    write_json(run / 'summary.json', summary)
    artifacts = {path.name: digest(path) for path in sorted(run.glob('tile_*.json'))}
    artifacts['identity.json'] = digest(identity_path)
    artifacts['summary.json'] = digest(run / 'summary.json')
    manifest = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                    status='certified', stage='segmented-address-transport-cell',
                    elapsed_seconds=time.monotonic() - started, artifacts=artifacts,
                    snapshot_payload_reads=0)
    write_json(manifest_path, manifest)
    print(f'[completed] {len(rows)}/{len(offsets)} certified tiles | '
          f'copied {summary["mass"]["copied"]:,} | '
          f'transformed {summary["mass"]["transformed"]:,} | '
          f'ones {summary["saved_cell_ones"]:,} matched | '
          f'{(time.monotonic() - started) / 60:.1f} min', flush=True)
    print('Manifest SHA-256:', digest(manifest_path), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--window', type=int, choices=range(6), default=5)
    parser.add_argument('--cell', type=int, choices=range(256), default=128)
    parser.add_argument('--tile-bits', type=int, default=1 << 16)
    parser.add_argument('--max-visits', type=int, default=6_000_000)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    try:
        list(tile_offsets(args.tile_bits))
    except ValueError as error:
        parser.error(str(error))
    if args.max_visits < 1:
        parser.error('--max-visits must be positive')
    if not args.execute:
        print(f'Plan: B@24 window {args.window} cell {args.cell}; '
              f'{CELL_BITS // args.tile_bits} tiles of {args.tile_bits:,} bits; '
              f'{args.workers} workers. Add --execute.')
        return 0
    execute(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
