"""First B organisation package: archived panel, synthetic controls and lazy trace."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import time

from hsi_v2_b_historical_reconstruction import derive
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.organisation_colored import ColoredRope
from v2.predictive_growth.organisation_panel import CELL_BITS, decomposition, diagnostics, digest, inventory_growth, load_saved_panel
from v2.predictive_growth.organisation_synthetic import run_synthetic


REPO = Path(__file__).resolve().parent
RESULTS = REPO / 'results/hsi_v2'
COUNTS = RESULTS / 'compact_lineage/prepare_20260923/fine_counts.json'
PREDICTIONS = RESULTS / 'compact_lineage/prepare_20260923/predictions_before_payload.json'
HISTORY = RESULTS / 'growth_blocks/historical_reconstruction_20260921_v2/predictions_before_log.json'
CODE = [Path(__file__), *(REPO / 'v2/predictive_growth' / name for name in
                         ('organisation_trace.py', 'organisation_colored.py', 'organisation_oracle.py',
                          'organisation_panel.py', 'organisation_synthetic.py',
                          'historical_rope.py')),
        REPO / 'hsi_v2_b_historical_reconstruction.py']


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')


def _trace_panel(panel, max_nodes, window_id=None, cell_id=None):
    rope = Rope()
    roots = {}
    print('[derive] Rebuilding symbolic B22..24; archived metadata only, zero snapshot reads', flush=True)
    derived = derive(rope, on_snapshot=lambda depth, root: roots.setdefault(depth, root))
    root23, root24 = roots[23], roots[24]
    if (rope.nodes[root24].bits != panel['observable_bits']
            or derived[-1]['observable'] != panel['observable_bits']):
        raise RuntimeError('Symbolic and archived B24 lengths disagree')
    source_chars = rope.nodes[root23].chars
    base = rope.sub(root24, 0, source_chars + 1)
    literal = rope.expand(rope.sub(base, source_chars, source_chars + 1))
    trace = ColoredRope(rope, max_nodes=max_nodes)
    source = trace.source(root23, 'B23:base-occurrence')
    base_view = trace.cat(source, trace.literal(literal, 'B24:terminal-state'))
    frame = trace.join((trace.literal('(', 'B24:wrap'), base_view,
                        trace.literal(')', 'B24:wrap'), trace.literal('1', 'B24:frame-suffix')))
    initial = rope.sub(root24, source_chars + 1,
                       source_chars + 1 + rope.nodes[trace.nodes[frame].content].chars)
    if initial != trace.nodes[frame].content:
        raise RuntimeError('Trace initial frame is not the audited B24 frame')
    passes = derived[-1]['passes']
    edges = [0, rope.nodes[root23].bits + 1,
             2 * rope.nodes[root23].bits + 3]
    for row in passes[:-1]:
        edges.append(edges[-1] + row['output_bits'])
    if edges[-1] != rope.nodes[root24].bits:
        raise RuntimeError('Pass edges do not partition B24')
    outputs = []
    max_stop = max(w['stop'] for w in panel['panel'])
    for number, row in enumerate(passes, 1):
        output = trace.hybrid(frame)
        node = rope.nodes[trace.nodes[output].content]
        if (node.chars, node.bits, node.ones) != (row['output_chars'], row['output_bits'], row['output_ones']):
            raise RuntimeError(f'Historical pass {number} content mismatch')
        outputs.append(output)
        print(f'[pass {number}] {node.bits:,} output bits; {len(trace.nodes):,} colored nodes; '
              f'RAM {rope.process.memory_info().rss / 1024**2:.0f} MiB', flush=True)
        frame = output
        if edges[number + 2] >= max_stop:
            break
    coverage = []
    for window in panel['panel']:
        if window_id is not None and int(window['id'].split('-')[-1]) != window_id:
            continue
        frame_index = next((i for i in range(2, len(edges) - 1)
                            if edges[i] <= window['start'] and window['stop'] <= edges[i + 1]), None)
        if frame_index is None or frame_index - 2 >= len(outputs):
            raise RuntimeError(f'Window {window["id"]} has no reconstructed frame')
        output = outputs[frame_index - 2]
        local_start, local_stop = window['start'] - edges[frame_index], window['stop'] - edges[frame_index]
        if rope.counts(trace.nodes[output].content, local_start, local_stop, 256) != window['counts']:
            raise RuntimeError(f'{window["id"]}: symbolic counts differ from saved payload counts')
        cells = [dict(window=window['id'], cell=i, start=window['start'] + i * CELL_BITS,
                      stop=window['start'] + (i + 1) * CELL_BITS, ones=window['counts'][i],
                      copied=0, transformed=0, literal=0, unknown=0, copied_ones=0,
                      transformed_ones=0, literal_ones=0, identification_lower_ones=0,
                      identification_upper_ones=0) for i in range(256)]
        for i, cell in enumerate(cells):
            if cell_id is not None and i != cell_id:
                continue
            lo = local_start + i * CELL_BITS
            part = trace.count_range(output, lo, lo + CELL_BITS)
            cell.update(part)
            cell['unknown'] = 0
            if sum(cell[key] for key in ('copied', 'transformed', 'literal', 'unknown')) != CELL_BITS:
                raise AssertionError('Causal classes do not partition a cell')
            if cell['copied_ones'] + cell['transformed_ones'] + cell['literal_ones'] != cell['ones']:
                raise AssertionError('Causal one-counts do not reproduce saved payload count')
            cell['identification_lower_ones'] = cell['copied_ones'] + cell['literal_ones']
            cell['identification_upper_ones'] = (cell['identification_lower_ones']
                                                   + cell['transformed'] + cell['unknown'])
            if not cell['identification_lower_ones'] <= cell['ones'] <= cell['identification_upper_ones']:
                raise AssertionError('Exact observation escapes causal identification bound')
        selected = [cell for cell in cells if cell_id is None or cell['cell'] == cell_id]
        coverage.extend(selected)
        totals = {key: sum(cell[key] for cell in selected)
                  for key in ('copied', 'transformed', 'literal', 'unknown')}
        print(f'[trace] {window["id"]}: exact causal-class mass; '
              f'copied {totals["copied"]:,}, transformed {totals["transformed"]:,}, '
              f'unknown {totals["unknown"]:,}', flush=True)
    return coverage, dict(symbolic_nodes=len(rope.nodes), colored_nodes=len(trace.nodes),
                                 sampled_peak_rss_bytes=rope.peak_rss,
                                 reference_depth=23, frame_edges=edges,
                                 colored_node_ceiling=max_nodes,
                                 source_address_status='not-certified-by-class-mass',
                                 diagnostic_subset=dict(window_id=window_id, cell_id=cell_id))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('inventory', 'synthetic', 'trace', 'diagnose'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--max-colored-nodes', type=int, default=3_000_000)
    parser.add_argument('--trace-window', type=int, choices=range(6))
    parser.add_argument('--trace-cell', type=int, choices=range(256))
    parser.add_argument('--coverage', type=Path, help='Completed trace coverage.csv for exact decomposition')
    parser.add_argument('--growth-run-dir', type=Path, help='Optional archived B19..24 growth run, metadata only')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.max_colored_nodes < 1_000:
        parser.error('Colored node ceiling must be at least 1000')
    if args.trace_cell is not None and args.trace_window is None:
        parser.error('--trace-cell requires --trace-window')
    if not args.execute:
        print(f'Plan: {args.stage}; output {args.run_dir.resolve()}; '
              'saved metadata or synthetic inputs only; add --execute to create results')
        return 0
    run = args.run_dir.resolve()
    if run.exists():
        parser.error('Use a new run directory; archived results are immutable')
    started = time.monotonic()
    print(f'[start] {args.stage}; new result directory {run}', flush=True)
    if args.stage == 'synthetic':
        print('[synthetic] Fixed F0..F7 families; 4096/16384 bits; development and acceptance seeds', flush=True)
        product = run_synthetic()
        completed = f'{len(product["cases"]):,} synthetic cases'
        panel = None
    else:
        print('[input] Reading three registered saved JSON records; no snapshot payload', flush=True)
        panel = load_saved_panel(COUNTS, PREDICTIONS, HISTORY)
        if args.stage == 'inventory':
            product = panel
            completed = f'{len(panel["panel"]):,} saved windows'
            if args.growth_run_dir is not None:
                product['growth_profiles'] = inventory_growth(args.growth_run_dir)
                print('[inventory] Archived B19..24 profile supports indexed; no snapshot payload', flush=True)
        elif args.stage == 'trace':
            coverage, meta = _trace_panel(panel, args.max_colored_nodes,
                                          args.trace_window, args.trace_cell)
            completed = f'{len(coverage):,} traced cells'
            product = dict(schema_version=1, status='retrospective-diagnostic',
                           coverage=coverage, metadata=meta,
                           note='Exact class mass relative to B23; absolute source addresses, affine transport and nonlinear support sets not yet certified.')
        else:
            print('[diagnose] Exact aggregation and weighted dyadic variance on six saved windows', flush=True)
            product = dict(schema_version=1, panel=diagnostics(panel),
                           note='Descriptive multiscale field only; no causal join attribution')
            completed = f'{len(product["panel"]):,} diagnosed windows'
            if args.coverage is not None:
                product['causal_decomposition'] = decomposition(panel, args.coverage)
                print('[diagnose] Exact copied/collapsed/literal mass and cross-energy term', flush=True)
    run.mkdir(parents=True)
    if args.stage == 'trace':
        with (run / 'coverage.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(product['coverage'][0]))
            writer.writeheader()
            writer.writerows(product.pop('coverage'))
    write_json(run / 'summary.json', product)
    manifest = dict(schema_version=1, stage=args.stage, created_utc=datetime.now(timezone.utc).isoformat(),
                    python=platform.python_version(), command_config=dict(
                        max_colored_nodes=args.max_colored_nodes, trace_window=args.trace_window,
                        trace_cell=args.trace_cell),
                    elapsed_seconds=time.monotonic() - started,
                    snapshot_payload_reads=0,
                    code={str(path.relative_to(REPO)): digest(path) for path in CODE},
                    inputs=({} if panel is None else panel['input_identities'])
                           | ({str(args.coverage.resolve()): digest(args.coverage)}
                              if args.coverage is not None else {})
                           | ({str((args.growth_run_dir / 'manifest.json').resolve()):
                               digest(args.growth_run_dir / 'manifest.json')}
                              if args.growth_run_dir is not None else {}),
                    artifacts={path.name: digest(path) for path in run.iterdir() if path.is_file()})
    write_json(run / 'manifest.json', manifest)
    print(f'[completed] {args.stage}; {time.monotonic() - started:.1f} s; {completed}', flush=True)
    print('Output:', run)
    print('Manifest SHA-256:', digest(run / 'manifest.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
