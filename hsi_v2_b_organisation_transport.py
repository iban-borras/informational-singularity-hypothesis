"""Bounded B24 occurrence-address transport pilot on an archived fine cell."""
import argparse
from contextlib import redirect_stdout
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import time

from hsi_v2_b_historical_reconstruction import derive
from hsi_v2_b_organisation_dynamics import COUNTS, HISTORY, PREDICTIONS
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.organisation_panel import CELL_BITS, digest, load_saved_panel
from v2.predictive_growth.organisation_trace import Trace


REPO = Path(__file__).resolve().parent


def pilot(window_id, cell_id, bits, max_visits, offset=0, verbose=True):
    panel = load_saved_panel(COUNTS, PREDICTIONS, HISTORY)
    window = panel['panel'][window_id]
    if not 0 <= offset < CELL_BITS or not 0 < bits <= CELL_BITS - offset:
        raise ValueError('Transport tile exceeds its fine cell')
    target_start = window['start'] + cell_id * CELL_BITS + offset
    target_stop = target_start + bits
    rope = Rope(max_nodes=1_500_000, max_seconds=180, rss_limit=4 * 1024**3)
    roots = {}
    if verbose:
        print('[derive] Historical symbolic B22..24; no snapshot payload reads', flush=True)
    if verbose:
        derived = derive(rope, on_snapshot=lambda depth, root: roots.setdefault(depth, root))
    else:
        with redirect_stdout(io.StringIO()):
            derived = derive(rope, on_snapshot=lambda depth, root: roots.setdefault(depth, root))
    previous = roots[23]
    target = roots[24]
    if rope.nodes[target].bits != panel['observable_bits']:
        raise RuntimeError('Archived B24 length differs from symbolic reconstruction')
    source_chars = rope.nodes[previous].chars
    base = rope.sub(target, 0, source_chars + 1)
    terminal = rope.expand(rope.sub(base, source_chars, source_chars + 1))
    trace = Trace(rope, max_views=1_500_000)
    source = trace.source(previous, 'B23:base-occurrence')
    base_view = trace.concat((source, trace.literal(terminal, 'B24:terminal-state')))
    frame = trace.concat((trace.literal('(', 'B24:wrap'), base_view,
                          trace.literal(')', 'B24:wrap'), trace.literal('1', 'B24:frame-suffix')))
    initial = rope.sub(target, source_chars + 1,
                       source_chars + 1 + rope.nodes[frame.content].chars)
    if initial != frame.content:
        raise RuntimeError('Initial frame differs from historical B24 construction')
    passes = derived[-1]['passes']
    edges = [0, rope.nodes[previous].bits + 1, 2 * rope.nodes[previous].bits + 3]
    for row in passes[:-1]:
        edges.append(edges[-1] + row['output_bits'])
    if edges[-1] != rope.nodes[target].bits:
        raise RuntimeError('Historical pass edges do not partition B24')
    for number, row in enumerate(passes[:-1], 1):
        output = trace.hybrid(frame)
        node = rope.nodes[output.content]
        if (node.chars, node.bits, node.ones) != (
                row['output_chars'], row['output_bits'], row['output_ones']):
            raise RuntimeError(f'Pass {number} differs from archived historical metadata')
        if verbose:
            print(f'[pass {number}] {node.bits:,} bits; {trace.next_uid:,} views; '
                  f'RAM {rope.process.memory_info().rss / 1024**2:.0f} MiB', flush=True)
        if edges[number + 1] <= target_start and target_stop <= edges[number + 2]:
            lo, hi = target_start - edges[number + 1], target_stop - edges[number + 1]
            expected = (rope.prefix_ones(output.content, hi)
                        - rope.prefix_ones(output.content, lo))
            traced = trace.transport_range(output, lo, hi, CELL_BITS, max_visits)
            mass = traced['mass']
            if mass['unknown'] == 0 and sum(mass[key] for key in (
                    'copied_ones', 'transformed_ones', 'literal_ones')) != expected:
                raise RuntimeError('Address trace does not reproduce symbolic one-count')
            if offset == 0 and bits == CELL_BITS and expected != window['counts'][cell_id]:
                raise RuntimeError('Symbolic one-count differs from saved payload cell')
            return dict(schema_version=1, status='certified' if mass['unknown'] == 0 else 'bounded-partial',
                        window=window['id'], cell=cell_id, target_bits=[target_start, target_stop],
                        source_cell_bits=CELL_BITS, symbolic_ones=expected,
                        saved_cell_ones=window['counts'][cell_id] if offset == 0 and bits == CELL_BITS else None,
                        trace=traced, sampled_peak_rss_bytes=rope.peak_rss,
                        frame_pass=number, reference_depth=23,
                        claim='Affine source addresses only for copied bits; collapses have no point preimage')
        frame = output
    raise RuntimeError('Requested interval was not located in a historical pass')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--window', type=int, choices=range(6), default=0)
    parser.add_argument('--cell', type=int, choices=range(256), default=128)
    parser.add_argument('--bits', type=int, default=4096)
    parser.add_argument('--max-visits', type=int, default=200_000)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.bits <= CELL_BITS or args.max_visits < 1:
        parser.error('Bits must fit one fine cell; max-visits must be positive')
    if not args.execute:
        print(f'Plan: B24 window {args.window}, cell {args.cell}, first {args.bits:,} bits; '
              'symbolic metadata only; add --execute')
        return 0
    run = args.run_dir.resolve()
    if run.exists():
        parser.error('Use a new run directory; past outputs are immutable')
    started = time.monotonic()
    print(f'[start] Address-transport pilot; window {args.window}, cell {args.cell}, '
          f'{args.bits:,} bits; visit ceiling {args.max_visits:,}', flush=True)
    result = pilot(args.window, args.cell, args.bits, args.max_visits)
    run.mkdir(parents=True)
    summary = run / 'summary.json'
    summary.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    code = [Path(__file__), REPO / 'hsi_v2_b_organisation_dynamics.py',
            REPO / 'hsi_v2_b_historical_reconstruction.py',
            REPO / 'v2/predictive_growth/historical_rope.py',
            REPO / 'v2/predictive_growth/organisation_panel.py',
            REPO / 'v2/predictive_growth/organisation_trace.py']
    manifest = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                    stage='address-transport-pilot', elapsed_seconds=time.monotonic() - started,
                    snapshot_payload_reads=0, status=result['status'],
                    config=dict(window=args.window, cell=args.cell, bits=args.bits,
                                max_visits=args.max_visits),
                    code={str(path.relative_to(REPO)): digest(path) for path in code},
                    inputs={path.name: digest(path) for path in (COUNTS, PREDICTIONS, HISTORY)},
                    artifacts={'summary.json': digest(summary)})
    manifest_path = run / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    mass = result['trace']['mass']
    print(f'[completed] {result["status"]}; copied {mass["copied"]:,}, '
          f'transformed {mass["transformed"]:,}, unknown {mass["unknown"]:,}; '
          f'{result["trace"]["visits"]:,} visits; {time.monotonic() - started:.1f} s', flush=True)
    print('Output:', run)
    print('Manifest SHA-256:', digest(manifest_path))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
