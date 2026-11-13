"""Map saved B24 fine counts against certified historical construction seams."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from statistics import mean

from hsi_v2_b_historical_reconstruction import derive
from v2.predictive_growth.compact_lineage import WINDOW_BITS, WINDOW_CELLS
from v2.predictive_growth.fine_genealogy import (
    CELL_BITS, haar_energy, historical_frame_edges, nearest_distance,
    seam_positions, trace_hybrid,
)
from v2.predictive_growth.historical_rope import Rope


REPO = Path(__file__).resolve().parent
RESULTS = REPO / 'results/hsi_v2'
COUNTS = RESULTS / 'compact_lineage/prepare_20260923/fine_counts.json'
PREDICTIONS = RESULTS / 'compact_lineage/prepare_20260923/predictions_before_payload.json'
HISTORY = RESULTS / 'growth_blocks/historical_reconstruction_20260921_v2/predictions_before_log.json'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def load_inputs():
    history = {row['depth']: row for row in json.loads(HISTORY.read_text(encoding='utf-8'))}
    predictions = json.loads(PREDICTIONS.read_text(encoding='utf-8'))
    counts = json.loads(COUNTS.read_text(encoding='utf-8'))
    windows = predictions['windows']
    if len(windows) != 6 or len(counts['counts']) != 6:
        raise ValueError('Unexpected saved-window inventory')
    if counts['observable_bits'] != history[24]['observable']:
        raise ValueError('Saved counts and historical reconstruction have different supports')
    if counts['compressed_sha256'] != predictions['source_sha256']:
        raise ValueError('Saved count and prediction source identities differ')
    for index, (window, vector) in enumerate(zip(windows, counts['counts'])):
        if (window['window'] != index or window['stop'] - window['start'] != WINDOW_BITS
                or len(vector) != WINDOW_CELLS or any(not 0 <= x <= CELL_BITS for x in vector)):
            raise ValueError(f'Invalid saved window {index}')
    return history, windows, counts['counts']


def reconstruct_seams(history, windows, counts):
    rope = Rope()
    roots = {}
    derived = derive(rope, on_snapshot=lambda depth, root: roots.setdefault(depth, root))
    if any(row['observable'] != history[row['depth']]['observable']
           for row in derived):
        raise RuntimeError('Symbolic reconstruction disagrees with archived lengths')
    root23, root24 = roots[23], roots[24]
    previous_bits = rope.nodes[root23].bits
    rows = history[24]['passes']
    edges = historical_frame_edges(previous_bits, rows)
    if edges[-1] != rope.nodes[root24].bits:
        raise RuntimeError('Archived pass lengths do not partition B24')
    base_chars = rope.nodes[root23].chars + 1
    initial_frame = rope.sub(root24, base_chars, base_chars + rows[0]['input_chars'])
    if rope.nodes[initial_frame].bits != previous_bits + 2:
        raise RuntimeError('Initial frame does not contain the declared B23 copy')
    if (rope.sub(root24, 0, base_chars - 1) != root23
            or rope.sub(root24, base_chars + 1,
                        base_chars + 1 + rope.nodes[root23].chars) != root23):
        raise RuntimeError('Direct B23 copies lack structural identity certificates')
    if max(w['stop'] for w in windows) > edges[-1]:
        raise RuntimeError('Window beyond the symbolic B24 support')

    chunks, blocks = [], []
    frame = initial_frame
    for number, row in enumerate(rows, 1):
        output, _, traced_chunks, traced_blocks = trace_hybrid(rope, frame, edges[number + 1])
        node = rope.nodes[output]
        if (node.chars, node.bits, node.ones) != (row['output_chars'], row['output_bits'], row['output_ones']):
            raise RuntimeError(f'Traced pass {number} disagrees with archived reconstruction')
        for window, vector in zip(windows, counts):
            if edges[number + 1] <= window['start'] and window['stop'] <= edges[number + 2]:
                local_start = window['start'] - edges[number + 1]
                local_stop = window['stop'] - edges[number + 1]
                if rope.counts(output, local_start, local_stop, WINDOW_CELLS) != vector:
                    raise RuntimeError(f'Traced pass {number} disagrees with saved window {window["window"]}')
        for entry in traced_chunks:
            entry['pass_number'] = number
        for entry in traced_blocks:
            entry['pass_number'] = number
        chunks.extend(traced_chunks)
        blocks.extend(traced_blocks)
        print(f'[trace] B24 pass {number}: {len(traced_chunks)} regex chunks; '
              f'{node.bits:,} output bits', flush=True)
        frame = output
        if edges[number + 2] >= max(w['stop'] for w in windows):
            break

    print('[check] Comparing symbolic oracle counts with all 1,536 saved cells', flush=True)
    for window, vector in zip(windows, counts):
        if rope.counts(root24, window['start'], window['stop'], WINDOW_CELLS) != vector:
            raise RuntimeError(f'Saved counts disagree with symbolic oracle in window {window["window"]}')
    return edges, chunks, blocks, len(rope.nodes), rope.peak_rss


def analyse(windows, counts, edges, chunks, blocks):
    chunk_seams = seam_positions(chunks)
    block_seams = seam_positions(blocks)
    direct_copies = [dict(output_bits=[0, edges[1] - 1], source_bits=[0, edges[1] - 1],
                          source='B23', status='direct-copy-certified'),
                     dict(output_bits=[edges[1], edges[1] + edges[1] - 1],
                          source_bits=[0, edges[1] - 1], source='B23',
                          status='direct-copy-certified')]
    copy_stop = max(row['output_bits'][1] for row in direct_copies)
    cells, reports = [], []
    for window, vector in zip(windows, counts):
        start, stop = window['start'], window['stop']
        inside = [x for x in edges if start < x < stop]
        frame_index = next((i for i, (a, b) in enumerate(zip(edges, edges[1:]))
                            if a <= start and stop <= b), None)
        local_chunks = [x for x in chunk_seams if start < x < stop]
        local_blocks = [x for x in block_seams if start < x < stop]
        average = sum(vector) / (len(vector) * CELL_BITS)
        seam_jumps = []
        for seam in local_chunks:
            index, remainder = divmod(seam - start, CELL_BITS)
            left = vector[index - 2:index]
            right = vector[index:index + 2] if remainder == 0 else vector[index + 1:index + 3]
            if len(left) == 2 and len(right) == 2:
                seam_jumps.append(dict(position=seam, jump=abs(mean(left) - mean(right)) / CELL_BITS))
        near, far = [], []
        for i, one_count in enumerate(vector):
            cell_start = start + i * CELL_BITS
            center = cell_start + CELL_BITS // 2
            distance = nearest_distance(center, chunk_seams)
            deviation = abs(one_count / CELL_BITS - average)
            (near if distance is not None and distance <= 2 * CELL_BITS else far).append(deviation)
            cells.append(dict(window=window['window'], cell=i, start=cell_start,
                              stop=cell_start + CELL_BITS, ones=one_count,
                              density=one_count / CELL_BITS,
                              frame_index=frame_index, chunk_seam_distance_bits=distance,
                              block_seam_distance_bits=nearest_distance(center, block_seams),
                              frame_seam_distance_bits=nearest_distance(center, edges[1:-1]),
                              copy_status='unresolved' if cell_start >= copy_stop else 'direct-copy'))
        reports.append(dict(window=window['window'], start=start, stop=stop,
                            frame_index=frame_index, frame_joins_inside=inside,
                            regex_chunk_joins_inside=local_chunks,
                            regex_chunk_two_cell_jumps=seam_jumps,
                            outer_block_joins_inside=local_blocks,
                            direct_copy_covered_bits=max(0, min(stop, copy_stop) - start),
                            unresolved_bits=stop - max(start, min(stop, copy_stop)),
                            mean_density=average, cell_variance=mean(
                                (value / CELL_BITS - average) ** 2 for value in vector),
                            haar_energy=haar_energy(vector),
                            near_chunk_cells=len(near), far_chunk_cells=len(far),
                            near_chunk_mean_abs_deviation=mean(near) if near else None,
                            far_chunk_mean_abs_deviation=mean(far) if far else None))
    return direct_copies, cells, reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Explicit --execute required')
    if args.run_dir.exists():
        parser.error('Use a new result directory; existing outputs are immutable')

    print('[input] Archived symbolic metadata and six saved fine-count vectors only', flush=True)
    history, windows, counts = load_inputs()
    print('[derive] Rebuilding historical symbolic rope; no snapshot payload I/O', flush=True)
    edges, chunks, blocks, node_count, peak_rss = reconstruct_seams(history, windows, counts)
    direct_copies, cells, reports = analyse(windows, counts, edges, chunks, blocks)
    args.run_dir.mkdir(parents=True)
    summary = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                   status='retrospective-diagnostic', snapshot_payload_reads=0,
                   source='B24', window_count=len(windows), cell_bits=CELL_BITS,
                   direct_copies=direct_copies, frame_edges=edges,
                   regex_chunk_joins=seam_positions(chunks),
                   outer_block_joins=seam_positions(blocks),
                   windows=reports, symbolic_nodes=node_count, sampled_peak_rss_bytes=peak_rss,
                   epistemic_limit='Only the two direct B23 copies are certified. '
                   'Pass-output and regex-chunk boundaries are implementation seams, '
                   'not certified copy junctions. Tail ancestry remains unresolved.')
    (args.run_dir / 'summary.json').write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n',
                                               encoding='utf-8')
    with (args.run_dir / 'cells.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(cells[0]))
        writer.writeheader()
        writer.writerows(cells)
    with (args.run_dir / 'chunks.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(chunks[0]))
        writer.writeheader()
        writer.writerows(chunks)
    manifest = dict(schema_version=1, inputs={str(p.relative_to(REPO)): digest(p)
                                              for p in (COUNTS, PREDICTIONS, HISTORY)},
                    code={str(p.relative_to(REPO)): digest(p) for p in
                          (Path(__file__).resolve(),
                           REPO / 'v2/predictive_growth/fine_genealogy.py',
                           REPO / 'v2/predictive_growth/historical_rope.py',
                           REPO / 'hsi_v2_b_historical_reconstruction.py')},
                    artifacts={p.name: digest(p) for p in args.run_dir.iterdir() if p.is_file()})
    manifest_path = args.run_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n',
                             encoding='utf-8')
    print(f'[completed] {len(windows)} windows, {len(chunks)} traced chunks; '
          f'{sum(r["direct_copy_covered_bits"] for r in reports):,} target bits '
          'in certified direct B23 copies', flush=True)
    print('Output:', args.run_dir.resolve())
    print('Manifest SHA-256:', digest(manifest_path))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
