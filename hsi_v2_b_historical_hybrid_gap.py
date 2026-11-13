"""Measure one-step differences between local and historical B collapse paths."""
import argparse
import json
from pathlib import Path
import time

from hsi_v2_b_historical_reconstruction import derive
from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.historical_hybrid import digest
from v2.predictive_growth.historical_rope import Rope


def local_snapshot(rope, initial, base):
    pieces = [base]
    frame = initial
    for count in range(1, 101):
        rope.guard()
        pieces.append(frame)
        following, changed = rope.prune(frame)
        if not changed or rope.nodes[following].chars <= 1:
            return rope.join(pieces), count
        frame = following
    raise RuntimeError('Local collapse exceeded 100 passes')


def compare_counts(left, right):
    total_left, total_right = sum(left), sum(right)
    return dict(left_bits=total_left, right_bits=total_right,
                mean_absolute_fraction_error=sum(abs(a/total_left-b/total_right)
                                                 for a, b in zip(left, right)),
                maximum_absolute_fraction_error=max(abs(a/total_left-b/total_right)
                                                    for a, b in zip(left, right)))


def compare_support(rope, local, historical, local_start, historical_start, k):
    local_stop, historical_stop = rope.nodes[local].bits, rope.nodes[historical].bits
    a = rope.counts(local, local_start, local_stop, k)
    b = rope.counts(historical, historical_start, historical_stop, k)
    local_widths = [(i+1)*(local_stop-local_start)//k-i*(local_stop-local_start)//k
                    for i in range(k)]
    historical_widths = [(i+1)*(historical_stop-historical_start)//k
                         -i*(historical_stop-historical_start)//k for i in range(k)]
    errors = [abs(x/w-y/v) for x, y, w, v in zip(a, b, local_widths, historical_widths)]
    return dict(k=k, local_bits=local_stop-local_start,
                historical_bits=historical_stop-historical_start,
                mean_absolute_density_error=sum(errors)/k,
                maximum_absolute_density_error=max(errors))


def run(output, recursive=False):
    if output.exists():
        raise ValueError('Use a new output directory')
    output.mkdir(parents=True)
    rope, roots = Rope(max_seconds=120, rss_limit=2*1024**3), {}
    report = dict(outcome='stopped', scope='retrospective local-vs-hybrid diagnostic',
                  recursive=recursive,
                  snapshot_payload_reads=0, snapshot_payload_writes=0, comparisons=[])
    try:
        print('[reference] Reconstructing B22..24 with historical chunk semantics', flush=True)
        derive(rope, lambda depth, root: roots.__setitem__(depth, root))
        graph, source = frame_after_prefix(21)
        frame = rope.import_blocks(graph, source)
        base = rope.sub(frame, 1, rope.nodes[frame].chars-2)
        depths = (22, 23, 24)
        previous_local = previous_historical = rope.nodes[base].bits-1
        initial_bits = previous_local if recursive else None
        if recursive:
            roots[21] = rope.sub(base, 0, rope.nodes[base].chars-1)
            graph20, source20 = frame_after_prefix(20)
            frame = rope.import_blocks(graph20, source20)
            base = rope.sub(frame, 1, rope.nodes[frame].chars-2)
            previous_local = previous_historical = rope.nodes[base].bits-1
            initial_bits = previous_local
            depths = (21, 22, 23, 24)
        for depth in depths:
            rope.guard()
            local, passes = local_snapshot(rope, frame, base)
            historical = roots[depth]
            local_bits = rope.nodes[local].bits
            historical_bits = rope.nodes[historical].bits
            values = compare_counts(rope.counts(local, 0, local_bits),
                                    rope.counts(historical, 0, historical_bits))
            regions = {}
            for name, local_start, historical_start in (
                    ('full', 0, 0), ('growth', previous_local, previous_historical),
                    ('tail', 2*previous_local+3, 2*previous_historical+3),
                    ('accumulated', initial_bits, initial_bits)):
                if name == 'accumulated' and initial_bits is None:
                    continue
                if local_start >= local_bits or historical_start >= historical_bits:
                    continue
                regions[name] = {str(k): compare_support(rope, local, historical,
                                                         local_start, historical_start, k)
                                 for k in (256, 4096)}
            report['comparisons'].append(dict(depth=depth, local_passes=passes,
                                              supports=regions, **values))
            print(f'[B{depth}] local {local_bits:,} bits; historical {historical_bits:,} bits; '
                  f'full L1 {values["mean_absolute_fraction_error"]:.8g}; '
                  f'tail E256 {regions["tail"]["256"]["mean_absolute_density_error"]:.8g}',
                  flush=True)
            previous_local, previous_historical = local_bits, historical_bits
            base = rope.cat(local if recursive else historical, rope.literals['0'])
            frame = rope.join([rope.literals['('], base, rope.literals[')'], rope.literals['1']])
        report['outcome'] = 'one-step-hybrid-gap-measured'
    except Exception as error:
        report['error'] = repr(error)
    report.update(elapsed_seconds=time.monotonic()-rope.started, nodes=len(rope.nodes),
                  sampled_peak_rss_bytes=max(rope.peak_rss, rope.process.memory_info().rss))
    result = output/'report.json'
    result.write_text(json.dumps(report, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    manifest = output/'manifest.json'
    manifest.write_text(json.dumps(dict(artifacts={'report.json': digest(result.read_bytes())},
                                        code_sha256={Path(__file__).name: digest(Path(__file__).read_bytes())}),
                                   indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print('Outcome:', report['outcome'])
    if 'error' in report:
        print('STOP:', report['error'])
    print('Manifest SHA-256:', digest(manifest.read_bytes()))
    return 0 if report['outcome'] == 'one-step-hybrid-gap-measured' else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--recursive', action='store_true',
                        help='Propagate the local path recursively from B20')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Explicit --execute required')
    return run(args.run_dir.resolve(), args.recursive)


if __name__ == '__main__':
    raise SystemExit(main())
