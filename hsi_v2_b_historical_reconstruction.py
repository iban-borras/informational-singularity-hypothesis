"""Bounded symbolic B22..24 history reconstruction, not snapshot regeneration."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import re
import time

from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.historical_hybrid import digest, parse_hybrid_log
from v2.predictive_growth.historical_rope import Rope, legacy_hybrid_pass


def derive(rope, on_snapshot=None):
    graph, initial_frame = frame_after_prefix(21)
    frame = rope.import_blocks(graph, initial_frame)
    base = rope.sub(frame, 1, rope.nodes[frame].chars-2)
    results = []
    for depth in (22, 23, 24):
        pieces, rows = [base], []
        for number in range(1, 101):
            rope.guard()
            pieces.append(frame)
            following, changed, blocks = legacy_hybrid_pass(rope, frame)
            node = rope.nodes[following]
            row = dict(pass_number=number, input_chars=rope.nodes[frame].chars,
                       output_chars=node.chars, output_bits=node.bits, output_ones=node.ones,
                       had_changes=changed, blocks=blocks)
            rows.append(row)
            if number == 1 or number % 3 == 0 or not changed:
                print(f'[B{depth} pass {number}] {node.chars:,} chars | '
                      f'{len(rope.nodes):,} nodes | RAM {rope.process.memory_info().rss/1024**2:.0f} MiB', flush=True)
            if not changed or node.chars <= 1:
                terminal = following
                break
            frame = following
        else:
            raise RuntimeError('Historical reconstruction exceeded 100 passes')
        snapshot = rope.join(pieces)
        node = rope.nodes[snapshot]
        results.append(dict(depth=depth, passes=rows, structural=node.chars,
                            observable=node.bits, ones=node.ones,
                            terminal_chars=rope.nodes[terminal].chars,
                            terminal_preview=rope.expand(rope.sub(terminal, 0, min(50, rope.nodes[terminal].chars)))))
        if on_snapshot is not None:
            on_snapshot(depth, snapshot)
        # The historical B branch globally simplifies the terminal state,
        # ignoring parentheses, before the next iteration appends that state.
        terminal_node = rope.nodes[terminal]
        state = rope.literals[str(int(terminal_node.ones == terminal_node.bits))]
        base = rope.cat(snapshot, state)
        frame = rope.join([rope.literals['('], base, rope.literals[')'], rope.literals['1']])
    return results


def compare(predictions, text):
    targets = {r['depth']: r for r in parse_hybrid_log(text)}
    lines = text.splitlines()
    checks = []
    for result in predictions:
        depth = result['depth']
        target = targets[depth]
        rows = {r['pass_number']: r for r in result['passes']}
        pairs = [
            ('observable', result['observable'], target['declared_observable']),
            ('pass-count', len(rows), target['passes']),
            ('terminal-preview', result['terminal_preview'], target['terminal_preview_not_full_state']),
            ('first-pass-length', rows[1]['output_chars'], target['first_pass_output_chars']),
            ('first-pass-block-read-stops', [b['read_stop'] for b in rows[1]['blocks']], target['block_cumulative_chars']),
        ]
        for line in lines[target['start_line']-1:target['completed_line']]:
            match = re.search(r'\[pass (\d+)\].*bytes\s*->\s*([\d,]+) chars', line)
            if match:
                number, expected = int(match[1]), int(match[2].replace(',', ''))
                actual = rows.get(number, {}).get('output_chars')
                pairs.append((f'pass-{number}-length', actual, expected))
        checks.extend(dict(depth=depth, field=field, derived=actual, recorded=expected, match=actual == expected)
                      for field, actual, expected in pairs)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Explicit --execute required')
    if args.run_dir.exists():
        parser.error('Use a new directory; no overwrite or snapshot resume')
    if args.log.name != 'variant_B_execution.log.md' or args.log.stat().st_size > 8*1024**2:
        parser.error('Expected the bounded historical text log only')
    args.run_dir.mkdir(parents=True)
    rope = Rope()
    report = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                  python=platform.python_version(), outcome='stopped', snapshot_payload_reads=0,
                  snapshot_payload_writes=0, payload_identity_claim=False,
                  limits=dict(seconds=120, rss_bytes=2*1024**3, nodes=1000000),
                  scope='retrospective symbolic reconstruction compared with historical log')
    print('[derive] B22..24; historical 30 GB / 500 MB / 10k overlap; no snapshot I/O', flush=True)
    try:
        predictions = derive(rope)
        path = args.run_dir/'predictions_before_log.json'
        path.write_text(json.dumps(predictions, indent=2, sort_keys=True)+'\n', encoding='utf-8')
        raw = args.log.read_bytes()
        checks = compare(predictions, raw.decode('utf-8-sig'))
        report.update(log_sha256=digest(raw), checks=checks,
                      outcome='historical-log-reconstructed' if all(c['match'] for c in checks) else 'historical-log-mismatch')
    except Exception as exc:
        report['error'] = repr(exc)
    report.update(elapsed_seconds=time.monotonic()-rope.started, nodes=len(rope.nodes),
                  sampled_peak_rss_bytes=max(rope.peak_rss, rope.process.memory_info().rss))
    (args.run_dir/'report.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    repo = Path(__file__).resolve().parent
    sources = [Path(__file__), *(repo/'v2/predictive_growth'/name for name in
               ('historical_rope.py', 'historical_first_pass.py', 'historical_hybrid.py', 'block_probe.py'))]
    manifest = dict(artifacts={p.name: digest(p.read_bytes()) for p in args.run_dir.iterdir()},
                    code_sha256={str(p.relative_to(repo)): digest(p.read_bytes()) for p in sources})
    path = args.run_dir/'manifest.json'
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print('Outcome:', report['outcome'])
    for check in report.get('checks', []):
        if not check['match']:
            print('Mismatch:', check)
    if 'error' in report:
        print('STOP:', report['error'])
    print('Output:', args.run_dir.resolve())
    print('Manifest SHA-256:', digest(path.read_bytes()))
    return 0 if report['outcome'] == 'historical-log-reconstructed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
