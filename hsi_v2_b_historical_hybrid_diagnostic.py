"""Inspect historical B boundary semantics using code, a log and tiny fixtures."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from v2.predictive_growth.historical_hybrid import (
    boundary_witnesses, digest, historical_prefix_summary, parse_hybrid_log,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--log', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.run_dir.exists():
        parser.error('Use a new diagnostic directory; old artifacts stay immutable')
    if args.log.name != 'variant_B_execution.log.md' or args.log.stat().st_size > 8*1024**2:
        parser.error('Expected the bounded historical B text log only')
    repo = Path(__file__).resolve().parent
    raw = subprocess.check_output(['git', 'show', '24ff1d2:level0/hybrid_collapse_engine.py'], cwd=repo)
    revision = subprocess.check_output(['git', 'rev-parse', '24ff1d2'], cwd=repo).decode().strip()
    print('[synthetic] Historical method AST; fixed 10,000-character overlap; tiny inputs only')
    witnesses = boundary_witnesses(raw)
    print('[derive] Compact historical B1..21; no snapshot materialization')
    prefix = historical_prefix_summary()
    print('[metadata] Reading the 2026 execution log, not snapshots')
    log_raw = args.log.read_bytes()
    log_rows = parse_hybrid_log(log_raw.decode('utf-8-sig'))
    first = next(row for row in log_rows if row['depth'] == 22)
    report = dict(schema_version=1, created_utc=datetime.now(timezone.utc).isoformat(),
                  source_revision=revision, source_sha256=digest(raw),
                  log_path=str(args.log.resolve()), log_sha256=digest(log_raw),
                  witnesses=witnesses, prefix_reference=prefix, historical_log=log_rows,
                  first_frame_length_matches=(first['block_cumulative_chars'][-1] == prefix['b22_frame_chars']),
                  first_pass_observed_minus_ideal=(first['first_pass_output_chars']-prefix['b22_ideal_first_pass_chars']),
                  snapshot_payload_reads=0, snapshot_payload_writes=0,
                  exact_historical_payload_identity_established=False,
                  full_b22_b24_reconstruction=False,
                  scope='retrospective code/log diagnosis; no production or repaired data')
    args.run_dir.mkdir(parents=True)
    (args.run_dir/'historical_hybrid.py.txt').write_bytes(raw)
    (args.run_dir/'report.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    sources = [Path(__file__), repo/'v2/predictive_growth/historical_hybrid.py',
               repo/'v2/predictive_growth/block_probe.py']
    manifest = dict(artifacts={p.name: digest(p.read_bytes()) for p in args.run_dir.iterdir()},
                    code_sha256={str(p.relative_to(repo)): digest(p.read_bytes()) for p in sources})
    path = args.run_dir/'manifest.json'
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    for row in witnesses:
        print(f"[witness] {row['case']}: equal={row['equal']}")
    print('First-pass log minus ideal:', report['first_pass_observed_minus_ideal'], 'characters')
    print('Output:', args.run_dir.resolve())
    print('Manifest SHA-256:', digest(path.read_bytes()))


if __name__ == '__main__':
    main()
