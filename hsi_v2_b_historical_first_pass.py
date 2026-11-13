"""Compare the legacy B22 first-pass length model with the existing log capture."""
import argparse
import json
from pathlib import Path

from v2.predictive_growth.historical_first_pass import first_hybrid_pass
from v2.predictive_growth.historical_hybrid import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic-report', type=Path, required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.run_dir.exists():
        parser.error('Use a new directory')
    print('[derive] Symbolic first-pass lengths; 30 GB outer / 500 MB inner / 10k overlap')
    report = first_hybrid_pass()
    if args.diagnostic_report.suffix != '.json' or args.diagnostic_report.stat().st_size > 8*1024**2:
        parser.error('Only a bounded diagnostic JSON is allowed')
    raw = args.diagnostic_report.read_bytes()
    previous = json.loads(raw)
    row = next(r for r in previous['historical_log'] if r['depth'] == 22)
    report.update(diagnostic_report_sha256=digest(raw),
                  logged_output_chars=row['first_pass_output_chars'],
                  exact_length_match=report['historical_output_chars'] == row['first_pass_output_chars'],
                  snapshot_payload_reads=0, snapshot_payload_writes=0,
                  full_b22_b24_reconstruction=False, payload_identity_claim=False)
    args.run_dir.mkdir(parents=True)
    (args.run_dir/'report.json').write_text(json.dumps(report, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    repo = Path(__file__).resolve().parent
    code = [Path(__file__), repo/'v2/predictive_growth/historical_first_pass.py',
            repo/'v2/predictive_growth/historical_hybrid.py', repo/'v2/predictive_growth/block_probe.py']
    manifest = dict(artifacts={'report.json': digest((args.run_dir/'report.json').read_bytes())},
                    code_sha256={str(p.relative_to(repo)): digest(p.read_bytes()) for p in code})
    path = args.run_dir/'manifest.json'
    path.write_text(json.dumps(manifest, sort_keys=True, indent=2)+'\n', encoding='utf-8')
    print('Predicted historical length:', report['historical_output_chars'])
    print('Logged length:', report['logged_output_chars'])
    print('Exact length match:', report['exact_length_match'])
    print('Manifest SHA-256:', digest(path.read_bytes()))


if __name__ == '__main__':
    main()
