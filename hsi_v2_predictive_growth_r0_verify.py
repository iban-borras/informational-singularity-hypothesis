"""Verify R0 synthetic results with separate algorithms, outside the sealed run."""
import argparse
from pathlib import Path
import tempfile

from v2.predictive_growth.oracle import verify_job, verify_acceptance
from v2.predictive_growth.runtime import Budget, atomic, check_manifest, read, schedule, sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    run, output = args.run_dir.resolve(), args.output.resolve()
    if output == run or run in output.parents or output.exists():
        parser.error('Use a new verification report outside the sealed run')
    manifest = check_manifest(run)
    ident = read(run/'identity.json')
    root = Path(__file__).resolve().parent
    # Verify the checker itself without importing any executor implementation.
    for name in ('hsi_v2_predictive_growth_r0_verify.py', 'v2/predictive_growth/oracle.py',
                 'v2/predictive_growth/runtime.py'):
        if sha(root/name) != ident['code'][name]:
            raise ValueError(f'Checker identity changed: {name}')
    folders = sorted({str((run/name).parent) for name in manifest['artifacts'] if name.endswith('/case.json')})
    with tempfile.TemporaryDirectory(prefix='hsi-r0-verification-') as scratch:
        # The same total ceiling includes the original bank and this verification.
        budget = Budget(scratch, previous=read(run/'progress.json')['elapsed_seconds'])
        checks = schedule(verify_job, folders, args.workers, budget, 'external verification')
        result = verify_acceptance(run, checks)
        if read(run/'summary.json') != result:
            raise AssertionError('Run summary differs from independent reconstruction')
        budget.sample()
        result.update(manifest_sha256=sha(run/'manifest.json'),
                      combined_elapsed_seconds=budget.elapsed,
                      verification_peak_rss_bytes=budget.peak)
    atomic(output, result)
    print(f'Independent algorithms: {result["status"]}; {result["cases"]} cases; '
          f'{result["attained_extrema_checks"]} attained-extrema comparisons.\nReport: {output}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
