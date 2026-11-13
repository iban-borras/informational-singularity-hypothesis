"""B@19..24 finite density forecast, or its isolated synthetic checks."""
import argparse
from pathlib import Path

from v2.predictive_growth.runtime import atomic, lock, sha
from v2.growth_forecast import execution, spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('synthetic', 'run', 'identity'), required=True)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--source-root', type=Path, default=spec.SOURCE_ROOT)
    parser.add_argument('--workers', type=int, choices=(1, 2, 3, 4), default=4)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--audit-sha256')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.stage == 'identity':
        print(execution.package_identity()['package_sha256'])
        return 0
    if not args.execute or args.run_dir is None:
        parser.error('--execute and --run-dir are required')
    if args.stage == 'synthetic':
        from v2.growth_forecast.synthetic import run_bank
        run_bank(args.run_dir.resolve())
    else:
        with lock(args.run_dir.resolve()):
            execution.execute(args)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
