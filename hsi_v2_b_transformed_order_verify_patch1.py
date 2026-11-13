"""Separate versioned verifier for existing, frozen B6g source runs."""
import argparse
from pathlib import Path
import sys

from v2.predictive_growth.transformed_order_source_verify_patch1 import verify_run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print('Dry run: versioned independent verifier; no inputs read. Add --execute to start.')
        return 0
    try:
        return verify_run(args.run_dir, args.manifest_sha256)
    except BaseException as error:
        print(f'[stopped] {error}\nPreserve {args.run_dir} and both verification directories.\n'
              'Resolve the cause, then repeat the same patch-1 verification command.', file=sys.stderr, flush=True)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
