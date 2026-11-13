"""Recompute a descriptive B6 readout outside both frozen stage directories."""
import argparse
from pathlib import Path

from v2.predictive_growth.dependency_grammar_readout import analyse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-run', type=Path, required=True)
    parser.add_argument('--prepared-manifest-sha256', required=True)
    parser.add_argument('--evaluated-run', type=Path, required=True)
    parser.add_argument('--evaluated-manifest-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    analyse(args.prepared_run, args.evaluated_run, args.output,
            args.prepared_manifest_sha256, args.evaluated_manifest_sha256)


if __name__ == '__main__':
    main()
