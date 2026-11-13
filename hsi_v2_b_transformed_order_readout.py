"""Summarize verified B6g records outside the original runs; no new experiment."""
import argparse
from pathlib import Path

from v2.predictive_growth.transformed_order_readout import save_readout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--review', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    result = save_readout(a.run_dir, a.review, a.manifest_sha256, a.output)
    print(f'Readout: {a.output}\n{result["cells"]} cells; '
          f'maps {result["map_histogram"]}; new scoring: none', flush=True)


if __name__ == '__main__':
    main()
