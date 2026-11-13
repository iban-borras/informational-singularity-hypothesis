"""Verify B6ai fractions by integer cross-products directly from saved pass counts."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

from hsi_v2_b_equal_pass_readout import ROOT, load_sources, read, require, save, sha


def same(value, numerator, denominator):
    require(value['denominator'] > 0 and
            value['numerator'] * denominator == numerator * value['denominator'], 'Rational cross-product mismatch')
    require(value['decimal'] == numerator / denominator, 'Displayed decimal mismatch')


def verify(data, cases):
    # This calculation does not call analyse(), fraction(), or its prefix tables.
    kmax = min(len(o['pass_curve'])-1 for c in cases.values() for o in c['observations'])
    require(data['common_k'] == kmax, 'Common coverage mismatch')
    expected = {(c, v, d, k) for c in ('A', 'B') for v in ('rotate', 'reverse')
                for d in (23, 24) for k in range(1, kmax+1)}
    rows = data['rows']
    require(len(rows) == len(expected) and
            {(r['cohort'], r['control'], r['depth'], r['k']) for r in rows} == expected, 'Row coverage mismatch')
    for row in rows:
        c, v, d, k = (row[x] for x in ('cohort', 'control', 'depth', 'k'))
        effects = {}
        for p in ('original', 'shifted'):
            a = cases[f'{c}_{v}_{p}']['observations'][d-23]
            b = cases[f'baseline_{p}']['observations'][d-23]
            na, nb = a['predecessor_bits'], b['predecessor_bits']
            sa = sum(a['pass_curve'][j]['output_bits'] for j in range(k))
            sb = sum(b['pass_curve'][j]['output_bits'] for j in range(k))
            ta = sum(x['output_bits'] for x in a['pass_curve'][:-1])
            tb = sum(x['output_bits'] for x in b['pass_curve'][:-1])
            numerator, denominator = sa*nb-sb*na, na*nb
            total = ta*nb-tb*na
            effect = row[p]
            same(effect['control_gain'], sa, na)
            same(effect['baseline_gain'], sb, nb)
            same(effect['effect'], numerator, denominator)
            same(effect['stopped_effect'], total, denominator)
            same(effect['remaining_effect'], total-numerator, denominator)
            require(effect['sign'] == (numerator > 0)-(numerator < 0), 'Sign mismatch')
            effects[p] = (numerator, denominator)
        a, b = effects['original'], effects['shifted']
        same(row['interaction'], b[0]*a[1]-a[0]*b[1], b[1]*a[1])
        require(row['opposite_nonzero_signs'] == (a[0]*b[0] < 0), 'Policy-sign mismatch')
    return dict(status='exact-integer-cross-products-verified', common_k=kmax,
                paired_rows=len(rows), policy_effects=2*len(rows), scalar_fractions=11*len(rows),
                new_H_trajectories=0, independent_scope='arithmetic only; shared immutable source/replay identity checks')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Preserve existing verification')
    manifest_path = args.input_dir / 'manifest.json'
    require(sha(manifest_path) == args.manifest_sha256.upper(), 'Analysis manifest identity')
    manifest = read(manifest_path)
    require(manifest['status'] == 'completed', 'Incomplete analysis')
    require(sha(ROOT / manifest['plan']['path']) == manifest['plan']['sha256'], 'Plan identity')
    for name, digest in manifest['code'].items():
        require(sha(ROOT / name) == digest, 'Analysis code identity')
    for name, digest in manifest['artifacts'].items():
        require(sha(args.input_dir / name) == digest, 'Analysis output identity')
    cases, _, count = load_sources()
    result = verify(read(args.input_dir / 'equal_pass.json'), cases)
    result.update(created_utc=datetime.now(timezone.utc).isoformat(), prior_package_entries=count,
                  manifest_sha256=sha(manifest_path), verifier_sha256=sha(Path(__file__)))
    save(args.output, result)
    print(f'Verified | {result["scalar_fractions"]} rational values | {result["policy_effects"]} effects | {args.output}')


if __name__ == '__main__':
    main()
