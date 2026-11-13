"""Compare a target-free block reference with six archived count JSONs only."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil

from v2.predictive_growth.block_reference import build, comparison, validate_result


DEPTHS = tuple(range(19, 25))
SCALES = (16, 64, 256, 1024, 4096)
MAX_JSON_BYTES = 8*1024**2
TIME_LIMIT_SECONDS = 15*60
RSS_LIMIT_BYTES = 2*1024**3


def digest(raw):
    return hashlib.sha256(raw).hexdigest().upper()


def read_bounded(path):
    with path.open('rb') as f:
        raw = f.read(MAX_JSON_BYTES+1)
    if len(raw) > MAX_JSON_BYTES:
        raise ValueError(f'JSON size limit exceeded: {path.name}')
    return raw


def checked_json(path, expected):
    raw = read_bounded(path)
    if digest(raw) != expected.upper():
        raise ValueError(f'Artifact identity mismatch: {path.name}')
    return json.loads(raw)


def save(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.write('\n')


class Limits:
    def __init__(self):
        self.start = time.monotonic()
        self.process = psutil.Process()
        self.peak = 0

    def check(self):
        rss = self.process.memory_info().rss
        self.peak = max(self.peak, rss)
        elapsed = time.monotonic()-self.start
        if rss > RSS_LIMIT_BYTES or elapsed > TIME_LIMIT_SECONDS:
            raise RuntimeError('Planning limit exceeded; stop without changing the model')
        return elapsed, rss


def run(args):
    archive, output = args.archive_run.resolve(), args.run_dir.resolve()
    if output == archive or archive in output.parents or output in archive.parents:
        raise ValueError('Output and immutable input trees must be separate')
    if output.exists():
        raise ValueError('Output exists; use a new directory, never overwrite a run')
    output.mkdir(parents=True)
    limits = Limits()
    consumed = []
    status, rows, predicted_rows = 'running', [], []
    verified_sources, checked_supports = 0, 0
    try:
        print('[derive] Exact stage-word graph through B24; no archived values loaded', flush=True)
        reference = build()
        roots = {str(d): dict(root=reference.root(d), observable=reference.length(d),
                             ones=reference.graph.nodes[reference.root(d)].ones)
                 for d in DEPTHS}
        save(output/'reference_before_comparison.json', dict(
            scope='mechanical-reference; historical agreement not yet checked',
            stages=reference.stages, nodes=[asdict(n) for n in reference.graph.nodes],
            sources=roots))
        limits.check()
        print('[identity] Reading only the archive manifest and B19..B24/result.json', flush=True)
        manifest = checked_json(archive/'manifest.json', args.archive_manifest_sha256)
        total_supports = sum(len(reference.supports(d)) for d in DEPTHS)
        for depth in DEPTHS:
            key = f'B{depth}/result.json'
            path = (archive/key).resolve()
            if archive not in path.parents:
                raise ValueError('Artifact resolves outside the archive')
            observed = checked_json(path, manifest['artifacts'][key])
            consumed.append(dict(path=key, sha256=manifest['artifacts'][key]))
            supports = reference.supports(depth)
            validate_result(observed, depth, supports)
            verified_sources += 1
            print(f'[length] B@{depth}: {reference.length(depth):,} bits MATCH', flush=True)
            for name, (start, stop) in supports.items():
                predicted = reference.graph.counts(reference.root(depth), start, stop, 4096)
                actual = observed['profiles'][name]['counts']
                predicted_rows.append(dict(depth=depth, support=name, start=start, stop=stop,
                                           counts=predicted))
                for k in SCALES:
                    rows.append(dict(depth=depth, support=name, **comparison(predicted, actual, k)))
                checked_supports += 1
                elapsed, rss = limits.check()
                eta = elapsed*(total_supports-checked_supports)/checked_supports
                print(f'[profiles] {checked_supports}/{total_supports} | B@{depth}/{name} | '
                      f'{elapsed:.1f}s | ETA ~{eta:.1f}s | RAM {rss/1024**2:.0f} MiB '
                      f'(sampled peak {limits.peak/1024**2:.0f}) | workers 1', flush=True)
                if rows[-1]['mismatches']:
                    first = next(i for i, (p, y) in enumerate(zip(predicted, actual)) if p != y)
                    save(output/'first_mismatch.json', dict(depth=depth, support=name, cell=first,
                         predicted=predicted[first], observed=actual[first]))
                    raise ValueError(f'Count mismatch at B{depth}/{name}/{first}; no further comparison')
        status = 'archived-profile-compatibility-exact'
    except Exception as error:
        status = 'stopped'
        save(output/'error.json', dict(type=type(error).__name__, message=str(error)))
        print('[stopped]', error, flush=True)
    elapsed = time.monotonic()-limits.start
    save(output/'predicted_profiles.json', predicted_rows)
    save(output/'comparison.json', rows)
    source_root = Path(__file__).resolve().parent
    sources = [Path(__file__).name, 'v2/predictive_growth/block_reference.py',
               'v2/predictive_growth/block_probe.py']
    summary = dict(outcome=status, sources_verified=verified_sources,
                   supports_compared=checked_supports, score_rows=len(rows),
                   finest_cells_compared=sum(r['cells'] for r in rows if r['k'] == 4096),
                   mismatches=sum(r['mismatches'] for r in rows),
                   elapsed_seconds=elapsed, sampled_peak_rss_bytes=limits.peak,
                   snapshot_payload_reads=0, observed_parameters_fitted=0,
                   production_bit_identity_claim=False, effective_closure_claim=False,
                   archive_manifest_sha256=args.archive_manifest_sha256.upper(),
                   consumed_artifacts=consumed,
                   code_sha256={s: digest((source_root/s).read_bytes()) for s in sources})
    save(output/'summary.json', summary)
    artifacts = {p.name: digest(p.read_bytes()) for p in output.iterdir() if p.is_file()}
    save(output/'manifest.json', dict(artifacts=artifacts))
    print('Outcome:', status)
    print('Output:', output)
    print('Manifest SHA-256:', digest((output/'manifest.json').read_bytes()))
    return 0 if status == 'archived-profile-compatibility-exact' else 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive-run', type=Path, required=True)
    p.add_argument('--archive-manifest-sha256', required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if not args.execute:
        print('Plan: derive through B24; read six archived JSON count tables; no snapshots.')
        print('Limits: 2 GiB sampled RSS, 15 minutes elapsed; fresh output, no resume needed for a short check.')
        return 0
    return run(args)


if __name__ == '__main__':
    sys.exit(main())
