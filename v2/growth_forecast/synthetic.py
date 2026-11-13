"""Synthetic evidence only; never resolves or opens the HSI source root."""
import gzip
import hashlib
import time
from pathlib import Path

import numpy as np

from v2.predictive_growth.runtime import atomic, digest, sha
from . import model, oracle, scan, spec


def pack(values):
    codes = np.asarray(values, dtype=np.uint8)
    if np.any(codes > 3):
        raise ValueError('Invalid synthetic symbol')
    padded = np.pad(codes, (0, (-len(codes)) % 4)).reshape(-1, 4)
    return ((padded[:, 0] << 6) | (padded[:, 1] << 4) | (padded[:, 2] << 2) | padded[:, 3]).tobytes()


def preflight():
    start = time.monotonic()
    comparisons = 0
    for byte in range(256):
        for valid in range(1, 5):
            raw = bytes([byte])
            result = scan.decode(np.frombuffer(raw, dtype=np.uint8), valid, scan.BITS, scan.SIZES)
            if result.tobytes() != oracle.project(raw, valid):
                raise AssertionError('Compiled decoder differs from independent bit-shift reference')
            comparisons += 1
    coefficients = dict(a=.125, b=.75)
    vectors = [np.full(16, .5), np.linspace(.05, .95, 16),
               np.tile([.1, .9], 8), np.linspace(.05, .95, 16)[::-1]]
    checked = 0
    max_delta = 0.
    for z0 in vectors:
        for name in spec.MODELS:
            z, n = z0, 257
            for step in range(4):
                total = 3*n+7
                curve, _ = model.compose(n, total, z, name, coefficients)
                for a, b in spec.domains(n, total).values():
                    query = spec.partition(a, b, 16)
                    actual = model.integrate(curve, query)
                    expected = np.asarray(oracle.integrals(curve, query))
                    delta = float(max(abs(actual-expected)))
                    max_delta = max(max_delta, delta)
                    if delta > spec.NUMERIC_ATOL:
                        raise AssertionError('Compiled integrator differs from rational oracle')
                    checked += 1
                z = model.integrate(curve, spec.partition(0, total, 16))
                n = total
    x = np.linspace(.1, .9, 256)
    learned = model.fit(x, .125+.75*x, np.ones(256))
    if abs(learned['a']-.125) > 1e-12 or abs(learned['b']-.75) > 1e-12:
        raise AssertionError('Planted affine rule not recovered')
    if not model.fit(np.full(256, .5), x, np.ones(256))['degenerate']:
        raise AssertionError('Constant fit not declared degenerate')
    if model.metrics(np.full(16, .5), np.full(16, .5), np.full(16, 100))['informative']:
        raise AssertionError('A constant cannot count as informative success')
    return dict(decoder_cases=comparisons, integration_cases=checked,
                maximum_integration_delta=max_delta, numeric_atol=spec.NUMERIC_ATOL,
                planted_fit=True, constant_guard=True, compiled=True,
                elapsed_seconds=time.monotonic()-start, hsi_payloads_read=0)


def synthetic_job(root, depth, word, parent_length, chunk=4096):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    # Parentheses and all possible end padding lengths are exercised elsewhere.
    symbols = np.concatenate(([2], np.frombuffer(word, dtype=np.uint8), [3])).astype(np.uint8)
    payload = pack(symbols)
    path = root/f'synthetic-{depth}.struct.gz'
    compressed = gzip.compress(payload, mtime=0)
    atomic(path, compressed)
    supports = {'full': (0, len(word))} if parent_length is None else spec.domains(parent_length, len(word))
    job_spec = dict(depth=depth, observable=len(word), structural=len(symbols), compressed=len(compressed),
                    expected_sha256=hashlib.sha256(compressed).hexdigest().upper(),
                    supports=supports, parent_length=parent_length, k=4096)
    return dict(spec=job_spec, path=str(path), folder=str(root/f'job-{depth}'),
                binding=digest(job_spec), chunk_bytes=chunk)


def run_bank(run):
    from .execution import freeze_forecast, evaluate, package_identity
    run = Path(run)
    if run.exists() and any(run.iterdir()):
        raise ValueError('Synthetic bank needs a new empty directory')
    run.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    print('[synthetic] Compiled decoder and rational integration witnesses; no HSI payload', flush=True)
    report = preflight()
    rng = np.random.Generator(np.random.PCG64(20260919))
    probabilities = np.repeat(np.linspace(.1, .9, 256), 32)
    words = {19: (rng.random(8192) < probabilities).astype(np.uint8).tobytes()}
    for depth in range(20, 25):
        prev = words[depth-1]
        words[depth] = oracle.expanded_copy(prev)+bytes(1-v for v in prev)
    results = {}
    for depth in (19, 20):
        job = synthetic_job(run/'inputs', depth, words[depth], len(words[depth-1]) if depth > 19 else None)
        results[depth] = scan.scan(job)
    prediction = freeze_forecast(results[19], results[20], [len(words[d]) for d in range(21, 25)])
    atomic(run/'forecast_before_readout.json', prediction)
    for depth in range(21, 25):
        job = synthetic_job(run/'inputs', depth, words[depth], len(words[depth-1]))
        job['spec']['supports']['accumulated'] = (len(words[20]), len(words[depth]))
        job['binding'] = digest(job['spec'])
        results[depth] = scan.scan(job)
    exact_count_checks = 0
    for depth, result in results.items():
        word = np.frombuffer(words[depth], dtype=np.uint8)
        for name, item in result['profiles'].items():
            bounds = spec.partition(item['start'], item['stop'], 4096)
            expected = [int(word[a:b].sum()) for a, b in zip(bounds, bounds[1:])]
            if expected != item['counts']:
                raise AssertionError('Streaming profiles differ from full synthetic array')
            exact_count_checks += 4096
    readout = evaluate(prediction, results)
    atomic(run/'summary.json', readout)
    report.update(exact_count_checks=exact_count_checks, sources=6,
                  elapsed_seconds=time.monotonic()-started, outcome='synthetic-growth-bank-verified')
    atomic(run/'verification.json', report)
    atomic(run/'package.json', package_identity())
    artifacts = {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*')) if p.is_file()}
    atomic(run/'manifest.json', dict(outcome=report['outcome'], artifacts=artifacts))
    print(f"[synthetic completed] {exact_count_checks:,} exact cell-count checks; {report['elapsed_seconds']:.1f}s\n"
          f"Manifest SHA-256: {sha(run/'manifest.json')}", flush=True)
