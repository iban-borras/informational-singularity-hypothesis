"""Prepare bounded B20->24 predictions; separately measure fixed fine B24 windows."""
import argparse
import math
from pathlib import Path
import platform
import statistics
import time

import numba
import numpy
import psutil

from v2.predictive_growth.compact_lineage import (
    TAIL_START, TAIL_STOP, WINDOW_CELLS, advance, densities, deserialize,
    normalized_edges,
    serialize, source_stages as lineage_seed, windows,
)
from v2.predictive_growth.fine_window_scan import count_windows
from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.historical_rope import Rope
from v2.predictive_growth.runtime import atomic, lock, read, sha
from v2.predictive_growth.stage_transport import from_counts


ROOT = Path(__file__).resolve().parent
ARCHIVE_MANIFEST_SHA256 = '12295E72B9DCD3FB5DDF95F7631E621E394B5189A2CA700507217556EA3D6B2A'
CODE = (
    Path(__file__), ROOT / 'v2/predictive_growth/compact_lineage.py',
    ROOT / 'v2/predictive_growth/fine_window_scan.py',
    ROOT / 'v2/predictive_growth/stage_transport.py',
    ROOT / 'v2/predictive_growth/historical_rope.py',
    ROOT / 'v2/predictive_growth/historical_first_pass.py',
    ROOT / 'v2/predictive_growth/block_probe.py',
    ROOT / 'v2/predictive_growth/runtime.py',
    ROOT / 'v2/growth_forecast/scan.py',
    ROOT / 'v2/growth_forecast/spec.py',
)


def code_identity():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in CODE}


def b20_seed():
    rope = Rope(max_seconds=600, rss_limit=2 * 2**30)
    graph, frame = frame_after_prefix(20)
    root = rope.import_blocks(graph, frame)
    base = rope.sub(root, 1, rope.nodes[root].chars - 2)
    root = rope.sub(base, 0, rope.nodes[base].chars - 1)
    profiles, motifs = [], []
    for j in range(21):
        n = rope.nodes[root].bits
        if n < 128:
            raise ValueError('B20 stage cannot seed 128 cells')
        profiles.append(from_counts(n, rope.counts(root, 0, n, 128)))

        def bits(start):
            return bytes(rope.prefix_ones(root, i + 1) - rope.prefix_ones(root, i)
                         for i in range(start, start + 64))

        motifs.append((bits(0), bits(n - 64)))
        if j < 20:
            root, _ = rope.prune(root)
        rope.guard()
    return tuple(profiles), tuple(motifs), rope.peak_rss


def prepare(run):
    if run.exists() and any(run.iterdir()):
        raise ValueError('Prepare requires a new empty directory')
    run.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    print('[B20 source] Deriving 21 stages and edge motifs symbolically; no snapshot I/O', flush=True)
    profiles, motifs, source_peak = b20_seed()
    states = dict(M0=profiles, M1=lineage_seed(profiles),
                  M2=lineage_seed(profiles, motifs))
    checkpoints, peak, parent_lengths = {}, source_peak, {}
    for depth in range(20, 25):
        for model in ('M0', 'M1', 'M2'):
            current = states[model]
            if depth == 24:
                # Historical endpoints are disclosed coarse side information.
                parent = parent_lengths[model]
                alignment = (TAIL_START, TAIL_STOP, 2 * parent + 3, current[0].length)
            else:
                alignment = (0, 0, 0, 0)
            blob = serialize(model, depth, current, alignment)
            if deserialize(blob) != (model, depth, current, alignment):
                raise AssertionError('Serialized live state changed on round trip')
            name = f'{model}-B{depth}.bin'
            atomic(run / name, blob)
            checkpoints[name] = dict(sha256=sha(run / name), bytes=len(blob),
                                     model=model, depth=depth,
                                     full_length=current[0].length)
            if depth == 23:
                parent_lengths[model] = current[0].length
            rss = psutil.Process().memory_info().rss
            peak = max(peak, rss)
            if rss > 2 * 2**30:
                raise RuntimeError('Preparation RSS exceeded 2 GiB')
            print(f'[prepare] {model} B{depth} | {len(blob):,}/65,536 state bytes | '
                  f'{current[0].length:,} ideal bits | RAM {rss/2**20:.0f} MiB', flush=True)
            if depth < 24:
                states[model] = advance(model, current)
    manifest = dict(schema_version=1, stage='prepare', source_depth=20,
                    target_depth=24, models=['M0', 'M1', 'M2'],
                    checkpoints=checkpoints, code_sha256=code_identity(),
                    environment=dict(python=platform.python_version(),
                                     numpy=numpy.__version__, numba=numba.__version__,
                                     platform=platform.platform()),
                    target_payload_reads=0, offsets_selected=False,
                    elapsed_seconds=time.monotonic() - began,
                    sampled_peak_rss_bytes=peak)
    atomic(run / 'prepare_manifest.json', manifest)
    print('Prepared: 15 bounded states; no B@24 offsets or payload selected', flush=True)
    print('Output:', run.resolve(), flush=True)
    print('Manifest SHA-256:', sha(run / 'prepare_manifest.json'), flush=True)


def state(run, manifest, model, depth):
    name = f'{model}-B{depth}.bin'
    record = manifest['checkpoints'][name]
    path = run / name
    if sha(path) != record['sha256']:
        raise ValueError(f'Checkpoint identity mismatch: {name}')
    actual_model, actual_depth, stages, alignment = deserialize(path.read_bytes())
    if (actual_model, actual_depth) != (model, depth):
        raise ValueError('Checkpoint model/depth mismatch')
    return stages, alignment


def archive_b24(archive):
    if sha(archive / 'manifest.json') != ARCHIVE_MANIFEST_SHA256:
        raise ValueError('Archived growth-run manifest identity mismatch')
    manifest = read(archive / 'manifest.json')
    result_path = archive / 'B24/result.json'
    if sha(result_path) != manifest['artifacts']['B24/result.json']:
        raise ValueError('Archived B24 coarse result identity mismatch')
    result = read(result_path)
    spec = result['spec']
    if (spec['depth'] != 24 or spec['observable'] != TAIL_STOP
            or tuple(spec['supports']['T']) != (TAIL_START, TAIL_STOP)
            or spec['k'] != 4096 or len(result['profiles']['T']['counts']) != 4096):
        raise ValueError('Archived B24 coarse geometry mismatch')
    return result, sha(result_path), sha(archive / 'manifest.json')


def fixed_predictions(run, manifest, archive):
    sites = windows()
    coarse, result_sha, archive_sha = archive_b24(archive)
    c = coarse['profiles']['T']['counts']
    span = TAIL_STOP - TAIL_START
    coarse_widths = [(i + 1) * span // 4096 - i * span // 4096
                     for i in range(4096)]
    from v2.predictive_growth.stage_transport import Profile
    coarse_profile = Profile(span, tuple(n / w for n, w in zip(c, coarse_widths)))
    model_states = {}
    for model in ('M0', 'M1', 'M2'):
        stages, alignment = state(run, manifest, model, 24)
        parent, _ = state(run, manifest, model, 23)
        expected = (TAIL_START, TAIL_STOP, 2 * parent[0].length + 3,
                    stages[0].length)
        if alignment != expected:
            raise ValueError(f'{model} alignment not bound to its prior state')
        model_states[model] = (stages[0], alignment)
    predictions = []
    for j, (start, stop) in enumerate(sites):
        observed_edges = [start + i * (stop - start) // WINDOW_CELLS
                          for i in range(WINDOW_CELLS + 1)]
        rows = {'C4096': densities(coarse_profile,
                                  [edge - TAIL_START for edge in observed_edges])}
        for model, (full, (_, _, tstart, tend)) in model_states.items():
            edges = normalized_edges(observed_edges, TAIL_START, TAIL_STOP,
                                     tstart, tend)
            rows[model] = densities(full, edges)
        predictions.append(dict(window=j, start=start, stop=stop,
                                predicted_densities=rows))
    return dict(schema_version=1, windows=predictions,
                archive_manifest_sha256=archive_sha,
                archived_result_sha256=result_sha,
                source_sha256=coarse['spec']['expected_sha256'],
                model_lengths={m: x[0].length for m, x in model_states.items()})


def scores(predictions, measurement):
    rows = []
    if len(predictions['windows']) != 6 or len(measurement['counts']) != 6:
        raise ValueError('Incomplete fine-window measurement')
    for window, counts in zip(predictions['windows'], measurement['counts']):
        width = (window['stop'] - window['start']) // WINDOW_CELLS
        if (window['stop'] - window['start'] != WINDOW_CELLS * width
                or len(counts) != WINDOW_CELLS
                or any(type(value) is not int or not 0 <= value <= width
                       for value in counts)):
            raise ValueError('Invalid fine-window integer counts')
        if set(window['predicted_densities']) != {'M0', 'M1', 'M2', 'C4096'}:
            raise ValueError('Incomplete model inventory')
        y = [value / width for value in counts]
        median = statistics.median(y)
        activity = sum(abs(value - median) for value in y) / len(y)
        ym = statistics.fmean(y)
        yvar = statistics.fmean((value - ym)**2 for value in y)
        results = {}
        for model, p in window['predicted_densities'].items():
            if len(p) != WINDOW_CELLS or any(not math.isfinite(v) or not 0 <= v <= 1
                                             for v in p):
                raise ValueError('Invalid predicted density vector')
            pm = statistics.fmean(p)
            pvar = statistics.fmean((value - pm)**2 for value in p)
            cov = statistics.fmean((a - ym) * (b - pm) for a, b in zip(y, p))
            results[model] = dict(error=statistics.fmean(abs(a - b) for a, b in zip(y, p)),
                                  bias=pm - ym,
                                  sd_ratio=math.sqrt(pvar / yvar) if yvar else None,
                                  correlation=(cov / math.sqrt(yvar * pvar)
                                               if yvar and pvar else None))
        rows.append(dict(window=window['window'], start=window['start'],
                         stop=window['stop'], activity=activity, models=results))
    m1_wins = sum(r['models']['M1']['error'] < min(r['models']['M0']['error'],
                      r['models']['C4096']['error']) for r in rows)
    m1_active = sum(r['activity'] > 0 and
                    r['models']['M1']['error'] <= r['activity'] / 2 for r in rows)
    m2_wins = sum(r['models']['M2']['error'] < r['models']['M1']['error'] for r in rows)
    mean = {m: statistics.fmean(r['models'][m]['error'] for r in rows)
            for m in ('M0', 'M1', 'M2', 'C4096')}
    primary = (m1_wins >= 4 and m1_active >= 4
               and mean['M1'] <= .9 * min(mean['M0'], mean['C4096']))
    incremental = m2_wins >= 4 and mean['M2'] <= .9 * mean['M1']
    return dict(windows=rows, pooled_error=mean, m1_wins=m1_wins,
                m1_informative_windows=m1_active, m2_wins=m2_wins,
                m1_improvement=primary, m2_incremental_improvement=incremental,
                outcome='descriptive-compact-lineage-measured')


def measure(run, archive, source):
    manifest_path = run / 'prepare_manifest.json'
    manifest = read(manifest_path)
    if manifest['stage'] != 'prepare' or manifest['code_sha256'] != code_identity():
        raise ValueError('Preparation identity or code changed; stop')
    if (run / 'manifest.json').exists():
        raise ValueError('Measurement already complete; preserve the run')
    predictions = fixed_predictions(run, manifest, archive)
    predicted_path = run / 'predictions_before_payload.json'
    if predicted_path.exists():
        if read(predicted_path) != predictions:
            raise ValueError('Previously saved predictions disagree; stop')
    else:
        atomic(predicted_path, predictions)
    coarse, _, _ = archive_b24(archive)
    spec = coarse['spec']
    print('[read] Six fixed fine windows; one complete certified B@24 gzip pass', flush=True)
    print('[resume] If interrupted, gzip restarts from byte zero; predictions stay fixed', flush=True)
    began, last, peak = time.monotonic(), 0.0, 0

    def progress(done, total, observable, elapsed):
        nonlocal last, peak
        now = time.monotonic()
        if done != total and now - last < 15:
            return
        last = now
        rss = psutil.Process().memory_info().rss
        peak = max(peak, rss)
        if rss > 2 * 2**30:
            raise RuntimeError('Streaming RSS exceeded 2 GiB; preserve predictions')
        rate = done / max(elapsed, 1e-9)
        eta = (total - done) / rate if rate else None
        print(f'[read] {done:,}/{total:,} packed bytes ({100*done/total:.1f}%) | '
              f'{observable:,} observable bits | {rate/2**20:.1f} MiB/s | '
              f'ETA {eta/60:.1f} min | RAM {rss/2**20:.0f} MiB '
              f'(peak {peak/2**20:.0f}) | workers 1', flush=True)
        atomic(run / 'progress.json', dict(stage='measure', packed_bytes=done,
                                          packed_total=total, observable_bits=observable,
                                          elapsed_seconds=elapsed, eta_seconds=eta,
                                          rss_bytes=rss, peak_rss_bytes=peak))

    measurement_path = run / 'fine_counts.json'
    if measurement_path.exists():
        measurement = read(measurement_path)
        if measurement['compressed_sha256'] != spec['expected_sha256']:
            raise ValueError('Existing measurement source identity mismatch')
    else:
        measurement = count_windows(source, spec,
                                    [(w['start'], w['stop']) for w in predictions['windows']],
                                    WINDOW_CELLS, progress)
        atomic(measurement_path, measurement)
    result = scores(predictions, measurement)
    result.update(stage='measure', prepare_manifest_sha256=sha(manifest_path),
                  predictions_sha256=sha(predicted_path),
                  source_sha256=measurement['compressed_sha256'],
                  elapsed_seconds=time.monotonic() - began,
                  sampled_peak_rss_bytes=peak)
    atomic(run / 'summary.json', result)
    paths = (manifest_path, predicted_path, measurement_path, run / 'summary.json')
    atomic(run / 'manifest.json', dict(schema_version=1, outcome=result['outcome'],
                                      inputs={p.name: sha(p) for p in paths},
                                      source_sha256=measurement['compressed_sha256'],
                                      code_sha256=code_identity()))
    print('Outcome:', result['outcome'], flush=True)
    print('M1 improvement:', result['m1_improvement'],
          '| M2 incremental:', result['m2_incremental_improvement'], flush=True)
    print('Output:', run.resolve(), flush=True)
    print('Manifest SHA-256:', sha(run / 'manifest.json'), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'measure'), required=True)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--archive-run', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--authorize-b24-read', action='store_true')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        parser.error('Explicit --execute required')
    if args.stage == 'measure' and (not args.archive_run or not args.source
                                    or not args.authorize_b24_read):
        parser.error('Measurement requires archive, source and explicit B@24 read flag')
    with lock(args.run_dir):
        if args.stage == 'prepare':
            prepare(args.run_dir)
        else:
            measure(args.run_dir, args.archive_run, args.source)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
