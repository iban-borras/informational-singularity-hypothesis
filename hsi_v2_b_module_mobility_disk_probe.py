"""Bounded B6i storage/resource check on an already visited B23 prefix, not a census."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_module_mobility_census_disk as cli
from v2.predictive_growth import module_mobility_disk as core
from v2.predictive_growth import module_mobility_disk_oracle as oracle
from v2.predictive_growth.runtime import atomic, sha


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    if not args.execute:
        print('Dry run; no source opened. Diagnostic prefix only, no scientific readout.')
        return
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=False)
    clock = cli.prior.Clock(run/'runtime', rss_limit=2 << 30)
    clock.seconds = 1800
    blobs, hashes = cli.inputs(cli.DEFAULT_INPUTS)
    g = cli.prior.receipt_check(blobs['B23.bin'], json.loads(blobs['B23.json']))
    store = core.Store(run/'probe.sqlite', g, clock.guard)
    started, last, phases = clock.elapsed, [0.], []
    def progress(e):
        now = time.monotonic()
        if now >= last[0]:
            print(f'[bounded storage probe] {e.next_term:,} terms / {e.next_fragment:,} proofs | '
                  f'{clock.elapsed:.1f}s | RAM {clock.sample()/2**20:.0f} MiB | '
                  f'DB {(run/"probe.sqlite").stat().st_size/2**20:.0f} MiB', flush=True)
            last[0] = now+10
    store.progress = progress
    try:
        # Same [0, 2^32) structural prefix at four nested scales; old run visited
        # at least 21 modules of width 2^30, so no new source domain is sampled.
        for k, count in ((24, 256), (26, 64), (28, 16), (30, 4)):
            t, before = clock.elapsed, store.next_fragment
            for j in range(count):
                store.module(k, j)
            phases.append(dict(level=k, modules=count, added_fragments=store.next_fragment-before,
                               seconds=clock.elapsed-t, sampled_rss_bytes=clock.sample()))
        counts = dict(terms=store.next_term, fragments=store.next_fragment)
    finally:
        store.close()
    production_seconds = clock.elapsed-started
    del g
    replay = oracle.Replay(run/'probe.sqlite', oracle.Source(blobs['B23.bin'], clock.guard), run/'replay', clock.guard)
    try:
        for row in replay.db.execute('SELECT * FROM modules ORDER BY level,module'):
            k, j, start, stop, first, last_bit, mask, content, proof, ones = row
            q = replay.fragment(proof)
            node, lo = replay.source.normal(replay.source.root, j << k, 1 << k)
            oracle.require(q[1:5] == (node, lo, k, content), 'probe root/source binding')
            oracle.require((start, stop, first, last_bit) ==
                           (j << k, (j+1) << k, replay.source.bit_rank(start), replay.source.bit_rank(stop)), 'probe coordinates')
            oracle.require(replay.term(content)[5:8] == (last_bit-first, ones, mask), 'probe mask/counts')
            replay.fm.add(proof)
        oracle.require(replay.proofs() == counts, 'probe inventory')
    finally:
        replay.close()
    report = dict(schema='b6i-disk-resource-probe-v1', source_files=hashes, phases=phases,
                  structural_prefix=[0, 1 << 32], production_seconds=production_seconds,
                  total_seconds=clock.elapsed, peak_sampled_rss_bytes=clock.peak, shared_store=counts,
                  sqlite_bytes=(run/'probe.sqlite').stat().st_size, independent_proof_replay='verified',
                  limits=dict(rss_bytes=2 << 30, active_seconds=1800), scientific_census=False,
                  source_scope='previously-visited-retained-B23-prefix-only',
                  code={n: sha(cli.ROOT/n) for n in cli.CODE},
                  probe_code_sha256=sha(Path(__file__)), created_utc=datetime.now(timezone.utc).isoformat())
    atomic(run/'report.json', report)
    atomic(run/'manifest.json', dict(artifacts={n: sha(run/n) for n in ('report.json', 'probe.sqlite')}))
    print(f'[probe verified] {counts} | {clock.elapsed:.1f}s | peak {clock.peak/2**20:.0f} MiB\nReport: {run/"report.json"}', flush=True)


if __name__ == '__main__':
    main()
