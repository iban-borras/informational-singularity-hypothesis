"""B6aj: ten missing one-generation crosses from certified saved B23 states."""
import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_cohort_cut_contrast as previous
from v2.predictive_growth import policy_cross as cross


prior, core = previous.prior, previous.core
require, Limit = previous.require, previous.Limit
ROOT, REPO = previous.ROOT, previous.REPO
BASE = REPO / 'results/hsi_v2/inherited_current_policy'
SOURCE = previous.BASE / 'B22_B24_two_cohorts_M512_20261028'
SOURCE_SHA = '046A21F62D8186D9D0F905A979658FCABA3B4E39A12D28B699411FC95EF79B34'
PLAN = ROOT / 'docs/prereg/HSI_v2_B6aj_Inherited_Current_Policy_v0.1.md'
AUTH = ROOT / 'msgs/20261028T1710_iban_to-ariadna_b6aj-policy-cross-go.md'
VALIDATION = BASE / 'b6aj_validation_20261028.json'
PACKAGES = {
    previous.BASE / 'readout_20261028/package_index.json': '23AD319028D1E8273D257354C2DE03F58A3AE906EAC32224095CA4859AE7BAC2',
    REPO / 'results/hsi_v2/equal_pass/readout_20261028/package_index.json': 'B56F807C96BE4C37737C4E5C558A641E5C0D9B69E4BAA4033B1CAA24873EAA85',
}
LIMITS, GEOMETRIES = dict(previous.LIMITS), dict(previous.GEOMETRIES)
CODE = list(dict.fromkeys([Path(__file__), REPO/'v2/predictive_growth/policy_cross.py',
    REPO/'v2/predictive_growth/equal_pass.py', REPO/'tests/test_inherited_current_policy.py', *previous.CODE]))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest().upper()


def code(): return {p.relative_to(ROOT).as_posix(): sha(p) for p in CODE}


class Budget(previous.Budget):
    def event(self, phase, done, heartbeat=False):
        now = time.monotonic()
        if phase != self.phase: self.phase_start = now
        self.phase, self.done, self.last = phase, done, now
        self.peak = max(self.peak, self.process.memory_info().rss)
        elapsed = now-self.phase_start
        rate = done/elapsed if elapsed > 0 else 0
        self.save('events.jsonl', dict(phase=phase, completed_passes=done, phase_seconds=elapsed,
            passes_per_second=rate, elapsed_seconds=now-self.start, sampled_peak_rss_bytes=self.peak,
            workers=1, heartbeat=heartbeat, eta_reason='variable pass count and compressed costs'), append=True)
        print(f'{phase} | {done} passes | {rate:.3f} passes/s this phase | {now-self.start:.1f}s | '
              f'RAM peak {self.peak/(1<<20):.1f} MiB | workers 1 | ETA unavailable: variable pass count/cost', flush=True)


def evolve(b, name, payload, source, geometry, index):
    g = core.graph.decode(payload, LIMITS['payload_bytes'])
    obs23 = source['observation']
    require(core.summary(g) == {k: obs23[k] for k in ('chars', 'bits', 'ones', 'delta', 'low')}, 'Decoded B23 summary')
    for tag, data in g.nodes:
        require(tag in (core.graph.EMPTY, core.graph.OPEN, core.graph.CLOSE, core.graph.RUN, core.graph.CONCAT)
                and (tag != core.graph.RUN or data[1] in (0, data[0])), 'Non-lossless B23 source')
    state = source['terminal_state']
    require(state == int(obs23['terminal_bits'] == obs23['terminal_ones']), 'B23 continuation state')
    b.save(name+'_source_certificate.json', dict(source, status='identity-state-summary-admitted',
        scope='saved lossless B23 artifact and verified observables; no new whole raw-snapshot equality'))

    def progress(engine, row):
        b.save(f'{name}_{engine}_passes.jsonl', row, append=True)
        if row['pass_number'] % 8 == 0 or not row['had_changes']:
            b.event(f'Case {index}/10 {name}: {engine} B24', row['pass_number'])
        else: b.guard()

    b.event(f'Case {index}/10 {name}: producer B24', 0)
    following, rows = core.next_snapshot(g, state, geometry, guard=b.guard,
                                        notify=lambda r: progress('producer', r))
    size = obs23['chars']
    require(following.sub(following.root, 0, size) == g.root and
            following.sub(following.root, size+2, 2*size+2) == g.root, 'Lost complete B23 aliases')
    obs = dict(depth=24, **core.observed(core.summary(following), rows, obs23['bits']))
    terminal = int(rows[-1]['output_bits'] == rows[-1]['output_ones'])
    intervals = cross.images(source['intervals'], size)
    raw = prior.checkpoint_payload(b, name, following, obs, intervals, terminal)
    del raw, following, g
    gc.collect()
    b.save(name+'_producer.json', obs)
    b.event(f'Case {index}/10 {name}: separate Rope import', 0)
    rope = prior.make_rope(b)
    initial = core.graph.decode(payload, LIMITS['payload_bytes'])
    node = core.graph_to_rope(initial, rope)
    require(prior.small_summary(rope.nodes[node]) == core.summary(initial), 'Rope source summary')
    del initial
    b.event(f'Case {index}/10 {name}: replay B24', 0)
    node, replay, replay_state = core.rope_next(rope, node, state, geometry,
                                               notify=lambda r: progress('replay', r))
    other = dict(depth=24, **core.observed(prior.small_summary(rope.nodes[node]), replay, obs23['bits']))
    require(other == obs and replay_state == terminal, 'Separate full-pass replay differs')
    b.save(name+'_replay.json', other)
    del rope
    gc.collect()
    result = dict(subject=source['subject'], inherited=source['inherited'], current=source['current'],
        status='verified-observables', reused=False, geometry=list(geometry), source_sha256=source['sha256'],
        source_terminal_state=state, source_observation=obs23, observation=obs, terminal_state=terminal,
        inherited_intervals=source['intervals'], direct_lineages=intervals)
    b.save(name+'_result.json', result)
    b.event(f'Completed case {index}/10 {name}', obs['passes'])
    return result


def run(b):
    for path, digest in PACKAGES.items():
        package = b.read(path, digest)
        for entry in package['entries']:
            p = (ROOT/entry['path']).resolve()
            require(p.is_relative_to(ROOT) and p.stat().st_size == entry['bytes'] and sha(p) == entry['sha256'], 'Prior package: '+str(p))
            b.guard()
    manifest = b.read(SOURCE/'manifest.json', SOURCE_SHA)
    old = b.read(previous.SOURCE/'manifest.json', previous.SOURCE_MANIFEST)
    require(manifest['status'] == old['status'] == 'completed', 'Complete prior runs required')
    for m in (manifest, old):
        for name, digest in m['code'].items(): require(sha(ROOT/name) == digest, 'Frozen code identity')
    cells, sources = [], []
    for subject in cross.SUBJECTS:
        for inherited in cross.POLICIES:
            label = subject+'_'+inherited
            result_name = 'baseline_original_reused.json' if label == 'baseline_original' else label+'_result.json'
            result = b.read(SOURCE/result_name, manifest['artifacts'][result_name])
            folder, parent, prefix = (previous.SOURCE, old, 'baseline') if label == 'baseline_original' else (SOURCE, manifest, label)
            if label == 'baseline_original':
                require(result == b.read(folder/'baseline_result.json', parent['artifacts']['baseline_result.json']), 'Reused original baseline identity')
            pending = b.read(folder/(prefix+'_B23_pending.json'), parent['artifacts'][prefix+'_B23_pending.json'])
            state = cross.source_state(result, pending)
            intervals = [] if subject == 'baseline' else result['direct_lineages']['23']
            current = cross.POLICIES[1-cross.POLICIES.index(inherited)]
            path = folder/(prefix+'_B23.bin')
            source = dict(subject=subject, inherited=inherited, current=current, path=str(path),
                          sha256=parent['artifacts'][path.name], terminal_state=state,
                          observation=result['observations'][0], intervals=intervals)
            sources.append(source)
            obs = result['observations'][1]
            direct = [] if subject == 'baseline' else result['direct_lineages']['24']
            cells.append(dict(subject=subject, inherited=inherited, current=inherited, status='verified-observables',
                reused=True, geometry=list(GEOMETRIES[inherited]), source_sha256=source['sha256'],
                source_terminal_state=state, source_observation=source['observation'], observation=obs,
                terminal_state=int(obs['terminal_bits'] == obs['terminal_ones']),
                inherited_intervals=intervals, direct_lineages=direct))
    b.save('source_inventory.json', sources)
    b.save('diagonal_reused.json', cells)
    for index, source in enumerate(sources, 1):
        name = source['subject']+'_'+source['inherited']+'_to_'+source['current']
        b.event(f'Case {index}/10 {name}: read saved B23/state', 0)
        payload = b.read(Path(source['path']), source['sha256'], True)
        cells.append(evolve(b, name, payload, source, GEOMETRIES[source['current']], index))
        del payload
        gc.collect()
    b.save('factorial.json', cross.analyse(cells))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', required=True, type=Path)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--validation-sha256', required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args(); folder = a.run_dir.resolve()
    require(a.execute and folder.is_relative_to(BASE) and not folder.exists(), 'Explicit execution and fresh output required')
    folder.mkdir(parents=True); b = Budget(folder); error = None
    print(f'B6aj | ten B23 inputs | 10 new crossed B24 cells + 10 reused diagonals\n'
          f'1800 s global / 900 s per Rope / 4 GiB RSS / 8M nodes / 128 MiB per binary / 512 MiB output\n'
          f'Workers 1; no automatic retry/resume; completed cases retained, partial artifacts provisional.\nOutput: {folder}', flush=True)
    try:
        b.read(PLAN, a.plan_sha256.upper(), True)
        v = b.read(VALIDATION, a.validation_sha256.upper())
        require(v['status'] == 'validated' and v['code'] == code() and v['plan_sha256'] == a.plan_sha256.upper(), 'Validation binding')
        b.read(AUTH, v['authority_sha256'], True)
        run(b); status = 'completed'
    except (Limit, core.graph.Unresolved, ValueError, RuntimeError, KeyError, OSError, RecursionError) as exc:
        status = 'resource-unresolved' if isinstance(exc, (Limit, core.graph.Unresolved)) or 'ceiling' in str(exc).lower() else 'stopped-invalid'
        error = f'{type(exc).__name__}: {exc}'
    results = [json.loads(p.read_text()) for p in folder.glob('*_result.json')]
    summary = dict(status=status, error=error, new_cases=len(results),
        verified_new_cases=sum(r['status'] == 'verified-observables' for r in results),
        active_seconds=time.monotonic()-b.start, sampled_peak_rss_bytes=b.peak, workers=1,
        raw_snapshot_reads=0, sql_queries=0, created_utc=datetime.now(timezone.utc).isoformat())
    b.save('summary.json', summary)
    b.save('manifest.json', dict(schema='b6aj-policy-cross-v1', status=status, limits=LIMITS,
        geometries=GEOMETRIES, code=code(), inputs=b.inputs, command=sys.argv,
        artifacts={p.name:sha(p) for p in sorted(folder.iterdir()) if p.is_file()}))
    print(f'{status} | {len(results)}/10 new cells | {summary["active_seconds"]:.2f}s | '
          f'peak {b.peak/(1<<20):.1f} MiB\nReport: {folder/"summary.json"}\n'
          f'{error or "STOP: finite readout and recap; no further evolution."}', flush=True)
    return 0 if status == 'completed' else 2


if __name__ == '__main__': raise SystemExit(main())
