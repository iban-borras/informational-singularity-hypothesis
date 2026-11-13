"""B6q: bounded certificate recovery, never a historical intervention."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
import time

import psutil

from v2.predictive_growth.historical_bridge_certificate import Reader, Limit, require, model_text, differences
from v2.predictive_growth.fixed_policy import model


REPO = Path(__file__).resolve().parent
ROOT = REPO.parent
BASE = REPO/'results/hsi_v2'
AUTH = ROOT/'msgs/20261026T1943_iban_to-ariadna_b6q-historical-bridge-go.md'
AUTH_SHA = '16C8FEAE97721360B89E1DFF5C829A007D9C3895A4B29A05E3BE9DA5DF3C467D'
PREP = BASE/'recursive_core_fringe/B23_prepare_20261019'
ANALYSE = BASE/'recursive_core_fringe/B23_prepare_20261019_analyse'
INVENTORY = BASE/'minimal_predictive_state/inventory_20261026'
PLAN = ROOT/'docs/prereg/HSI_v2_B6q_Historical_Bridge_Feasibility_v0.1.md'
LIMITS = dict(seconds=600, rss_bytes=512 << 20, hash_bytes=40 << 30,
              certificate_queries=4096, certificate_row_bytes=4 << 20, core_chars=65536)


def dump(path, data):
    require(not path.exists(), 'Output already exists')
    path.write_text(json.dumps(data, indent=2, sort_keys=True)+'\n', encoding='utf-8')


class Budget:
    def __init__(self):
        self.start = self.last = time.monotonic()
        self.process = psutil.Process()
        self.peak = self.bytes = 0
        self.inputs = {}

    def guard(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        if time.monotonic()-self.start > LIMITS['seconds'] or self.peak > LIMITS['rss_bytes']:
            raise Limit('time-or-rss-ceiling')

    def hash(self, path, expected=None):
        require(path.is_file() and not path.is_symlink(), 'Input is not a regular file')
        stat = path.stat(); h = hashlib.sha256()
        with path.open('rb') as f:
            while True:
                self.guard()
                b = f.read(4 << 20)
                if not b:
                    break
                self.bytes += len(b)
                if self.bytes > LIMITS['hash_bytes']:
                    raise Limit('hash-read-ceiling')
                h.update(b)
                now = time.monotonic()
                if now-self.last >= 15:
                    print(f'Integrity: {path.name} | {f.tell()/stat.st_size:.0%} | '
                          f'{now-self.start:.1f} s | RAM {self.peak/(1<<20):.0f} MiB | workers 1', flush=True)
                    self.last = now
        require((stat.st_size, stat.st_mtime_ns) == (path.stat().st_size, path.stat().st_mtime_ns), 'Input changed during hashing')
        actual = h.hexdigest().upper()
        require(expected is None or actual == expected, f'Identity mismatch: {path.name}')
        self.inputs[path.relative_to(ROOT).as_posix()] = dict(sha256=actual, bytes=stat.st_size)
        return actual

    def read(self, path, expected=None):
        require(path.stat().st_size <= 16 << 20, 'Compact input exceeds ceiling')
        self.hash(path, expected)
        return json.loads(path.read_text(encoding='utf-8'))


def inspect(run, budget, plan_sha):
    budget.hash(AUTH, AUTH_SHA); budget.hash(PLAN, plan_sha)
    inv = budget.read(INVENTORY/'manifest.json', '3FE386F5C31BF64B75980C59CBCE3EE8510DB56F65DBE36995F23A4C73A3BEED')
    prep = budget.read(PREP/'manifest.json', 'B0A24F24B25EB7D85842B4034519EAF2EE2670CDA8A971DC5FEB785464712F34')
    ana = budget.read(ANALYSE/'manifest.json', 'F952362A0101CA252BC3C52D76DBFB86B06628B2C9B454581CACEC5E46F4941C')
    classes = budget.read(ANALYSE/'classes.json', ana['artifacts']['classes.json'])
    identity = budget.read(PREP/'identity.json', prep['artifacts']['identity.json'])
    frozen = budget.read(PREP/'model.json', prep['artifacts']['model.json'])
    rows = {}
    for name in ('exception_classes.csv', 'exception_occurrences.csv'):
        path = INVENTORY/name; budget.hash(path, inv['output_hashes'][name])
        rows[name] = list(csv.DictReader(path.read_text(encoding='utf-8').splitlines()))
    selected = min(rows['exception_classes.csv'], key=lambda r: (int(r['ell']), r['class_key']))
    case = next(c for c in classes if c['key'] == selected['class_key'])
    control = min((c for c in classes if c['ell'] == case['ell'] and c['cores'] and not c['mismatched_cores']), key=lambda c: c['key'])
    occurrence = min((r for r in rows['exception_occurrences.csv'] if r['class_key'] == case['key']), key=lambda r: (int(r['start_char']), r['member']))
    selection = dict(case=case, control=control, occurrence=occurrence,
                     rule='lowest (ell,class_key) exception; lowest class_key zero-mismatch nonempty control in same band; lowest occurrence start_char/member')
    dump(run/'selection.json', selection)
    print(f'Selected: {case["key"]} / {occurrence["member"]}; control {control["key"]}. Selection saved before certificate queries.', flush=True)
    source, analysis = Path(identity['source_database']), ANALYSE/'analysis.sqlite'
    signatures = {}
    print('Integrity: streaming the two certificate databases; no SQL queries until both identities match.', flush=True)
    for path, expected in [(source, identity['source_database_sha256']), (analysis, ana['artifacts']['analysis.sqlite'])]:
        require(not any(Path(str(path)+suffix).exists() for suffix in ('-wal', '-journal')), 'Database has a live sidecar')
        budget.hash(path, expected)
        signatures[path] = (path.stat().st_size, path.stat().st_mtime_ns)
    dump(run/'input_identities.json', budget.inputs)
    g, types, model_meta = model()
    # Published model.json includes graph and root bindings; compare its declaration below.
    require(model_meta == frozen['frozen'], 'Frozen model declaration differs')
    print('Certificates: directed score/grammar traversal; exact roots stay compressed unless <= 65,536 characters.', flush=True)
    reader = Reader(source, analysis, budget.guard, LIMITS['certificate_queries'])
    try:
        outputs = []
        for label, descriptor, mismatch in [('exception', case, True), ('control', control, False)]:
            recovered = reader.recover(descriptor, mismatch)
            for core in recovered['cores']:
                budget.guard()
                root = types[tuple(core['type'])]
                require((g.summaries[root].chars, g.summaries[root].bits) == (core['chars'], core['bits']), 'Model/core dimensions differ')
                if mismatch:
                    witness = core['witness']; pos = witness['offset_char']
                    require(reader.symbol(core['roots'], pos) == witness['source_symbol'], 'Witness source symbol differs')
                    from v2.predictive_growth.operation_state_graph import RUN
                    node = g.sub(root, pos, pos+1)
                    require(g.nodes[node] == (RUN, (1, int(witness['model_symbol']))), 'Witness model symbol differs')
                    core['first_witness_core_bit'] = reader.rank(core['roots'], pos)
                    core['first_witness_global_char'] = int(occurrence['start_char'])+core['start_char']+pos
                    core['first_witness_global_bit'] = int(occurrence['start_bit'])+core['start_bit']+core['first_witness_core_bit']
                    require(core['first_witness_global_char'] == int(occurrence['first_difference_global_char']), 'Occurrence witness alignment differs')
                core['content_check'] = 'not-expanded-size-ceiling'
                if core['chars'] <= LIMITS['core_chars']:
                    actual, ideal = reader.expand(core['roots']), model_text(g, root)
                    delta = differences(actual, ideal)
                    require(bool(delta) == mismatch, 'Stored content verdict differs')
                    core.update(content_check='complete-literal-comparison', differences=delta,
                                source_sha256=hashlib.sha256(actual.encode()).hexdigest().upper(),
                                model_sha256=hashlib.sha256(ideal.encode()).hexdigest().upper())
                    if mismatch:
                        w = core['witness']; first = delta[0]
                        require((first['offset_char'], first['source'], first['model']) == (w['offset_char'], w['source_symbol'], w['model_symbol']), 'First witness differs')
                        require(reader.rank(core['roots'], first['offset_char']) == first['offset_bit'], 'Witness bit rank differs')
                    for name, text in [('source', actual), ('model', ideal)]:
                        (run/f'{label}_{core["score_id"]}_{name}.txt').write_text(text, encoding='ascii')
                outputs.append(dict(role=label, **core))
            dump(run/f'{label}_certificate.json', recovered)
        dump(run/'queried_rows.json', reader.records)
        stats = dict(queries=reader.queries, returned_row_bytes=reader.returned_bytes, vm_steps_lower_bound=reader.vm_steps)
    finally:
        reader.close()
    for path, signature in signatures.items():
        require(signature == (path.stat().st_size, path.stat().st_mtime_ns), 'Database changed during queries')
        require(not any(Path(str(path)+suffix).exists() for suffix in ('-wal', '-journal')), 'Database sidecar appeared')
    return dict(status='bounded-certificate-recovery-completed', selection=dict(exception=case['key'], control=control['key'], occurrence=occurrence['member']),
                cores=outputs, certificate_io=stats, historical_geometry=[30_000_000_000,500_000_000,10_000],
                historical_future_evaluated=False, target_support_recovered=False, raw_snapshot_reads=0,
                source_claim='retained B23 dictionary; no whole-gzip identity claim',
                next_gate='global-context/phase/target support certificate before any counterfactual response')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    require(args.execute, 'Explicit --execute is required')
    run = args.run_dir.resolve()
    require(run.is_relative_to(BASE/'historical_bridge') and not run.exists(), 'Use a fresh historical_bridge output directory')
    run.mkdir(parents=True)
    budget = Budget()
    print(f'B6q certificate feasibility | 1 exception + 1 control | workers 1 | no resume\n'
          f'Limits: 600 s, 512 MiB RSS, 40 GiB hash reads, 4,096 SQL point queries\nOutput: {run}', flush=True)
    try:
        result = inspect(run, budget, args.plan_sha256.upper())
    except (Limit, ValueError, sqlite3.Error, OSError, KeyError) as exc:
        result = dict(status='resource-unresolved' if isinstance(exc, Limit) else 'stopped-invalid', error=str(exc), scientific_verdict=None)
    result.update(active_seconds=time.monotonic()-budget.start, sampled_peak_rss_bytes=budget.peak, integrity_bytes_read=budget.bytes)
    dump(run/'summary.json', result)
    code = [Path(__file__), REPO/'v2/predictive_growth/historical_bridge_certificate.py', REPO/'v2/predictive_growth/fixed_policy.py', REPO/'v2/predictive_growth/operation_state_graph.py', REPO/'v2/predictive_growth/operation_state.py']
    dump(run/'manifest.json', dict(schema='b6q-feasibility-v1', command=sys.argv, limits=LIMITS, inputs=budget.inputs,
        code={f.relative_to(ROOT).as_posix():hashlib.sha256(f.read_bytes()).hexdigest().upper() for f in code},
        artifacts={f.name:hashlib.sha256(f.read_bytes()).hexdigest().upper() for f in sorted(run.iterdir()) if f.is_file()},
        status=result['status']))
    print(f'{result["status"]} | {result["active_seconds"]:.2f} s | peak {budget.peak/(1<<20):.1f} MiB\n'
          f'Report: {run/"summary.json"}\nSTOP: no counterfactual response or B24 intervention follows.', flush=True)
    return 0 if result['status']=='bounded-certificate-recovery-completed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
