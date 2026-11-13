"""Synthetic-only ordered-provenance capability bank. No HSI stage or data path."""
import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import re
import sys
import time

from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth import ordered_provenance as core
from v2.predictive_growth.ordered_provenance_cases import registry
from v2.predictive_growth.runtime import Budget, atomic, canonical, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
CODE = [Path(__file__), *(REPO/'v2/predictive_growth'/name for name in
        ('ordered_provenance.py', 'ordered_provenance_cases.py', 'operation_state.py',
         'operation_state_graph.py', 'runtime.py'))]
OUTCOME = 'synthetic-ordered-provenance-capabilities-measured'


def build(case, guard=lambda: None):
    p = core.Provenance(guard=guard)
    sources, contents, leaves = {}, {}, {}
    for s in case['sources']:
        segments = s.get('segments')
        if segments is None:
            segments = [(m[0][0], len(m[0])) for m in re.finditer(r'0+|1+|[()]', s['text'])]
        key = tuple(map(tuple, segments))
        if key not in contents:
            parts = []
            for symbol, n in segments:
                if symbol in '01':
                    if (symbol, n) not in leaves:
                        leaves[symbol, n] = p.g.add(graph.RUN, (n, n*int(symbol == '1')))
                    parts.append(leaves[symbol, n])
                else:
                    if symbol not in '()' or n > 200_000:
                        raise ValueError('Synthetic structural segment limit')
                    if (symbol, 1) not in leaves:
                        leaves[symbol, 1] = p.g.add(graph.OPEN if symbol == '(' else graph.CLOSE)
                    parts.extend([leaves[symbol, 1]]*n)
            contents[key] = p.g.join(parts)
        sources[s['name']] = p.source(contents[key], s['origin'], s['char_base'], s['bit_base'])
    p.g.root = p.views[next(iter(sources.values()))].content

    def expression(e):
        if e[0] == 'source':
            return sources[e[1]]
        if e[0] == 'literal':
            return p.literal(e[1], e[2])
        if e[0] == 'concat':
            return p.join(expression(child) for child in e[1:])
        raise ValueError('Unknown synthetic expression')

    start = root = expression(case['expression'])
    for step in case['steps']:
        guard()
        if step['op'] == 'prune':
            root = p.prune(root, step['label'])
        elif step['op'] in ('hybrid', 'append_hybrid'):
            following = p.hybrid(root, step['geometry'], step['label'])
            root = p.concat(root, following) if step['op'] == 'append_hybrid' else following
        elif step['op'] == 'unknown':
            root = p.unknown(root, step['reason'])
        else:
            raise ValueError('Unknown synthetic step')
    return p, start, root


def seal(folder, identity, outcome):
    atomic(folder/'manifest.json', dict(schema_version=1, identity=identity, outcome=outcome,
        artifacts={p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob('*'))
                   if p.is_file() and p != folder/'manifest.json'}))


def worker(task):
    folder, case, identity = Path(task['folder']), task['case'], task['identity']
    if (folder/'manifest.json').exists():
        manifest = check_manifest(folder)
        if manifest['identity'] != identity or read(folder/'case.json') != case:
            raise ValueError('Changed synthetic checkpoint identity')
        return read(folder/'summary.json')
    folder.mkdir(parents=True, exist_ok=True)
    atomic(folder/'case.json', case)
    clock = Budget(folder, seconds=3600, rss_limit=4*2**30)
    p = None
    try:
        p, start, root = build(case, clock.sample)
        a, b = case.get('query', [0, p.size(root)])
        certificate = p.certificate(root, a, b)
        payload = p.encode([start, root])
        loaded, roots = core.decode(payload)
        if loaded.certificate(roots[-1], a, b) != certificate or loaded.encode(roots) != payload:
            raise AssertionError('Codec/restart changed ordered provenance')
        atomic(folder/'provenance.json', payload)
        atomic(folder/'certificate.json', certificate)
        summary = dict(name=case['name'], required=case['required'], status='computed',
            input_chars=p.size(start), input_content_nodes=len(p.g.order(p.views[start].content)),
            graph_nodes=len(p.g.nodes), provenance_nodes=len(p.views), codec_bytes=len(payload),
            certificate_rows=certificate['emitted_rows'], output_chars=b-a,
            top_level_record_counts=dict(Counter(r['kind'] for r in certificate['atoms'])),
            independent_status='pending-separate-verification')
    except core.CapabilityLimit as exc:
        summary = dict(name=case['name'], required=case['required'], status='prototype-capability-limited',
            reason=str(exc), graph_nodes=len(p.g.nodes) if p else None,
            provenance_nodes=len(p.views) if p else None, independent_status='not-verified')
    clock.sample()
    summary.update(elapsed_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
                   snapshot_payload_reads=0, HSI_source_state_reads=0)
    atomic(folder/'summary.json', summary)
    seal(folder, identity, summary['status'])
    return summary


class ConsoleBudget(Budget):
    def show(self, phase, done, total, active, phase_start, force=False):
        now = time.monotonic()
        if not force and now-self.last < 10:
            return
        rss = self.sample()
        self.last = now
        print(f'[{phase}] {done}/{total} cases | {self.elapsed/60:.1f} min | '
              f'ETA unavailable: case sizes differ | RAM {rss/2**20:.0f} MiB '
              f'(peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(phase=phase, completed=done, total=total, workers=active,
                     elapsed_seconds=self.elapsed, rss_bytes=rss, peak_rss_bytes=self.peak)
        with (self.run/'events.jsonl').open('ab') as out:
            out.write(canonical(event))
        atomic(self.run/'progress.json', event)


def execute(run, workers):
    cases = registry()
    identity = dict(schema_version=1, stage='synthetic-only', cases_sha256=digest(cases),
        code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
        max_nodes=250_000, max_codec_bytes=32 << 20, max_certificate_rows=250_000,
        workers=workers, aggregate_rss_bytes=20*2**30, seconds=24*3600,
        python=sys.version, snapshot_payload_reads=0, HSI_source_state_reads=0)
    token = digest(identity)
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        if (run/'identity.json').exists() and read(run/'identity.json') != identity:
            raise ValueError('Changed bank identity; use a new run directory')
        atomic(run/'identity.json', identity)
        if (run/'manifest.json').exists():
            check_manifest(run)
            print('Completed bank already verified for integrity; use the separate verifier.', flush=True)
            return
        print(f'[start] Synthetic ordered provenance; {len(cases)} fixed cases; {workers} workers; no HSI', flush=True)
        print('Output:', run, flush=True)
        print('Completed checkpoints resume; interrupted cases restart. No source stage follows.', flush=True)
        tasks = [dict(folder=str(run/c['name']), case=c, identity=token) for c in cases]
        clock = ConsoleBudget(run, seconds=24*3600, rss_limit=20*2**30)
        try:
            results = schedule(worker, tasks, workers, clock, 'ordered parents / codec')
            results.sort(key=lambda r: r['name'])
            summary = dict(outcome=OUTCOME, cases=results,
                required_cases_completed=all(r['status'] == 'computed' for r in results if r['required']),
                limited_cases=[r['name'] for r in results if r['status'] != 'computed'],
                independent_status='pending-separate-verification', snapshot_payload_reads=0,
                HSI_source_state_reads=0, elapsed_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak)
            atomic(run/'summary.json', summary)
            fields = ['name', 'status', 'required', 'input_chars', 'input_content_nodes',
                      'graph_nodes', 'provenance_nodes', 'codec_bytes', 'certificate_rows',
                      'output_chars', 'elapsed_seconds', 'sampled_peak_rss_bytes']
            stream = io.StringIO(newline='')
            table = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n', extrasaction='ignore')
            table.writeheader()
            table.writerows(results)
            atomic(run/'capability_matrix.csv', stream.getvalue().encode())
            atomic(run/'progress.json', dict(status='completed', completed=len(cases), total=len(cases)))
            seal(run, token, OUTCOME)
        except BaseException as exc:
            atomic(run/'progress.json', dict(status='stopped', error=repr(exc)))
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the same command.', flush=True)
            raise
    print('Outcome:', OUTCOME)
    print('Manifest SHA-256:', sha(run/'manifest.json'))
    print('STOP: verify separately; no HSI execution is implemented or authorized.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        print(f'Plan: {len(registry())} synthetic cases; add --execute; no HSI inputs.')
        return 0
    execute(args.run_dir.resolve(), args.workers)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
