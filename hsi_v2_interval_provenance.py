"""Synthetic-only interval-demand ancestry bank. No HSI input or stage exists."""
import argparse
import csv
import io
from pathlib import Path
import re
import sys
import time

import hsi_v2_ordered_provenance as baseline
from v2.predictive_growth import interval_provenance as core
from v2.predictive_growth import operation_state_graph as graph
from v2.predictive_growth.ordered_provenance_cases import registry
from v2.predictive_growth.ordered_provenance_oracle import expand_atoms
from v2.predictive_growth.runtime import (Budget, atomic, canonical, check_manifest, digest, lock, read, schedule, sha)


REPO = Path(__file__).resolve().parent
CODE = [Path(__file__), REPO/'hsi_v2_ordered_provenance.py', *(REPO/'v2/predictive_growth'/n for n in
    ('interval_provenance.py', 'ordered_provenance.py', 'ordered_provenance_cases.py',
     'ordered_provenance_oracle.py', 'operation_state.py', 'operation_state_graph.py', 'runtime.py'))]
POLICY = 'eight-fixed-intervals-v1'
OUTCOME = 'synthetic-interval-provenance-capabilities-measured'


class ConsoleBudget(Budget):
    def show(self, phase, done, total, active, phase_start, force=False):
        now = time.monotonic()
        if not force and now-self.last < 10:
            return
        self.last = now
        rss = self.sample()
        rate = done/max(now-phase_start, .001)
        eta = '0s' if done == total else 'unavailable: fixed cases have different sizes' if done else 'unavailable: first case pending'
        print(f'[{phase}] {done}/{total} cases | {self.elapsed/60:.1f} min | {rate:.2f} cases/s | '
              f'ETA {eta} | RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        event = dict(status='running', phase=phase, completed=done, total=total, workers=active,
            elapsed_seconds=self.elapsed, throughput_cases_per_second=rate, rss_bytes=rss,
            peak_rss_bytes=self.peak, eta_seconds=0 if done == total else None)
        with (self.run/'events.jsonl').open('ab') as stream:
            stream.write(canonical(event))
        atomic(self.run/'progress.json', event)


def plan(a, b):
    mid = (a+b)//2
    return [('primary', a, b), ('left', a, mid), ('right', mid, b), ('empty', a, a),
            ('head', a, min(a+3, b)), ('tail', max(a, b-3), b),
            ('middle', mid, min(mid+1, b)), ('empty-end', b, b)]


def build(case, guard=lambda: None):
    p = core.Demand(guard=guard)
    sources, contents, leaves = {}, {}, {}
    for s in case['sources']:
        segments = s.get('segments')
        if segments is None:
            segments = [(m[0][0], len(m[0])) for m in re.finditer(r'0+|1+|[()]', s['text'])]
        key = tuple(map(tuple, segments))
        if key not in contents:
            parts = []
            for symbol, count in segments:
                if symbol not in '01()' or type(count) is not int or count < 1:
                    raise ValueError('Invalid fixed synthetic segment')
                if symbol in '01':
                    if (symbol, count) not in leaves:
                        leaves[symbol, count] = p.g.add(graph.RUN, (count, count*int(symbol == '1')))
                    parts.append(leaves[symbol, count])
                else:
                    if count > 200_000:
                        raise ValueError('Synthetic parenthesis ceiling')
                    if (symbol, 1) not in leaves:
                        leaves[symbol, 1] = p.g.add(graph.OPEN if symbol == '(' else graph.CLOSE)
                    parts.extend([leaves[symbol, 1]]*count)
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
        raise ValueError('Unknown fixed expression')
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
            raise ValueError('Unknown fixed step')
    return p, start, root


def same(a, b):
    if (a['query_chars'] != b['query_chars'] or a['query_bits'] != b['query_bits']
            or expand_atoms(a['atoms']) != expand_atoms(b['atoms'])):
        raise AssertionError('Demand differs from the eager ordered ancestry')


def worker(task):
    folder, case, identity = Path(task['folder']), task['case'], task['identity']
    if (folder/'manifest.json').exists():
        manifest = check_manifest(folder)
        if manifest['identity'] != identity or read(folder/'case.json') != case:
            raise ValueError('Changed interval checkpoint identity')
        return read(folder/'summary.json')
    folder.mkdir(parents=True, exist_ok=True)
    atomic(folder/'case.json', case)
    clock = Budget(folder, seconds=3600, rss_limit=4*2**30)
    p = None
    try:
        tick = time.perf_counter()
        p, start, root = build(case, clock.sample)
        construction = time.perf_counter()-tick
        a, b = case.get('query', [0, p.size(root)])
        queries = plan(a, b)
        tick = time.perf_counter()
        payload = p.encode([start, root])
        serialization = time.perf_counter()-tick
        results, metrics = [], []
        tick = time.perf_counter()
        for label, lo, hi in queries:
            certificate = p.certificate(root, lo, hi)
            results.append(dict(label=label, certificate=certificate))
            metrics.append(dict(label=label, output_chars=hi-lo, certificate_rows=certificate['emitted_rows'],
                                **p.last_query_stats))
        query_time = time.perf_counter()-tick
        if p.encode([start, root]) != payload:
            raise AssertionError('Demand queries mutated the frozen template codec')
        tick = time.perf_counter()
        eager, eager_start, eager_root = baseline.build(case, clock.sample)
        eager_construction = time.perf_counter()-tick
        tick = time.perf_counter()
        references = [eager.certificate(eager_root, lo, hi) for _, lo, hi in queries]
        eager_query = time.perf_counter()-tick
        for result, reference in zip(results, references):
            same(result['certificate'], reference)
        tick = time.perf_counter()
        eager_payload = eager.encode([eager_start, eager_root])
        eager_serialization = time.perf_counter()-tick
        tick = time.perf_counter()
        loaded, roots = core.decode(payload)
        for i in reversed(range(len(queries))):
            _, lo, hi = queries[i]
            if loaded.certificate(roots[-1], lo, hi) != results[i]['certificate']:
                raise AssertionError('Restart or query order changed exact certificates')
        if loaded.encode(roots) != payload:
            raise AssertionError('Restart changed canonical template bytes')
        restart = time.perf_counter()-tick
        atomic(folder/'provenance.json', payload)
        atomic(folder/'eager_provenance.json', eager_payload)
        atomic(folder/'queries.json', dict(queries=results, eager_reference=references))
        atomic(folder/'query_metrics.json', metrics)
        summary = dict(name=case['name'], required=case['required'], status='computed',
            input_chars=p.size(start), input_content_nodes=len(p.g.order(p.views[start].content)),
            graph_nodes=len(p.g.nodes), provenance_nodes=len(p.views), template_nodes=len(p.templates),
            codec_bytes=len(payload), eager_codec_bytes=len(eager_payload), eager_provenance_nodes=len(eager.views),
            queries=len(queries), primary_output_chars=b-a,
            certificate_rows=sum(r['certificate']['emitted_rows'] for r in results),
            construction_seconds=construction, query_seconds=query_time, serialization_seconds=serialization,
            eager_construction_seconds=eager_construction, eager_query_seconds=eager_query,
            eager_serialization_seconds=eager_serialization,
            restart_seconds=restart, independent_status='pending-separate-verification')
    except core.CapabilityLimit as exc:
        summary = dict(name=case['name'], required=case['required'], status='prototype-capability-limited',
            reason=str(exc), graph_nodes=len(p.g.nodes) if p else None,
            provenance_nodes=len(p.views) if p else None, template_nodes=len(p.templates) if p else None,
            independent_status='not-verified')
    clock.sample()
    summary.update(elapsed_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak,
                   snapshot_payload_reads=0, HSI_source_state_reads=0)
    atomic(folder/'summary.json', summary)
    baseline.seal(folder, identity, summary['status'])
    return summary


def execute(run, workers):
    cases = registry()
    identity = dict(schema_version=1, stage='synthetic-only', query_policy=POLICY,
        cases_sha256=digest(cases), code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
        workers=workers, max_nodes=250_000, max_codec_bytes=32 << 20, max_certificate_rows=250_000,
        aggregate_rss_bytes=20*2**30, worker_rss_bytes=4*2**30, worker_seconds=3600, seconds=24*3600,
        python=sys.version, snapshot_payload_reads=0, HSI_source_state_reads=0)
    token = digest(identity)
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        if (run/'identity.json').exists() and read(run/'identity.json') != identity:
            raise ValueError('Changed interval bank identity; preserve it and use a new directory')
        if (run/'manifest.json').exists():
            check_manifest(run)
            print('Completed bank integrity checked; use the independent verifier.')
            return
        atomic(run/'identity.json', identity)
        print(f'[start] Synthetic interval provenance; {len(cases)} cases / eight queries each; {workers} workers', flush=True)
        print('Output:', run, flush=True)
        print('Separate construction/query/codec costs; no HSI. Completed checkpoints resume.', flush=True)
        clock = ConsoleBudget(run, seconds=24*3600, rss_limit=20*2**30)
        try:
            results = schedule(worker, [dict(folder=str(run/c['name']), case=c, identity=token) for c in cases],
                               workers, clock, 'templates / demanded parents / eager comparison')
            results.sort(key=lambda r: r['name'])
            atomic(run/'summary.json', dict(outcome=OUTCOME, cases=results,
                required_cases_completed=all(r['status'] == 'computed' for r in results if r['required']),
                limited_cases=[r['name'] for r in results if r['status'] != 'computed'],
                independent_status='pending-separate-verification', elapsed_seconds=clock.elapsed,
                sampled_peak_rss_bytes=clock.peak, snapshot_payload_reads=0, HSI_source_state_reads=0))
            fields = ['name', 'status', 'required', 'input_chars', 'input_content_nodes', 'graph_nodes',
                'provenance_nodes', 'template_nodes', 'codec_bytes', 'eager_codec_bytes', 'eager_provenance_nodes',
                'queries', 'primary_output_chars', 'certificate_rows', 'construction_seconds', 'query_seconds',
                'serialization_seconds', 'eager_construction_seconds', 'eager_query_seconds', 'eager_serialization_seconds', 'restart_seconds',
                'elapsed_seconds', 'sampled_peak_rss_bytes']
            stream = io.StringIO(newline='')
            table = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
            table.writeheader(); table.writerows(results)
            atomic(run/'capability_matrix.csv', stream.getvalue().encode())
            atomic(run/'progress.json', dict(status='completed', completed=len(cases), total=len(cases)))
            baseline.seal(run, token, OUTCOME)
        except BaseException as exc:
            atomic(run/'progress.json', dict(status='stopped', error=repr(exc)))
            print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the same command.', flush=True)
            raise
    print('Outcome:', OUTCOME)
    print('Manifest SHA-256:', sha(run/'manifest.json'))
    print('STOP: verify separately; no HSI stage is implemented or authorized.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if args.execute:
        execute(args.run_dir.resolve(), args.workers)
    else:
        print('Plan: 32 synthetic cases / eight fixed queries; add --execute; no HSI inputs.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
