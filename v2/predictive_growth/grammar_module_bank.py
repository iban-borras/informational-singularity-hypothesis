"""Fixed synthetic B6j capability bank; no HSI input constructors or data reads."""
import json
from pathlib import Path
import random
import sqlite3
import sys
import time

from . import grammar_modules as core
from . import grammar_modules_oracle as oracle
from . import operation_state_graph as graph
from .module_mobility_disk import Store
from .module_mobility_disk_oracle import Replay, Source
from .runtime import atomic, digest, lock, read, sha


def word(text, skew=False):
    g = graph.Graph()
    nodes = [g.add(graph.RUN, (1, int(c))) if c in '01' else g.add(graph.OPEN if c == '(' else graph.CLOSE) for c in text]
    if skew:
        for node in nodes:
            g.root = g.cat(g.root, node)
    else:
        g.root = g.join(nodes)
    return g


def literal_modules(text, level):
    stack, matched = [], []
    for pos, c in enumerate(text):
        if c == '(':
            stack.append(pos)
        elif c == ')' and stack:
            a = stack.pop()
            if (1 << level) <= pos+1-a < (4 << level):
                matched.append((a, pos+1))
    return sorted(p for p in matched if not any(q[0] <= p[0] and p[1] <= q[1] and p != q for q in matched))


def repeat(g, node, exponent):
    for _ in range(exponent):
        node = g.cat(node, node)
    return node


def cases():
    for seed in range(12):
        rng = random.Random(seed)
        text = ''.join(rng.choice('01()') for _ in range(192))
        for skew in (False, True):
            yield f'random-{seed}-'+('skew' if skew else 'paired'), word(text, skew), [1, 2, 3, 4, 6], text
    for name, text in (('mobile', '(00)(11)(00)(11)'), ('flat', '(00)'*4),
                       ('nested', '((00)(11))'), ('open-fringe', '(00)(11)(((0')):
        yield name, word(text), [2, 3, 4], text
    g = word('(0)'); g.root = repeat(g, g.root, 36)
    yield 'huge-small-groups-only', g, list(core.LEVELS), None
    g = graph.Graph()
    a, b = repeat(g, g.add(graph.OPEN), 24), repeat(g, g.add(graph.CLOSE), 24)
    g.root = g.join([a, g.add(graph.RUN, (1, 0)), b])
    yield 'deep-nesting-16777216', g, list(core.LEVELS), None
    g = graph.Graph(); op, cl = g.add(graph.OPEN), g.add(graph.CLOSE)
    groups = [g.join([op, g.add(graph.RUN, (1 << 24, (1 << 24)*bit)), cl]) for bit in (0, 1)]
    g.root = g.join([g.add(graph.RUN, (1 << 33, 0)), *groups])
    yield 'large-coordinate-mobile', g, list(core.LEVELS), None
    g = graph.Graph(); op, cl = g.add(graph.OPEN), g.add(graph.CLOSE)
    g.root = g.join(g.join([op, g.add(graph.RUN, ((1 << k)-2, 0)), cl]) for k in (24, 26))
    yield 'lower-and-upper-boundaries', g, list(core.LEVELS), None


def run_bank(run):
    import hsi_v2_b_grammar_module_census as cli
    if run.exists() and any(run.iterdir()) and not (run/'identity.json').exists():
        raise ValueError('Nonempty unidentified fixture directory; preserve it and use a new directory')
    run.mkdir(parents=True, exist_ok=True)
    with lock(run):
        identity = dict(schema='b6j-synthetic-identity-v1', code=cli.code(), plan_sha256=sha(cli.PLAN), authorization_sha256=sha(cli.AUTH))
        if (run/'identity.json').exists() and read(run/'identity.json') != identity:
            raise ValueError('Synthetic bank identity differs; preserve it and use a new directory')
        if (run/'manifest.json').exists():
            m = read(run/'manifest.json')
            if m['code'] != cli.code() or m['schema'] != 'b6j-synthetic-bank-v1':
                raise ValueError('Completed synthetic bank identity differs')
            for name, h in m['artifacts'].items():
                if Path(name).is_absolute() or '..' in Path(name).parts or sha(run/name) != h:
                    raise ValueError('Completed synthetic bank artifact differs')
            r = read(run/'report.json')
            if not r['passed'] or len(r['cases']) != 32:
                raise ValueError('Completed synthetic bank did not pass')
            print('Already verified; synthetic manifest SHA-256: '+sha(run/'manifest.json'), flush=True)
            return 0
        atomic(run/'identity.json', identity)
        clock = cli.io.prior.Clock(run/'runtime', cli.io.prior.telemetry(run/'runtime/clock.json').get('active_seconds', 0.), rss_limit=2 << 30)
        clock.seconds = 1800
        results, artifact_names = [], ['identity.json']
        started = clock.elapsed
        for number, (name, original, levels, text) in enumerate(cases(), 1):
            folder = run/name; folder.mkdir(exist_ok=True)
            payload = original.encode(16 << 20)
            if (folder/'source.bin').exists() and (folder/'source.bin').read_bytes() != payload:
                raise ValueError('Synthetic source changed')
            if not (folder/'source.bin').exists():
                atomic(folder/'source.bin', payload)
            # Decode just as production does; storage node numbering must not leak into matching.
            g = graph.decode(payload, 16 << 20)
            nav = core.Navigator(g, clock.guard)
            store = Store(folder/'shared.sqlite', g, clock.guard)
            summaries = []
            t = clock.elapsed
            try:
                for k in levels:
                    values = core.census(store, nav, k)
                    if text is not None:
                        expected = literal_modules(text, k)
                        actual = [(r['start_char'], r['stop_char']) for r in values[1]]
                        if actual != expected:
                            raise ValueError('Literal grammar census differs: '+name)
                    cli.write_band(folder/('band-'+str(k)), values, clock.guard)
                    summaries.append(values[-1])
            finally:
                store.close()
            replay = Replay(folder/'shared.sqlite', Source(payload, clock.guard), folder/'replay', clock.guard)
            reference = oracle.Navigation(replay.source, clock.guard)
            try:
                reviewed = [oracle.verify_band(replay, reference, folder/('band-'+str(k)), k) for k in levels]
                counts = replay.proofs()
            finally:
                replay.close()
            value = dict(case=name, status='verified', bands=reviewed, summaries=summaries, shared_store=counts,
                         source_chars=nav.size, discovery_visits=nav.visits, active_seconds=clock.elapsed-t,
                         literal_checked=text is not None)
            atomic(folder/'review.json', value)
            results.append(value)
            artifact_names.extend(name+'/'+p for p in ('source.bin', 'shared.sqlite', 'review.json'))
            artifact_names.extend(name+'/band-'+str(k)+'/'+p for k in levels for p in cli.FILES)
            print(f'[synthetic grammar / independent replay] {number}/32 | {name} | '
                  f'{clock.elapsed-started:.1f}s | RAM {clock.sample()/2**20:.0f} MiB | workers 1', flush=True)
        by_name = {r['case']: r for r in results}
        passed = (len(results) == 32 and all(r['status'] == 'verified' for r in results)
                  and by_name['mobile']['summaries'][0]['mobile_classes'] == 1
                  and by_name['flat']['summaries'][0]['flat_classes'] == 1
                  and by_name['nested']['summaries'][0]['selected_modules'] == 1
                  and all(s['selected_modules'] == 0 for s in by_name['huge-small-groups-only']['summaries'])
                  and by_name['large-coordinate-mobile']['summaries'][0]['mobile_classes'] == 1)
        report = dict(outcome='synthetic-grammar-macro-capabilities-measured', passed=passed, cases=results,
                      active_seconds=clock.elapsed, peak_sampled_rss_bytes=clock.peak, HSI_reads=0,
                      limits=dict(rss_bytes=2 << 30, active_seconds=1800),
                      python=sys.version, sqlite=sqlite3.sqlite_version)
        atomic(run/'report.json', report)
        artifact_names.append('report.json')
        atomic(run/'manifest.json', dict(schema='b6j-synthetic-bank-v1', code=cli.code(),
               artifacts={n: sha(run/n) for n in artifact_names}))
        atomic(clock.run/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        if not passed:
            raise ValueError('Synthetic activity/capability gate did not pass')
    print(f'Outcome: {report["outcome"]}\nIndependent synthetic replay: verified; 32 cases\n'
          f'Manifest SHA-256: {sha(run/"manifest.json")}\n'
          'STOP: no HSI stage starts automatically.', flush=True)
    return 0
