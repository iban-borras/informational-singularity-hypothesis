"""B6eq separate Graph reconstruction; never imports the response producer."""
import argparse
from collections import Counter
import datetime
import hashlib
import json
from pathlib import Path
import re
import time
import psutil
from . import operation_state_graph as graph
from .historical_bridge_certificate import model_text

ROOT = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def dispatch(g, root, geometry, guard=lambda: None):
    outer, inner, overlap = geometry
    size = g.summaries[root].chars
    blocks, chunks, start = [], [], 0
    while start < size:
        guard()
        end = min(start+outer, size)
        last = g.last_depth(g.sub(root, start, end)) if end-start == outer else None
        stop = start + (last or end-start)
        assert start < stop <= end
        blocks.append(dict(start=start, read_stop=end, process_stop=stop,
                           last_local_zero=last, full_read=end-start == outer))
        left, ordinal = start, 0
        while left < stop:
            right = min(left+inner, stop)
            chunks.append(dict(id=len(chunks), start=left, stop=right,
                               block=len(blocks)-1, ordinal=ordinal))
            left = right-overlap if right < stop else right
            ordinal += 1
        start = stop
    return blocks, chunks


def reconstruct(g, root, control, chunks, overlap, guard=lambda: None):
    words = control['words']
    assert len(words) == 2 and words[0] != words[1]
    assert Counter(words[0]) == Counter(words[1])
    assert all(re.fullmatch(r'\([01]+\)', w) and '0' in w for w in words)
    differences = [i for i, pair in enumerate(zip(*words)) if pair[0] != pair[1]]
    assert control['differences'] == differences
    sites = control['sites']
    assert len(sites) == 4
    points = {}
    for si, site in enumerate(sites):
        word = words[site['origin']]
        assert model_text(g, g.sub(root, site['start'], site['stop']), 512) == word
        for d in differences:
            p = site['start']+d
            assert p not in points
            points[p] = si, d
    rows, covered, retained = [], set(), []
    for chunk in chunks:
        for p in sorted(points):
            if not chunk['start'] <= p < chunk['stop']:
                continue
            guard()
            covered.add(p)
            si, d = points[p]
            site = sites[si]
            row = dict(site=si, input_position=p, local_offset=d, chunk=chunk['id'])
            if chunk['start'] <= site['start'] and site['stop'] <= chunk['stop']:
                row.update(mode='collapsed-same-and', pruned_chars=None,
                           post_prune_offset=None, drop=None, retained_offset=None)
            else:
                left, right = chunk['start'], chunk['stop']
                full = g.prune(g.sub(root, left, right))
                n = g.summaries[full].chars
                prefix = g.prune(g.sub(root, left, p))
                q = g.summaries[prefix].chars
                # The changed point is an uncollapsed bit in a cut primitive leaf.
                assert 0 <= q < n
                assert model_text(g, g.sub(full, q, q+1), 1) == words[site['origin']][d]
                drop = overlap if chunk['ordinal'] and n > overlap else 0
                mode = 'retained-copy' if q >= drop else 'trimmed-copy'
                kept = q-drop if q >= drop else None
                row.update(mode=mode, pruned_chars=n, post_prune_offset=q,
                           drop=drop, retained_offset=kept)
                if kept is not None:
                    retained.append([chunk['id'], kept])
            rows.append(row)
    assert covered == set(points)
    assert len(retained) == len({tuple(p) for p in retained})
    return rows, retained


def literal_graph(text):
    g = graph.Graph()
    atoms = [g.add(graph.OPEN if ch == '(' else graph.CLOSE) if ch in '()'
             else g.add(graph.RUN, (1, int(ch))) for ch in text]
    g.root = g.join(atoms)
    return g


def fixtures():
    prune = lambda s: re.sub(r'\(([01]+)\)', lambda m: str(int('0' not in m[1])), s)
    cases = 0
    for word in ('(00101)', '((00101)1)', '01(00101)10', '((1)(00101)(0))1'):
        g = literal_graph(word)
        for a in range(len(word)):
            for z in range(a+1, len(word)+1):
                assert model_text(g, g.prune(g.sub(g.root, a, z))) == prune(word[a:z])
                cases += 1
    return dict(status='passed', literal_substrings=cases)


def verify(validation, run, output):
    started = time.monotonic()
    cfg, manifest = read(validation), read(run/'manifest.json')
    assert cfg['status'] == 'approved' and manifest['status'] == 'completed'
    assert manifest['validation_sha256'] == sha(validation)
    process = psutil.Process()
    peak, last_log = 0, started
    def guard():
        nonlocal peak, last_log
        peak = max(peak, process.memory_info().rss)
        now = datetime.datetime.now(datetime.timezone.utc)
        assert now < datetime.datetime.fromisoformat(cfg['main_cutoff']), 'Verification main cutoff'
        assert peak < 4 << 30, '4 GiB ceiling'
        assert sum(p.stat().st_size for p in run.parent.rglob('*') if p.is_file()) < 128 << 20
        if time.monotonic()-last_log > 15:
            last_log = time.monotonic()
            print(f'B6eq checker | {last_log-started:.1f}s | RAM {peak/2**20:.1f}MiB | 1 worker | ETA unavailable: compressed cost', flush=True)
    for item in cfg['inputs']:
        path = ROOT/item['path']
        assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
    for name, item in manifest['artifacts'].items():
        path = run/name
        assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
    controls = read(ROOT/cfg['controls'])
    assert read(run/'controls_before_responses.json') == controls
    assert len(controls['controls']) == 12 and not controls['responses_used_for_selection']
    bindings, bridge = read(ROOT/cfg['bindings']), read(ROOT/cfg['bridge'])
    source = bindings['23']
    assert source['path'] == cfg['source'] and sha(ROOT/cfg['source']) == source['sha256']
    obs = next(v for v in bridge['observations'] if v['depth'] == 23)
    assert obs['terminal_ones'] < obs['terminal_bits']
    guard()
    # Separate existing codec route; no producer Rope or graph_to_rope operation.
    g = graph.decode((ROOT/cfg['source']).read_bytes(), 16 << 20)
    assert g.summaries[g.root].chars == source['summary']['chars']
    assert all(tag != graph.OPAQUE and (tag != graph.RUN or data[1] in (0, data[0])) for tag, data in g.nodes)
    native_add = g.add
    def guarded_add(tag, data=None):
        if len(g.nodes) % 1024 == 0:
            guard()
        assert len(g.nodes) < 8000000
        return native_add(tag, data)
    g.add = guarded_add
    root = g.join([g.add(graph.OPEN), g.root, g.add(graph.RUN, (1, 0)),
                   g.add(graph.CLOSE), g.add(graph.RUN, (1, 1))])
    geometry = (30000000000, 500000000, 10000)
    blocks, chunks = dispatch(g, root, geometry, guard)
    plan = read(run/'schedule.json')
    assert plan == dict(blocks=[[r['start'], r['read_stop'], r['process_stop']] for r in blocks],
                        chunks=chunks, input_chars=g.summaries[root].chars, geometry=list(geometry))
    frame = read(run/'frame_binding.json')
    assert frame == dict(source=source, state=0, terminal_bits=obs['terminal_bits'],
                         terminal_ones=obs['terminal_ones'], frame='(W0)1', site_shift=1,
                         frame_chars=g.summaries[root].chars)
    results, partial_chunks = [], set()
    previous = read(ROOT/cfg['prior_summary'])
    for number, original in enumerate(controls['controls']):
        guard()
        assert original['assignments'] == [[0, 1], [1, 0]]
        assert [(s['origin'], s['copy']) for s in original['sites']] == [(0, 1), (0, 2), (1, 1), (1, 2)]
        n = bindings['22']['summary']['chars']
        for site in original['sites']:
            a, z = original['origins'][site['origin']]
            shift = (site['copy']-1)*(n+2)
            assert (site['start'], site['stop']) == (a+shift, z+shift)
            assert site['word'] == original['words'][site['origin']]
        shifted = dict(original, sites=[dict(s, start=s['start']+1, stop=s['stop']+1) for s in original['sites']])
        expected, retained = reconstruct(g, root, shifted, chunks, geometry[2], guard)
        case = read(run/f'case{number:02d}.json')
        assert case['case'] == number and case['control'] == original
        actual = []
        for row in case['ledger']:
            assert row['copy'] == original['sites'][row['site']]['copy']
            assert row['origin'] == original['sites'][row['site']]['origin']
            actual.append({k: row[k] for k in expected[0]})
        order = lambda r: (r['chunk'], r['input_position'])
        assert sorted(actual, key=order) == sorted(expected, key=order)
        counts = dict(Counter(r['mode'] for r in expected))
        partial_chunks.update(r['chunk'] for r in expected if r['mode'] != 'collapsed-same-and')
        result = case['result']
        assert result == dict(status='response-certified' if retained else 'erasure-certified',
                              output_hamming_distance=len(retained), whole_H_output_equal=not retained,
                              unresolved_images=0, image_counts=counts,
                              retained_output_keys=result['retained_output_keys'])
        assert sorted(result['retained_output_keys']) == sorted(retained)
        results.append(dict(case=number, old_H_W_distance=previous['results'][number]['output_hamming_distance'], **result))
        print(f'B6eq checker | {number+1}/12 cases verified | {time.monotonic()-started:.1f}s | RAM {peak/2**20:.1f}MiB', flush=True)
    expected_summary = dict(status='completed', cases=12, results=results,
        case_status_counts=dict(Counter(c['status'] for c in results)), partial_chunks=len(partial_chunks),
        outer_blocks=len(blocks), inner_chunks=len(chunks), H_context='(W0)1',
        separate_interventions=True, independent_samples=False, new_complete_H_passes=0, whole_B24_claim=False)
    assert read(run/'summary.json') == expected_summary
    guard()
    receipt = dict(status='passed', cases=12, run_manifest_sha256=sha(run/'manifest.json'),
        validation_sha256=sha(validation), checker_sha256=sha(__file__),
        schedule_reconstructed=True, complete_ledgers_reconstructed=True,
        source_decoder='existing operation_state_graph.decode; historical source certification reused',
        response_engine='Graph.prune/last_depth; no producer import',
        results=[dict(case=r['case'], distance=r['output_hamming_distance']) for r in results],
        elapsed_seconds=time.monotonic()-started, rss_peak_bytes=peak,
        finished_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
    with output.open('x', encoding='utf8') as handle:
        json.dump(receipt, handle, indent=2)
        handle.write('\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validation', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--fixtures', action='store_true')
    args = parser.parse_args()
    if args.fixtures:
        result = fixtures()
        args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf8')
        return
    verify(args.validation, args.run, args.output)


if __name__ == '__main__':
    main()
