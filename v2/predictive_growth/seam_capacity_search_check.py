"""B6ew independent Graph span checks; does not import the producer."""
import argparse
from collections import Counter
import datetime
import hashlib
import itertools
import json
from pathlib import Path
import re
import time
import psutil
from . import operation_state_graph as graph
from .historical_bridge_certificate import model_text
from .historical_frame_response_check import dispatch, literal_graph

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def text(g, root, a, z, cap=512):
    return model_text(g, g.sub(root, a, z), cap)


def verify_span(g, chunk, q, a, z, kind, value):
    """Check forward image independently of producer's inverse-boundary routine."""
    n = g.summaries[chunk].chars
    assert 0 <= a < z <= n and kind in ('copy', 'and')
    prefix = g.prune(g.sub(chunk, 0, a))
    assert g.summaries[prefix].chars == q
    if kind == 'and':
        s = g.summaries[g.sub(chunk, a+1, z-1)]
        assert text(g, chunk, a, a+1) == '(' and text(g, chunk, z-1, z) == ')'
        assert s.chars == s.bits and s.bits > 0
        assert value == str(int(s.ones == s.bits))
    else:
        assert z == a+1 and text(g, chunk, a, z) == value and value in '01'
        pre, post = g.summaries[g.sub(chunk, 0, a)], g.summaries[g.sub(chunk, z, n)]
        assert not (pre.last == '(' and post.first == ')'), 'Copy cannot lie in complete primitive leaf'
    assert text(g, g.prune(chunk), q, q+1) == value


def matching(origins, required):
    """Independent finite feasibility by augmenting paths over physical donor labels."""
    def key(w):
        return ''.join('b' if c in '01' else c for c in w), w.count('1')
    edges = {}
    for i, origin in enumerate(origins):
        wanted = required.get(i, [])
        edges[i] = [j for j, donor in enumerate(origins)
                    if key(origin['word']) == key(donor['word'])
                    and all(donor['word'][k] == '1' for k in wanted)]
    assigned = {}
    def augment(i, visited):
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in assigned or augment(assigned[j], visited):
                assigned[j] = i
                return True
        return False
    for i in sorted(edges, key=lambda k: (len(edges[k]), k)):
        if not augment(i, set()):
            return None
    return {i: origins[j]['word'] for j, i in assigned.items()}


def fixtures():
    count = 0
    for word in ('(00101)', '((00101)1)', '01(00101)10', '(01)(11)', '01(11', '01)11'):
        for a in range(len(word)):
            for z in range(a+1, len(word)+1):
                source = word[a:z]
                spans = []
                cursor = 0
                for m in re.finditer(r'\([01]+\)', source):
                    spans.extend((k, k+1, 'copy', source[k]) for k in range(cursor, m.start()) if source[k] in '01')
                    spans.append((m.start(), m.end(), 'and', str(int('0' not in m[0]))))
                    cursor = m.end()
                spans.extend((k, k+1, 'copy', source[k]) for k in range(cursor, len(source)) if source[k] in '01')
                g = literal_graph(source)
                for x, y, kind, value in spans:
                    q = len(re.sub(r'\([01]+\)', lambda m: str(int('0' not in m[0])), source[:x]))
                    verify_span(g, g.root, q, x, y, kind, value)
                    count += 1
    cases = 0
    for words in itertools.product(('(001)', '(010)', '(100)'), repeat=3):
        origins = [dict(word=w) for w in words]
        for offsets in itertools.product(((), (1,), (2,), (1, 2)), repeat=3):
            required = dict(enumerate(offsets))
            literal = any(all(all(w[k] == '1' for k in required[i]) for i, w in enumerate(p))
                          for p in itertools.permutations(words))
            assert (matching(origins, required) is not None) == literal
            cases += 1
    return dict(status='passed', forward_span_cases=count, inventory_matching_cases=cases)


def reconstruct_prefix(cfg, guard):
    bindings = read(ROOT/cfg['bindings'])
    assert cfg['source'] == bindings['23']['path']
    assert sha(ROOT/cfg['source']) == bindings['23']['sha256']
    bridge = read(ROOT/cfg['bridge'])
    obs23 = next(o for o in bridge['observations'] if o['depth'] == 23)
    obs24 = next(o for o in bridge['observations'] if o['depth'] == 24)
    assert obs23['terminal_ones'] < obs23['terminal_bits']
    assert obs24['pass_curve'][0]['output_chars'] > 30000000000
    g = graph.decode((ROOT/cfg['source']).read_bytes(), 16 << 20)
    assert all(tag != graph.OPAQUE and (tag != graph.RUN or data[1] in (0, data[0])) for tag, data in g.nodes)
    native = g.add
    def add(tag, data=None):
        if len(g.nodes) % 1024 == 0:
            guard()
        assert len(g.nodes) < 8000000
        return native(tag, data)
    g.add = add
    frame = g.join([g.add(graph.OPEN), g.root, g.add(graph.RUN, (1, 0)),
                    g.add(graph.CLOSE), g.add(graph.RUN, (1, 1))])
    blocks, chunks = dispatch(g, frame, (30000000000, 500000000, 10000), guard)
    plan = read(ROOT/cfg['prior_schedule'])
    assert plan['chunks'] == chunks
    assert plan['blocks'] == [[b['start'], b['read_stop'], b['process_stop']] for b in blocks]
    prefix, segments, roots = 0, [], {}
    for c in chunks[:3]:
        guard()
        node = g.sub(frame, c['start'], c['stop'])
        roots[c['id']] = node
        p = g.prune(node)
        n = g.summaries[p].chars
        drop = 10000 if c['ordinal'] and n > 10000 else 0
        start = g.summaries[prefix].chars
        prefix = g.cat(prefix, g.sub(p, drop, n))
        segments.append(dict(chunk=c['id'], pruned_chars=n, drop=drop,
                             output=[start, g.summaries[prefix].chars]))
    n = g.summaries[prefix].chars
    early = g.last_depth(g.sub(prefix, 0, 500000000))
    witness = g.last_depth(prefix)
    assert n == 682266259 and n <= 30000000000
    assert early in (None, 0) or witness is not None and witness >= 500000000
    cert = dict(status='certified', segments=segments, prefix_chars=n,
                last_zero_through_inner=early, last_zero_in_prefix=witness,
                proof='no-positive-zero-through-inner' if early in (None, 0) else 'zero-at-or-after-inner')
    assert cert == read(ROOT/cfg['prior_prefix'])
    return g, frame, prefix, chunks, roots, cert


def verify_report(cfg, report, guard):
    g, frame, prefix, chunks, roots, cert = reconstruct_prefix(cfg, guard)
    assert report['prefix_certificate'] == cert
    support = read(ROOT/cfg['support'])
    origins = support['origins']
    assert len(origins) == 117
    assert report['pool_origins'] == 117 and report['geometry'] == [30000000000, 500000000, 10000]
    assert report['source'] == read(ROOT/cfg['bindings'])['23']
    sites = []
    for i, o in enumerate(origins):
        guard()
        a, z = o['origin']
        w = o['word']
        assert re.fullmatch(r'\([01]+\)', w) and len(w) <= 512
        for off in (1, 90362617151):
            assert text(g, frame, a+off, z+off) == w
            sites.append((a+off, z+off, i))
    sites.sort()
    assert all(a[1] <= b[0] for a, b in zip(sites, sites[1:]))
    assert len(report['contexts']) == 2
    checked = []
    for row, segment in zip(report['contexts'], cert['segments'][1:]):
        guard()
        seam = segment['output'][0]
        assert row['seam'] == seam
        pre = g.summaries[g.sub(prefix, 0, seam)]
        post = g.summaries[g.sub(prefix, seam, g.summaries[prefix].chars)]
        crossing = pre.last == '(' and post.first == ')' and pre.tail > 0 and post.head > 0
        if not crossing:
            assert row['status'] == 'no-primitive-bit-interior-crossing'
            checked.append(dict(seam=seam, status=row['status']))
            continue
        a, z = seam-pre.tail-1, seam+post.head+1
        assert row['leaf'] == [a, z]
        if [a, z] == [229072718, 229072825]:
            assert row['status'] == 'excluded-old-target'
            checked.append(dict(seam=seam, status=row['status']))
            continue
        if z-a-2 > 512 or not 0 <= a < z <= 499990000:
            assert row['status'] == 'unresolved-target-cap-or-coverage'
            checked.append(dict(seam=seam, status=row['status']))
            continue
        word = text(g, prefix, a, z, 514)
        assert word == row['word'] and re.fullmatch(r'\([01]+\)', word)
        assert [r['position'] for r in row['tokens']] == list(range(a+1, z-1))
        required, constants = {}, []
        for token in row['tokens']:
            guard()
            p = token['position']
            s = next(s for s in cert['segments'] if s['output'][0] <= p < s['output'][1])
            c = chunks[s['chunk']]
            q = p-s['output'][0]+s['drop']
            assert token['chunk'] == c['id'] and token['q'] == q
            x, y = token['source']
            assert str(token['value']) == word[p-a]
            verify_span(g, roots[c['id']], q, x-c['start'], y-c['start'], token['kind'], str(token['value']))
            oid, offset = None, None
            if token['kind'] == 'copy':
                found = [(lo, hi, i) for lo, hi, i in sites if lo < x < hi-1]
                assert len(found) <= 1
                if found:
                    lo, hi, oid = found[0]
                    offset = x-lo
                    required.setdefault(oid, set()).add(offset)
                else:
                    constants.append(dict(position=p, value=token['value'], reason='outside-fixed-pool'))
            else:
                found = [i for lo, hi, i in sites if (lo, hi) == (x, y)]
                assert len(found) <= 1
                oid = found[0] if found else None
                assert all(not (max(lo, x) < min(hi, y)) or (lo, hi) == (x, y) for lo, hi, i in sites)
                constants.append(dict(position=p, value=token['value'], reason='complete-leaf-same-AND' if found else 'outside-fixed-pool'))
            assert token['origin'] == oid and token['offset'] == offset
        required = {i: sorted(v) for i, v in required.items()}
        assert row['requirements'] == {str(i): offsets for i, offsets in sorted(required.items())}
        assert row['constants'] == constants
        filters = []
        for i, offsets in sorted(required.items()):
            original = origins[i]['word']
            texts = sorted({o['word'] for o in origins if len(o['word']) == len(original) and o['word'].count('1') == original.count('1')})
            allowed = [w for w in texts if all(w[k] == '1' for k in offsets)]
            filters.append(dict(origin=i, distinct_required=len(offsets), available_ones=original.count('1'),
                                capacity_pass=len(offsets) <= original.count('1'), eligible_texts=allowed))
        assert row['filters'] == filters
        zeros = sum(c['value'] == 0 for c in constants)
        cap = all(f['capacity_pass'] for f in filters)
        exact = all(f['eligible_texts'] for f in filters)
        assert (row['fixed_zero_terms'], row['capacity_pass'], row['exact_text_pass'], row['original_AND']) == (zeros, cap, exact, int('0' not in word))
        if '0' not in word:
            assert row['status'] == 'already-active'
        elif zeros or not cap or not exact:
            assert row['status'] == 'blocked-before-joint-search'
        else:
            assignment = matching(origins, required)
            if row['status'] == 'joint-infeasible':
                assert assignment is None
            elif row['status'] == 'joint-feasible':
                assert assignment is not None
                chosen = row['joint']['assignment']
                assert len(chosen) == len(origins) and Counter(chosen) == Counter(o['word'] for o in origins)
                for i, w in enumerate(chosen):
                    original = origins[i]['word']
                    assert re.fullmatch(r'\([01]+\)', w) and len(w) == len(original) and w.count('1') == original.count('1')
                    assert all(w[k] == '1' for k in required.get(i, []))
                pieces, cursor = [], 0
                replacements = [(lo, hi, chosen[i]) for lo, hi, i in sites if chosen[i] != origins[i]['word']]
                for lo, hi, w in replacements:
                    pieces.extend([g.sub(frame, cursor, lo), literal_into(g, w)])
                    cursor = hi
                pieces.append(g.sub(frame, cursor, g.summaries[frame].chars))
                alternate = g.join(pieces)
                parts = []
                for s in cert['segments']:
                    c = chunks[s['chunk']]
                    pruned = g.prune(g.sub(alternate, c['start'], c['stop']))
                    assert g.summaries[pruned].chars == s['pruned_chars']
                    parts.append(g.sub(pruned, s['drop'], s['pruned_chars']))
                changed = text(g, g.join(parts), a, z, 514)
                assert changed == '('+'1'*(z-a-2)+')'
                assert row['physical_witness'] == dict(target_word=changed, changed_origins=sum(w != o['word'] for w, o in zip(chosen, origins)), changed_sites=len(replacements), target_AND=1)
            else:
                assert row['status'] == 'unresolved-state-cap'
        checked.append(dict(seam=seam, status=row['status'], full_source_tokens=len(row['tokens']), fixed_zero_terms=zeros))
    return dict(status='passed', contexts=checked, prefix_chars=cert['prefix_chars'], pool_origin_count=len(origins),
                engine='Graph forward pruning and capacitated matching; producer not imported')


def literal_into(g, word):
    return g.join([g.add(graph.OPEN if c == '(' else graph.CLOSE) if c in '()'
                   else g.add(graph.RUN, (1, int(c))) for c in word])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--validation', type=Path)
    p.add_argument('--run', type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--fixtures', action='store_true')
    args = p.parse_args()
    if args.fixtures:
        result = fixtures()
    else:
        started = time.monotonic()
        cfg, manifest = read(args.validation), read(args.run/'manifest.json')
        assert cfg['status'] == 'approved' and manifest['status'] == 'completed'
        assert manifest['validation_sha256'] == sha(args.validation)
        process, peak = psutil.Process(), 0
        def guard():
            nonlocal peak
            peak = max(peak, process.memory_info().rss)
            assert peak < 4 << 30
            assert datetime.datetime.now(datetime.timezone.utc) < datetime.datetime.fromisoformat(cfg['main_cutoff'])
            assert sum(f.stat().st_size for f in args.run.parent.rglob('*') if f.is_file()) < 128 << 20
        for item in cfg['inputs']:
            path = ROOT/item['path']
            assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
        for name, item in manifest['artifacts'].items():
            path = args.run/name
            assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
        guard()
        report = read(args.run/'report.json')
        result = verify_report(cfg, report, guard)
        rows = report['contexts']
        assert read(args.run/'summary.json') == dict(status='completed', selected_seams=len(rows),
            statuses=dict(Counter(c['status'] for c in rows)), new_contexts=sum(c['status'] != 'excluded-old-target' for c in rows),
            joint_searches=sum('joint' in c for c in rows), physical_activations=sum('physical_witness' in c for c in rows),
            new_complete_H_passes=0, source_depth=23, full_source_census=False, target_response_only=True, probability_measure=None)
        guard()
        result.update(elapsed_seconds=time.monotonic()-started, rss_peak_bytes=peak,
                      run_manifest_sha256=sha(args.run/'manifest.json'), checker_sha256=sha(__file__),
                      validation_sha256=sha(args.validation), source_validity='reused historical certification')
    with args.output.open('x', encoding='utf8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print('B6ew independent Graph check:', result['status'], flush=True)


if __name__ == '__main__':
    main()
