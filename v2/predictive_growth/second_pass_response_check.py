"""B6er separate Graph certificates; no second-pass producer import."""
import argparse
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


def changed_output(g, chunk, changes):
    """Group jointly changed bits by their actual primitive leaf, if any."""
    n = g.summaries[chunk].chars
    groups, copies, rows = {}, [], []
    for q, before, after in changes:
        assert before in '01' and after in '01' and before != after
        assert model_text(g, g.sub(chunk, q, q+1), 1) == before
        pre = g.summaries[g.sub(chunk, 0, q)]
        post = g.summaries[g.sub(chunk, q+1, n)]
        a = q-pre.tail-1
        z = q+1+post.head+1
        complete = a >= 0 and z <= n and pre.last == '(' and post.first == ')'
        row = dict(input_position=q, before=before, after=after,
                   complete_primitive_leaf=complete)
        if complete:
            groups.setdefault((a, z), []).append((q, before, after))
            row['leaf'] = [a, z]
        else:
            offset = g.summaries[g.prune(g.sub(chunk, 0, q))].chars
            copies.append(offset)
            row['output_position'] = offset
        rows.append(row)
    leaves, retained = [], list(copies)
    for (a, z), points in sorted(groups.items()):
        s = g.summaries[g.sub(chunk, a+1, z-1)]
        assert s.chars == s.bits and s.bits > 0
        delta = sum(int(after)-int(before) for _, before, after in points)
        assert 0 <= s.ones+delta <= s.bits
        old, new = int(s.ones == s.bits), int(s.ones+delta == s.bits)
        offset = g.summaries[g.prune(g.sub(chunk, 0, a))].chars
        if old != new:
            retained.append(offset)
        leaves.append(dict(span=[a, z], bits=s.bits, ones=s.ones,
                           alternate_ones=s.ones+delta, old_and=old,
                           alternate_and=new, output_position=offset,
                           changed_positions=[p[0] for p in points]))
    assert len(retained) == len(set(retained))
    return dict(rows=rows, leaves=leaves, changed_output_positions=sorted(retained),
                distance=len(retained))


def fixtures():
    prune = lambda text: re.sub(r'\(([01]+)\)', lambda m: str(int('0' not in m[1])), text)
    cases = 0
    for text in ('(0011)', '(0111)', '((011)1)', '(01)(10)', '0(11)0', '(001', '001)', ')01('):
        bits = [i for i, c in enumerate(text) if c in '01']
        for size in range(1, min(4, len(bits))+1):
            for chosen in itertools.combinations(bits, size):
                g = literal_graph(text)
                alt = list(text)
                changes = []
                for q in chosen:
                    alt[q] = str(1-int(text[q]))
                    changes.append((q, text[q], alt[q]))
                x, y = prune(text), prune(''.join(alt))
                assert len(x) == len(y)
                result = changed_output(g, g.root, changes)
                assert result['changed_output_positions'] == [i for i, (a, b) in enumerate(zip(x, y)) if a != b]
                cases += 1
    coverage_cases = 0
    for chars in itertools.product('()0', repeat=8):
        depth, zeros = 0, []
        for i, char in enumerate(chars, 1):
            depth += (char == '(')-(char == ')')
            if depth == 0:
                zeros.append(i)
        actual_cut = zeros[-1] if zeros else 8
        early = max((z for z in zeros if z <= 4), default=0)
        for prefix_size in range(4, 9):
            witness = max((z for z in zeros if z <= prefix_size), default=0)
            if early == 0 or witness >= 4:
                assert actual_cut >= 4
            coverage_cases += 1
    return dict(status='passed', joint_bit_flip_fixtures=cases,
                literal_coverage_implication_fixtures=coverage_cases)


def reconstruct(cfg, guard):
    old = ROOT/cfg['prior_run']
    package = {e['path']: e['sha256'] for e in read(ROOT/cfg['parent_package'])['entries']}
    for key in ('prior_case', 'prior_schedule', 'prior_manifest', 'prior_check', 'bindings', 'bridge'):
        assert sha(ROOT/cfg[key]) == package[cfg[key]]
    prior_check = read(ROOT/cfg['prior_check'])
    assert prior_check['status'] == 'passed' and prior_check['run_manifest_sha256'] == sha(ROOT/cfg['prior_manifest'])
    bindings = read(ROOT/cfg['bindings'])
    assert cfg['source'] == bindings['23']['path'] and sha(ROOT/cfg['source']) == bindings['23']['sha256']
    bridge = read(ROOT/cfg['bridge'])
    obs23 = next(x for x in bridge['observations'] if x['depth'] == 23)
    obs24 = next(x for x in bridge['observations'] if x['depth'] == 24)
    assert obs23['terminal_ones'] < obs23['terminal_bits']
    assert obs24['pass_curve'][0]['output_chars'] > 30000000000
    case = read(old/'case02.json')
    assert case['case'] == 2 and case['result']['output_hamming_distance'] == 4
    rows = [r for r in case['ledger'] if r['mode'] == 'retained-copy']
    assert len(rows) == 4 and all(r['chunk'] == 0 and r['drop'] == 0 for r in rows)
    changes = []
    for r in rows:
        site = case['control']['sites'][r['site']]
        words = case['control']['words']
        changes.append((r['retained_offset'], words[site['origin']][r['local_offset']],
                        words[1-site['origin']][r['local_offset']]))
    assert len(set(q for q, _, _ in changes)) == 4
    g = graph.decode((ROOT/cfg['source']).read_bytes(), 16 << 20)
    assert all(tag != graph.OPAQUE and (tag != graph.RUN or value[1] in (0, value[0])) for tag, value in g.nodes)
    native_add = g.add
    def add(tag, data=None):
        if len(g.nodes) % 1024 == 0:
            guard()
        assert len(g.nodes) < 8000000
        return native_add(tag, data)
    g.add = add
    root = g.join([g.add(graph.OPEN), g.root, g.add(graph.RUN, (1, 0)), g.add(graph.CLOSE), g.add(graph.RUN, (1, 1))])
    blocks, chunks = dispatch(g, root, (30000000000, 500000000, 10000), guard)
    saved = read(old/'schedule.json')
    assert saved['blocks'] == [[b['start'], b['read_stop'], b['process_stop']] for b in blocks]
    assert saved['chunks'] == chunks
    prefix, stages, proof = 0, [], None
    early = witness = None
    for c in chunks[:8]:
        guard()
        p = g.prune(g.sub(root, c['start'], c['stop']))
        pn = g.summaries[p].chars
        drop = 10000 if c['ordinal'] and pn > 10000 else 0
        prefix = g.cat(prefix, g.sub(p, drop, pn))
        n = g.summaries[prefix].chars
        stages.append(dict(chunk=c['id'], pruned_chars=pn, drop=drop, prefix_chars=n))
        if n < 500000000:
            continue
        assert n <= 30000000000
        first = g.sub(prefix, 0, 500000000)
        early = g.last_depth(first)
        witness = g.last_depth(prefix)
        if early in (None, 0) or early == 500000000 or (witness is not None and witness >= 500000000):
            proof = dict(last_zero_first_chunk=early, last_zero_prefix=witness,
                         prefix_chars=n, first_chunk_stop=500000000)
            break
    if proof is None:
        return dict(status='unresolved', prefix_stages=stages,
                    changes=[list(x) for x in changes],
                    last_zero_through_inner=early, last_zero_in_prefix=witness)
    assert max(q for q, _, _ in changes) < 500000000-10000
    answer = changed_output(g, first, changes)
    return dict(status='certified', prefix_stages=stages, coverage=proof,
                changes=[list(x) for x in changes], **answer)


def compare(cfg, run, result):
    changes = [dict(position=q, original=a, replacement=b) for q, a, b in result['changes']]
    case = read(ROOT/cfg['prior_case'])
    assert read(run/'changes_before_response.json') == dict(changes=changes, upstream_control=case['control'])
    segments, start = [], 0
    for row in result['prefix_stages']:
        segments.append(dict(chunk=row['chunk'], pruned_chars=row['pruned_chars'], drop=row['drop'], output=[start, row['prefix_chars']]))
        start = row['prefix_chars']
    if result['status'] == 'unresolved':
        reason = 'no-outer-coverage-proof-within-eight-chunks'
        assert read(run/'prefix_certificate.json') == dict(status='unresolved', reason=reason,
            segments=segments, prefix_chars=start,
            last_zero_through_inner=result['last_zero_through_inner'],
            last_zero_in_prefix=result['last_zero_in_prefix'])
        assert read(run/'summary.json') == dict(status='unresolved', distance=None,
            whole_second_H_equal=None, reason=reason)
        assert not (run/'response.json').exists()
        return
    coverage = result['coverage']
    early, witness = coverage['last_zero_first_chunk'], coverage['last_zero_prefix']
    assert read(run/'prefix_certificate.json') == dict(status='certified', segments=segments,
        prefix_chars=start, last_zero_through_inner=early, last_zero_in_prefix=witness,
        proof='no-positive-zero-through-inner' if early in (None, 0) else 'zero-at-or-after-inner')
    assert segments[0]['pruned_chars'] == next(r['pruned_chars'] for r in case['ledger'] if r['mode'] == 'retained-copy')
    ledger = []
    for leaf in result['leaves']:
        items = [c for c in changes if c['position'] in leaf['changed_positions']]
        ledger.append(dict(kind='and', input=leaf['span'], changes=items,
            zeros_original=leaf['bits']-leaf['ones'], zeros_replacement=leaf['bits']-leaf['alternate_ones'],
            original_output=leaf['old_and'], replacement_output=leaf['alternate_and'],
            output_position=leaf['output_position'], changed=leaf['old_and'] != leaf['alternate_and'], drop=0))
    for row in result['rows']:
        if row['complete_primitive_leaf']:
            continue
        q = row['input_position']
        ledger.append(dict(kind='copy', input=[q, q+1], changes=[c for c in changes if c['position'] == q],
            zeros_original=None, zeros_replacement=None, original_output=int(row['before']),
            replacement_output=int(row['after']), output_position=row['output_position'], changed=True, drop=0))
    ledger.sort(key=lambda r: (r['kind'], *r['input']))
    keys = [r['output_position'] for r in ledger if r['changed']]
    expected = dict(status='response-certified' if keys else 'erasure-certified', distance=len(keys),
        whole_second_H_equal=not keys, changed_output_positions=keys, ledger=ledger, covering_chunks=[0])
    assert read(run/'response.json') == expected
    assert read(run/'summary.json') == dict(status='completed', response_status=expected['status'],
        distance=len(keys), whole_second_H_equal=not keys, first_distance=4,
        first_pass_chunks_reconstructed=len(segments), prefix_chars=start, complete_H_passes=0,
        new_B24_source_reads=0, independent_samples=False,
        intervention='same B6eq case2; fixed state and complement')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validation', type=Path)
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--fixtures', action='store_true')
    args = parser.parse_args()
    if args.fixtures:
        result = fixtures()
    else:
        started = time.monotonic()
        cfg, manifest = read(args.validation), read(args.run/'manifest.json')
        assert cfg['status'] == 'approved' and manifest['status'] in ('completed', 'unresolved')
        assert manifest['validation_sha256'] == sha(args.validation)
        process, peak = psutil.Process(), 0
        def guard():
            nonlocal peak
            peak = max(peak, process.memory_info().rss)
            assert peak < 4 << 30
            assert datetime.datetime.now(datetime.timezone.utc) < datetime.datetime.fromisoformat(cfg['main_cutoff'])
            assert sum(p.stat().st_size for p in args.run.parent.rglob('*') if p.is_file()) < 128 << 20
        for item in cfg['inputs']:
            path = ROOT/item['path']
            assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
        for name, item in manifest['artifacts'].items():
            path = args.run/name
            assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
        guard()
        result = reconstruct(cfg, guard)
        assert (result['status'] == 'certified') == (manifest['status'] == 'completed')
        compare(cfg, args.run, result)
        guard()
        result.update(domain_status=result['status'], status='passed', elapsed_seconds=time.monotonic()-started, rss_peak_bytes=peak,
                      run_manifest_sha256=sha(args.run/'manifest.json'),
                      checker_sha256=sha(__file__), validation_sha256=sha(args.validation),
                      source_validity='reused historical certification',
                      response_engine='Graph.prune and last_depth; no producer import')
    with args.output.open('x', encoding='utf8') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print('B6er checker:', result['status'], flush=True)


if __name__ == '__main__':
    main()
