"""B6x separate literal, analytic and compressed-reference evaluation."""
import re
from dataclasses import asdict

from . import operation_state_graph as graph
from .compressed_context import MAX_BYTES, require, wire, digest
from .historical_rope import Rope, legacy_hybrid_pass


def literal_h(text, geometry):
    outer, inner, overlap = geometry
    pos, result, blocks, schedule = 0, '', [], []
    while pos < len(text):
        end = min(pos+outer, len(text))
        depth, last = 0, 0
        for i, c in enumerate(text[pos:end], 1):
            depth += (c == '(')-(c == ')')
            if depth == 0:
                last = i
        full = end-pos == outer
        cut = (last or end-pos) if full else end-pos
        local, count, before = 0, 0, len(result)
        while local < cut:
            stop = min(local+inner, cut)
            part = re.sub(r'\([01]+\)', lambda m: '0' if '0' in m[0] else '1', text[pos+local:pos+stop])
            drop = overlap if local > 0 and len(part) > overlap else 0
            schedule.append([pos, end, pos+cut, pos+local, pos+stop, drop, len(result), len(result)+len(part)-drop])
            result += part[drop:]
            local = stop-overlap if stop < cut else stop
            count += 1
        blocks.append(dict(input_start=pos, read_stop=end, process_stop=pos+cut,
                           last_local_zero=last if full else None, full_read=full,
                           output_chars=len(result)-before, regex_chunks=count))
        pos += cut
    return result, blocks, schedule


def append_run(out, char, n):
    if not n:
        return
    if out and out[-1][0] == char:
        out[-1][1] += n
    else:
        out.append([char, n])
    require(len(out) <= 4096, 'output run ceiling; do not expand')


def runs(source, root, rope=False):
    memo = {}
    def visit(i):
        if i in memo:
            return memo[i]
        s = source.nodes[i] if rope else source.summaries[i]
        if not s.chars:
            result = []
        elif s.bits == s.chars and s.ones in (0, s.bits):
            result = [[str(int(s.ones > 0)), s.chars]]
        elif s.delta in (s.chars, -s.chars):
            result = [['(' if s.delta > 0 else ')', s.chars]]
        else:
            a, b = (s.left, s.right) if rope else source.nodes[i][1]
            result = []
            for c, n in visit(a)+visit(b):
                append_run(result, c, n)
        memo[i] = result
        return result
    return visit(root)


def literal_runs(text):
    out = []
    for c in text:
        append_run(out, c, 1)
    return out


def reference_initial(geometry):
    r = Rope(max_nodes=100000, max_seconds=90, rss_limit=512 << 20)
    atom = r.text('(01)')
    def repeat(n):
        if n == 1:
            return atom
        half = repeat(n//2)
        double = r.cat(half, half)
        return r.cat(double, atom) if n % 2 else double
    root = r.join([r.text('1'), repeat(geometry[0]//4+2), r.text('((01))')])
    return r, root


def analytic(h):
    # Closed form fixed in the contract; does not execute H or read predictions.
    require(h in (1, 2), 'analytic horizon')
    out = []
    append_run(out, '1', 1)
    append_run(out, '0', 124999999)
    for c in '(01':
        append_run(out, c, 1)
    for _ in range(59):
        append_run(out, '0', 124990000)
        for c in '(01':
            append_run(out, c, 1)
    append_run(out, '0', 140003)
    for c in '(0)' if h == 1 else '0':
        append_run(out, c, 1)
    return out


def analytic_trace(h):
    R, M, O, stride = 30000000000, 500000000, 10000, 499990000
    schedule, offset = [], 0
    if h == 1:
        for j in range(61):
            start, stop = j*stride, min(j*stride+M, R-3)
            post = 125000003 if j < 60 else 150000
            drop = O if j else 0
            schedule.append([0, R, R-3, start, stop, drop, offset, offset+post-drop])
            offset += post-drop
        blocks = [dict(input_start=0, read_stop=R, process_stop=R-3, last_local_zero=R-3,
                       full_read=True, output_chars=offset, regex_chunks=61)]
        schedule.append([R-3, R+15, R+15, R-3, R+15, 0, offset, offset+6])
        blocks.append(dict(input_start=R-3, read_stop=R+15, process_stop=R+15,
                           last_local_zero=None, full_read=False, output_chars=6, regex_chunks=1))
    else:
        n = 7499550186
        for j in range(15):
            start, stop = j*stride, min(j*stride+M, n)
            post = stop-start-(2 if j == 14 else 0)
            drop = O if j else 0
            schedule.append([0, n, n, start, stop, drop, offset, offset+post-drop])
            offset += post-drop
        blocks = [dict(input_start=0, read_stop=n, process_stop=n, last_local_zero=None,
                       full_read=False, output_chars=offset, regex_chunks=15)]
    return blocks, schedule


def evaluate(predictions, guard=lambda: None):
    reports, short_no_trim, positive_trim = [], 0, 0
    for case in predictions:
        geometry = case['initial']['geometry']
        main = case['name'] == 'historical-geometry-constructed'
        r, root = reference_initial(geometry)
        literal = None if main else '1'+'(01)'*(geometry[0]//4+2)+'((01))'
        require(main or len(literal) <= 4096, 'literal expansion ceiling')
        current, rows = case['initial'], []
        for h, saved in enumerate(case['rows'], 1):
            guard()
            require(saved['input_sha256'] == digest(wire(current)), 'autonomous chain')
            require(saved['filesystem_open_probe_denied'] and not saved['forbidden_imports'], 'worker isolation')
            raw = bytes.fromhex(current['state'])
            plain = graph.decode(raw, MAX_BYTES)
            require(saved['input_state_bytes'] == len(raw) and saved['input_envelope_bytes'] == len(wire(current)), 'input cost')
            require(saved['input_nodes'] == len(plain.order()), 'input node count')
            exact = plain.hybrid(plain.root, *geometry, guard=guard)
            require(plain.encode(MAX_BYTES, exact).hex() == saved['context']['state'], 'uninstrumented Graph output')
            output = bytes.fromhex(saved['context']['state'])
            got = graph.decode(output, MAX_BYTES)
            require(saved['context']['geometry'] == geometry and saved['output_sha256'] == digest(wire(saved['context'])), 'successor context identity')
            require(saved['output_state_bytes'] == len(output) and saved['output_envelope_bytes'] == len(wire(saved['context'])), 'output cost')
            require(saved['output_nodes'] == len(got.order()) and saved['summary'] == asdict(got.summaries[got.root]), 'output summaries')
            actual = runs(got, got.root)
            root, _, outer = legacy_hybrid_pass(r, root, *geometry)
            require(actual == runs(r, root, rope=True), 'compressed reference content')
            fields = ('input_start', 'read_stop', 'process_stop', 'output_chars', 'regex_chunks')
            require([{k:b[k] for k in fields} for b in saved['blocks']] == outer, 'compressed reference outer dispatch')
            if main:
                expected = analytic(h)
                blocks, schedule = analytic_trace(h)
            else:
                literal, blocks, schedule = literal_h(literal, geometry)
                expected = literal_runs(literal)
            require(actual == expected, 'whole output differs from analytic/literal reference')
            require(saved['blocks'] == blocks and saved['schedule'] == schedule, 'complete dispatch/trim trace')
            require(saved['summary']['chars'] == sum(n for _, n in actual), 'represented length')
            require(saved['summary']['bits'] == sum(n for c, n in actual if c in '01') and
                    saved['summary']['ones'] == sum(n for c, n in actual if c == '1'), 'complete-output bit counts')
            for row in schedule:
                post = row[7]-row[6]+row[5]
                positive_trim += row[5] > 0
                short_no_trim += row[3] > row[0] and post <= geometry[2] and row[5] == 0
            rows.append(dict(h=h, full_output_runs=actual, output_chars=saved['summary']['chars'],
                             output_bits=saved['summary']['bits'], output_ones=saved['summary']['ones'],
                             blocks=len(blocks), chunks=len(schedule), state_bytes=saved['output_state_bytes'],
                             envelope_bytes=saved['output_envelope_bytes'], nodes=saved['output_nodes'],
                             trace_verified=True, whole_output_verified=True))
            current = saved['context']
        if main:
            require(rows[0]['full_output_runs'] != rows[1]['full_output_runs'], 'restart countercontrol must differ')
            require([v['output_chars'] for v in rows] == [7499550186, 7499550184], 'analytic lengths')
            require(all(v['output_bits'] == 7499550124 and v['output_ones'] == 61 for v in rows), 'analytic bits/ones')
        reports.append(dict(name=case['name'], initial_state_bytes=len(bytes.fromhex(case['initial']['state'])),
                            initial_envelope_bytes=len(wire(case['initial'])), rows=rows))
    require(positive_trim > 0 and short_no_trim > 0, 'both conditional-trim branches must be exercised')
    return dict(status='verified', cases=reports, positive_trim_chunks=positive_trim,
                noninitial_short_chunks_without_trim=short_no_trim, historical_payload_reads=0,
                unknown_relational_variables_tested=False, historical_utility='not-evaluated')
