"""Separate B6y compatible-assignment, literal and closed-form evaluation."""
from dataclasses import asdict
from itertools import combinations, product
import json

from . import symbolic_context as sym, operation_state_graph as exact
from .compressed_context import update as exact_update
from .compressed_context_evaluation import literal_h, literal_runs, runs, append_run
from .symbolic_context_cases import CASES, initial


def assignments(blocks):
    pools = []
    for n, z in blocks:
        pool = []
        for zeros in combinations(range(n), z):
            pool.append(tuple(int(i not in zeros) for i in range(n)))
        pools.append(pool)
    return product(*pools)


def value(expression, assignment):
    return expression if type(expression) is int else int(all(
        assignment[b][i] for b, start, stop in expression for i in range(start, stop)))


def instantiate(g, assignment):
    out, ids = exact.Graph(), {}
    for i in g.order():
        tag, data = g.nodes[i]
        if tag == sym.CONCAT:
            node = out.cat(*(ids[c] for c in data))
        elif tag == sym.RUN:
            node = out.add(exact.RUN, (data[1], data[0]*data[1]))
        elif tag == sym.EXPR:
            node = out.add(exact.RUN, (1, value(data, assignment)))
        else:
            node = out.add({sym.EMPTY:exact.EMPTY, sym.OPEN:exact.OPEN, sym.CLOSE:exact.CLOSE}[tag])
        ids[i] = node
    out.root = ids[g.root]
    return out


def symbolic_runs(g):
    """Marginal runs; never infer homogeneous bits from an AND summary."""
    memo = {}
    for i in g.order():
        tag, data = g.nodes[i]
        out = []
        if tag == sym.CONCAT:
            for c, n in memo[data[0]]+memo[data[1]]:
                append_run(out, c, n)
        elif tag == sym.RUN:
            out = [[str(data[0]), data[1]]]
        elif tag == sym.EXPR:
            out = [['?', 1]]
        elif tag in (sym.OPEN, sym.CLOSE):
            out = [['(' if tag == sym.OPEN else ')', 1]]
        memo[i] = out
    return memo[g.root]


def union_runs(words):
    positions, remains, out = [0]*len(words), [w[0][1] if w else 0 for w in words], []
    while any(remains):
        sym.require(all(remains), 'assignment output length differs')
        n = min(remains)
        chars = {w[p][0] for w, p in zip(words, positions)}
        sym.require(len(chars) == 1 or chars <= {'0', '1'}, 'assignment mask differs')
        append_run(out, next(iter(chars)) if len(chars) == 1 else '?', n)
        for j, w in enumerate(words):
            remains[j] -= n
            if not remains[j]:
                positions[j] += 1
                if positions[j] < len(w):
                    remains[j] = w[positions[j]][1]
    return out


def literal_initial(geometry, mode, assignment):
    R, M, O = geometry
    a = assignment[0][0]
    b = a if mode == 'copied' else assignment[1][0] if mode == 'independent' else assignment[0][1]
    return '1'+'(01)'*(R//4-1)+'(('+ '1'*(M-O-3)+')'+'1'*(O-1)+str(a)+str(b)+')'


def analytic(h, a, b):
    out = [['1', 1], ['0', 124999999]]
    for j in range(60):
        if j:
            append_run(out, '0', 124990000)
        for c in '(01':
            append_run(out, c, 1)
    append_run(out, '0', 140000)
    if h == 1:
        append_run(out, '(', 1)
        append_run(out, '1', 10000)
        append_run(out, str(a), 1)
        append_run(out, str(b), 1)
        append_run(out, ')', 1)
    else:
        append_run(out, str(a & b), 1)
    return out


def analytic_trace(h):
    R, M, O, stride = 30000000000, 500000000, 10000, 499990000
    schedule, offset = [], 0
    if h == 1:
        for j in range(61):
            start, stop = j*stride, min(j*stride+M, R-3)
            post, drop = (125000003 if j < 60 else 150000), (O if j else 0)
            schedule.append([0, R, R-3, start, stop, drop, offset, offset+post-drop])
            offset += post-drop
        blocks = [dict(input_start=0, read_stop=R, process_stop=R-3, last_local_zero=R-3,
                       full_read=True, output_chars=offset, regex_chunks=61)]
        end, before = R+M-1, offset
        schedule.append([R-3, end, end, R-3, R-3+M, 0, offset, offset+O+2])
        offset += O+2
        schedule.append([R-3, end, end, R-3+stride, end, O, offset, offset+2])
        blocks.append(dict(input_start=R-3, read_stop=end, process_stop=end, last_local_zero=None,
                           full_read=False, output_chars=O+4, regex_chunks=2))
        sym.require(before == 7499550180, 'fixed F length')
    else:
        n = 7499560184
        for j in range(15):
            start, stop = j*stride, min(j*stride+M, n)
            post = stop-start-(10003 if j == 14 else 0)
            drop = O if j else 0
            schedule.append([0, n, n, start, stop, drop, offset, offset+post-drop])
            offset += post-drop
        blocks = [dict(input_start=0, read_stop=n, process_stop=n, last_local_zero=None,
                       full_read=False, output_chars=offset, regex_chunks=15)]
    return blocks, schedule


def evaluate(predictions, guard=lambda: None):
    sym.require([(p['name'], tuple(p['initial']['geometry']), p['mode']) for p in predictions] == list(CASES), 'fixed cases')
    reports, comparisons, literals, analytic_checks, positive, short = [], 0, 0, 0, 0, 0
    for case, (_, geometry, mode) in zip(predictions, CASES):
        sym.require(case['initial'] == initial(geometry, mode) and len(case['rows']) == 2, 'fixed initial state/horizons')
        seed = sym.decode(bytes.fromhex(case['initial']['state']))
        main = geometry[0] > 4096
        omega = list(assignments(seed.blocks))
        references, texts, outputs, assignment_reports = [], [], [[], []], []
        for assignment in omega:
            g = instantiate(seed, assignment)
            references.append(dict(state=g.encode(sym.MAX_BYTES).hex(), geometry=list(geometry)))
            texts.append(None if main else literal_initial(geometry, mode, assignment))
        current, rows = case['initial'], []
        for h, saved in enumerate(case['rows'], 1):
            guard()
            sym.require(saved['input_sha256'] == sym.digest(sym.wire(current)), 'worker chain')
            sym.require(saved['filesystem_open_probe_denied'] and not saved['forbidden_imports'], 'worker isolation')
            previous = sym.decode(bytes.fromhex(current['state']))
            successor = saved['context']
            g = sym.decode(bytes.fromhex(successor['state']))
            sym.require(successor['geometry'] == list(geometry) and g.blocks == seed.blocks, 'geometry/constraints retained')
            sym.require(saved['output_sha256'] == sym.digest(sym.wire(successor)), 'output identity')
            for prefix, state, decoded in (('input', current, previous), ('output', successor, g)):
                payload = bytes.fromhex(state['state'])
                sym.require(saved[prefix+'_payload_sha256'] == sym.digest(payload), 'payload identity')
                sym.require(saved[prefix+'_state_bytes'] == len(payload) and
                            saved[prefix+'_envelope_bytes'] == len(sym.wire(state)) and
                            saved[prefix+'_nodes'] == len(decoded.order()), 'complete state costs')
            sym.require(saved['summary'] == json.loads(sym.wire(asdict(g.summaries[g.root]))), 'structural summary')
            sym.require(saved['constraint_blocks'] == len(g.blocks) and
                        saved['logical_variables'] == sum(n for n, _ in g.blocks), 'constraint cost accounting')
            for k, assignment in enumerate(omega):
                guard()
                reference = exact_update(references[k], guard)
                known = exact.decode(bytes.fromhex(reference['context']['state']), sym.MAX_BYTES)
                predicted = instantiate(g, assignment)
                actual, expected = runs(predicted, predicted.root), runs(known, known.root)
                sym.require(actual == expected, 'pointwise complete compressed output')
                sym.require(saved['blocks'] == reference['blocks'] and saved['schedule'] == reference['schedule'], 'full compressed dispatch')
                if main:
                    a = assignment[0][0]
                    b = a if mode == 'copied' else assignment[1][0] if mode == 'independent' else assignment[0][1]
                    blocks, schedule = analytic_trace(h)
                    sym.require(actual == analytic(h, a, b), 'principal complete closed form')
                    analytic_checks += 1
                else:
                    texts[k], blocks, schedule = literal_h(texts[k], geometry)
                    sym.require(actual == literal_runs(texts[k]), 'full literal output')
                    literals += 1
                sym.require(saved['blocks'] == blocks and saved['schedule'] == schedule, 'complete analytic/literal dispatch')
                outputs[h-1].append(actual)
                assignment_reports.append(dict(h=h, assignment=assignment, full_output_runs=actual))
                references[k] = reference['context']
                comparisons += 1
            marginals = union_runs(outputs[h-1])
            sym.require(symbolic_runs(g) == marginals, 'full marginal union')
            if main:
                sym.require(g.summaries[g.root].chars == (7499560184 if h == 1 else 7499550181), 'principal length')
                sym.require(g.summaries[g.root].bits == (7499560122 if h == 1 else 7499550121), 'principal bit length')
            for row in saved['schedule']:
                positive += row[5] > 0
                short += row[3] > row[0] and row[7]-row[6]+row[5] <= geometry[2] and row[5] == 0
            rows.append(dict(h=h, full_marginal_runs=marginals, output_chars=g.summaries[g.root].chars,
                             output_bits=g.summaries[g.root].bits, blocks=len(saved['blocks']), chunks=len(saved['schedule']),
                             state_bytes=saved['output_state_bytes'], envelope_bytes=saved['output_envelope_bytes'],
                             nodes=saved['output_nodes'], pointwise_checks=len(omega)))
            current = successor
        target = sorted({int(word[-1][0]) for word in outputs[1]}) if main else None
        if main:
            sym.require(target == ([0] if mode == 'paired' else [0, 1]), 'main target class')
        reports.append(dict(name=case['name'], mode=mode, geometry=geometry, compatible_assignments=len(omega),
                            initial_state_bytes=len(bytes.fromhex(case['initial']['state'])),
                            initial_envelope_bytes=len(sym.wire(case['initial'])),
                            initial_nodes=len(seed.order()), blocks=seed.blocks,
                            rows=rows, target_after_h2=target, pointwise_outputs=assignment_reports))
    sym.require(reports[0]['rows'][0]['full_marginal_runs'] == reports[1]['rows'][0]['full_marginal_runs'] ==
                reports[2]['rows'][0]['full_marginal_runs'], 'same first-pass main marginals')
    sym.require(comparisons == 48 and literals == 32 and analytic_checks == 16 and positive > 0 and short > 0, 'fixed coverage')
    return dict(status='verified', cases=reports, pointwise_comparisons=comparisons, literal_comparisons=literals,
                analytic_comparisons=analytic_checks, positive_trim_chunks=positive,
                noninitial_short_chunks_without_trim=short, historical_payload_reads=0,
                historical_utility='not-evaluated', same_information_interval_benchmark=False)
