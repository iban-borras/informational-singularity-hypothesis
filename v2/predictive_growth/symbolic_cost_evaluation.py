"""B6z separate exact-expression formulas and complete small literal classes."""
from . import symbolic_context as sym
from .symbolic_cost import CASES, selected, initial, measure, atomic_runs, append
from .symbolic_context_evaluation import assignments, instantiate
from .compressed_context_evaluation import literal_h, literal_runs, runs


def terminal(case):
    if case['kind'] == 'known':
        return str(case['value'])
    ids = selected(case)
    if len(ids) > case['n']//2:
        return '0'
    # Independent construction from sorted IDs, not the predictor's range union.
    ranges = []
    for i in sorted(ids):
        if ranges and ranges[-1][2] == i:
            ranges[-1] = (0, ranges[-1][1], i+1)
        else:
            ranges.append((0, i, i+1))
    return tuple(ranges)


def analytic_word(case, h):
    out = [['1', 1], ['0', 124999999]]
    for j in range(60):
        if j:
            append(out, '0', 124990000)
        for c in '(01':
            append(out, c, 1)
    append(out, '0', 140000)
    if h == 1:
        append(out, '(', 1)
        append(out, '1', 10000)
        if case['kind'] == 'known':
            append(out, str(case['value']), case['q'])
        else:
            for _ in range(case['k']):
                for i in selected(case):
                    append(out, ((0, i, i+1),), 1)
        append(out, ')', 1)
    else:
        append(out, terminal(case), 1)
    return out


def analytic_trace(case, h):
    R, M, O, stride = 30000000000, 500000000, 10000, 499990000
    q, schedule, offset = case['q'], [], 0
    if h == 1:
        for j in range(61):
            start, stop = j*stride, min(j*stride+M, R-3)
            post, drop = (125000003 if j < 60 else 150000), (O if j else 0)
            schedule.append([0, R, R-3, start, stop, drop, offset, offset+post-drop])
            offset += post-drop
        blocks = [dict(input_start=0, read_stop=R, process_stop=R-3, last_local_zero=R-3,
                       full_read=True, output_chars=offset, regex_chunks=61)]
        end = R+M+q-3
        schedule.append([R-3, end, end, R-3, R-3+M, 0, offset, offset+O+2])
        offset += O+2
        schedule.append([R-3, end, end, R-3+stride, end, O, offset, offset+q])
        blocks.append(dict(input_start=R-3, read_stop=end, process_stop=end, last_local_zero=None,
                           full_read=False, output_chars=O+q+2, regex_chunks=2))
    else:
        n = 7499550180+O+q+2
        for j in range(15):
            start, stop = j*stride, min(j*stride+M, n)
            post = stop-start-(O+q+1 if j == 14 else 0)
            drop = O if j else 0
            schedule.append([0, n, n, start, stop, drop, offset, offset+post-drop])
            offset += post-drop
        blocks = [dict(input_start=0, read_stop=n, process_stop=n, last_local_zero=None,
                       full_read=False, output_chars=offset, regex_chunks=15)]
    return blocks, schedule


def literal_initial(case, assignment):
    R, M, O = case['geometry']
    sym.require(R+M+case['q']-3 <= 8192, 'literal input ceiling')
    content = str(case['value'])*case['q'] if case['kind'] == 'known' else (
        ''.join(str(assignment[0][i]) for i in selected(case))*case['k'])
    return '1'+'(01)'*(R//4-1)+'(('+'1'*(M-O-3)+')'+'1'*(O-1)+content+')'


def evaluate(predictions, guard=lambda: None, progress=lambda done: None):
    sym.require([p['case'] for p in predictions] == CASES, 'fixed case selection')
    reports, analytical, literals, done = [], 0, 0, 0
    for pred, case in zip(predictions, CASES):
        guard()
        context = pred['initial']
        sym.require(context == initial(case) and len(pred['rows']) == 2, 'initial case/horizon identity')
        seed = sym.decode(bytes.fromhex(context['state']))
        metrics = [measure(context)]
        sym.require(metrics[0] == pred['initial_metrics'], 'initial accounting')
        if case['scale'] == 'small':
            omega = list(assignments(seed.blocks))
            sym.require(len(omega) <= 70, 'small class ceiling')
            texts = [literal_initial(case, a) for a in omega]
        rows = []
        for h, saved in enumerate(pred['rows'], 1):
            guard()
            result = saved['result']
            sym.require(result['input_sha256'] == sym.digest(sym.wire(context)), 'input chain')
            sym.require(result['filesystem_open_probe_denied'] and not result['forbidden_imports'], 'worker isolation')
            following = result['context']
            sym.require(following['geometry'] == case['geometry'] and
                        result['output_sha256'] == sym.digest(sym.wire(following)), 'successor identity')
            g = sym.decode(bytes.fromhex(following['state']))
            sym.require(g.blocks == seed.blocks, 'constraints retained')
            got = atomic_runs(g)
            metric = measure(following)
            sym.require(metric == saved['metrics'], 'saved output accounting')
            for prefix, current, m in (('input', context, metrics[-1]), ('output', following, metric)):
                sym.require(result[prefix+'_state_bytes'] == m['state_bytes'] and
                            result[prefix+'_envelope_bytes'] == m['envelope_bytes'] and
                            result[prefix+'_nodes'] == m['nodes'], 'worker byte/node accounting')
                sym.require(result[prefix+'_payload_sha256'] == sym.digest(bytes.fromhex(current['state'])), 'payload identity')
            sym.require(result['summary']['chars'] == metric['represented_chars'] and
                        result['summary']['bits'] == metric['represented_bits'], 'structural counts')
            if case['scale'] == 'main':
                expected = analytic_word(case, h)
                blocks, schedule = analytic_trace(case, h)
                sym.require(got == expected, 'entire principal symbolic word')
                sym.require(result['blocks'] == blocks and result['schedule'] == schedule, 'entire principal dispatch')
                analytical += 1
                if case['kind'] == 'uncertain' and case['order'] != 'full':
                    sym.require(metric['active_variables'] == case['n']//2, 'active IDs retained')
                    sym.require(metric['physical_unknown_positions'] == (case['q'] if h == 1 else 1), 'physical uncertainty retained')
                    sym.require(metric['serialized_support_ranges'] ==
                                (case['n']//2 if h == 1 or case['order'] == 'scattered' else 1), 'canonical range counts')
            else:
                for i, assignment in enumerate(omega):
                    guard()
                    texts[i], blocks, schedule = literal_h(texts[i], case['geometry'])
                    known = instantiate(g, assignment)
                    sym.require(runs(known, known.root) == literal_runs(texts[i]), 'whole small pointwise word')
                    sym.require(result['blocks'] == blocks and result['schedule'] == schedule, 'complete small literal trace')
                    literals += 1
            metrics.append(metric)
            rows.append(dict(h=h, full_symbolic_runs=got, metrics=metric,
                             blocks=len(result['blocks']), chunks=len(result['schedule']),
                             temporary_nodes=result['temporary_nodes'], worker_seconds=result['elapsed_seconds']))
            context = following
            done += 1
            progress(done)
        reports.append(dict(case=case, metrics=metrics, rows=rows,
                            terminal_expression=terminal(case) if case['scale'] == 'main' else None))

    # Known controls match physical length q, not the initial information class.
    known = {(r['case']['scale'], r['case']['q'], r['case']['value']):r
             for r in reports if r['case']['kind'] == 'known'}
    contrasts = []
    for report in reports:
        c = report['case']
        if c['kind'] != 'uncertain':
            continue
        controls = [known[c['scale'], c['q'], bit] for bit in (0, 1)]
        for h in range(3):
            m = report['metrics'][h]
            for control in controls:
                km = control['metrics'][h]
                sym.require((m['represented_chars'], m['represented_bits']) ==
                            (km['represented_chars'], km['represented_bits']), 'matched structural baseline')
            contrasts.append(dict(name=c['name'], horizon=h, q=c['q'],
                                  known_controls=[k['case']['name'] for k in controls],
                                  state_overhead_vs_known=[m['state_bytes']-k['metrics'][h]['state_bytes'] for k in controls],
                                  wire_overhead_vs_known=[m['envelope_bytes']-k['metrics'][h]['envelope_bytes'] for k in controls]))
    orders = []
    for n in (4, 8, 16, 32, 64):
        for k in (1, 2, 4, 8):
            a, b = [next(r for r in reports if r['case']['name'] == f'main-n{n}-k{k}-{order}')
                    for order in ('contiguous', 'scattered')]
            orders.append(dict(n=n, k=k, same_physical_compatible_class=True,
                               scattered_minus_contiguous_bytes=[y['state_bytes']-x['state_bytes']
                                   for x, y in zip(a['metrics'], b['metrics'])]))
    sym.require(done == 144 and analytical == 116 and literals == 620, 'declared coverage')
    return dict(status='verified', cases=reports, matched_known_contrasts=contrasts,
                isomorphic_order_contrasts=orders, transitions=done,
                principal_symbolic_horizons=analytical, small_pointwise_literal_horizons=literals,
                historical_payload_reads=0, historical_utility='not-evaluated',
                claim='bounded codec sensitivity and cost; no asymptotic law or same-information prediction comparison')
