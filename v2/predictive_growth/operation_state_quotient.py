"""B4 shared run-count quotient and its paired lossless control. No source builder."""
from dataclasses import asdict
import heapq
from pathlib import Path
import time

from . import operation_state_adapter as adapter
from . import operation_state_cost as cost
from . import operation_state_graph as graph
from .runtime import atomic, digest, sha


MODELS = ('E', 'QG')
HORIZON = 4
AVAILABLE = 'state-available'
UNRESOLVED = 'support-unresolved'
LIMITED = 'codec-limit-exceeded'
SKIPPED = 'not-attempted-after-stop'


def normalize(g, model, guard=lambda: None):
    if model not in MODELS:
        raise ValueError('Unknown quotient model')
    out, mapped, literals = graph.Graph(), {}, {(graph.EMPTY, None): 0}
    for index, i in enumerate(g.order()):
        if index % 1024 == 0:
            guard()
        tag, data = g.nodes[i]
        s = g.summaries[i]
        if tag == graph.OPAQUE:
            raise ValueError('Quotient requires an explicit parenthesis skeleton')
        binary = s.chars == s.bits and s.bits > 0
        mixed = binary and 0 < s.ones < s.bits
        if model == 'E' and tag == graph.RUN and mixed:
            raise ValueError('Lossless control cannot recover a mixed RUN')
        if binary and (model == 'QG' or not mixed):
            tag, data = graph.RUN, (s.bits, s.ones)
        if tag == graph.CONCAT:
            mapped[i] = out.cat(*(mapped[c] for c in data))
        elif tag == graph.RUN and mixed:
            # Equal counts are not equality of words. Memoization is by input ID.
            mapped[i] = out.add(tag, data)
        else:
            key = tag, data
            if key not in literals:
                literals[key] = out.add(tag, data)
            mapped[i] = literals[key]
    out.root = mapped[g.root]
    if out.summaries[out.root] != g.summaries[g.root]:
        raise AssertionError('Normalization changed the root summary')
    guard()
    return out


def measure(payload, model, ceiling):
    g = graph.decode(payload, ceiling)
    if model not in MODELS or any(g.nodes[i][0] == graph.OPAQUE for i in g.order()):
        raise ValueError('Invalid quotient state')
    mixed = [i for i in g.order() if g.nodes[i][0] == graph.RUN
             and 0 < g.summaries[i].ones < g.summaries[i].bits]
    if model == 'E' and mixed:
        raise ValueError('Lossless control contains mixed RUNs')
    witness = None
    if mixed:
        i = mixed[0]
        n, u = g.nodes[i][1]
        witness = dict(record_id=i, record_id_domain='decoded-arena-including-dummy-empty',
            bits=n, ones=u, assignments=[[[0, n-u], [1, u]], [[1, u], [0, n-u]]],
            copies='same-record-same-assignment', other_variables='outer-relaxation')
    inventory = graph.inventory(g, ceiling)
    inventory['tag_counts'] = {str(tag): number for tag, number in inventory['tag_counts'].items()}
    return dict(actual_bytes=len(payload), inventory=inventory,
        summary=asdict(g.summaries[g.root]), mixed_run_count=len(mixed),
        information_loss_certified=bool(mixed), ambiguity_witness=witness)


def advance(payload, model, operator, ceiling, geometry, guard=lambda: None):
    if model not in MODELS or operator not in ('P', 'H'):
        raise ValueError('Unknown model or operation')
    measure(payload, model, ceiling)
    g = cost.ProbeGraph(graph.decode(payload, ceiling), guard)
    try:
        guard()
        g.root = g.prune(g.root) if operator == 'P' else g.hybrid(g.root, *geometry, guard=guard)
        out = normalize(g, model, guard)
        size = cost.code_size(out)
        if size > ceiling:
            return None, LIMITED, dict(required_bytes=size, codec_ceiling_bytes=ceiling)
        return out.encode(ceiling), '', dict(required_bytes=size)
    except graph.Unresolved as exc:
        if model == 'E' or operator == 'P':
            raise ValueError(f'Unexpected information stop in {model}/{operator}: {exc}') from exc
        return None, UNRESOLVED, dict(g.failure or {}, reason=str(exc))


def count(g, intervals):
    """Sparse topological traversal; use the unchanged weighted-extrema kernel."""
    intervals = list(intervals)
    graph.weighted_bounds(g.summaries[g.root].bits, 0, 0, intervals)
    pending, queue = {g.root: list(intervals)}, [-g.root]
    lower = upper = 0
    while queue:
        i = -heapq.heappop(queue)
        selected = pending.pop(i)
        s, (tag, data) = g.summaries[i], g.nodes[i]
        if tag != graph.CONCAT:
            lo, hi = graph.weighted_bounds(s.bits, s.ones, s.ones, selected)
            lower += lo
            upper += hi
            continue
        a, b = data
        cut = g.summaries[a].bits
        for start, stop, weight in graph.coalesce(s.bits, selected):
            if start == 0 and stop == s.bits:
                lower += weight*s.ones
                upper += weight*s.ones
                continue
            for child, x, y in ((a, start, min(stop, cut)),
                                (b, max(start, cut)-cut, stop-cut)):
                if x < 0 or x >= y:
                    continue
                if child not in pending:
                    pending[child] = []
                    heapq.heappush(queue, -child)
                pending[child].append((x, y, weight))
    return lower, upper


def state_path(run, row):
    path = (Path(run)/row['state_file']).resolve()
    if not path.is_relative_to(Path(run).resolve()) or sha(path) != row['state_sha256']:
        raise ValueError('Quotient state identity changed')
    return path


def check_row(run, row, model, operator, step, previous, ceiling):
    if (row['model'], row['operator'], row['step'], row['input_sha256']) != (
            model, operator, step, previous):
        raise ValueError('Quotient checkpoint chain differs')
    if row['status'] == AVAILABLE:
        measured = measure(state_path(run, row).read_bytes(), model, ceiling)
        if digest(measured) != digest({k: row[k] for k in measured}):
            raise ValueError('Quotient checkpoint accounting changed')
    elif row['status'] not in (UNRESOLVED, LIMITED) or any(row[k] is not None for k in (
            'state_file', 'state_sha256', 'actual_bytes', 'summary', 'inventory',
            'mixed_run_count', 'information_loss_certified', 'ambiguity_witness')):
        raise ValueError('Invalid quotient stop record')
    elif row['status'] == LIMITED and row['detail'].get('required_bytes', 0) <= ceiling:
        raise ValueError('Invalid codec stop')
    elif row['status'] == UNRESOLVED and (model != 'QG' or operator != 'H'):
        raise ValueError('Unexpected information stop')


def path_worker(task):
    run, model, operator = Path(task['run']), task['model'], task['operator']
    folder = run/'paths'/f'{model}_{operator}'
    folder.mkdir(parents=True, exist_ok=True)
    clock = adapter.ActiveBudget(folder, seconds=task['seconds'], rss_limit=task['rss'])
    rows, previous, stop = [], None, None
    for step in range(1, HORIZON+1):
        clock.sample()
        empty = dict(state_file=None, state_sha256=None, actual_bytes=None, summary=None,
            inventory=None, mixed_run_count=None, information_loss_certified=None,
            ambiguity_witness=None)
        if stop:
            rows.append(dict(empty, model=model, operator=operator, step=step,
                status=SKIPPED, input_sha256=None, detail=dict(previous_stop=stop),
                elapsed_seconds=0, peak_rss_bytes=0))
            continue
        seed = previous if previous else task['initial']
        input_sha = seed['state_sha256']
        checkpoint = folder/f'step_{step}.json'
        row = adapter.checkpoint(checkpoint, task['identity'])
        if row is None:
            started = adapter.active_seconds()
            print(f'[{model}/{operator} {step}/{HORIZON}] previous state '
                  f'{seed["actual_bytes"]:,} bytes; no source refresh', flush=True)
            payload, status, detail = advance(state_path(run, seed).read_bytes(), model,
                operator, task['ceiling'], task['geometry'], clock.sample)
            row = dict(empty, model=model, operator=operator, step=step,
                status=AVAILABLE if payload is not None else status, input_sha256=input_sha,
                detail=detail, elapsed_seconds=adapter.active_seconds()-started,
                peak_rss_bytes=clock.peak)
            if payload is not None:
                name = f'paths/{model}_{operator}/state_{step}.bin'
                atomic(run/name, payload)
                row.update(measure(payload, model, task['ceiling']),
                           state_file=name, state_sha256=sha(run/name))
            adapter.checkpoint(checkpoint, task['identity'], row)
        check_row(run, row, model, operator, step, input_sha, task['ceiling'])
        rows.append(row)
        previous = row
        stop = row['status'] if row['status'] != AVAILABLE else None
        print(f'[{model}/{operator} {step}/{HORIZON}] {row["status"]} | '
              f'{row["actual_bytes"] if row["actual_bytes"] is not None else "-"} bytes | '
              f'{row["elapsed_seconds"]:.1f}s', flush=True)
    atomic(folder/'progress.json', dict(status='completed', model=model, operator=operator,
        slots=len(rows), stopped_capability=stop, elapsed_seconds=clock.elapsed,
        peak_rss_bytes=clock.peak))
    return rows


def query_worker(task):
    run, model = Path(task['run']), task['model']
    folder = run/'queries'/model
    folder.mkdir(parents=True, exist_ok=True)
    clock = adapter.ActiveBudget(folder, seconds=task['seconds'], rss_limit=task['rss'])
    state = task['initial']
    path = state_path(run, state)
    checkpoint = folder/'panel.json'
    result = adapter.checkpoint(checkpoint, task['identity'])
    if result is not None:
        if result['model'] != model or result['state_sha256'] != state['state_sha256']:
            raise ValueError('Query checkpoint input differs')
        return result
    g = graph.decode(path.read_bytes(), task['ceiling'])
    exact = cost.ExactCounts(g) if model == 'E' else None
    rows, started = [], time.monotonic()
    for index, (i, a, b) in enumerate(task['supports']):
        if index % 256 == 0:
            clock.show(f'{model} source-cell counts', index, len(task['supports']), 1, started)
        lo, hi = exact.count(a, b) if exact else count(g, [(a, b, 1)])
        rows.append(dict(model=model, query_id=i, start=a, stop=b, support_bits=b-a,
            lower_ones=lo, upper_ones=hi, normalized_width=(hi-lo)/(b-a),
            point_identified=lo == hi))
    clock.show(f'{model} source-cell counts', len(rows), len(rows), 0, started, True)
    result = dict(model=model, state_sha256=state['state_sha256'], rows=rows,
                  elapsed_seconds=clock.elapsed, peak_rss_bytes=clock.peak)
    adapter.checkpoint(checkpoint, task['identity'], result)
    return result


def validate_paths(run, rows, initial, ceiling):
    expected = {(m, op, h) for m in MODELS for op in ('P', 'H') for h in range(1, HORIZON+1)}
    if len(rows) != len(expected) or {(r['model'], r['operator'], r['step']) for r in rows} != expected:
        raise ValueError('Incomplete or duplicate quotient trajectory')
    for model in MODELS:
        for operator in ('P', 'H'):
            previous, stop = initial[model]['state_sha256'], None
            for r in sorted((r for r in rows if (r['model'], r['operator']) == (model, operator)),
                            key=lambda r: r['step']):
                if stop:
                    if (r['status'], r['input_sha256'], r['state_file'], r['summary'],
                            r['actual_bytes'], r['detail']) != (SKIPPED, None, None, None,
                            None, dict(previous_stop=stop)):
                        raise ValueError('Invalid skipped quotient horizon')
                    continue
                check_row(run, r, model, operator, r['step'], previous, ceiling)
                previous = r['state_sha256']
                stop = r['status'] if r['status'] != AVAILABLE else None
