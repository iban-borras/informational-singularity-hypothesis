"""B2 source-only allocation and disconnected panel workers."""
from bisect import bisect_right
from collections import deque
from dataclasses import asdict
import hashlib
import os
import time
from pathlib import Path

import psutil

from . import operation_state as op
from . import operation_state_graph as graph
from .organisation_prediction import decode_state
from .runtime import Budget, atomic, digest, read, sha


GEOMETRY = (30_000_000_000, 500_000_000, 10_000)
BUDGETS = (16_384, 65_536, 262_144)
CELL_BITS = 1 << 20


def active_seconds():
    """Windows monotonic includes suspend; this system clock excludes it."""
    if os.name != 'nt':
        return time.monotonic()
    import ctypes
    ticks = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value / 10_000_000


class ActiveBudget(Budget):
    def __init__(self, *args, clock=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.clock = clock or active_seconds
        self.started = self.clock()
        self.phase_starts = {}

    @property
    def elapsed(self):
        return self.previous + self.clock() - self.started

    def sample(self):
        parent = psutil.Process()
        rss = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self.peak = max(self.peak, rss)
        if rss > self.rss_limit:
            raise RuntimeError(f'RAM ceiling reached: {rss/2**30:.3f} GiB > '
                               f'{self.rss_limit/2**30:.3f} GiB; keep checkpoints')
        if self.elapsed > self.seconds:
            raise RuntimeError(f'Active-time ceiling reached: {self.elapsed:.1f}s > '
                               f'{self.seconds:.1f}s; suspend/hibernation excluded; keep checkpoints')
        return rss

    def show(self, phase, done, total, active, phase_start, force=False):
        start = self.phase_starts.setdefault((phase, phase_start), self.clock())
        adjusted_start = time.monotonic() - (self.clock() - start)
        return super().show(phase, done, total, active, adjusted_start, force)


def node_summary(node):
    return op.Summary(**{name: getattr(node, name) for name in op.Summary.__dataclass_fields__})


def compact(s):
    if not s.chars:
        return graph.EMPTY, None
    if s.chars == s.bits:
        return graph.RUN, (s.bits, s.ones)
    if s.chars == 1:
        return (graph.OPEN if s.first == '(' else graph.CLOSE), None
    return graph.OPAQUE, s


def allocate(source, root, budget, guard=lambda: None):
    """BFS of source IDs only: no queries, selectors or answer table arguments."""
    retained = {root: compact(node_summary(source.nodes[root]))}
    size = graph.HEADER.size + graph.SIZES[retained[root][0]]
    if size > budget:
        raise ValueError('Budget cannot hold root record')
    queue, seen, trace = deque([root]), {root}, []
    while queue:
        i = queue.popleft()
        if len(trace) % 256 == 0:
            guard()
        node = source.nodes[i]
        tag, _ = retained[i]
        if node.chars <= 1 or (node.bits == node.chars and node.ones in (0, node.bits)):
            continue
        children = (node.left, node.right)
        additions = {c: compact(node_summary(source.nodes[c])) for c in children if c not in retained}
        proposed = size-graph.SIZES[tag]+graph.SIZES[graph.CONCAT]
        proposed += sum(graph.SIZES[value[0]] for value in additions.values())
        accepted = proposed <= budget
        trace.append(dict(source_node=i, accepted=accepted, proposed_bytes=proposed))
        if not accepted:
            continue
        retained[i] = graph.CONCAT, children
        retained.update(additions)
        size = proposed
        for child in children:
            if child not in seen:
                queue.append(child)
                seen.add(child)
    g, mapped, stack = graph.Graph(), {}, [(root, False)]
    while stack:
        i, returning = stack.pop()
        if i in mapped:
            continue
        tag, data = retained[i]
        if tag == graph.CONCAT and not returning:
            stack.extend(((i, True), (data[1], False), (data[0], False)))
            continue
        mapped[i] = g.add(tag, tuple(mapped[c] for c in data) if tag == graph.CONCAT else data)
    g.root = mapped[root]
    payload = g.encode(budget)
    if len(payload) != size or g.summaries[g.root] != node_summary(source.nodes[root]):
        raise AssertionError('Allocation accounting or source summary changed')
    return payload, trace


def checkpoint(path, identity, value=None):
    path = Path(path)
    if value is None:
        if not path.exists():
            return None
        saved = read(path)
        if saved['identity'] != identity or saved['digest'] != digest(saved['payload']):
            raise ValueError(f'Checkpoint identity/content changed: {path}')
        return saved['payload']
    if path.exists():
        if checkpoint(path, identity) != value:
            raise ValueError(f'Cannot replace a completed checkpoint: {path}')
    else:
        atomic(path, dict(identity=identity, digest=digest(value), payload=value))
    return value


def byte_sha(payload):
    return hashlib.sha256(payload).hexdigest().upper()


def encode_worker(task):
    # Import exact machinery ONLY in this short-lived encoder/reference process.
    from hsi_v2_b_organisation_prediction import source_b23
    run = Path(task['run'])
    clock = ActiveBudget(run, seconds=task['seconds'], rss_limit=task['rss'])
    missing = [b for b in BUDGETS if checkpoint(run/f'encode_{b}.json', task['identity']) is None]
    if not missing:
        return 'encoding-reused'
    started = active_seconds()
    source, root = source_b23()
    s = node_summary(source.nodes[root])
    if (s.bits, s.ones) != tuple(task['source_counts']):
        raise ValueError('Compact B23 differs from certified source counts')
    construction = active_seconds()-started
    for budget in missing:
        begin = active_seconds()
        payload, trace = allocate(source, root, budget, clock.sample)
        info = graph.inventory(graph.decode(payload, budget), budget)
        info.update(model='G', sha256=byte_sha(payload),
                    build_seconds=active_seconds()-begin, source_build_seconds=construction,
                    source_allocated_nodes=len(source.nodes), sampled_rss_bytes=clock.sample())
        atomic(run/f'states/G_{budget}.bin', payload)
        atomic(run/f'allocation_{budget}.json', trace)
        info['trace_sha256'] = sha(run/f'allocation_{budget}.json')
        checkpoint(run/f'encode_{budget}.json', task['identity'], info)
        print(f'[encode] G {budget//1024} KiB: {info["actual_bytes"]:,} bytes; '
              f'{info["reachable_nodes"]:,} nodes; {info["representation"]}', flush=True)
    return 'encoding-completed'


def density_count(length, segments, ends, start, stop):
    if not 0 <= start <= stop <= length:
        raise ValueError('Density query outside support')
    lower = upper = 0
    cursor = start
    while cursor < stop:
        a, b, ones = segments[bisect_right(ends, cursor)]
        end = min(b, stop)
        lo, hi = graph.weighted_bounds(b-a, ones, ones, [(cursor-a, end-a, 1)])
        lower += lo
        upper += hi
        cursor = end
    return lower, upper


def query_worker(task):
    run, model, budget = Path(task['run']), task['model'], task['budget']
    clock = ActiveBudget(run, seconds=task['seconds'], rss_limit=task['rss'])
    path = Path(task['state'])
    if sha(path) != task['state_sha256']:
        raise ValueError('Query state identity changed')
    payload = path.read_bytes()
    if model == 'G':
        g = graph.decode(payload, budget)
        def count(a, b):
            return g.count([(a, b, 1)])
    else:
        length, segments = decode_state(payload)
        ends = [row[1] for row in segments]
        def count(a, b):
            return density_count(length, segments, ends, a, b)
    rows = []
    for batch in range(0, len(task['supports']), 256):
        saved_path = run/f'queries/{model}_{budget}_{batch:05d}.json'
        saved = checkpoint(saved_path, task['identity'])
        if saved is None:
            saved = []
            for cell, start, stop in task['supports'][batch:batch+256]:
                clock.sample()
                lo, hi = count(start, stop)
                saved.append(dict(model=model, budget_bytes=budget, source_cell=cell,
                                  start_bit=start, stop_bit=stop, lower_ones=lo, upper_ones=hi,
                                  midpoint=(lo+hi)/2,
                                  bound_kind='point-identified' if lo == hi else 'outer-enclosure',
                                  unresolved_reason='' if lo == hi else 'retained-count-ambiguity'))
            checkpoint(saved_path, task['identity'], saved)
        rows.extend(saved)
    return dict(model=model, budget_bytes=budget, rows=rows)


def operator_worker(task):
    run, budget, operator = Path(task['run']), task['budget'], task['operator']
    control = task['control']
    clock = ActiveBudget(run, seconds=task['seconds'], rss_limit=task['rss'])
    initial = Path(task['state'])
    if sha(initial) != task['state_sha256']:
        raise ValueError('Operator input state changed')
    payload, rows, stopped = initial.read_bytes(), [], False
    for step in range(1, 5):
        stem = f'operators/{budget}_{operator}_{control}_{step}'
        saved = checkpoint(run/(stem+'.json'), task['identity'])
        if saved is not None:
            if saved['status'] == 'exact-state-update':
                payload = (run/(stem+'.bin')).read_bytes()
                if byte_sha(payload) != saved['output_sha256']:
                    raise ValueError('Operator checkpoint bytes changed')
            else:
                stopped = True
            rows.append(saved)
            continue
        row = dict(model='G-annotations-hidden' if control else 'G', budget_bytes=budget,
                   operator=operator, step=step, input_sha256=byte_sha(payload))
        if stopped:
            row.update(status='not-attempted-after-stop', reason='earlier-step-unresolved')
        else:
            clock.sample()
            out, reason = graph.advance(payload, budget, operator, GEOMETRY,
                                        annotations=not control, guard=clock.sample)
            if out is None:
                row.update(status='budget-exceeded' if reason == 'output-byte-budget-exceeded'
                           else 'support-unresolved', reason=reason)
                stopped = True
            else:
                payload = out
                g = graph.decode(payload, budget)
                row.update(status='exact-state-update', reason='', actual_bytes=len(payload),
                           output_sha256=byte_sha(payload), summary=asdict(g.summaries[g.root]),
                           correlation_relaxation=False)
                atomic(run/(stem+'.bin'), payload)
        checkpoint(run/(stem+'.json'), task['identity'], row)
        rows.append(row)
    return rows


def reference_worker(task):
    from hsi_v2_b_organisation_prediction import source_b23
    from .historical_rope import legacy_hybrid_pass
    run = Path(task['run'])
    clock = ActiveBudget(run, seconds=task['seconds'], rss_limit=task['rss'])
    needed = {name: max([r['step'] for r in task['rows']
                        if r['operator'] == name and r['status'] == 'exact-state-update'] or [0])
              for name in ('P', 'H')}
    if not any(needed.values()):
        return dict(status='complete', source_builds=0, rows=[], reason='no-exact-claims-to-check')
    started = active_seconds()
    source, root = source_b23()
    if (source.nodes[root].bits, source.nodes[root].ones) != tuple(task['source_counts']):
        raise ValueError('Reference source identity differs')
    rows = []
    for operator, steps in needed.items():
        current = root
        for step in range(1, steps+1):
            clock.sample()
            if operator == 'P':
                current, _ = source.prune(current)
            else:
                current, _, _ = legacy_hybrid_pass(source, current, *GEOMETRY)
            row = dict(operator=operator, step=step, summary=asdict(node_summary(source.nodes[current])))
            checkpoint(run/f'reference/{operator}_{step}.json', task['identity'], row)
            rows.append(row)
    return dict(status='complete', source_builds=1, rows=rows,
                elapsed_seconds=active_seconds()-started, sampled_rss_bytes=clock.sample())
