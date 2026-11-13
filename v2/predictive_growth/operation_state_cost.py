"""Unchanged-codec size ladder and source-disconnected operation diagnostics."""
from dataclasses import asdict
from pathlib import Path

from . import operation_state_graph as graph


LADDER = (512*1024, 1 << 20, 2 << 20, 4 << 20, 8 << 20)
CODEC_LIMIT = 16 << 20
TAG_NAMES = ('empty', 'open', 'close', 'run', 'opaque', 'concat')


def exact_graph(source, root, guard=lambda: None):
    """Ordered DAG induction; only homogeneous binary words become RUN leaves."""
    from .operation_state_adapter import node_summary
    out, mapped, stack = graph.Graph(), {}, [(root, False)]
    while stack:
        i, returning = stack.pop()
        if i in mapped:
            continue
        if len(mapped) % 1024 == 0:
            guard()
        n = source.nodes[i]
        if not n.chars:
            tag, data = graph.EMPTY, None
        elif n.chars == n.bits and n.ones in (0, n.bits):
            tag, data = graph.RUN, (n.bits, n.ones)
        elif n.chars == 1:
            tag, data = (graph.OPEN if n.first == '(' else graph.CLOSE), None
        else:
            if not returning:
                stack.extend(((i, True), (n.right, False), (n.left, False)))
                continue
            tag, data = graph.CONCAT, (mapped[n.left], mapped[n.right])
        mapped[i] = out.add(tag, data)
    out.root = mapped[root]
    if out.summaries[out.root] != node_summary(source.nodes[root]):
        raise AssertionError('Exact encoder changed the source summary')
    return out


def code_size(g, root=None):
    return graph.HEADER.size + sum(graph.SIZES[g.nodes[i][0]] for i in g.order(root))


class ExactCounts:
    """Prefix descent over lossless serialized records, not the source builder."""
    def __init__(self, g):
        if any(g.nodes[i][0] == graph.OPAQUE or
               (g.nodes[i][0] == graph.RUN and 0 < g.summaries[i].ones < g.summaries[i].bits)
               for i in g.order()):
            raise ValueError('Exact count shortcut requires a lossless graph')
        self.g = g

    def prefix(self, stop):
        g, root, ones = self.g, self.g.root, 0
        while stop:
            s = g.summaries[root]
            if stop == s.bits:
                return ones+s.ones
            tag, data = g.nodes[root]
            if tag == graph.RUN:
                return ones+(stop if s.ones else 0)
            if tag != graph.CONCAT:
                raise AssertionError('Lossless prefix descended into an invalid leaf')
            left, right = data
            a = g.summaries[left]
            if stop <= a.bits:
                root = left
            else:
                ones += a.ones
                stop -= a.bits
                root = right
        return ones

    def count(self, start, stop):
        if (type(start) is not int or type(stop) is not int or
                not 0 <= start <= stop <= self.g.summaries[self.g.root].bits):
            raise ValueError('Invalid observable-bit interval')
        value = self.prefix(stop)-self.prefix(start)
        return value, value


class ProbeGraph(graph.Graph):
    """Record the first deepest failed call; never supply missing information."""
    def __init__(self, original, guard=lambda: None):
        super().__init__()
        self.nodes, self.summaries = list(original.nodes), list(original.summaries)
        self.root, self.failure, self.guard, self.calls = original.root, None, guard, 0
        self.input_records = len(original.nodes)

    def probe(self, method, root, *args):
        self.calls += 1
        if self.calls % 1024 == 0:
            self.guard()
        try:
            return method(root, *args)
        except graph.Unresolved as exc:
            if self.failure is None:
                tag, _ = self.nodes[root]
                self.failure = dict(reason=str(exc), method=method.__name__,
                    record_id=root, record_kind=TAG_NAMES[tag],
                    record_id_domain='decoded-arena-including-dummy-empty',
                    input_record_index=root-1 if 0 < root < self.input_records else None,
                    summary=asdict(self.summaries[root]),
                    coordinates='local-structural-characters', arguments=list(args),
                    missing_information={'prune': 'ordered interior structure',
                        'sub': 'ordered structural slice',
                        'last_depth': 'interior depth path'}[method.__name__])
            raise

    def prune(self, root):
        return self.probe(super().prune, root)

    def sub(self, root, start, stop):
        return self.probe(super().sub, root, start, stop)

    def last_depth(self, root, target=0):
        return self.probe(super().last_depth, root, target)


def advance_probe(payload, budget, operator, geometry, guard=lambda: None):
    if operator not in ('P', 'H'):
        raise ValueError('Unknown constituent operator')
    g = ProbeGraph(graph.decode(payload, budget), guard)
    out_root = None
    try:
        guard()
        out_root = g.prune(g.root) if operator == 'P' else g.hybrid(g.root, *geometry, guard=guard)
        needed = code_size(g, out_root)
        if needed > CODEC_LIMIT:
            return None, 'output-codec-limit-exceeded', dict(required_bytes=needed, codec_limit=CODEC_LIMIT)
        return g.encode(budget, out_root), '', dict(required_bytes=needed)
    except graph.Unresolved as exc:
        detail = g.failure or dict(required_bytes=code_size(g, out_root), budget_bytes=budget)
        return None, str(exc), detail


def encode_worker(task):
    # Only this terminated encoder process owns the exact historical source.
    from hsi_v2_b_organisation_prediction import source_b23
    from . import operation_state_adapter as adapter
    from .runtime import atomic, sha
    run = Path(task['run'])
    clock = adapter.ActiveBudget(run, seconds=task['seconds'], rss_limit=task['rss'])
    keys = ['G_exact', *(f'G_{b}' for b in LADDER)]
    missing = [key for key in keys if adapter.checkpoint(run/f'encoding/{key}.json', task['identity']) is None]
    if not missing:
        return 'encodings-reused'
    started = adapter.active_seconds()
    source, root = source_b23()
    if (source.nodes[root].bits, source.nodes[root].ones) != tuple(task['source_counts']):
        raise ValueError('Symbolic source differs from certified B23 counts')
    construction = adapter.active_seconds()-started
    for key in missing:
        begin = adapter.active_seconds()
        if key == 'G_exact':
            g = exact_graph(source, root, clock.sample)
            budget = code_size(g)
            if budget > CODEC_LIMIT:
                info = dict(model=key, available=False, measured_bytes=budget,
                            reason='input-codec-limit-exceeded', codec_limit=CODEC_LIMIT)
                adapter.checkpoint(run/f'encoding/{key}.json', task['identity'], info)
                continue
            payload, trace = g.encode(budget), []
        else:
            budget = int(key[2:])
            payload, trace = adapter.allocate(source, root, budget, clock.sample)
            g = graph.decode(payload, budget)
        info = graph.inventory(g, budget)
        if key == 'G_exact' and info['representation'] != 'lossless-by-construction':
            raise AssertionError('Exact encoder left count-only records')
        info.update(model=key, available=True, sha256=adapter.byte_sha(payload),
                    build_seconds=adapter.active_seconds()-begin,
                    source_build_seconds=construction, source_allocated_nodes=len(source.nodes),
                    sampled_rss_bytes=clock.sample(), file=f'states/{key}.bin')
        atomic(run/info['file'], payload)
        if trace:
            name = f'allocation/{key}.json'
            atomic(run/name, trace)
            refused = [t['proposed_bytes'] for t in trace if not t['accepted']]
            info.update(trace_file=name, trace_sha256=sha(run/name),
                        accepted_refinements=sum(t['accepted'] for t in trace),
                        rejected_refinements=len(refused),
                        min_rejected_proposal_bytes=min(refused, default=None),
                        max_accepted_proposal_bytes=max((t['proposed_bytes'] for t in trace if t['accepted']), default=None),
                        max_proposal_bytes=max(t['proposed_bytes'] for t in trace))
        adapter.checkpoint(run/f'encoding/{key}.json', task['identity'], info)
        print(f'[encode] {key}: {len(payload):,} bytes / {budget:,}; '
              f'{info["reachable_nodes"]:,} reachable records; {info["representation"]}', flush=True)
    return 'encodings-completed'


def query_worker(task):
    from . import operation_state_adapter as adapter
    from .runtime import sha
    run, path = Path(task['run']), Path(task['state'])
    clock = adapter.ActiveBudget(run, seconds=task['seconds'], rss_limit=task['rss'])
    if sha(path) != task['state_sha256']:
        raise ValueError('Query state identity changed')
    g = graph.decode(path.read_bytes(), task['budget'])
    exact = ExactCounts(g) if task['lossless'] else None
    rows, measured, reused = [], 0, 0
    started, last = adapter.active_seconds(), adapter.active_seconds()
    for batch in range(0, len(task['supports']), 256):
        saved_path = run/f'queries/{task["model"]}_{batch:05d}.json'
        saved = adapter.checkpoint(saved_path, task['identity'])
        if saved is None:
            saved = []
            for cell, start, stop in task['supports'][batch:batch+256]:
                clock.sample()
                lo, hi = exact.count(start, stop) if exact else g.count([(start, stop, 1)])
                saved.append(dict(model=task['model'], budget_bytes=task['budget'],
                    source_cell=cell, start_bit=start, stop_bit=stop,
                    lower_ones=lo, upper_ones=hi))
            adapter.checkpoint(saved_path, task['identity'], saved)
            measured += len(saved)
        else:
            reused += len(saved)
        rows.extend(saved)
        now = adapter.active_seconds()
        if now-last >= 20 or len(rows) == len(task['supports']):
            elapsed = now-started
            rate = measured/elapsed if elapsed > 0 else 0
            eta = 0 if len(rows) == len(task['supports']) else ((len(task['supports'])-len(rows))/rate) if rate else None
            eta_text = f'{eta/60:.1f} min' if eta is not None else 'unavailable: cached work only'
            print(f'[queries {task["model"]}] {len(rows):,}/{len(task["supports"]):,} source intervals | '
                  f'{rate:.1f} intervals/s | ETA {eta_text} | {reused:,} checkpoint rows reused', flush=True)
            last = now
    return dict(model=task['model'], rows=rows)


def operator_worker(task):
    from . import operation_state_adapter as adapter
    from .runtime import atomic, sha
    run, path = Path(task['run']), Path(task['state'])
    saved_path = run/f'operators/{task["model"]}_{task["operator"]}.json'
    saved = adapter.checkpoint(saved_path, task['identity'])
    if saved is not None:
        if saved['status'] == 'exact-state-update' and sha(run/saved['output_file']) != saved['output_sha256']:
            raise ValueError('Operator checkpoint bytes changed')
        return saved
    clock = adapter.ActiveBudget(run, seconds=task['seconds'], rss_limit=task['rss'])
    if sha(path) != task['state_sha256']:
        raise ValueError('Operator input state changed')
    payload = path.read_bytes()
    started = adapter.active_seconds()
    out, reason, context = advance_probe(payload, task['budget'], task['operator'],
                                        task['geometry'], clock.sample)
    row = dict(model=task['model'], budget_bytes=task['budget'], operator=task['operator'],
               step=1, input_sha256=task['state_sha256'], reason=reason, diagnostic=context,
               elapsed_seconds=adapter.active_seconds()-started, peak_rss_bytes=clock.peak)
    if out is None:
        row['status'] = ('budget-exceeded' if reason == 'output-byte-budget-exceeded' else
                         'codec-limit-exceeded' if reason == 'output-codec-limit-exceeded' else
                         'support-unresolved')
    else:
        g = graph.decode(out, task['budget'])
        row.update(status='exact-state-update', output_sha256=adapter.byte_sha(out),
                   output_file=f'operators/{task["model"]}_{task["operator"]}.bin',
                   actual_bytes=len(out), summary=asdict(g.summaries[g.root]))
        atomic(run/row['output_file'], out)
    adapter.checkpoint(saved_path, task['identity'], row)
    return row
