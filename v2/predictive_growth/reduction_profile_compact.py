"""B6aw: exact reachable-DAG collection between unchanged global P passes."""
from array import array
import hashlib
import struct
import time

from .first_divergence import Engine
from .historical_bridge_certificate import require
from . import operation_state_graph as graph
from .reduction_profile import coefficients


def record_hash(h, tag, data):
    h.update(bytes((tag,)))
    if tag == graph.RUN:
        h.update(struct.pack('<QQ', *data))
    elif tag == graph.CONCAT:
        h.update(struct.pack('<II', *data))


def collect(g, root, guard=lambda: None):
    """Stable in-place relabeling; keep ordered edges, leaves and sharing exactly."""
    guard()
    start = time.monotonic()
    n = len(g.nodes)
    require(n == len(g.summaries) and 0 <= root < n and g.nodes[0] == (graph.EMPTY, None),
            'Valid arena and permanent empty sentinel')
    summary = g.summaries[root]
    # No cache may retain IDs from before collection, including construction cats.
    caches = ('cats', 'orders', 'slices', 'pruned', 'depths')
    cache_entries = {k: len(getattr(g, k)) for k in caches}
    for k in caches:
        getattr(g, k).clear()
    live = bytearray(n)
    live[root] = live[0] = 1
    for i in range(root, -1, -1):
        if i % 16384 == 0:
            guard()
        if not live[i]:
            continue
        tag, data = g.nodes[i]
        require(tag in (graph.EMPTY, graph.OPEN, graph.CLOSE, graph.RUN, graph.CONCAT), 'Lossless reachable node')
        if tag == graph.CONCAT:
            require(len(data) == 2 and all(type(c) is int and 0 <= c < i for c in data), 'Backward ordered DAG edges')
            live[data[0]] = live[data[1]] = 1
        elif tag == graph.RUN:
            require(data[0] > 0 and data[1] in (0, data[0]), 'Homogeneous reachable run')
    missing = 2**32-1
    mapping = array('I', [missing])*n
    require(mapping.itemsize == 4, '32-bit relabeling storage')
    expected = hashlib.sha256()
    kept = edges = 0
    for old in range(root+1):
        if old % 16384 == 0:
            guard()
        if not live[old]:
            continue
        tag, data = g.nodes[old]
        saved_summary = g.summaries[old]
        if tag == graph.CONCAT:
            data = tuple(mapping[c] for c in data)
            require(all(c < kept for c in data), 'Every retained child already mapped')
            edges += 2
        require(kept <= old, 'Stable in-place movement cannot overwrite unread nodes')
        mapping[old] = kept
        record_hash(expected, tag, data)
        g.nodes[kept] = (tag, data)
        g.summaries[kept] = saved_summary
        kept += 1
    following = mapping[root]
    del mapping, live
    del g.nodes[kept:]
    del g.summaries[kept:]
    g.root = following
    actual = hashlib.sha256()
    for i, (tag, data) in enumerate(g.nodes):
        if i % 16384 == 0:
            guard()
        record_hash(actual, tag, data)
        if tag == graph.CONCAT:
            require(all(c < i for c in data), 'Collected DAG remains topological')
            g.cats[data] = i
    require(expected.digest() == actual.digest() and g.summaries[following] == summary,
            'All retained records/ordered edges and full root summary preserved')
    guard()
    return following, dict(method='stable-reachable-DAG-relabeling', nodes_before=n, nodes_after=kept,
        nodes_removed=n-kept, checked_nodes=kept, checked_edges=edges, old_root=root, new_root=following,
        relabeled_record_sha256=actual.hexdigest().upper(), cleared_cache_entries=cache_entries,
        full_summary_preserved=True, seconds=time.monotonic()-start)


class CompactEngine(Engine):
    def __init__(self, store, guard=lambda: None, raw_notify=lambda row: None, compact_notify=lambda row: None):
        super().__init__(store)
        self.guard, self.raw_notify, self.compact_notify = guard, raw_notify, compact_notify
        self.calls, self.last = 0, None

    def prune(self, root):
        self.calls += 1
        before = self.counts(root)
        nodes_before = len(self.store.nodes)
        start = time.monotonic()
        result = super().prune(root)
        raw_seconds = time.monotonic()-start
        after = self.counts(result)
        row = dict(rank=self.calls, before=before, after=after, **coefficients(before, after))
        allocated = len(self.store.nodes)-nodes_before
        self.raw_notify(dict(profile=row, raw_prune_seconds=raw_seconds, allocated_nodes=allocated,
                             nodes_before=nodes_before, nodes_after_prune=len(self.store.nodes)))
        receipt = None
        if row['L']:
            result, receipt = collect(self.store, result, self.guard)
            self.compact_notify(dict(rank=self.calls, **receipt))
        self.last = dict(raw_prune_seconds=raw_seconds, allocated_nodes=allocated, collection=receipt)
        return result
