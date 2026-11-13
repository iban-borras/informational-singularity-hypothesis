"""Bounded exact HSIOPSD2 -> HSISYM01 admission; no H or source construction."""
from collections import Counter
from dataclasses import asdict

from . import operation_state_graph as old
from . import symbolic_context as sym

SOURCE_LIMIT = 16 << 20
COMMON = ('chars', 'bits', 'delta', 'low', 'high', 'head', 'tail', 'first', 'last')
CAP_ERRORS = {'B6y: temporary node ceiling', 'B6y: structural size/height ceiling'}


def equal_summary(source, target):
    return (all(getattr(source, k) == getattr(target, k) for k in COMMON) and
            target.head_value == int(source.head_ones == source.head) and
            target.tail_value == int(source.tail_ones == source.tail))


def preflight(payload, receipt, guard=lambda: None, progress=lambda done, total: None):
    guard()
    sym.require(len(payload) <= SOURCE_LIMIT and len(payload) >= old.HEADER.size, 'B6aa source bytes')
    sym.require(len(payload) == receipt['state_bytes'] and
                sym.digest(payload) == receipt['state_sha256'], 'B6aa receipt identity')
    header = old.HEADER.unpack_from(payload)
    sym.require(header[2] <= 500000, 'B6aa source record ceiling')
    source = old.decode(payload, SOURCE_LIMIT)
    sym.require(asdict(source.summaries[source.root]) == receipt['summary'], 'B6aa receipt summary')
    order = source.order()
    sym.require(all(tag != old.OPAQUE and (tag != old.RUN or data[1] in (0, data[0]))
                    for tag, data in (source.nodes[i] for i in order)), 'B6aa source is not exact')
    graph, ids = sym.Graph(), {}
    report = dict(schema='b6aa-admission-v1', status='blocked-current-import',
                  source_bytes=len(payload), source_sha256=sym.digest(payload),
                  source_records=header[2], source_reachable_nodes=len(order),
                  source_tags=dict(Counter(source.nodes[i][0] for i in order)),
                  source_summary=receipt['summary'], converted_source_nodes=0,
                  conversion_complete=False, accepted_state=False, uncertain_variables=0,
                  h_updates=0, limits=dict(bytes=sym.MAX_BYTES, nodes=sym.MAX_NODES, height=sym.MAX_HEIGHT),
                  equality_basis='constructor-preserving induction; summary checks are additional',
                  scope='fixed literal import with existing interning; not a compression lower bound')
    guard()
    for index, i in enumerate(order):
        if index % 512 == 0:
            guard()
            progress(index, len(order))
        tag, data = source.nodes[i]
        try:
            if tag == old.CONCAT:
                node = graph.cat(*(ids[c] for c in data))
            elif tag == old.RUN:
                node = graph.add(sym.RUN, (int(data[1] == data[0]), data[0]))
            else:
                node = graph.add(tag)
        except ValueError as exc:
            if str(exc) not in CAP_ERRORS:
                raise
            report.update(obstruction=str(exc), converted_source_nodes=index,
                          temporary_nodes=len(graph.nodes), max_imported_height=max(graph.heights))
            return report, None
        sym.require(equal_summary(source.summaries[i], graph.summaries[node]), 'B6aa node semantics')
        ids[i] = node
    graph.root = ids[source.root]
    guard()
    reachable = graph.order()
    mapped = {i:j for j, i in enumerate(reachable)}
    records = [[tag, [mapped[c] for c in data] if tag == sym.CONCAT else data]
               for tag, data in (graph.nodes[i] for i in reachable)]
    # Measurement only: an over-budget candidate is never accepted or persisted.
    candidate = sym.MAGIC+sym.wire(dict(blocks=graph.blocks, nodes=records))
    sym.require(len(candidate) <= SOURCE_LIMIT, 'B6aa diagnostic byte ceiling')
    report.update(conversion_complete=True, converted_source_nodes=len(order),
                  temporary_nodes=len(graph.nodes), reachable_nodes=len(reachable),
                  max_imported_height=max(graph.heights), candidate_bytes=len(candidate),
                  candidate_sha256=sym.digest(candidate), symbolic_summary=asdict(graph.summaries[graph.root]))
    guard()
    if len(candidate) > sym.MAX_BYTES:
        report['obstruction'] = 'B6y: state byte ceiling'
        return report, None
    encoded = graph.encode()
    restored = sym.decode(encoded)
    sym.require(candidate == encoded == restored.encode() and
                equal_summary(source.summaries[source.root], restored.summaries[restored.root]),
                'B6aa symbolic round-trip')
    report.update(status='admitted-known-context', accepted_state=True, obstruction=None,
                  accepted_state_bytes=len(encoded), round_trip=True)
    progress(len(order), len(order))
    guard()
    return report, encoded
