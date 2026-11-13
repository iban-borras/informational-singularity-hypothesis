"""B6ab: one local exact reassociation pass, proof checker and cost accounting."""
from collections import Counter
from dataclasses import asdict

from . import operation_state_graph as graph
from . import symbolic_context as sym

LIMIT = 500000
BYTE_LIMIT = 16 << 20


def exact(g):
    order = g.order()
    sym.require(len(g.nodes) <= LIMIT, 'B6ab diagnostic node ceiling')
    sym.require(all(g.nodes[i][0] != graph.OPAQUE and
                    (g.nodes[i][0] != graph.RUN or g.nodes[i][1][1] in (0, g.nodes[i][1][0]))
                    for i in order), 'B6ab exact source required')
    return order


def verify_e(source, target, guard=lambda: None):
    exact(source)
    exact(target)
    stack, seen, counts = [(source.root, target.root)], set(), Counter()
    while stack:
        pair = stack.pop()
        if pair in seen:
            continue
        seen.add(pair)
        if len(seen) % 512 == 0:
            guard()
        sym.require(len(seen) <= LIMIT, 'B6ab E proof pair ceiling')
        a, b = pair
        x, y = source.summaries[a], target.summaries[b]
        sym.require(x == y, 'B6ab E summary mismatch')
        tag, data = target.nodes[b]
        if tag == graph.RUN:
            sym.require(x.chars == x.bits == data[0] and x.ones == data[1] and
                        data[1] in (0, data[0]), 'B6ab E homogeneous proof')
            counts['homogeneous_pairs'] += 1
        elif tag == graph.CONCAT:
            sym.require(source.nodes[a][0] == graph.CONCAT, 'B6ab E constructor mismatch')
            stack.extend(zip(source.nodes[a][1], data))
            counts['concat_pairs'] += 1
        else:
            sym.require(source.nodes[a] == target.nodes[b], 'B6ab E atom mismatch')
            counts['atom_pairs'] += 1
    guard()
    return dict(status='verified', pair_count=len(seen), **counts)


def compact(g, guard=lambda: None, progress=lambda n, total: None):
    order = exact(g)
    out, images, rows = graph.Graph(), {}, []
    atoms = {(graph.EMPTY, None): 0}
    for index, i in enumerate(order):
        if index % 512 == 0:
            guard()
            progress(index, len(order))
        tag, value = g.nodes[i]
        rule = 'atom'
        if tag == graph.CONCAT:
            a, b = (images[c] for c in value)
            node = out.cats.get((a, b))
            rule = 'join'
            if node is None and out.nodes[a][0] == graph.CONCAT:
                x, y = out.nodes[a][1]
                inner = out.cats.get((y, b))
                if inner is not None:
                    node = out.cats.get((x, inner))
                    if node is not None:
                        rule = 'left'
            if node is None and out.nodes[b][0] == graph.CONCAT:
                y, z = out.nodes[b][1]
                inner = out.cats.get((a, y))
                if inner is not None:
                    node = out.cats.get((inner, z))
                    if node is not None:
                        rule = 'right'
            if node is None:
                node = out.cat(a, b)
        else:
            key = tag, value
            if key not in atoms:
                atoms[key] = out.add(tag, value)
            node = atoms[key]
        images[i] = node
        rows.append([i, node, rule])
        sym.require(len(out.nodes) <= LIMIT, 'B6ab construction ceiling')
    out.root = images[g.root]
    proof = dict(schema='b6ab-local-proof-v1', root=out.root, nodes=out.nodes, images=rows)
    guard()
    return out, proof


def verify_local(source, proof, expected_payload, guard=lambda: None):
    order = exact(source)
    sym.require(set(proof) == {'schema', 'root', 'nodes', 'images'} and
                proof['schema'] == 'b6ab-local-proof-v1', 'B6ab proof schema')
    nodes, rows = proof['nodes'], proof['images']
    sym.require(1 <= len(nodes) <= LIMIT and list(nodes[0]) == [graph.EMPTY, None] and
                len(rows) == len(order), 'B6ab proof coverage/arena')
    arena = graph.Graph()
    for index, (tag, value) in enumerate(nodes[1:], 1):
        if index % 512 == 0:
            guard()
        sym.require(type(tag) is int and tag in (graph.OPEN, graph.CLOSE, graph.RUN, graph.CONCAT),
                    'B6ab proof node type')
        if tag in (graph.RUN, graph.CONCAT):
            sym.require(type(value) in (list, tuple) and len(value) == 2, 'B6ab proof node value')
            value = tuple(value)
        else:
            sym.require(value is None, 'B6ab proof atom value')
        if tag == graph.RUN:
            sym.require(value[1] in (0, value[0]), 'B6ab proof mixed RUN')
        arena.add(tag, value)
    images, counts = {}, Counter()
    for index, (expected, row) in enumerate(zip(order, rows)):
        if index % 512 == 0:
            guard()
        sym.require(type(row) in (list, tuple) and len(row) == 3, 'B6ab proof row')
        old_id, new_id, rule = row
        sym.require(type(old_id) is int and old_id == expected and type(new_id) is int and
                    0 <= new_id < len(arena.nodes), 'B6ab proof image ID')
        tag, data = source.nodes[old_id]
        out_tag, out_data = arena.nodes[new_id]
        if tag != graph.CONCAT:
            sym.require(rule == 'atom' and (tag, data) == (out_tag, out_data), 'B6ab proof atom identity')
        else:
            a, b = (images[c] for c in data)
            sym.require(out_tag == graph.CONCAT, 'B6ab proof concat image')
            if rule == 'join':
                sym.require(out_data == (a, b), 'B6ab proof join')
            elif rule == 'left':
                sym.require(arena.nodes[a][0] == graph.CONCAT, 'B6ab proof left premise')
                x, y = arena.nodes[a][1]
                first, inner = out_data
                sym.require(first == x and arena.nodes[inner] == (graph.CONCAT, (y, b)),
                            'B6ab proof left associativity')
            elif rule == 'right':
                sym.require(arena.nodes[b][0] == graph.CONCAT, 'B6ab proof right premise')
                y, z = arena.nodes[b][1]
                inner, last = out_data
                sym.require(last == z and arena.nodes[inner] == (graph.CONCAT, (a, y)),
                            'B6ab proof right associativity')
            else:
                raise ValueError('B6ab unknown proof rule')
        sym.require(source.summaries[old_id] == arena.summaries[new_id], 'B6ab proof summary')
        images[old_id] = new_id
        counts[rule] += 1
    sym.require(type(proof['root']) is int and proof['root'] == images[source.root], 'B6ab proof root')
    arena.root = proof['root']
    sym.require(arena.encode(BYTE_LIMIT) == expected_payload, 'B6ab proof payload binding')
    guard()
    return dict(status='verified', covered_source_nodes=len(rows), arena_nodes=len(arena.nodes),
                rules=dict(counts), exact_root_summary=asdict(arena.summaries[arena.root]))


def costs(g, guard=lambda: None, compare_payload=None):
    """Count full candidate syntax; never construct an over-cap symbolic Graph."""
    order = exact(g)
    records, intern, mapped, heights = [(sym.EMPTY, None)], {(sym.EMPTY, None): 0}, {}, [1]
    for index, i in enumerate(order):
        if index % 512 == 0:
            guard()
        tag, data = g.nodes[i]
        if tag == graph.RUN:
            data = int(data[1] == data[0]), data[0]
        elif tag == graph.CONCAT:
            data = tuple(mapped[c] for c in data)
        key = tag, data
        if key not in intern:
            intern[key] = len(records)
            records.append(key)
            heights.append(1+max(heights[c] for c in data) if tag == graph.CONCAT else 1)
        mapped[i] = intern[key]
    seen, post, stack = set(), [], [(mapped[g.root], False)]
    while stack:
        i, returning = stack.pop()
        if returning:
            post.append(i)
        elif i not in seen:
            seen.add(i)
            stack.append((i, True))
            if records[i][0] == sym.CONCAT:
                a, b = records[i][1]
                stack.extend(((b, False), (a, False)))
    ids = {i:j for j,i in enumerate(post)}
    nodes = [[tag, [ids[c] for c in data] if tag == sym.CONCAT else data]
             for tag, data in (records[i] for i in post)]
    payload = sym.MAGIC+sym.wire(dict(blocks=[], nodes=nodes))
    sym.require(len(payload) <= BYTE_LIMIT, 'B6ab diagnostic syntax bytes')
    sym.require(compare_payload is None or payload == compare_payload, 'B6ab exact codec comparison')
    guard()
    return dict(binary_bytes=len(g.encode(BYTE_LIMIT)), source_reachable_nodes=len(order),
                source_arena_nodes=len(g.nodes), hypothetical_symbolic_bytes=len(payload),
                hypothetical_symbolic_sha256=sym.digest(payload), symbolic_reachable_nodes=len(post),
                symbolic_arena_nodes=len(records), height=max(heights),
                violations=[name for name, fail in (
                    ('bytes', len(payload) > sym.MAX_BYTES), ('nodes', len(records) > sym.MAX_NODES),
                    ('height', max(heights) > sym.MAX_HEIGHT)) if fail],
                cost_only=True, predictive_state_admitted=False)


def input_cuts(g, geometry, guard=lambda: None):
    outer, inner, overlap = geometry
    sym.require(outer > 0 and 0 < overlap < inner, 'B6ab geometry')
    size, pos, blocks, chunks = g.summaries[g.root].chars, 0, [], []
    while pos < size:
        guard()
        sym.require(len(blocks) < sym.MAX_BLOCKS, 'B6ab outer schedule ceiling')
        end = min(pos+outer, size)
        part = g.sub(g.root, pos, end)
        last = g.last_depth(part) if end-pos == outer else None
        cut = (last or end-pos) if end-pos == outer else end-pos
        sym.require(cut > 0, 'B6ab nonadvancing input cut')
        blocks.append([pos, end, pos+cut, last])
        local = 0
        while local < cut:
            guard()
            sym.require(len(chunks) < sym.MAX_CHUNKS, 'B6ab inner schedule ceiling')
            stop = min(local+inner, cut)
            chunks.append([pos+local, pos+stop])
            local = stop-overlap if stop < cut else stop
        pos += cut
        sym.require(len(g.nodes) <= LIMIT, 'B6ab cut-query arena ceiling')
    return dict(geometry=list(geometry), origin=0, input_chars=size, outer=blocks, inner=chunks,
                scope='input cuts only; post-P output offsets and trimming not computed')
