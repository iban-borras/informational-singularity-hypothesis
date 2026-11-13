"""B5 complete-word source binding and compact trace codec. No gzip expansion."""
from dataclasses import asdict
from pathlib import Path
import struct

from . import operation_state as op
from . import operation_state_graph as graph
from . import ordered_composition as core
from .runtime import atomic, read, sha


GEOMETRY = (30_000_000_000, 500_000_000, 10_000)
HORIZONS = (1, 2, 4, 8, 16, 32)
NODE_LIMIT = 8_000_000
CODEC_LIMIT = 16 << 20
HEADER = struct.Struct('<8sII')
U32, U64, PAIR, EVENT = struct.Struct('<I'), struct.Struct('<Q'), struct.Struct('<II'), struct.Struct('<BQQB')
MAGIC = b'HSIB5TR1'


def checked_file(path, expected, limit):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > limit or sha(path) != expected:
        raise ValueError(f'Source identity/size mismatch: {path}')
    return path


class SourceGraph(graph.Graph):
    def __init__(self, guard=lambda: None):
        self.guard = guard
        super().__init__()
        self.changed = False

    def add(self, tag, data=None):
        if len(self.nodes) >= NODE_LIMIT:
            raise RuntimeError('Source graph node ceiling; no raw expansion fallback')
        if len(self.nodes) % 1024 == 0:
            self.guard()
        return super().add(tag, data)

    def prune(self, root):
        result = super().prune(root)
        self.changed |= self.summaries[root].chars != self.summaries[result].chars
        return result


def next_snapshot(original, state_bit, geometry=GEOMETRY, guard=lambda: None, notify=lambda row: None):
    """Historical B accumulation from a saved exact predecessor, not Level 0 I/O."""
    if state_bit not in (0, 1):
        raise ValueError('Terminal state bit must be established from the retained history')
    g = SourceGraph(guard)
    g.nodes, g.summaries = list(original.nodes), list(original.summaries)
    g.cats = {data: i for i, (tag, data) in enumerate(g.nodes) if tag == graph.CONCAT}
    base = g.cat(original.root, g.add(graph.RUN, (1, state_bit)))
    frame = g.join([g.add(graph.OPEN), base, g.add(graph.CLOSE), g.add(graph.RUN, (1, 1))])
    pieces, records = [base], []
    for number in range(1, 101):
        guard()
        pieces.append(frame)
        g.changed = False
        following = g.hybrid(frame, *geometry, guard=guard)
        s = g.summaries[following]
        row = dict(pass_number=number, input_chars=g.summaries[frame].chars,
                   output_chars=s.chars, output_bits=s.bits, output_ones=s.ones,
                   had_changes=g.changed)
        records.append(row)
        notify(row)
        if not g.changed or s.chars <= 1:
            g.root = g.join(pieces)
            return g, records
        frame = following
    raise RuntimeError('Historical source adaptation exceeded the retained 100-pass ceiling')


def validate_history(g, records, expected):
    s = g.summaries[g.root]
    if (s.chars, s.bits, s.ones) != tuple(expected[k] for k in ('structural', 'observable', 'ones')):
        raise ValueError('Complete symbolic B24 differs from the retained historical totals')
    fields = ('pass_number', 'input_chars', 'output_chars', 'output_bits', 'output_ones', 'had_changes')
    target = [{k: row[k] for k in fields} for row in expected['passes']]
    if records != target:
        raise ValueError('B24 adaptation differs from the retained per-pass history')


def source_states(binding, output, guard=lambda: None):
    output = Path(output)
    manifest_path = checked_file(binding['b23_manifest'], binding['b23_manifest_sha256'], 8 << 20)
    parent = read(manifest_path)
    saved = checked_file(binding['b23_state'], binding['b23_state_sha256'], CODEC_LIMIT)
    if parent['artifacts'].get('states/G_exact.bin') != binding['b23_state_sha256']:
        raise ValueError('Retained B23 state is not bound by its parent manifest')
    history = read(checked_file(binding['history'], binding['history_sha256'], 8 << 20))
    expected = {row['depth']: row for row in history}
    g23 = graph.decode(saved.read_bytes(), CODEC_LIMIT)
    # Reject every ambiguous leaf before any new query or source operation.
    for i in g23.order():
        tag, data = g23.nodes[i]
        if tag == graph.OPAQUE or (tag == graph.RUN and data[1] not in (0, data[0])):
            raise ValueError('Retained B23 graph is not lossless')
    s = g23.summaries[g23.root]
    if (s.chars, s.bits, s.ones) != tuple(expected[23][k] for k in ('structural', 'observable', 'ones')):
        raise ValueError('Saved B23 source and retained history disagree')
    records = []
    for depth in (23, 24):
        path, receipt = output/f'B{depth}.bin', output/f'B{depth}.json'
        if receipt.exists():
            meta = read(receipt)
            if meta['binding'] != binding:
                raise ValueError('Changed source binding; do not reuse its checkpoint')
            checked_file(path, meta['state_sha256'], CODEC_LIMIT)
            loaded = graph.decode(path.read_bytes(), CODEC_LIMIT)
            if asdict(loaded.summaries[loaded.root]) != meta['summary']:
                raise ValueError('Source checkpoint summary differs')
            print(f'[source resume] B@{depth}: complete exact state verified', flush=True)
        else:
            copies = []
            if depth == 23:
                loaded, passes = g23, []
            else:
                # A retained zero in the terminal preview proves its global AND is 0.
                if '0' not in expected[23]['terminal_preview']:
                    raise ValueError('B23 terminal-state bit is not certified by the retained preview')
                print('[source] Adapting complete symbolic B@24 from saved B@23; no gzip reads', flush=True)
                loaded, passes = next_snapshot(g23, 0, guard=guard, notify=lambda r: print(
                    f'[source B@24] pass {r["pass_number"]}: {r["output_chars"]:,} chars; '
                    f'changed={r["had_changes"]}', flush=True))
                validate_history(loaded, passes, expected[24])
                for kind, start, bit_start in ((1, 0, 0), (2, s.chars+2, s.bits+1)):
                    # Both are actual aliases of the saved predecessor, not equal-density guesses.
                    if loaded.sub(loaded.root, start, start+s.chars) != g23.root:
                        raise AssertionError('Declared B23 copy is not the predecessor node')
                    copies.append(dict(kind=kind, start=start, stop=start+s.chars,
                                       bit_start=bit_start, bit_stop=bit_start+s.bits,
                                       predecessor_sha256=binding['b23_state_sha256'],
                                       proof='same-predecessor-node-in-construction-arena'))
            payload = loaded.encode(CODEC_LIMIT)
            atomic(path, payload)
            meta = dict(depth=depth, binding=binding, state_sha256=sha(path),
                        state_bytes=len(payload), summary=asdict(loaded.summaries[loaded.root]),
                        representation='lossless-by-construction', passes=passes,
                        copy_maps=copies,
                        provenance='retained-state' if depth == 23 else 'historical-recipe-from-retained-B23',
                        independent_snapshot_payload_equality_claim=False,
                        snapshot_payload_reads=0, snapshot_payload_writes=0)
            atomic(receipt, meta)
        records.append(meta)
        guard()
    return records


def encode_trace(trace, roots):
    seen, pending = set(), list(roots)
    while pending:
        i = pending.pop()
        if i in seen:
            continue
        seen.add(i)
        if trace.nodes[i].tag == 'cat':
            pending.extend(trace.nodes[i].data)
    order = sorted(seen)
    ids = {old: new for new, old in enumerate(order)}
    out = bytearray(HEADER.pack(MAGIC, len(order), len(roots)))
    for root in roots:
        out.extend(U32.pack(ids[root]))
    for i in order:
        n = trace.nodes[i]
        if n.tag == 'empty':
            out.append(0)
        elif n.tag == 'literal':
            out.append(1+'01()'.index(n.data[0]))
            out.extend(U64.pack(n.data[1]))
        elif n.tag == 'cat':
            out.append(5)
            out.extend(PAIR.pack(*(ids[c] for c in n.data)))
        elif n.tag == 'event':
            out.append(6)
            out.extend(EVENT.pack(n.data, n.source_chars, n.source_bits, n.rank))
        else:
            raise ValueError('Unsupported trace record')
    return bytes(out)


def decode_trace(payload, guard=lambda: None):
    t = core.Trace(NODE_LIMIT, guard)
    try:
        magic, count, root_count = HEADER.unpack_from(payload)
        if magic != MAGIC or not 1 <= count <= NODE_LIMIT or not 1 <= root_count <= 33:
            raise ValueError('Invalid trace header')
        pos = HEADER.size
        roots = [U32.unpack_from(payload, pos+4*j)[0] for j in range(root_count)]
        pos += 4*root_count
        if any(r >= count for r in roots):
            raise ValueError('Invalid trace root')
        ids = []
        for j in range(count):
            tag = payload[pos]
            pos += 1
            if tag == 0:
                i = 0
            elif 1 <= tag <= 4:
                value, = U64.unpack_from(payload, pos)
                pos += U64.size
                i = t.literal('01()'[tag-1], value)
            elif tag == 5:
                a, b = PAIR.unpack_from(payload, pos)
                pos += PAIR.size
                if a >= j or b >= j:
                    raise ValueError('Forward trace reference')
                i = t.cat(ids[a], ids[b])
            elif tag == 6:
                bit, chars, bits, rank = EVENT.unpack_from(payload, pos)
                pos += EVENT.size
                if bit not in (0, 1) or not 0 < bits < chars or not 1 <= rank <= 32:
                    raise ValueError('Invalid ancestry event')
                i = t._add(core.Node('event', bit, op.run_summary(1, bit), chars, bits, rank))
            else:
                raise ValueError('Unknown trace tag')
            ids.append(i)
        selected = [ids[i] for i in roots]
        if pos != len(payload) or encode_trace(t, selected) != payload:
            raise ValueError('Noncanonical, unreachable or trailing trace records')
        t.root = selected[0]
        return t, selected
    except (IndexError, struct.error) as exc:
        raise ValueError('Truncated trace') from exc


def prepare_trace(state, folder, identity, guard=lambda: None):
    """Checkpoint each horizon; keep only the current arena on resume."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    t = root = current = None
    previous = 0
    fixed_at = None
    rows = []
    for h in HORIZONS:
        path, receipt = folder/f'h{h:02}.bin', folder/f'h{h:02}.json'
        if receipt.exists():
            meta = read(receipt)
            if meta['identity'] != identity or meta['horizon'] != h:
                raise ValueError('Trace checkpoint identity changed')
            checked_file(path, meta['sha256'], 1 << 30)
            rows.append(meta)
            previous = h
            fixed_at = meta.get('fixed_point_pass')
            t = None
            continue
        if t is None:
            if previous:
                t, (root, current) = decode_trace((folder/f'h{previous:02}.bin').read_bytes(), guard)
            else:
                g = graph.decode(Path(state).read_bytes(), CODEC_LIMIT)
                t = core.Trace(NODE_LIMIT, guard)
                root = current = t.from_graph(g)
        for step in range(previous+1, h+1):
            if fixed_at is not None:
                break
            guard()
            following = t.prune(current, step)
            if following == current:
                fixed_at = step
            current = following
            print(f'[trace] {folder.name} P pass {step}/32; {len(t.nodes):,} shared records', flush=True)
        if (t.nodes[current].source_chars, t.nodes[current].source_bits) != (
                t.nodes[root].summary.chars, t.nodes[root].summary.bits):
            raise AssertionError('Pruning changed the original support')
        payload = encode_trace(t, [root, current])
        atomic(path, payload)
        meta = dict(identity=identity, horizon=h, sha256=sha(path), bytes=len(payload),
                    allocated_nodes=len(t.nodes), input_summary=asdict(t.nodes[root].summary),
                    output_summary=asdict(t.nodes[current].summary), fixed_point_pass=fixed_at)
        atomic(receipt, meta)
        rows.append(meta)
        previous = h
        # Match fresh-process resume semantics and release unreachable intermediate caches.
        t = None
    return rows
