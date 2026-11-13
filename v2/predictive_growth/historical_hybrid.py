"""Bounded historical-code witnesses; never reads or writes snapshot payloads."""
import ast
from contextlib import redirect_stdout
import hashlib
import io
import re
from types import SimpleNamespace

from .block_probe import Blocks


def digest(raw):
    return hashlib.sha256(raw).hexdigest().upper()


def old_methods(source):
    tree = ast.parse(source.decode('utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == 'HybridCollapseEngine')
    names = {'_collapse_regex', '_find_safe_cut_point'}
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in methods} != names:
        raise ValueError('Historical witness methods missing')
    namespace = {'Tuple': tuple}
    exec(compile(ast.Module(body=methods, type_ignores=[]), '<historical-hybrid>', 'exec'), namespace)
    return namespace


def boundary_witnesses(source):
    methods = old_methods(source)
    engine = SimpleNamespace(_pattern=re.compile(r'\(([01]+)\)'),
                             simplify_fn=lambda bits: '0' if '0' in bits else '1')
    collapse = methods['_collapse_regex']
    rows = []
    # Keep the historical overlap (10,000) unchanged; lower only max_chunk.
    for name, repeats, chunk in [('overlap-duplicates', 12000, 30000),
                                  ('overlap-deletes', 30000, 60000),
                                  ('direct-control', 12000, 36000)]:
        data = '(0)' * repeats
        with redirect_stdout(io.StringIO()):
            actual, changed = collapse(engine, data, max_chunk=chunk)
        expected = '0' * repeats
        rows.append(dict(case=name, input_chars=len(data), max_chunk=chunk,
                         overlap=10000, expected_chars=len(expected), actual_chars=len(actual),
                         expected_bits=len(expected), actual_bits=sum(c in '01' for c in actual),
                         delta_chars=len(actual)-len(expected), changed=changed,
                         equal=actual == expected, expected_sha256=digest(expected.encode()),
                         actual_sha256=digest(actual.encode())))
    data = '(0000)1'
    cut = methods['_find_safe_cut_point'](engine, data[:4], 3)
    # Exact fallback in old collapse_one_pass: safe_cut == 0 -> len(data).
    actual = ''.join(collapse(engine, part)[0] for part in (data[:4], data[4:]))
    expected = collapse(engine, data)[0]
    rows.append(dict(case='outer-block-splits-match', input=data, safe_cut=cut,
                     fallback_cut=4, actual=actual, expected=expected,
                     equal=actual == expected))
    return rows


def historical_prefix_summary():
    """Virtual structural DAG through B21, with the code-derived extra zero."""
    graph = Blocks()
    root = graph.empty
    rows = []
    for depth in range(1, 22):
        base = graph.concat(root, graph.zero)
        frame = graph.concat(graph.wrap(base), graph.one)
        frame_chars = graph.nodes[frame].chars
        pieces = [base]
        while True:
            pieces.append(frame)
            following = graph.prune(frame)
            if following == frame or graph.nodes[following].chars == 1:
                break
            frame = following
        if frame_chars <= 100_000_000:
            pieces.append(graph.zero)
        root = graph.concat(*pieces)
        node = graph.nodes[root]
        rows.append(dict(depth=depth, observable=node.bits, ones=node.ones, structural=node.chars))
    frame22 = graph.concat(graph.wrap(graph.concat(root, graph.zero)), graph.one)
    exact_pass = graph.prune(frame22)
    return dict(lengths=rows, nodes=len(graph.nodes),
                b22_frame_chars=graph.nodes[frame22].chars,
                b22_ideal_first_pass_chars=graph.nodes[exact_pass].chars,
                b22_ideal_first_pass_bits=graph.nodes[exact_pass].bits,
                payload_materialized=False)


def parse_hybrid_log(text):
    last_completed = None
    active = None
    rows = []
    for line_number, line in enumerate(text.splitlines(), 1):
        completed = re.search(r'\[iter\s+(\d+)\].*length = ([\d,]+) bits', line)
        if completed:
            depth = int(completed[1])
            if active is not None and active['depth'] == depth:
                active['declared_observable'] = int(completed[2].replace(',', ''))
                active['completed_line'] = line_number
                active = None
            last_completed = depth
        if '[hybrid] Decay frame' in line and '> 30 GB RAM limit' in line:
            if last_completed is None or active is not None:
                raise ValueError('Ambiguous historical iteration boundary')
            active = dict(depth=last_completed+1, start_line=line_number,
                          block_cumulative_chars=[], pass_records=[])
            rows.append(active)
        if active is None:
            continue
        block = re.search(r'\[hybrid\] Block \d+: ([\d,]+) chars processed', line)
        if block:
            active['block_cumulative_chars'].append(int(block[1].replace(',', '')))
        output = re.search(r'\[hybrid\] Complete:.*logical_out=([\d,]+)', line)
        if output:
            active['first_pass_output_chars'] = int(output[1].replace(',', ''))
            active['first_pass_output_line'] = line_number
        passed = re.search(r'\[pass (\d+)\].*?([\d,]+) bytes\s*$', line)
        if passed:
            active['pass_records'].append(dict(pass_number=int(passed[1]),
                                              output_reported=int(passed[2].replace(',', ''))))
        terminal = re.search(r"\[hybrid\] Completed in (\d+) passes, final: '(.*)'", line)
        if terminal:
            active['passes'] = int(terminal[1])
            active['terminal_preview_not_full_state'] = terminal[2]
            active['terminal_line'] = line_number
    return rows
