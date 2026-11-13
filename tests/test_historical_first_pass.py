from contextlib import redirect_stdout
import io
from pathlib import Path
import random
import re
import subprocess
from types import SimpleNamespace

import pytest

from v2.predictive_growth.historical_hybrid import old_methods
from v2.predictive_growth.historical_first_pass import (
    collapsed_range_chars, first_hybrid_pass, frame_after_prefix, legacy_regex_trace,
)


@pytest.mark.parametrize('depth', range(7))
def test_partial_range_matches_expanded_regex(depth):
    graph, root = frame_after_prefix(depth)
    word = graph.expand(root)
    rng = random.Random(81+depth)
    ranges = [(0, len(word)), (0, 1), (1, len(word)-1), (len(word)-1, len(word))]
    ranges += [tuple(sorted(rng.choices(range(len(word)+1), k=2))) for _ in range(200)]
    for start, stop in ranges:
        expected = re.sub(r'\(([01]+)\)', lambda m: '0' if '0' in m[1] else '1', word[start:stop])
        assert collapsed_range_chars(graph, root, start, stop) == len(expected)


@pytest.mark.parametrize('start', [0, 1, 123])
def test_overlap_trace_matches_actual_old_method(start):
    repo = Path(__file__).resolve().parents[1]
    raw = subprocess.check_output(['git', 'show', '24ff1d2:level0/hybrid_collapse_engine.py'], cwd=repo)
    collapse = old_methods(raw)['_collapse_regex']
    graph, root = frame_after_prefix(8)
    word = graph.expand(root)
    engine = SimpleNamespace(_pattern=re.compile(r'\(([01]+)\)'),
                             simplify_fn=lambda s: '0' if '0' in s else '1')
    with redirect_stdout(io.StringIO()):
        actual, _ = collapse(engine, word[start:], max_chunk=20000)
    rows = legacy_regex_trace(graph, root, start, len(word), max_chunk=20000)
    assert sum(r['output_chars'] for r in rows) == len(actual)


def test_production_boundary_trace_is_bounded():
    report = first_hybrid_pass()
    assert report['frame_chars'] == 32_317_132_985
    assert len(report['trace']) < 100
    assert report['nodes'] < 5000
    assert report['historical_output_chars'] < report['ideal_output_chars']
