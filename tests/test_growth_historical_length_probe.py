"""Check the historical scalar model against executable old control-flow AST."""
import ast
from pathlib import Path
import re
import subprocess

import pytest

from hsi_v2_b_growth_historical_length_probe import scalar_rows


def old_dispatch():
    repo = Path(__file__).resolve().parents[1]
    source = subprocess.check_output(['git', 'show', 'cc8f4dc:level0/generator.py'], cwd=repo)
    function = next(x for x in ast.parse(source.decode('utf-8')).body
                    if isinstance(x, ast.FunctionDef) and x.name == 'simulate_phi')
    loop = next(x for x in function.body if isinstance(x, ast.For)
                and isinstance(x.target, ast.Name) and x.target.id == 'iteration')
    index = next(i for i, x in enumerate(loop.body) if isinstance(x, ast.If)
                 and ast.unparse(x.test) == "variant == 'B'")
    # Only the two dispatch statements, not the generator's I/O or outer loop.
    module = ast.Module(body=loop.body[index:index+2], type_ignores=[])
    return compile(ast.fix_missing_locations(module), '<historical-dispatch>', 'exec')


def small_run(depth):
    code = old_dispatch()
    def simplify(word):
        return '0' if '0' in word else '1'
    def local(word):
        return re.sub(r'\([01]+\)', lambda m: simplify(m[0]), word)
    env = dict(variant='B', used_hybrid=False, accumulation_manager=None,
               accumulation='', _collapse_inside_parentheses_local=local,
               _collapse_global_ignore_parentheses=simplify,
               _collapse_inside_parentheses=lambda s: simplify(local(s)))
    state = '0'
    result = []
    for _ in range(depth):
        env['accumulation'] += state
        frame = '('+env['accumulation']+')1'
        env.update(state=frame, state_len=len(frame), previous=None, collapse_pass=0)
        exec(code, env)
        state = env['state']
        word = env['accumulation']
        result.append(dict(observable=sum(c in '01' for c in word),
                           ones=word.count('1'), structural=len(word)))
    return result


@pytest.mark.parametrize('depth', range(1, 9))
def test_historical_dispatch_matches_scalar_model(depth):
    actual = small_run(depth)[-1]
    derived = scalar_rows(100_000_000)[depth-1]
    assert all(derived[k] == v for k, v in actual.items())


def test_trigger_comes_from_frame_size_not_fitted_iteration():
    rows = scalar_rows(100_000_000)
    assert [r['depth'] for r in rows if r['fallback_zero']] == list(range(1, 17))
    assert rows[15]['decay_frame_chars'] <= 100_000_000 < rows[16]['decay_frame_chars']
