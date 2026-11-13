"""B6o A: fixed synthetic inputs only, with no evaluator or oracle dependency.

The catalogue and its order are fixed. Each call returns a tuple of fresh dicts,
so a consumer cannot mutate the catalogue through a previous returned record.
Horizons 0..4 belong to the runner contract, not to individual case inputs.
"""
from itertools import product


HALOS = (-1, 0, 1, 2)
GEOMETRIES = (
    (1, 2, 1), (3, 4, 1), (4, 6, 1), (6, 4, 1), (8, 4, 3),
    (64, 4, 1), (64, 6, 3), (64, 9, 3), (64, 12, 3), (5, 8, 1),
)
RESPONSE_GEOMETRY = (20, 8, 4)
DIRECTED = (
    ('adaptive-outer-cut', '(0)(11)', (5, 8, 1)),
    ('outer-no-zero-fallback', '(0000)1', (4, 8, 1)),
    ('balanced-input-orphan-output', '(0)(0)', (64, 4, 1)),
    ('drop-guard-equal-duplicates', '(0)' * 5, (64, 9, 3)),
    ('drop-guard-less-duplicates', '(0)' * 3, (64, 6, 3)),
    ('drop-guard-greater-deletes', '(0)' * 7, (64, 12, 3)),
    ('structural-length-growth', '(0)' * 3, (64, 4, 3)),
    ('negative-prefix-return-zero', ')(', (2, 4, 1)),
    ('retained-orphan-20-6-4', '(0)(0)00', (20, 6, 4)),
    ('context-duplication-20-6-4', '(0)((0))', (20, 6, 4)),
    ('b6n-clock-short', '((0))', (20, 6, 1)),
    ('b6n-clock-long', '((0010100))', (20, 6, 1)),
)


def _case(stem, panel, text, geometry, halo):
    suffix = 'lossless' if halo == -1 else str(halo)
    return dict(name=f'{stem}-h{suffix}', panel=panel, text=text, geometry=geometry, halo=halo)


def build_cases():
    """Return the 6,996 predetermined cases; no source access or target values."""
    cases = []
    for size in range(5):
        for index, letters in enumerate(product('01()', repeat=size)):
            text = ''.join(letters)
            for geometry_index, geometry in enumerate(GEOMETRIES):
                stem = f'conformance-n{size}-w{index:03d}-g{geometry_index:02d}'
                for halo in (-1, 0):
                    cases.append(_case(stem, 'conformance', text, geometry, halo))
    for bits in product('01', repeat=4):
        tail = ''.join(bits)
        for label, suffix in (('single', ''), ('followed', '(0)')):
            text = f'(111(11){tail})' + suffix
            for halo in HALOS:
                cases.append(_case(f'response-{label}-tail{tail}', 'response', text, RESPONSE_GEOMETRY, halo))
    for label, text, geometry in DIRECTED:
        for halo in HALOS:
            cases.append(_case('directed-' + label, 'directed', text, geometry, halo))
    return tuple(cases)
