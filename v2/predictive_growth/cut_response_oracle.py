"""Independent literal H oracle for bounded B6o response checks.

Only standard-library regex and character slices are used. Each initial
parenthesis is labelled by its character coordinate. H may copy, remove or
orphan these labels; they are never repaired into a new tree or renumbered.
Events include every local P collapse, even when output-overlap trimming
discards its result. Coordinates are structural characters, never bit indices.
"""
import re


MAX_CHARS = 16_384
MAX_HORIZONS = 4
LEAF = re.compile(r'\(([01]+)\)')


class ResourceLimit(ValueError):
    """Literal materialization exceeds the declared resource capability."""


def _geometry(geometry):
    if type(geometry) not in (tuple, list) or len(geometry) != 3:
        raise ValueError('Geometry must be (ram_chars, max_chunk, overlap)')
    if any(type(value) is not int for value in geometry):
        raise ValueError('Geometry values must be integers')
    ram, chunk, overlap = geometry
    if ram < 1 or not 0 < overlap < chunk:
        raise ValueError('Geometry requires ram_chars >= 1 and 0 < overlap < max_chunk')
    return ram, chunk, overlap


def _hybrid(tokens, geometry, guard):
    ram, chunk, overlap = geometry
    following, events, schedule = [], [], []
    block = 0
    while block < len(tokens):
        end = min(block+ram, len(tokens))
        cut = end-block
        if cut == ram:
            depth, last_zero = 0, 0
            for index, (symbol, _) in enumerate(tokens[block:end], 1):
                depth += (symbol == '(')-(symbol == ')')
                if depth == 0:
                    last_zero = index
            cut = last_zero or cut
        local = 0
        while local < cut:
            if guard is not None:
                guard()
            stop = min(local+chunk, cut)
            source = tokens[block+local:block+stop]
            text = ''.join(symbol for symbol, _ in source)
            pruned, positions, cursor = [], [], 0
            # Matches are found in the unchanged local input; an exposed parent
            # cannot collapse until a later H invocation or another input copy.
            for match in LEAF.finditer(text):
                pruned.extend(source[cursor:match.start()])
                value = int('0' not in match[1])
                event = dict(block=block, chunk=local,
                    start=block+local+match.start(), stop=block+local+match.end(),
                    open=source[match.start()][1], close=source[match.end()-1][1],
                    values=[value], kept=False)
                positions.append((event, len(pruned)))
                events.append(event)
                pruned.append((str(value), None))
                cursor = match.end()
            pruned.extend(source[cursor:])
            # Strict > is historical semantics: at equality the whole local
            # output survives, potentially duplicating original parentheses.
            drop = overlap if local > 0 and len(pruned) > overlap else 0
            for event, position in positions:
                event['kept'] = position >= drop
            out_start = len(following)
            out_stop = out_start+len(pruned)-drop
            if out_stop > MAX_CHARS:
                raise ResourceLimit('Literal successor exceeds the character ceiling')
            following.extend(pruned[drop:])
            schedule.append([block, end, block+cut, block+local, block+stop,
                             drop, out_start, out_stop])
            local = stop-overlap if stop < cut else stop
        block += cut
    return following, events, schedule


def trace(text, geometry, horizons=4, *, guard=None):
    """Return rows h=0..horizons with word, surviving brackets, events, schedule.

    ``brackets`` contains [current_position, symbol, initial_character_origin]
    for each surviving parenthesis occurrence, in output order. Duplicate
    origins are allowed. Event ``open``/``close`` are those initial origins,
    not a promise that they formed a matched pair in the initial word.

    ``events`` and ``schedule`` belong to the transition into that row; both
    are empty at h=0. ``kept`` says whether that local collapsed output bit
    survives that chunk's post-P prefix trim. It does not assert survival in
    later horizons. The optional guard is called before every input chunk.
    Empty, unbalanced and empty-group words are valid over the alphabet 01().
    """
    if type(text) is not str:
        raise ValueError('Literal input must be text')
    if len(text) > MAX_CHARS:
        raise ResourceLimit('Literal input exceeds the character ceiling')
    if any(symbol not in '01()' for symbol in text):
        raise ValueError('Literal alphabet must be 01()')
    geometry = _geometry(geometry)
    if type(horizons) is not int or not 0 <= horizons <= MAX_HORIZONS:
        raise ValueError('Horizons must be an integer in 0..4')
    if guard is not None and not callable(guard):
        raise ValueError('Guard must be callable')
    tokens = [(symbol, index if symbol in '()' else None) for index, symbol in enumerate(text)]
    rows, events, schedule = [], [], []
    for h in range(horizons+1):
        rows.append(dict(h=h, word=''.join(symbol for symbol, _ in tokens),
            brackets=[[index, symbol, origin] for index, (symbol, origin) in enumerate(tokens)
                      if symbol in '()'], events=events, schedule=schedule))
        if h < horizons:
            tokens, events, schedule = _hybrid(tokens, geometry, guard)
    return rows
