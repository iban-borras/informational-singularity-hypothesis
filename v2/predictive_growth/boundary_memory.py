"""Bounded B6p input encoding and analytical collision witnesses.

This is preparation code, never imported by the source-disconnected worker.
The collision family varies geometry with radius and depth; it does not refute
every finite radius at one fixed geometry. Old B6o code remains unchanged.
"""
from . import cut_response_state as core


MAX_HALO = 128
MAX_DEPTH = 16
RADII = (0, 1, 2, 4, 8, 16, 32, 64)
DEPTHS = (0, 1, 2, 4, 8, 12)


def _bounded_integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer in {low}..{high}')
    return value


def initial_state(text, halo=0):
    """Keep exact initial endpoint bits and a zero count for each run centre."""
    _bounded_integer(halo, -1, MAX_HALO, 'halo')
    if halo == -1:
        return core.from_text(text, -1)
    if type(text) is not str or any(symbol not in '01()' for symbol in text):
        raise ValueError('Initial text must use the alphabet 01()')
    if len(text) > core.MAX_CHARS:
        raise core.ResourceLimit('Initial text exceeds the character ceiling')
    state, pos = [], 0
    while pos < len(text):
        if text[pos] in '()':
            state.append(['p', text[pos], pos])
            pos += 1
            continue
        end = pos + 1
        while end < len(text) and text[end] in '01':
            end += 1
        bits = text[pos:end]
        left = min(halo, len(bits))
        right = max(left, len(bits) - halo)
        state.extend(core.from_text(bits[:left], -1))
        if right > left:
            zeros = bits[left:right].count('0')
            state.append(['r', right-left, zeros, zeros])
        state.extend(core.from_text(bits[right:], -1))
        pos = end
    return core.normalize(state)


def collision_pair(radius, depth=0):
    """Return balanced words with equal radius descriptors, unequal H targets.

    Put s=radius+depth+3. The first H keeps precisely tail[s-1:] and produces
    a nested leaf of length 2s, so later H passes are literal simultaneous P.
    The initial outer delimiters collapse at horizon depth+2, to 1 for x and
    0 for y. Both initial tails have one zero hidden from the radius halo.
    """
    _bounded_integer(radius, 0, MAX_HALO-1, 'radius')
    _bounded_integer(depth, 0, MAX_DEPTH, 'depth')
    span = radius + depth + 3
    tails = ('1'*radius + '0' + '1'*(depth+radius+2),
             '1'*(depth+radius+2) + '0' + '1'*radius)
    prefix = '('*(depth+1) + '1'*(radius+2) + '(' + '1'*(depth+radius+1) + ')'
    suffix = ')'*(depth+1)
    words = [prefix + tail + suffix for tail in tails]
    return dict(x=words[0], y=words[1], geometry=[4*span-1, 2*span, span],
                horizons=depth+2, radius=radius, depth=depth,
                tail_start=2*span, selected_tail_start=span-1,
                target_open=0, target_close=len(words[0])-1)


def cases():
    """The fixed 2,264-case bank, including no-cut and lossless controls.

    U enumerates every centre position of the single zero, not a selected
    favourable pair. E isolates abstract excess; D is a directed h=3 witness.
    New dictionaries are constructed on each call, with no cached predictions.
    """
    result = []

    def add(panel, text, geometry, halos, radius, depth, assignment, horizons):
        for halo in halos:
            name = f'{panel}-r{radius:03d}-d{depth:02d}-j{assignment:02d}-h{halo}'
            result.append(dict(name=name, panel=panel, text=text,
                               geometry=list(geometry), halo=halo, horizons=horizons,
                               family_r=radius, depth=depth, assignment=assignment))

    for radius in RADII:
        halos = (-1, radius, radius+1)
        for depth in DEPTHS:
            pair = collision_pair(radius, depth)
            length = depth + 2*radius + 3
            prefix = pair['x'][:pair['tail_start']]
            suffix = ')'*(depth+1)
            for assignment in range(depth+3):
                zero = radius+assignment
                text = prefix + '1'*zero + '0' + '1'*(length-zero-1) + suffix
                add('U', text, pair['geometry'], halos, radius, depth, assignment, depth+2)
                add('U_no_cut', text, (len(text)+1, len(text)+1, 1),
                    halos, radius, depth, assignment, depth+2)
        for assignment, middle in enumerate(('01', '10')):
            text = '((' + '1'*(radius+1) + ')' + '1'*radius + middle + '1'*radius + ')'
            add('E', text, (3*radius+8, 2*radius+5, 1), halos, radius, 0, assignment, 2)
            add('E_no_cut', text, (len(text)+1, len(text)+1, 1),
                halos, radius, 0, assignment, 2)
    for assignment, text in enumerate(('(11((11))0011)', '(11((11))0101)')):
        add('D', text, (128, 8, 5), (-1, 0, 1, 2), 1, 1, assignment, 3)
    return result
