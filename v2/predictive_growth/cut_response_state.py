"""B6o exact masks and conservative zero intervals for historical H.

No source callbacks, oracle imports or future operation tables. The codec is
HSICUT01 followed by canonical unsigned 64-bit LEB128 integers and byte tags.
"""

MAGIC = b'HSICUT01'
MAX_CHARS = 16_384
MAX_TOKENS = 32_768
MAX_BYTES = 4 * 1024 * 1024
MAX_INTEGER = (1 << 64) - 1


class ResourceLimit(ValueError):
    """A declared state/codec ceiling was exceeded, not a scientific failure."""


def _integer(value, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_INTEGER:
        raise ValueError('Expected an unsigned 64-bit integer in range')
    return value


def _length(token):
    return token[1] if token[0] == 'r' else 1


def _homogeneous(token):
    return token[0] == 'r' and token[2] == token[3] and token[2] in (0, token[1])


def _append(output, token):
    if (output and _homogeneous(output[-1]) and _homogeneous(token)
            and (output[-1][2] == 0) == (token[2] == 0)):
        for index in (1, 2, 3):
            output[-1][index] += token[index]
    else:
        if len(output) >= MAX_TOKENS:
            raise ResourceLimit('State token limit exceeded')
        output.append(token)


def normalize(state):
    """Validate/copy; only adjacent homogeneous runs of equal value merge."""
    if type(state) is not list:
        raise ValueError('State must be a list of tokens')
    if len(state) > MAX_TOKENS:
        raise ResourceLimit('State token limit exceeded')
    output, chars = [], 0
    for token in state:
        if type(token) is not list or not token or type(token[0]) is not str:
            raise ValueError('Malformed state token')
        if token[0] == 'r' and len(token) == 4:
            length, low, high = (_integer(value) for value in token[1:])
            if length == 0 or not 0 <= low <= high <= length:
                raise ValueError('Invalid run length or zero interval')
            copy = ['r', length, low, high]
        elif token[0] == 'p' and len(token) == 3 and token[1] in ('(', ')'):
            copy = ['p', token[1], _integer(token[2])]
        else:
            raise ValueError('Malformed state token')
        chars += _length(copy)
        if chars > MAX_CHARS:
            raise ResourceLimit('State character limit exceeded')
        _append(output, copy)
    return output


def from_text(text, halo=0):
    """Encode arbitrary finite 01() words; halo=-1 retains exact binary RLE."""
    if type(text) is not str or type(halo) is not int or halo not in (-1, 0, 1, 2):
        raise ValueError('Expected text and halo in {-1,0,1,2}')
    if len(text) > MAX_CHARS:
        raise ResourceLimit('Source character limit exceeded')
    output, pos = [], 0

    def exact(bits):
        for bit in bits:
            zero = int(bit == '0')
            _append(output, ['r', 1, zero, zero])

    while pos < len(text):
        if text[pos] in '()':
            _append(output, ['p', text[pos], pos])
            pos += 1
        elif text[pos] in '01':
            end = pos + 1
            while end < len(text) and text[end] in '01':
                end += 1
            bits = text[pos:end]
            if halo == -1:
                exact(bits)
            else:
                left = min(halo, len(bits))
                right = max(left, len(bits) - halo)
                exact(bits[:left])
                if right > left:
                    zeros = bits[left:right].count('0')
                    _append(output, ['r', right - left, zeros, zeros])
                exact(bits[right:])
            pos = end
        else:
            raise ValueError('Source alphabet must be 01()')
    return normalize(output)


def _uvarint(value):
    value, output = _integer(value), bytearray()
    while value >= 128:
        output.append((value & 127) | 128)
        value >>= 7
    output.append(value)
    return output


def encode(state):
    state = normalize(state)
    output = bytearray(MAGIC) + _uvarint(len(state))
    for token in state:
        if token[0] == 'p':
            output.append(0 if token[1] == '(' else 1)
            output.extend(_uvarint(token[2]))
        else:
            output.append(2)
            for value in token[1:]:
                output.extend(_uvarint(value))
        if len(output) > MAX_BYTES:
            raise ResourceLimit('Encoded byte limit exceeded')
    if len(output) > MAX_BYTES:
        raise ResourceLimit('Encoded byte limit exceeded')
    return bytes(output)


def decode(data):
    if type(data) is not bytes:
        raise ValueError('Encoded state must be bytes')
    if len(data) > MAX_BYTES:
        raise ResourceLimit('Encoded byte limit exceeded')
    if not data.startswith(MAGIC) or len(data) <= len(MAGIC):
        raise ValueError('Invalid or truncated state header')
    pos = len(MAGIC)

    def byte():
        nonlocal pos
        if pos >= len(data):
            raise ValueError('Truncated state')
        value = data[pos]
        pos += 1
        return value

    def integer():
        value = 0
        for index in range(10):
            item = byte()
            if index == 9 and item > 1:
                raise ValueError('Unsigned varint overflow')
            value |= (item & 127) << (7 * index)
            if item < 128:
                if index and item == 0:
                    raise ValueError('Noncanonical unsigned varint')
                return value
        raise ValueError('Unsigned varint overflow')

    count = integer()
    if count > MAX_TOKENS:
        raise ResourceLimit('State token limit exceeded')
    state = []
    for _ in range(count):
        tag = byte()
        if tag in (0, 1):
            state.append(['p', '(' if tag == 0 else ')', integer()])
        elif tag == 2:
            state.append(['r', integer(), integer(), integer()])
        else:
            raise ValueError('Unknown state tag')
    if pos != len(data):
        raise ValueError('Trailing encoded bytes')
    if normalize(state) != state:
        raise ValueError('Noncanonical adjacent homogeneous runs')
    return state


def size(state):
    return sum(_length(token) for token in normalize(state))


def zero_bounds(state):
    runs = [token for token in normalize(state) if token[0] == 'r']
    return sum(token[2] for token in runs), sum(token[3] for token in runs)


def bracket_trace(state):
    output, pos = [], 0
    for token in normalize(state):
        if token[0] == 'p':
            output.append([pos, token[1], token[2]])
        pos += _length(token)
    return output


def _slice(state, start, stop):
    output, pos = [], 0
    for token in state:
        length = _length(token)
        taken = min(stop, pos + length) - max(start, pos)
        if taken > 0:
            if token[0] == 'p':
                _append(output, token[:])
            else:
                low = max(0, token[2] - (length - taken))
                high = min(taken, token[3])
                _append(output, ['r', taken, low, high])
        pos += length
        if pos >= stop:
            break
    return output


def _last_zero(state):
    depth, pos, last = 0, 0, 0
    for token in state:
        pos += _length(token)
        if token[0] == 'p':
            depth += 1 if token[1] == '(' else -1
        if depth == 0:
            last = pos
    return last


def _prune(state, block, chunk):
    output, events, index, input_pos, output_pos = [], [], 0, 0, 0
    while index < len(state):
        token = state[index]
        stop, length, low, high = index + 1, 0, 0, 0
        if token[0] == 'p' and token[1] == '(':
            while stop < len(state) and state[stop][0] == 'r':
                run = state[stop]
                length += run[1]
                low += run[2]
                high += run[3]
                stop += 1
            if length and stop < len(state) and state[stop][:2] == ['p', ')']:
                values = [0] if low else [1] if high == 0 else [0, 1]
                out = ['r', 1, int(values == [0]), int(values != [1])]
                start = block + chunk + input_pos
                event = dict(block=block, chunk=chunk, start=start, stop=start + length + 2,
                             open=token[2], close=state[stop][2], values=values, kept=True)
                events.append((event, output_pos))
                _append(output, out)
                input_pos += length + 2
                output_pos += 1
                index = stop + 1
                continue
        _append(output, token[:])
        input_pos += _length(token)
        output_pos += _length(token)
        index += 1
    return output, events, output_pos


def hybrid(state, geometry, guard=None):
    """Exact H dispatch, conservative values; optional guard runs per chunk."""
    if type(geometry) not in (list, tuple) or len(geometry) != 3:
        raise ValueError('Geometry must be (outer, inner, overlap)')
    outer, inner, overlap = (_integer(value, minimum=1) for value in geometry)
    if overlap >= inner:
        raise ValueError('Overlap must be strictly smaller than inner chunk')
    if guard is not None and not callable(guard):
        raise ValueError('Guard must be callable')
    source = normalize(state)
    total = sum(_length(token) for token in source)
    output, events, schedule, pos, output_size = [], [], [], 0, 0
    while pos < total:
        end = min(pos + outer, total)
        part = _slice(source, pos, end)
        cut = (_last_zero(part) or end - pos) if end - pos == outer else end - pos
        part = _slice(part, 0, cut)
        local = 0
        while local < cut:
            if guard is not None:
                guard()
            stop = min(local + inner, cut)
            full, collapsed, post_size = _prune(_slice(part, local, stop), pos, local)
            drop = overlap if local and post_size > overlap else 0
            kept_size = post_size - drop
            if output_size + kept_size > MAX_CHARS:
                raise ResourceLimit('H output character limit exceeded')
            for token in _slice(full, drop, post_size):
                _append(output, token)
            for event, offset in collapsed:
                event['kept'] = offset >= drop
                events.append(event)
            schedule.append([pos, end, pos + cut, pos + local, pos + stop, drop,
                             output_size, output_size + kept_size])
            output_size += kept_size
            local = stop - overlap if stop < cut else stop
        pos += cut
    return output, events, schedule
