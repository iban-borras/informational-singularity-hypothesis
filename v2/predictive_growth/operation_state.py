"""Reduced operation states. Decoders see serialized records, never a source oracle."""
from dataclasses import dataclass
import struct


HEADER = struct.Struct('<8sBiI')
J_RECORD = struct.Struct('<QQQqqqQQQQBB')
COUNTS = struct.Struct('<QQ')
MAGIC = b'HSIOPST1'
KINDS = ('D', 'J', 'L')
PARENS = ('', '(', ')')


def natural(value):
    if type(value) is not int or not 0 <= value < 2**63:
        raise ValueError('Expected a nonnegative 63-bit integer')
    return value


@dataclass(frozen=True, slots=True)
class Summary:
    chars: int = 0
    bits: int = 0
    ones: int = 0
    delta: int = 0
    low: int = 0
    high: int = 0
    head: int = 0
    head_ones: int = 0
    tail: int = 0
    tail_ones: int = 0
    first: str = ''
    last: str = ''

    def __post_init__(self):
        for name in ('chars', 'bits', 'ones', 'head', 'head_ones', 'tail', 'tail_ones'):
            natural(getattr(self, name))
        for name in ('delta', 'low', 'high'):
            value = getattr(self, name)
            if type(value) is not int or not -2**63 < value < 2**63:
                raise ValueError('Invalid signed depth')
        parens = self.chars - self.bits
        if (not 0 <= self.ones <= self.bits <= self.chars
                or not self.low <= min(0, self.delta) <= max(0, self.delta) <= self.high
                or self.high - self.low > parens or (parens - self.delta) % 2
                or not 0 <= self.head_ones <= self.head <= self.bits
                or not 0 <= self.tail_ones <= self.tail <= self.bits
                or self.first not in PARENS or self.last not in PARENS):
            raise ValueError('Inconsistent join summary')
        if parens == 0:
            if (self.first or self.last or self.delta or self.low or self.high
                    or (self.head, self.tail) != (self.bits, self.bits)
                    or (self.head_ones, self.tail_ones) != (self.ones, self.ones)):
                raise ValueError('Invalid binary-only summary')
        elif (not self.first or not self.last or self.head + self.tail > self.bits
              or self.head_ones + self.tail_ones > self.ones
              or self.head - self.head_ones + self.tail - self.tail_ones > self.bits - self.ones):
            raise ValueError('Invalid boundary runs')


@dataclass(frozen=True, slots=True)
class Run:
    bits: int
    ones: int

    def __post_init__(self):
        if not 0 <= natural(self.ones) <= natural(self.bits) or self.bits == 0:
            raise ValueError('Run must have positive length and valid ones')


def run_summary(bits, ones):
    return Summary(bits, bits, ones, 0, 0, 0, bits, ones, bits, ones)


def token_summary(token):
    if isinstance(token, Summary):
        return token
    if isinstance(token, Run):
        return run_summary(token.bits, token.ones)
    if token == '(':
        return Summary(1, 0, 0, 1, 0, 1, first='(', last='(')
    if token == ')':
        return Summary(1, 0, 0, -1, -1, 0, first=')', last=')')
    raise ValueError('Invalid frontier record')


def join(a, b):
    if not a.chars:
        return b
    if not b.chars:
        return a
    return Summary(a.chars + b.chars, a.bits + b.bits, a.ones + b.ones,
                   a.delta + b.delta, min(a.low, a.delta + b.low),
                   max(a.high, a.delta + b.high),
                   a.head if a.first else a.chars + b.head,
                   a.head_ones if a.first else a.ones + b.head_ones,
                   b.tail if b.last else a.tail + b.chars,
                   b.tail_ones if b.last else a.tail_ones + b.ones,
                   a.first or b.first, b.last or a.last)


def normalize(records):
    out = []
    for token in records:
        s = token_summary(token)
        if not s.chars:
            continue
        if not s.first:
            token = Run(s.bits, s.ones)
        if isinstance(token, Run) and out and isinstance(out[-1], Run):
            previous = out.pop()
            token = Run(previous.bits + token.bits, previous.ones + token.ones)
        out.append(token)
    return tuple(out)


@dataclass(frozen=True, slots=True)
class State:
    kind: str
    depth: int
    records: tuple

    def __post_init__(self):
        if self.kind not in KINDS or type(self.depth) is not int or type(self.records) is not tuple:
            raise ValueError('Invalid state header')
        if self.kind == 'D':
            if self.depth != -1 or len(self.records) != 2:
                raise ValueError('Invalid density state')
            bits, ones = map(natural, self.records)
            if ones > bits:
                raise ValueError('Density count exceeds support')
        elif self.kind == 'J':
            if self.depth != -1 or len(self.records) != 1 or not isinstance(self.records[0], Summary):
                raise ValueError('Invalid join state')
        elif not 0 <= self.depth <= 64 or normalize(self.records) != self.records:
            raise ValueError('Invalid or noncanonical frontier')


def summary(state):
    if state.kind == 'D':
        return None
    if state.kind == 'J':
        return state.records[0]
    result = Summary()
    for token in state.records:
        result = join(result, token_summary(token))
    return result


def counts(state):
    s = summary(state)
    return state.records if s is None else (s.bits, s.ones)


def summarize_text(text):
    result = Summary()
    for ch in text:
        result = join(result, run_summary(1, int(ch)) if ch in '01' else token_summary(ch))
    return result


def from_text(text, kind='L', depth=0):
    """Bounded synthetic encoder; not a full-snapshot parser or an HSI adapter."""
    if not isinstance(text, str) or len(text) > 200_000 or any(ch not in '01()' for ch in text):
        raise ValueError('Only bounded synthetic structural words are accepted')
    if kind == 'D':
        return State('D', -1, (text.count('0') + text.count('1'), text.count('1')))
    if kind == 'J':
        return State('J', -1, (summarize_text(text),))
    if kind != 'L' or type(depth) is not int or not 0 <= depth <= 64:
        raise ValueError('Invalid structural cut depth')
    stack, pairs = [], {}
    for i, ch in enumerate(text):
        if ch == '(':
            stack.append(i)
        elif ch == ')' and stack:
            pairs[stack.pop()] = i
    records, i, level = [], 0, 0
    while i < len(text):
        ch = text[i]
        if ch in '01':
            end = i + 1
            while end < len(text) and text[end] in '01':
                end += 1
            records.append(Run(end - i, text.count('1', i, end)))
            i = end
        elif ch == '(' and i in pairs and level >= depth:
            end = pairs[i] + 1
            records.append(summarize_text(text[i:end]))
            i = end
        else:
            records.append(ch)
            level = level + 1 if ch == '(' else max(0, level - 1)
            i += 1
    return State('L', depth, normalize(records))


@dataclass(frozen=True, slots=True)
class Result:
    state: State | None
    reason: str = ''

    @property
    def status(self):
        return 'exact-state-update' if self.state is not None else 'unresolved'


def _frontier(state):
    return normalize(state.records) if state.kind == 'L' else normalize((summary(state),))


def _output(state, records):
    value = State('L', max(0, state.depth), normalize(records))
    return value if state.kind == 'L' else State('J', -1, (summary(value),))


def concat(left, right):
    if (left.kind, left.depth) != (right.kind, right.depth):
        raise ValueError('Concatenation requires the same state family and cut depth')
    if left.kind == 'D':
        return State('D', -1, tuple(a + b for a, b in zip(left.records, right.records)))
    if left.kind == 'J':
        return State('J', -1, (join(summary(left), summary(right)),))
    return State('L', left.depth, normalize(left.records + right.records))


def prune(state):
    if state.kind == 'D':
        return Result(None, 'density-has-no-structural-eligibility')
    source, output, i = _frontier(state), [], 0
    while i < len(source):
        token = source[i]
        # Match INPUT records only: a parent exposed by collapse waits a pass.
        if (token == '(' and i + 2 < len(source) and isinstance(source[i + 1], Run)
                and source[i + 2] == ')'):
            run = source[i + 1]
            output.append(Run(1, int(run.bits == run.ones)))
            i += 3
            continue
        if isinstance(token, Summary):
            if (token.chars == token.bits + 2 and token.bits > 0
                    and token.first == '(' and token.last == ')'
                    and token.head == token.tail == 0):
                output.append(Run(1, int(token.bits == token.ones)))
            else:
                return Result(None, 'opaque-interior-pruning-not-determined')
        else:
            output.append(token)
        i += 1
    return Result(_output(state, output))


def slice_chars(state, start, stop):
    """Whole records and homogeneous runs are sliceable; mixed subruns are not."""
    natural(start)
    natural(stop)
    if state.kind == 'D':
        return Result(None, 'density-has-no-structural-coordinates')
    if not 0 <= start <= stop <= summary(state).chars:
        raise ValueError('Slice outside structural character support')
    if start == 0 and stop == summary(state).chars:
        return Result(state)
    output, pos = [], 0
    for token in _frontier(state):
        s = token_summary(token)
        a, b = max(start, pos), min(stop, pos + s.chars)
        if a < b:
            if a == pos and b == pos + s.chars:
                output.append(token)
            elif isinstance(token, Run) and token.ones in (0, token.bits):
                output.append(Run(b - a, b - a if token.ones else 0))
            else:
                return Result(None, 'mixed-run-or-opaque-slice-not-determined')
        pos += s.chars
    return Result(_output(state, output))


def last_zero(state):
    """Return (known, position); unknown is distinct from the empty zero prefix."""
    if state.kind == 'D':
        return False, None
    s = summary(state)
    if s.delta == 0:
        return True, s.chars
    position, depth = s.chars, s.delta
    for token in reversed(_frontier(state)):
        part = token_summary(token)
        start_depth = depth - part.delta
        if depth == 0:
            return True, position
        if part.low <= -start_depth <= part.high:
            if isinstance(token, Summary):
                return False, None
            if start_depth == 0:
                return True, position - part.chars
        depth, position = start_depth, position - part.chars
    return True, 0


def hybrid(state, ram_chars, max_chunk, overlap):
    """Historical dispatch on retained records only; never ask for a hidden slice."""
    if not 0 < overlap < max_chunk or ram_chars < 1:
        raise ValueError('Invalid historical character geometry')
    if state.kind == 'D':
        return Result(None, 'density-has-no-structural-coordinates')
    size, pos, output = summary(state).chars, 0, _output(state, ())
    while pos < size:
        end = min(pos + ram_chars, size)
        part = slice_chars(state, pos, end)
        if part.state is None:
            return part
        cut = end - pos
        if cut == ram_chars:
            known, cut = last_zero(part.state)
            if not known:
                return Result(None, 'last-depth-zero-cut-not-determined')
            cut = cut or end - pos
        part = slice_chars(part.state, 0, cut)
        if part.state is None:
            return part
        local = 0
        while local < cut:
            stop = min(local + max_chunk, cut)
            chunk = slice_chars(part.state, local, stop)
            if chunk.state is None:
                return chunk
            advanced = prune(chunk.state)
            if advanced.state is None:
                return advanced
            result = advanced.state
            if local and summary(result).chars > overlap:
                trimmed = slice_chars(result, overlap, summary(result).chars)
                if trimmed.state is None:
                    return trimmed
                result = trimmed.state
            output = concat(output, result)
            local = stop - overlap if stop < cut else stop
        pos += cut
    return Result(output)


def _pack_summary(value):
    return J_RECORD.pack(*(getattr(value, f) for f in tuple(Summary.__dataclass_fields__)[:10]),
                         PARENS.index(value.first), PARENS.index(value.last))


def encode(state):
    count = len(state.records) if state.kind == 'L' else 1
    data = bytearray(HEADER.pack(MAGIC, KINDS.index(state.kind), state.depth, count))
    if state.kind == 'D':
        data.extend(COUNTS.pack(*state.records))
    elif state.kind == 'J':
        data.extend(_pack_summary(summary(state)))
    else:
        for token in state.records:
            if isinstance(token, Run):
                data.extend(b'\x00' + COUNTS.pack(token.bits, token.ones))
            elif isinstance(token, Summary):
                data.extend(b'\x03' + _pack_summary(token))
            else:
                data.append(PARENS.index(token))
    return bytes(data)


def decode(data, budget):
    if type(data) is not bytes or len(data) > natural(budget) or len(data) > 16 * 2**20:
        raise ValueError('Serialized state exceeds byte budget')
    pos = 0

    def take(fmt):
        nonlocal pos
        result = fmt.unpack_from(data, pos)
        pos += fmt.size
        return result

    def read_summary():
        v = take(J_RECORD)
        return Summary(*v[:10], PARENS[v[10]], PARENS[v[11]])

    try:
        magic, kind_id, depth, n = take(HEADER)
        if magic != MAGIC or kind_id >= len(KINDS) or n > 200_000:
            raise ValueError('Invalid serialized state header')
        kind = KINDS[kind_id]
        if kind != 'L' and n != 1:
            raise ValueError('Wrong state record count')
        if kind == 'D':
            records = take(COUNTS)
        elif kind == 'J':
            records = (read_summary(),)
        else:
            parts = []
            for _ in range(n):
                tag = data[pos]
                pos += 1
                if tag == 0:
                    parts.append(Run(*take(COUNTS)))
                elif tag in (1, 2):
                    parts.append(PARENS[tag])
                elif tag == 3:
                    parts.append(read_summary())
                else:
                    raise ValueError('Unknown frontier record tag')
            records = tuple(parts)
        if pos != len(data):
            raise ValueError('Trailing bytes in state')
        return State(kind, depth, records)
    except (struct.error, IndexError) as exc:
        raise ValueError('Truncated or malformed state') from exc
