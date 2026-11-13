"""B6n external-context response states; no source or oracle access.

The codec is MSB-first, with zero padding only in its last byte. Resource
limits are explicit: 128 group levels, 10,000 nodes, one million template
characters, 4 MiB encoded bytes and 256-bit positive gamma integers.
"""

MAGIC = b'HSICR001'
MAX_DEPTH = 128
MAX_NODES = 10_000
MAX_TEMPLATE_CHARS = 1_000_000
MAX_BYTES = 4 * 1024 * 1024
MAX_INTEGER_BITS = 256
MAX_INTEGER = (1 << MAX_INTEGER_BITS) - 1


def _integer(value, minimum=0, maximum=MAX_INTEGER):
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('Integer outside the declared range')
    return value


def _append(nodes, node):
    if node[0] == 'run' and nodes and nodes[-1][0] == 'run':
        nodes[-1][1] &= node[1]
        return 0
    else:
        nodes.append(node)
        return 1


def normalize(forest):
    """Validate and copy a forest, merging adjacent run classes."""
    seen, count = set(), 0

    def visit(nodes, depth):
        nonlocal count
        if type(nodes) is not list or depth > MAX_DEPTH:
            raise ValueError('Expected a forest within the depth limit')
        if len(nodes) > MAX_NODES - count:
            raise ValueError('Node limit exceeded')
        result = []
        for node in nodes:
            count += 1
            if count > MAX_NODES:
                raise ValueError('Node limit exceeded')
            if type(node) is not list or not node or type(node[0]) is not str:
                raise ValueError('Malformed node')
            kind = node[0]
            if kind == 'run' and len(node) == 2:
                copy = ['run', _integer(node[1], maximum=1)]
            elif kind == 'clock' and len(node) == 2:
                copy = ['clock', _integer(node[1], minimum=1)]
            elif kind == 'group' and len(node) == 3:
                label = _integer(node[1], maximum=MAX_INTEGER - 1)
                if label in seen:
                    raise ValueError('Duplicate context id')
                seen.add(label)
                children = visit(node[2], depth + 1)
                if not children:
                    raise ValueError('Empty context group')
                copy = ['group', label, children]
            else:
                raise ValueError('Malformed node')
            _append(result, copy)
        return result

    return visit(forest, 0)


def parse_context(template, heights):
    """Parse ASCII 01()AB; assign occurrence ids in zero-based preorder."""
    if type(template) is not str or len(template) > MAX_TEMPLATE_CHARS:
        raise ValueError('Template exceeds the declared limit or is not text')
    if type(heights) is not dict or any(key not in ('A', 'B') for key in heights):
        raise ValueError('Heights must map A/B to positive integers')
    for value in heights.values():
        _integer(value, minimum=1)
    forest, label, count = [], 0, 0
    stack = [forest]
    for char in template:
        if char in '01':
            count += _append(stack[-1], ['run', int(char)])
        elif char in ('A', 'B'):
            if char not in heights:
                raise ValueError('Missing core height')
            stack[-1].append(['clock', heights[char]])
            count += 1
        elif char == '(':
            if len(stack) > MAX_DEPTH:
                raise ValueError('Context depth limit exceeded')
            children = []
            stack[-1].append(['group', label, children])
            stack.append(children)
            label += 1
            count += 1
        elif char == ')':
            if len(stack) == 1 or not stack[-1]:
                raise ValueError('Unmatched close or empty context group')
            stack.pop()
        else:
            raise ValueError('Template alphabet is 01()AB')
        if count > MAX_NODES:
            raise ValueError('Node limit exceeded')
    if len(stack) != 1:
        raise ValueError('Unmatched open context group')
    return normalize(forest)


def _gamma(value):
    binary = format(_integer(value, minimum=1), 'b')
    return '0' * (len(binary) - 1) + binary


def _payload(forest):
    forest = normalize(forest)
    parts = [_gamma(len(forest) + 1)]

    def emit(nodes):
        for node in nodes:
            if node[0] == 'run':
                parts.append('00' if node[1] else '01')
            elif node[0] == 'clock':
                parts.extend(('10', _gamma(node[1])))
            else:
                parts.extend(('11', _gamma(node[1] + 1), _gamma(len(node[2]) + 1)))
                emit(node[2])

    emit(forest)
    bits = ''.join(parts)
    if len(MAGIC) + (len(bits) + 7) // 8 > MAX_BYTES:
        raise ValueError('Encoded byte limit exceeded')
    return bits


def encode(forest):
    """Encode the normalized forest using the fixed B6n gamma codec."""
    bits = _payload(forest)
    size = (len(bits) + 7) // 8
    return MAGIC + int(bits.ljust(size * 8, '0'), 2).to_bytes(size, 'big')


def decode(data):
    """Reject malformed, noncanonical, truncated and over-limit states."""
    if type(data) is not bytes or not len(MAGIC) < len(data) <= MAX_BYTES:
        raise ValueError('Expected encoded bytes within the declared limit')
    if not data.startswith(MAGIC):
        raise ValueError('Invalid state header')
    body = data[len(MAGIC):]
    bits = format(int.from_bytes(body, 'big'), f'0{len(body) * 8}b')
    pos, count = 0, 0

    def read(size):
        nonlocal pos
        if pos + size > len(bits):
            raise ValueError('Truncated state')
        value = bits[pos:pos + size]
        pos += size
        return value

    def gamma():
        zeros = 0
        while read(1) == '0':
            zeros += 1
            if zeros >= MAX_INTEGER_BITS:
                raise ValueError('Gamma integer limit exceeded')
        return int('1' + read(zeros), 2)

    def nodes(size, depth):
        nonlocal count
        if depth > MAX_DEPTH or size > MAX_NODES - count:
            raise ValueError('State depth or node limit exceeded')
        result = []
        for _ in range(size):
            count += 1
            if count > MAX_NODES:
                raise ValueError('Node limit exceeded')
            tag = read(2)
            if tag in ('00', '01'):
                result.append(['run', int(tag == '00')])
            elif tag == '10':
                result.append(['clock', gamma()])
            else:
                label, children = gamma() - 1, gamma() - 1
                result.append(['group', label, nodes(children, depth + 1)])
        return result

    forest = nodes(gamma() - 1, 0)
    if len(bits) - pos > 7 or '1' in bits[pos:]:
        raise ValueError('Trailing bytes or nonzero padding')
    if normalize(forest) != forest:
        raise ValueError('Noncanonical adjacent runs')
    return forest


def advance(forest):
    """One simultaneous P response step; newly exposed parents must wait."""
    events = []

    def visit(nodes):
        result = []
        for node in nodes:
            if node[0] == 'clock':
                out = ['clock', node[1] - 1] if node[1] > 1 else ['run', 0]
            elif node[0] == 'run':
                out = node[:]
            elif all(child[0] == 'run' for child in node[2]):
                value = int(all(child[1] for child in node[2]))
                events.append({'id': node[1], 'value': value})
                out = ['run', value]
            else:
                out = ['group', node[1], visit(node[2])]
            _append(result, out)
        return result

    output = visit(normalize(forest))
    return output, sorted(events, key=lambda event: event['id'])


def _walk(forest):
    stack = list(reversed(normalize(forest)))
    while stack:
        node = stack.pop()
        yield node
        if node[0] == 'group':
            stack.extend(reversed(node[2]))


def alive(forest):
    return sorted(node[1] for node in _walk(forest) if node[0] == 'group')


def logical_bits(forest):
    """Header plus payload bits, excluding final-byte padding."""
    return 8 * len(MAGIC) + len(_payload(forest))


def node_count(forest):
    return sum(1 for _ in _walk(forest))
