"""Independent literal B6n oracle: initial character labels, then regex P.

This module never imports the response-state encoder/updater or uses heights,
core types, or prospective collapse times. Only context parentheses receive
labels; core parentheses remain anonymous throughout the literal calculation.
"""
import re


MATCH = re.compile(r'\(([01]+)\)')
MAX_CHARS = 1_000_000


def _valid_word(text):
    if not isinstance(text, str) or len(text) > MAX_CHARS:
        raise ValueError('Literal word type or character ceiling')
    stack = []
    for symbol in text:
        if symbol == '(':
            stack.append(False)
        elif symbol == ')':
            if not stack or not stack.pop():
                raise ValueError('Unbalanced or empty group')
            if stack:
                stack[-1] = True
        elif symbol in '01':
            if stack:
                stack[-1] = True
        else:
            raise ValueError('Literal alphabet must be 01()')
    if stack:
        raise ValueError('Unbalanced group')


def _annotate(template, cores):
    if not isinstance(template, str) or not isinstance(cores, dict):
        raise ValueError('Template and core mapping required')
    for name, text in cores.items():
        if not isinstance(name, str) or len(name) != 1 or not 'A' <= name <= 'Z':
            raise ValueError('Hole names must be single uppercase letters')
        _valid_word(text)
        if not text or text[0] != '(':
            raise ValueError('A core must be one nonempty wrapped word')
        depth = 0
        for index, symbol in enumerate(text):
            depth += (symbol == '(')-(symbol == ')')
            if depth == 0 and index != len(text)-1:
                raise ValueError('A core must be one wrapped word')
    tokens, stack, used, next_id = [], [], set(), 0
    for symbol in template:
        if symbol == '(':
            stack.append(next_id)
            tokens.append((symbol, next_id)); next_id += 1
        elif symbol == ')':
            if not stack:
                raise ValueError('Unbalanced context')
            tokens.append((symbol, stack.pop()))
        elif symbol in '01':
            tokens.append((symbol, None))
        elif symbol in cores:
            used.add(symbol)
            tokens.extend((char, None) for char in cores[symbol])
        else:
            raise ValueError('Unknown template symbol or missing core')
        if len(tokens) > MAX_CHARS:
            raise ValueError('Literal expansion character ceiling')
    if stack or used != set(cores):
        raise ValueError('Unbalanced context or unused core')
    _valid_word(''.join(char for char, _ in tokens))
    return tokens


def render(template, cores):
    """Expand holes literally after checking the declared nonempty-group domain."""
    return ''.join(char for char, _ in _annotate(template, cores))


def trace(template, cores, horizons=8, include_words=False):
    """Return h=0..horizons; events belong to that pass, not the full history.

    IDs are zero-based initial context preorder. Values are integer bits. Every
    pass finds all regex matches in the *old* literal word before replacing any
    of them, so newly exposed parents cannot collapse in the same pass.
    """
    if type(horizons) is not int or horizons < 0:
        raise ValueError('Horizons must be a nonnegative integer')
    tokens = _annotate(template, cores)
    result, events = [], []
    for h in range(horizons+1):
        word = ''.join(char for char, _ in tokens)
        row = dict(h=h, alive=sorted(label for char, label in tokens
                   if char == '(' and label is not None), events=events)
        if include_words:
            row['word'] = word
        result.append(row)
        if h == horizons:
            break
        following, events, cursor = [], [], 0
        for match in MATCH.finditer(word):
            following.extend(tokens[cursor:match.start()])
            value = int('0' not in match[1])
            label = tokens[match.start()][1]
            if label is not None:
                events.append(dict(id=label, value=value))
            following.append((str(value), None))
            cursor = match.end()
        tokens = following+tokens[cursor:]
        events.sort(key=lambda event: event['id'])
    return result


def literal_cost(template, cores):
    """Exact modeled bit cost of a lossless, same-label literal tree codec.

    Encoding: 8 fixed header bytes, gamma(number_of_roots+1), then preorder
    nodes. Two-bit tags distinguish a literal bit run (00), an anonymous core
    group (01), and a labeled context group (10); 11 is reserved. A run stores
    gamma(length) and every raw bit. Every group stores gamma(children+1), and
    a context group first stores gamma(initial_id+1). Runs are maximal within
    each sibling list. Gamma(k) occupies 2*floor(log2(k))+1 bits, for k>=1.
    Bytes include zero padding of the final byte. This reports a specified
    lossless comparator's cost, not the size of a JSON representation or a
    materialized comparator file. It includes all core syntax and context IDs.
    """
    roots = []
    stack = [roots]
    for char, label in _annotate(template, cores):
        if char == '(':
            node = ['group', label, []]
            stack[-1].append(node); stack.append(node[2])
        elif char == ')':
            stack.pop()
        elif stack[-1] and stack[-1][-1][0] == 'run':
            stack[-1][-1][1] += 1
        else:
            stack[-1].append(['run', 1])
    gamma = lambda value: 2*value.bit_length()-1
    logical_bits, nodes, pending = 64+gamma(len(roots)+1), 0, list(roots)
    while pending:
        node = pending.pop(); nodes += 1; logical_bits += 2
        if node[0] == 'run':
            logical_bits += gamma(node[1])+node[1]
        else:
            if node[1] is not None:
                logical_bits += gamma(node[1]+1)
            logical_bits += gamma(len(node[2])+1)
            pending.extend(node[2])
    return dict(logical_bits=logical_bits, bytes=(logical_bits+7)//8, nodes=nodes)
