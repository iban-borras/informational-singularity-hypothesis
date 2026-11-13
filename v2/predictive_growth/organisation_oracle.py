"""Small explicit-string lineage oracle; no compressed-trace imports."""
import re


MATCH = re.compile(r'\([01]+\)')


def labelled_source(text, origin):
    if len(text) > 200_000:
        raise ValueError('Explicit oracle is limited to 200,000 characters')
    result, bit = [], 0
    for symbol in text:
        result.append((symbol, 'copied', origin, bit if symbol in '01' else None))
        bit += symbol in '01'
    return result


def pass_once(labelled):
    text = ''.join(row[0] for row in labelled)
    result, cursor = [], 0
    for match in MATCH.finditer(text):
        result.extend(labelled[cursor:match.start()])
        value = str(int('0' not in match.group()[1:-1]))
        support = tuple((row[2], row[3]) for row in labelled[match.start():match.end()]
                        if row[3] is not None)
        result.append((value, 'transformed', support, None))
        cursor = match.end()
    result.extend(labelled[cursor:])
    return result


def hybrid(labelled, ram_chars, max_chunk, overlap):
    if not 0 < overlap < max_chunk or ram_chars < 1:
        raise ValueError('Invalid historical geometry')
    result, pos = [], 0
    while pos < len(labelled):
        end = min(pos + ram_chars, len(labelled))
        data = labelled[pos:end]
        cut = len(data)
        if len(data) == ram_chars:
            depth, last = 0, 0
            for index, row in enumerate(data, 1):
                depth += (row[0] == '(') - (row[0] == ')')
                if depth == 0:
                    last = index
            cut = last or len(data)
        part, local = data[:cut], 0
        while local < len(part):
            chunk_end = min(local + max_chunk, len(part))
            output = pass_once(part[local:chunk_end])
            if local > 0 and len(output) > overlap:
                output = output[overlap:]
            result.extend(output)
            local = chunk_end - overlap if chunk_end < len(part) else chunk_end
        pos += cut
    return result


def observable(labelled):
    return [row for row in labelled if row[0] in '01']
