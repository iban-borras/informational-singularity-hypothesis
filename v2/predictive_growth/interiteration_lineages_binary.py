"""Independent B6ag binary reader with an explicit byte budget; original reader preserved."""
import struct
from .source_provenance_verify import NODE_LIMIT, require


def binary(payload, arena, max_bytes=16 << 20):
    require(isinstance(payload, bytes) and 24 <= len(payload) <= max_bytes, 'Independent binary size')
    magic, version, count, root, flags = struct.unpack_from('<8sIIII', payload)
    require(magic == b'HSIOPSD2' and version == 1 and flags == 0 and root == count-1
            and 0 < count <= min(NODE_LIMIT, len(payload)-24), 'Independent binary header')
    rows, pos = [], 24
    try:
        for _ in range(count):
            tag = payload[pos]; pos += 1
            data = None
            if tag == 3:
                data = struct.unpack_from('<QQ', payload, pos); pos += 16
            elif tag == 5:
                data = struct.unpack_from('<II', payload, pos); pos += 8
            require(tag in (0, 1, 2, 3, 5), 'Independent binary opaque tag')
            rows.append((tag, data))
    except (IndexError, struct.error) as exc:
        raise ValueError('Independent binary truncated') from exc
    require(pos == len(payload), 'Independent binary trailing bytes')
    ids = arena.records(rows)
    seen, stack = set(), [root]
    while stack:
        i = stack.pop()
        if i not in seen:
            seen.add(i)
            if rows[i][0] == 5:
                stack.extend(rows[i][1])
    require(len(seen) == count, 'Independent binary unreachable records')
    return rows, ids, root

