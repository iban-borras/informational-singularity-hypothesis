"""One verified v33 pass yielding only integer counts for fixed windows."""
from bisect import bisect_right
import gzip
import time
from pathlib import Path

import numpy as np

from v2.growth_forecast.scan import BITS, SIZES, HashingReader, decode


def count_windows(source, spec, windows, cells=256, progress=None, chunk_bytes=16 << 20):
    source = Path(source)
    if not 1 <= chunk_bytes <= 16 << 20 or not windows or cells < 1:
        raise ValueError('Invalid streaming scan configuration')
    if any(not 0 <= a < b <= spec['observable'] for a, b in windows):
        raise ValueError('Window outside certified observable support')
    if any(windows[i][1] > windows[i + 1][0] for i in range(len(windows) - 1)):
        raise ValueError('Windows must be disjoint and ordered')
    cell_bounds = [[a + i * (b - a) // cells for i in range(cells + 1)]
                   for a, b in windows]
    ranges = [(edges[i], edges[i + 1], j, i)
              for j, edges in enumerate(cell_bounds) for i in range(cells)]
    if any(a >= b for a, b, _, _ in ranges):
        raise ValueError('Zero-width measurement cell')
    stops = [b for _, b, _, _ in ranges]
    counts = np.zeros((len(windows), cells), dtype=np.int64)
    stat = source.stat()
    if stat.st_size != spec['compressed']:
        raise ValueError('Certified compressed source size mismatch')
    packed_total = (spec['structural'] + 3) // 4
    decode(np.array([0], dtype=np.uint8), 4, BITS, SIZES)
    started = time.monotonic()
    packed = structural = position = 0
    with source.open('rb') as raw:
        hashed = HashingReader(raw)
        with gzip.GzipFile(fileobj=hashed, mode='rb') as stream:
            while packed < packed_total:
                block = stream.read(min(chunk_bytes, packed_total - packed))
                if not block:
                    raise ValueError('Premature end of certified packed source')
                valid = min(len(block) * 4, spec['structural'] - structural)
                if valid % 4 and block[-1] & ((1 << (2 * (4 - valid % 4))) - 1):
                    raise ValueError('Nonzero v33 padding')
                bits = decode(np.frombuffer(block, dtype=np.uint8), valid, BITS, SIZES)
                end = position + len(bits)
                if end > spec['observable']:
                    raise ValueError('Observable length exceeded certificate')
                index = bisect_right(stops, position)
                while index < len(ranges) and ranges[index][0] < end:
                    a, b, j, i = ranges[index]
                    lo, hi = max(position, a), min(end, b)
                    if lo < hi:
                        counts[j, i] += int(bits[lo - position:hi - position].sum(dtype=np.int64))
                    index += 1
                packed += len(block)
                structural += valid
                position = end
                if progress is not None:
                    progress(packed, packed_total, position, time.monotonic() - started)
            if stream.read(1):
                raise ValueError('Unexpected trailing packed data')
        compressed_sha = hashed.hash.hexdigest().upper()
        if hashed.bytes_read != stat.st_size:
            raise ValueError('Compressed source was not fully accounted for')
    after = source.stat()
    if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Source changed during measurement')
    if (structural != spec['structural'] or position != spec['observable']
            or compressed_sha != spec['expected_sha256'].upper()):
        raise ValueError('Certified source identity or length mismatch')
    return dict(counts=counts.tolist(), compressed_sha256=compressed_sha,
                structural_symbols=structural, observable_bits=position,
                packed_bytes=packed, elapsed_seconds=time.monotonic() - started)
