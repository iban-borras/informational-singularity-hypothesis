"""Bounded v33 streaming: exact counts and observable-content certificates."""
import gzip
import hashlib
import time
from pathlib import Path

import numpy as np
from numba import njit

from v2.predictive_growth.runtime import atomic, digest, read, sha
from .spec import partition


def lookup_tables():
    bits = np.zeros((256, 4), dtype=np.uint8)
    sizes = np.zeros(256, dtype=np.int64)
    for byte in range(256):
        values = [(byte >> shift) & 3 for shift in (6, 4, 2, 0)]
        obs = [x for x in values if x < 2]
        bits[byte, :len(obs)] = obs
        sizes[byte] = len(obs)
    return bits, sizes


BITS, SIZES = lookup_tables()


@njit(cache=True)
def decode(raw, valid_symbols, bits, sizes):
    """One table lookup per packed byte; no Python loop over source symbols."""
    out = np.empty(len(raw)*4+4, dtype=np.uint8)
    written = 0
    whole = valid_symbols//4
    for i in range(whole):
        byte = raw[i]
        out[written] = bits[byte, 0]
        out[written+1] = bits[byte, 1]
        out[written+2] = bits[byte, 2]
        out[written+3] = bits[byte, 3]
        written += sizes[byte]
    if valid_symbols % 4:
        byte = raw[whole]
        for j in range(valid_symbols % 4):
            code = (byte >> (6-2*j)) & 3
            if code < 2:
                out[written] = code
                written += 1
    return out[:written]


class HashingReader:
    def __init__(self, file):
        self.file, self.hash = file, hashlib.sha256()
        self.bytes_read = 0

    def read(self, size=-1):
        block = self.file.read(size)
        self.hash.update(block)
        self.bytes_read += len(block)
        return block


def profile(result, support, k):
    item = result['profiles'][support]
    counts = np.asarray(item['counts'], dtype=np.int64)
    if len(counts) % k:
        raise ValueError('Requested scale is not nested')
    counts = counts.reshape(k, -1).sum(axis=1)
    edges = partition(item['start'], item['stop'], k)
    widths = np.diff(edges)
    return counts, widths, counts/widths


def checkpoint(folder, binding):
    folder = Path(folder)
    marker = folder/'checkpoint.json'
    if not marker.exists():
        return None
    data = read(marker)
    if data['binding'] != binding or sha(folder/'result.json') != data['result_sha256']:
        raise ValueError(f'Invalid checkpoint: {folder}')
    return read(folder/'result.json')


def scan(job):
    path, folder = Path(job['path']), Path(job['folder'])
    spec, binding = job['spec'], job['binding']
    folder.mkdir(parents=True, exist_ok=True)
    old = checkpoint(folder, binding)
    if old is not None:
        if path.stat().st_size != old['file_size'] or path.stat().st_mtime_ns != old['mtime_ns']:
            raise ValueError('Source stat changed after checkpoint; preserve the run')
        return old
    if job.get('sidecar'):
        if sha(job['sidecar']) != spec['sidecar_sha256']:
            raise ValueError('Sidecar identity changed')
    stat = path.stat()
    if stat.st_size != spec['compressed']:
        raise ValueError('Compressed length differs from specification')
    starts = {name: partition(a, b, spec['k']) for name, (a, b) in spec['supports'].items()}
    all_edges = np.array(sorted({x for values in starts.values() for x in values}), dtype=np.int64)
    if all_edges[0] != 0 or all_edges[-1] != spec['observable']:
        raise ValueError('Profiles must include the full source')
    cumulative = np.zeros(len(all_edges), dtype=np.int64)
    edge_index, ones, position, structural_read, packed_read = 1, 0, 0, 0, 0
    packed_total = (spec['structural']+3)//4
    parent = spec['parent_length']
    spans = {'full': (0, spec['observable'])}
    if parent is not None:
        spans.update(prefix=(0, parent), copy=(parent+1, 2*parent+1))
    hashes = {name: hashlib.sha256() for name in spans}
    literals = {}
    literal_positions = () if parent is None else (parent, 2*parent+1, 2*parent+2)
    started, last = time.monotonic(), 0.
    chunk = job.get('chunk_bytes', 16*2**20)
    if not 1 <= chunk <= 16*2**20:
        raise ValueError('Chunk must be 1 byte to 16 MiB')

    def progress(phase, force=False):
        nonlocal last
        now = time.monotonic()
        if force or now-last >= 5:
            elapsed = now-started
            atomic(folder/'progress.json', dict(phase=phase, packed_bytes=packed_read,
                   packed_total=packed_total, observable_bits=position, seconds=elapsed,
                   rate_packed_bytes=packed_read/max(elapsed, 1e-9)))
            last = now

    progress('compiled preflight', True)
    decode(np.array([0], dtype=np.uint8), 4, BITS, SIZES)
    with path.open('rb') as raw_stream:
        hashed = HashingReader(raw_stream)
        with gzip.GzipFile(fileobj=hashed, mode='rb') as stream:
            while packed_read < packed_total:
                raw = stream.read(min(chunk, packed_total-packed_read))
                if not raw:
                    raise ValueError('Premature end of packed source')
                valid = min(len(raw)*4, spec['structural']-structural_read)
                if valid % 4 and raw[-1] & ((1 << (2*(4-valid % 4)))-1):
                    raise ValueError('Nonzero v33 padding')
                observable = decode(np.frombuffer(raw, dtype=np.uint8), valid, BITS, SIZES)
                end = position+len(observable)
                if end > spec['observable']:
                    raise ValueError('Observable length exceeded')
                cursor = 0
                while edge_index < len(all_edges) and all_edges[edge_index] <= end:
                    stop = int(all_edges[edge_index]-position)
                    ones += int(observable[cursor:stop].sum(dtype=np.int64))
                    cumulative[edge_index] = ones
                    cursor, edge_index = stop, edge_index+1
                ones += int(observable[cursor:].sum(dtype=np.int64))
                view = memoryview(observable)
                for name, (a, b) in spans.items():
                    lo, hi = max(position, a), min(end, b)
                    if hi > lo:
                        hashes[name].update(view[lo-position:hi-position])
                for p in literal_positions:
                    if position <= p < end:
                        literals[str(p)] = int(observable[p-position])
                position = end
                packed_read += len(raw)
                structural_read += valid
                progress('decompress / decode / count / content hashes')
            if stream.read(1):
                raise ValueError('Trailing packed bytes')
        compressed_sha = hashed.hash.hexdigest().upper()
        if hashed.bytes_read != stat.st_size:
            raise ValueError('Compressed file not fully accounted for')
    after = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('Source changed during scan')
    if position != spec['observable'] or structural_read != spec['structural']:
        raise ValueError('Source length mismatch')
    if spec.get('expected_sha256') and spec['expected_sha256'] != compressed_sha:
        raise ValueError('Source SHA-256 mismatch')
    profiles = {}
    for name, edges in starts.items():
        count = np.diff(cumulative[np.searchsorted(all_edges, edges)])
        if np.any(count < 0) or np.any(count > np.diff(edges)):
            raise ArithmeticError('Regional count outside integer bounds')
        profiles[name] = dict(start=edges[0], stop=edges[-1], counts=count.tolist())
    result = dict(spec=spec, profiles=profiles, compressed_sha256=compressed_sha,
                  content_sha256={k: h.hexdigest().upper() for k, h in hashes.items()},
                  literals=literals, file_size=stat.st_size, mtime_ns=stat.st_mtime_ns,
                  elapsed_seconds=time.monotonic()-started, packed_bytes=packed_read,
                  padding_symbols=4*packed_read-spec['structural'],
                  identity_status='inherited-sha-match' if spec.get('expected_sha256')
                  else 'new-content-identity-metadata-length-checked')
    atomic(folder/'result.json', result)
    atomic(folder/'checkpoint.json', dict(binding=binding, result_sha256=sha(folder/'result.json')))
    progress('completed', True)
    # Fresh and resumed results must have identical JSON types (lists, not tuples).
    return read(folder/'result.json')


def certify(parent, child):
    n = parent['spec']['observable']
    expected = {str(n): 0, str(2*n+1): 0, str(2*n+2): 1}
    valid = (child['spec']['parent_length'] == n
             and child['content_sha256']['prefix'] == parent['content_sha256']['full']
             and child['content_sha256']['copy'] == parent['content_sha256']['full']
             and child['literals'] == expected)
    if not valid:
        raise ValueError('Declared prefix/copy/literal recipe not established; no phase search permitted')
    return dict(parent_depth=parent['spec']['depth'], child_depth=child['spec']['depth'],
                observable_recipe='X || 0 || X || 0 || 1 || T',
                content_status='cryptographic-content-compatible',
                historical_lineage='unresolved-not-claimed',
                parent_sha256=parent['compressed_sha256'], child_sha256=child['compressed_sha256'])
