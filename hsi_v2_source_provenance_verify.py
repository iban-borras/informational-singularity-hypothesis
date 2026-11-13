"""Independent compressed verification of retained-source ordered provenance."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

from v2.predictive_growth import source_provenance_verify as oracle


B5_SHA = '4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest().upper()


def load(path, ceiling=oracle.BYTE_LIMIT):
    oracle.require(path.stat().st_size <= ceiling, 'Independent input byte ceiling')
    return json.loads(path.read_bytes())


def check(path, digest):
    oracle.require(sha(path) == digest, 'Independent file identity differs: '+str(path))


def manifest(run, expected):
    check(run/'manifest.json', expected)
    m = load(run/'manifest.json', 8 << 20)
    oracle.require(m['schema'] == 'hsi-source-provenance-manifest-v1', 'Independent manifest schema')
    for name, digest in m['artifacts'].items():
        path = (run/name).resolve()
        oracle.require(run.resolve() in path.parents, 'Independent inventory path escape')
        check(path, digest)
    check(run/'identity.json', m['identity_sha256'])
    return m


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    with temp.open('xb') as stream:
        stream.write((json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode())
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)


def rss():
    if os.name == 'nt':
        class Counters(ctypes.Structure):
            _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong)]+[
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                 'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                 'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        c = Counters(); c.cb = ctypes.sizeof(c)
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        psapi = ctypes.WinDLL('psapi', use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = (ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong)
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        handle = kernel.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(c), c.cb):
            raise OSError('Cannot sample verifier RSS')
        return c.WorkingSetSize
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*(1 if os.sys.platform == 'darwin' else 1024)


class Guard:
    def __init__(self, previous=0, checkpoint=None):
        self.started, self.previous, self.next, self.peak = time.monotonic(), previous, 0., 0
        self.checkpoint = checkpoint
        self.phase, self.done, self.total, self.next_log = 'compressed replay', 0, None, 0.

    def progress(self, phase, done, total):
        self.phase, self.done, self.total = phase, done, total

    @property
    def elapsed(self):
        return self.previous+time.monotonic()-self.started

    def __call__(self):
        oracle.require(self.elapsed <= 86400, 'Independent active-time ceiling; preserve run')
        now = time.monotonic()
        if now >= self.next:
            self.peak = max(self.peak, rss())
            oracle.require(self.peak <= 4 << 30, 'Independent process RSS ceiling; preserve run')
            self.next = now+.25
        if now >= self.next_log:
            total = str(self.total) if self.total is not None else '?'
            print(f'[{self.phase}] {self.done:,}/{total} records | {self.elapsed/60:.1f} active min | '
                  f'RAM peak {self.peak/2**20:.0f} MiB | workers 1 | '
                  'ETA unavailable: compressed replay costs differ', flush=True)
            if self.checkpoint is not None:
                write(self.checkpoint, dict(active_seconds=self.elapsed, peak_rss_bytes=self.peak))
            self.next_log = now+10


def verify(run, expected, guard=None, expected_b5=B5_SHA):
    analysis = manifest(run, expected)
    oracle.require(analysis['outcome'] == 'descriptive-closed-source-provenance-measured',
                   'Independent analysis outcome')
    ident = load(run/'identity.json', 1 << 20)
    prepared = Path(analysis['prepared']['run']).resolve()
    prep = manifest(prepared, analysis['prepared']['manifest_sha256'])
    oracle.require(prep['outcome'] == 'retained-source-provenance-bound', 'Independent prepare outcome')
    pi, inputs, book, plan = (load(prepared/name) for name in
                              ('identity.json', 'inputs.json', 'bindings.json', 'query_inventory.json'))
    oracle.require(ident['prepared'] == analysis['prepared'] and ident['code'] == pi['code'] and
                   ident['sources'] == pi['sources'] == inputs['sources'] and
                   pi['prepared'] is None and pi['b5_manifest_sha256'] == inputs['b5_manifest_sha256'] == expected_b5,
                   'Independent execution chain')
    root = Path(__file__).resolve().parent
    for name, digest in pi['code'].items():
        path = (root/name).resolve()
        oracle.require(root in path.parents, 'Independent code path escape')
        check(path, digest)
    g = guard or Guard(analysis['active_seconds'])
    print('[verify] Retained binary parsers, independent summary algebra and every relative template', flush=True)
    reader = oracle.Reader((prepared/'arena.json').read_bytes(), g)
    b5 = Path(inputs['b5_run']).resolve()
    check(b5/'manifest.json', expected_b5)
    parent = load(b5/'manifest.json', 8 << 20)
    source_node = None
    target_rows = target_ids = target_root = None
    for depth in (23, 24):
        for suffix in ('bin', 'json'):
            name = f'sources/B{depth}.{suffix}'
            expected_source = parent['artifacts'][name]
            expected_source = expected_source['sha256'] if isinstance(expected_source, dict) else expected_source
            oracle.require(inputs['sources'][name] == expected_source, 'Independent source parent binding')
            check(b5/name, expected_source)
            oracle.require((b5/name).stat().st_size <= (16 << 20 if suffix == 'bin' else 8 << 20),
                           'Independent source file size')
        rows, ids, r = oracle.binary((b5/f'sources/B{depth}.bin').read_bytes(), reader.a)
        receipt = load(b5/f'sources/B{depth}.json', 8 << 20)
        oracle.require(receipt == inputs['receipts'][f'B{depth}.json'] and
                       receipt['state_sha256'] == inputs['sources'][f'sources/B{depth}.bin'],
                       'Independent retained-state receipt')
        if depth == 23:
            source_node = ids[r]
        else:
            # The executor Graph decoder prepends its own empty node. Preserve raw proof IDs.
            target_rows = [(0, None)]+[(t, tuple(c+1 for c in d) if t == 5 else d) for t, d in rows]
            target_ids, target_root = [0]+ids, r+1
    source = reader.views[book['source']]
    oracle.require(source['data'][0] == 'B23/'+inputs['sources']['sources/B23.bin'],
                   'Independent source identity label')
    proofs = load(prepared/'proofs.json')
    oracle.check_proofs(reader, target_rows, target_ids, proofs)
    oracle.recipe(reader, source_node, target_rows, target_ids, target_root, proofs, book,
                  inputs['receipts'], plan['source_partition'], (30_000_000_000, 500_000_000, 10_000))
    oracle.require(plan['queries'] == oracle.fixed_queries(plan['source_partition']), 'Independent query plan')
    result = load(run/'queries.json')
    oracle.require(len(result['queries']) == len(plan['queries']) == 288 and
                   result['b6f_domain_status'] == plan['b6f_domain_status'] ==
                   'not-mapped: event/token indices are not certified source coordinates',
                   'Independent query coverage/domain limitation')
    frames = {r['frame']: r for r in book['frames']}
    for request, answer in zip(plan['queries'], result['queries']):
        oracle.require(all(answer[k] == request[k] for k in request), 'Independent query inventory changed')
        row, cert = frames[request['frame']], answer['certificate']
        oracle.require(cert['view'] == row['view'] and cert['query_chars'] == request['query_chars'],
                       'Independent query bound to another frame')
        reader.query(cert)
        oracle.require(answer['ordered_interfaces'] == reader.frontier(cert['view'], *cert['query_chars']),
                       'Independent ordered interfaces/multiplicity differ')
        oracle.require(answer['target_chars'] == [row['start_char']+x for x in cert['query_chars']] and
                       answer['target_bits'] == [row['start_bit']+x for x in cert['query_bits']],
                       'Independent global query coordinates')
        g()
    oracle.require(len(proofs)+sum(len(r['ordered_interfaces']) for r in result['queries']) <= oracle.RECORD_LIMIT,
                   'Independent combined proof/interface record ceiling')
    return dict(status='verified', schema='hsi-source-provenance-review-v1', manifest_sha256=expected,
                prepared_manifest_sha256=analysis['prepared']['manifest_sha256'],
                frames=36, queries=288, proof_records=len(proofs),
                coverage='complete ordered closed dependencies for the declared frame queries; leaves not expanded',
                b6f_domain_status=plan['b6f_domain_status'],
                whole_gzip_identity_claim=False, raw_snapshot_payload_reads=0,
                active_seconds=g.elapsed, peak_rss_bytes=g.peak)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--execute', action='store_true')
    args = p.parse_args(argv)
    if not args.execute:
        p.error('--execute required')
    run = args.run_dir.resolve()
    output = run.with_name(run.name+'_review.json')
    state = run.with_name(run.name+'_verify_clock.json')
    previous = load(state)['active_seconds'] if state.exists() else load(run/'manifest.json')['active_seconds']
    guard = Guard(previous, state)
    try:
        result = verify(run, args.manifest_sha256.upper(), guard)
        oracle.require(not output.exists(), 'Review already exists; do not overwrite an anchored report')
        write(output, result)
        print(f'Independent review: verified; 36 frames; 288 closed queries\nReport: {output}\n'
              'STOP: no scientific interpretation or next stage starts automatically.', flush=True)
    finally:
        write(state, dict(active_seconds=guard.elapsed, peak_rss_bytes=guard.peak))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
