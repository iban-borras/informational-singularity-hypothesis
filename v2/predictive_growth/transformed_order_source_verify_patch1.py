"""Versioned B6g replay with exact, memoized template-range composition.

The frozen executor and original oracle stay unchanged. Only the independent
ancestry traversal is replaced; all score and qualifier checks are reused.
"""
import csv
import gc
from pathlib import Path
import sys
import time

import numpy as np

from . import transformed_order_source_verify as original
from .runtime import Budget, atomic, digest, lock, read, sha


require = original.require
CODE = ('hsi_v2_b_transformed_order_verify_patch1.py',
        'v2/predictive_growth/transformed_order_source_verify_patch1.py',
        'tests/test_transformed_order_verify_patch1.py')


class Queries(original.Queries):
    def __init__(self, reader, guard=lambda: None):
        super().__init__(reader, guard)
        self.spans = {}

    def span(self, tid, lo, hi):
        key = tid, lo, hi
        if key in self.spans:
            return self.spans[key]
        self.tick()
        t = self.r.v['templates'][tid]
        ni = self.r.a.sums[self.r.ids[t['input']]][0]
        no = self.r.a.sums[self.r.ids[t['output']]][0]
        require(0 <= lo < hi <= no, 'nonempty template span')
        if lo == 0 and hi == no:
            result = 0, ni, no, ni != no
        else:
            parts, cursor = [], 0
            for p in t['parts']:
                n = p[3]-p[2] if p[0] == 'child' else p[2]-p[1] if p[0] == 'copy' else 1
                a, b = max(lo, cursor), min(hi, cursor+n)
                if a < b:
                    if p[0] == 'child':
                        x, y, count, collapsed = self.span(p[1], p[2]+a-cursor, p[2]+b-cursor)
                        parts.append((p[4]+x, p[4]+y, count, collapsed))
                    elif p[0] == 'copy':
                        parts.append((p[1]+a-cursor, p[1]+b-cursor, b-a, False))
                    else:
                        require(p[0] == 'collapse', 'unknown template part')
                        parts.append((p[2], p[3], 1, True))
                cursor += n
            require(bool(parts) and all(a[1] == b[0] for a, b in zip(parts, parts[1:])),
                    'composed P input partition has a gap')
            result = parts[0][0], parts[-1][1], sum(p[2] for p in parts), any(p[3] for p in parts)
        require(result[2] == hi-lo and 0 <= result[0] < result[1] <= ni, 'complete template span')
        self.spans[key] = result
        return result

    def routes(self, tid, lo, hi, offset=0):
        # Every P route partitions a contiguous input interval, in order.
        # Fold shared child spans instead of enumerating their occurrences.
        if lo == hi:
            no = self.r.a.sums[self.r.ids[self.r.v['templates'][tid]['output']]][0]
            require(0 <= lo <= no, 'empty template range')
            return
        a, b, n, collapsed = self.span(tid, lo, hi)
        yield offset+a, offset+b, n, collapsed


def verify_geometry(reader, value, guard=lambda: None):
    view, width = value['view'], value['width_bits']
    root = reader.ids[reader.views[view]['content']]
    bits = reader.a.sums[root][1]
    require(len(value['pieces']) == (bits+width-1)//width == len(value['handles']), 'physical piece coverage')
    previous = 0
    for i, (piece, handle) in enumerate(zip(value['pieces'], value['handles'])):
        if i % 128 == 0:
            q = Queries(reader, guard)
        lo, hi = i*width, min((i+1)*width, bits)
        stop = original.bit_boundary(reader, view, hi)
        original.bank.equal(dict(position=i, bits=hi-lo, bit_start=lo, bit_stop=hi,
            certificate=q.certificate(view, previous, stop)), piece)
        original.bank.equal(q.handle(view, previous, stop), handle)
        previous = stop
        guard()
    require(previous == reader.a.sums[root][0], 'structural endpoint coverage')


def verify_panel(reader, response, value, binding, folder, guard=lambda: None):
    es, tokens, expected_words = [], [], []
    with np.load(folder/'bound.npz', allow_pickle=False) as arrays:
        for track, (depth, view) in enumerate(zip((23, 24), value['views'])):
            e, meta, _ = original.native.read_events(
                dict(source=value['source_run'], parent_identity=value['parent_identity']), binding, depth)
            root = reader.ids[reader.views[view]['content']]
            require((meta['source_chars'], meta['source_bits']) == tuple(reader.a.sums[root][:2]),
                    'native content length binding')
            classes = np.empty(len(e), np.uint8)
            flags = np.empty(len(e), np.uint8)
            keys = np.full((len(e), 6), -1, np.int64)
            source_info = reader.views[value['views'][0]]['data']
            for i, event in enumerate(e):
                if i % 512 == 0:
                    q = Queries(reader, guard)
                lo, hi = map(int, event[:2])
                c = q.certificate(view, lo, hi)
                response.event(view, event)
                classes[i] = ('C', 'A', 'U').index(c['physical_class'])
                flags[i] = sum(1 << j for j, name in enumerate(('collapse', 'literal', 'unknown'))
                               if name in c['flags'])
                if c['affine'] and c['affine'][0] == source_info[0]:
                    a, b = c['affine'][1]-source_info[1], c['affine'][2]-source_info[1]
                    src = reader.ids[reader.views[value['views'][0]]['content']]
                    keys[i] = a, b, reader.a.rank(src, a), reader.a.rank(src, b), int(event[4]), int(event[5])
                guard()
            for name, expected in (('classes', classes), ('flags', flags), ('counterpart_keys', keys)):
                require(np.array_equal(expected, arrays[f'{track}-{name}']), 'event attribute ledger '+name)
            ts = original.native.symbols(e, binding['panel']['ell'])
            expected_words.append(original.words_oracle(e, ts, classes, flags, keys,
                value['construction_frame_cuts'] if track else ()))
            es.append(e)
            tokens.append(ts)
        source_words = {(r['order'], tuple(r['word'])) for r in expected_words[0]}
        for row in expected_words[1]:
            row['source_word_present'] = (row['order'], tuple(row['word'])) in source_words
        original.bank.equal(expected_words, read(folder/'words.json'))
        source_keys = {tuple(map(int, e[:6])): i for i, e in enumerate(es[0])}
        matches, statuses = [], []
        for kind, key in zip(arrays['1-classes'], arrays['1-counterpart_keys']):
            match = source_keys.get(tuple(map(int, key)), -1) if kind == 0 else -1
            matches.append(match)
            statuses.append(1 if kind == 1 else 2 if kind == 2 else 0 if match >= 0 else 3)
        require(np.array_equal(matches, arrays['matches']) and np.array_equal(statuses, arrays['match_status']),
                'selected counterpart ledger')
        source_symbols = set(tokens[0])
        require(np.array_equal([x in source_symbols for x in tokens[1]], arrays['target_symbol_present_in_source']),
                'symbol identity axis')
    return sum(map(len, es))


def active_time():
    if sys.platform != 'win32':
        return time.monotonic()
    import ctypes
    ticks = ctypes.c_ulonglong()
    if not ctypes.windll.kernel32.QueryUnbiasedInterruptTime(ctypes.byref(ticks)):
        raise ctypes.WinError()
    return ticks.value/10_000_000


def verify_run(run, expected):
    """Check frozen artifacts with a separately identified, resumable oracle."""
    run = Path(run).resolve()
    require(expected is not None, 'explicit manifest identity required')

    def member(root, name, h, cap=512 << 20):
        root = Path(root).resolve()
        path = (root/name).resolve()
        require(root in path.parents and path.is_file() and path.stat().st_size <= cap
                and sha(path) == h, 'member '+name)
        return path

    def inventory(root, h):
        m = read(member(root, 'manifest.json', h, 8 << 20))
        for name, hh in m['artifacts'].items():
            member(root, name, hh)
        return m

    manifest = inventory(run, expected)
    value = read(run/'identity.json')
    repo = Path(__file__).resolve().parents[2]
    require(bool(value['code']) and all(sha(repo/k) == h for k, h in value['code'].items()),
            'original execution code identity changed')
    require(manifest['identity_sha256'] == digest(value), 'run identity binding')
    cells = original.expected_cells()
    original.bank.equal(cells, value['cells'])
    original.bank.equal(sorted({4*(1 << c['high']) for c in cells}), value['widths'])
    require(value['stage'] in ('prepare', 'analyse') and value['snapshot_payload_reads'] == 0, 'execution domain')
    prep = Path(value['prepared_run']) if value['stage'] == 'analyse' else run
    if prep != run:
        pm = inventory(prep, value['prepared_manifest_sha256'])
        pi = read(prep/'identity.json')
        require(pi['code'] == value['code'] and pm['identity_sha256'] == digest(pi), 'prepared identity')
    code = {name: sha(repo/name) for name in CODE}
    check_identity = dict(schema='hsi-b6g-independent-verification-patch1', manifest_sha256=expected,
        original_execution_code=value['code'], verification_code=code,
        prepared_manifest_sha256=value['prepared_manifest_sha256'])
    work = run.with_name(run.name+'_verification_patch1')
    report = run.with_name(run.name+'_review_patch1.json')
    work.mkdir(parents=True, exist_ok=True)

    class VerifyBudget(Budget):
        @property
        def elapsed(self):
            return self.previous+active_time()-self.active_start

        def sample(self):
            rss = super().sample()
            now = time.monotonic()
            if now-self.saved > 10:
                atomic(work/'clock.json', dict(active_seconds=self.elapsed, peak_rss_bytes=self.peak))
                self.saved = now
            return rss

    with lock(work):
        if (work/'identity.json').exists():
            original.bank.equal(check_identity, read(work/'identity.json'))
        else:
            atomic(work/'identity.json', check_identity)
        previous = read(work/'clock.json')['active_seconds'] if (work/'clock.json').exists() else 0.
        clock = VerifyBudget(work, previous=previous, seconds=86400, rss_limit=4 << 30)
        clock.active_start, clock.saved = active_time(), 0.
        next_sample, phase = [0.], ['compressed arena', 0, 1]
        phase_start = [time.monotonic()]

        def guard():
            now = time.monotonic()
            if now-next_sample[0] >= .25:
                clock.sample()
                clock.show(phase[0], phase[1], phase[2], 1, phase_start[0])
                next_sample[0] = now

        def start(label, total):
            phase[:] = [label, 0, total]
            phase_start[0] = time.monotonic()
            clock.show(label, 0, total, 1, phase_start[0], True)

        def prior(name):
            path = work/(name+'.json')
            if not path.exists():
                return None
            old = read(path)
            require(old['identity_sha256'] == digest(check_identity), 'verification checkpoint')
            return old['result']

        def done(name, result):
            atomic(work/(name+'.json'), dict(identity_sha256=digest(check_identity), result=result))
            return result

        print(f'[verify patch 1] Frozen runs untouched; sequential independent replay\nOutput: {work}\n'
              'Limits unchanged: 4 GiB sampled RSS, 24 active hours, 1,000,000 query states/batch.\n'
              'Old aborted checkpoints are preserved; this code has separate checkpoints.', flush=True)
        require(sha(Path(value['provenance_run'])/'manifest.json') == value['provenance_manifest_sha256'],
                'provenance identity')
        arena = member(value['provenance_run'], 'arena.json', value['arena_sha256'])
        reader = original.codec.Reader(arena.read_bytes(), guard)
        responses = original.Responses(reader, guard)
        geometry_checks = []
        start('independent geometry', len(value['widths'])*2)
        for width in value['widths']:
            for view in value['views']:
                name = f'geometry-v{view}-w{width}'
                result = prior(name)
                if result is None:
                    data = read(prep/'geometry'/f'v{view}-w{width}'/'geometry.json')
                    verify_geometry(reader, data, guard)
                    result = done(name, dict(pieces=len(data['pieces'])))
                geometry_checks.append(result)
                phase[1] += 1
                guard()
        panel_checks = []
        start('independent response/word ledgers', len(value['bindings']))
        for binding in value['bindings']:
            name = 'panel-'+binding['key']
            result = prior(name)
            if result is None:
                count = verify_panel(reader, responses, value, binding, prep/'panels'/binding['key'], guard)
                result = done(name, dict(response_rows=count))
            panel_checks.append(result)
            phase[1] += 1
            guard()
        del reader, responses
        gc.collect()
        cell_checks = []
        start('independent descriptors / probabilities', len(cells))
        for cell in cells:
            key = f'h{cell["horizon"]}-p{cell["phase_quarters"]}-{cell["ownership"]}-f{cell["low"]}-{cell["high"]}'
            name = 'cell-'+key
            result = prior(name)
            if result is None:
                prepared, models = original.verify_prepared_cell(value, cell, prep, guard)
                count = 0
                if value['stage'] == 'analyse':
                    rr = read(run/'cells'/key/'analysis.json')
                    count = original.verify_scores(prepared, models, rr, guard)
                    original.verify_qualifiers(prepared, models, rr)
                result = done(name, dict(score_rows=count))
            cell_checks.append(result)
            phase[1] += 1
            guard()
        total = sum(c['score_rows'] for c in cell_checks)
        require(read(run/'summary.json')['score_rows'] == total, 'whole-run row count')
        if value['stage'] == 'analyse':
            start('complete flat CSV', len(cells))
            with (run/'all_scores.csv').open(newline='', encoding='utf-8') as stream:
                rows = csv.DictReader(stream)
                for cell in cells:
                    key = f'h{cell["horizon"]}-p{cell["phase_quarters"]}-{cell["ownership"]}-f{cell["low"]}-{cell["high"]}'
                    for row in read(run/'cells'/key/'analysis.json')['rows']:
                        actual = next(rows, None)
                        require(actual == {k: '' if v is None else str(v) for k, v in dict(cell=key, **row).items()},
                                'complete CSV flattening')
                    phase[1] += 1
                    guard()
                require(next(rows, None) is None, 'extra CSV rows')
        require(all(sha(repo/name) == h for name, h in code.items()), 'verification patch changed while running')
        result = dict(status='verified', manifest_sha256=expected, stage=value['stage'], cells=len(cells),
            score_rows=total, response_rows=sum(r['response_rows'] for r in panel_checks),
            geometry_checks=geometry_checks, original_execution_code=value['code'], verification_code=code,
            schema=check_identity['schema'], snapshot_payload_reads=0, descriptive_only=True,
            checks='compressed complete parents; saved responses; words; rigid maps; both weights; probabilities; paired invariants')
        if report.exists():
            original.bank.equal(result, read(report))
        else:
            atomic(report, result)
        atomic(work/'clock.json', dict(active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
        atomic(work/'progress.json', dict(status='completed', completed=len(cells), total=len(cells), workers=0,
            active_seconds=clock.elapsed, peak_rss_bytes=clock.peak))
    print(f'Independent review: verified; {len(cells)} cells; {total} score rows\nReport: {report}\n'
          'STOP: descriptive results; no next stage starts automatically.', flush=True)
    return 0
