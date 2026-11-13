"""B6a accounting of frozen losses, words and exact saved-event copy matches."""
import csv
import io
from pathlib import Path

import numpy as np
from numba import njit

from . import dependency_grammar_source as source
from . import dependency_grammar_readout as accounting
from .runtime import atomic, digest, read, sha


STAGE = 'cartography'
OUTCOME = 'descriptive-frozen-word-cartography-completed'
DIAGNOSTICS = ('position', 'context_id', 'context_tokens', 'region',
    'answer_coordinate_candidates', 'answer_typed_candidates',
    'word_coordinate_candidates', 'word_typed_candidates', 'partition',
    'ambiguous_word', 'char_union', 'char_hull', 'char_gap',
    'bit_union', 'bit_hull', 'bit_gap', 'unique_training_word_start')
PARTITIONS = ('unknown-or-mixed', 'certified-unmatched-or-fallback', 'exact-training-word')
COL = {name: i for i, name in enumerate(DIAGNOSTICS)}


def csv_data(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode()


def coverage(intervals):
    """Literal union/hull/gap oracle, including overlapping/nested fixtures."""
    ordered = sorted((int(a), int(b)) for a, b in intervals)
    if not ordered:
        return 0, 0, 0
    if any(a < 0 or a >= b for a, b in ordered):
        raise ValueError('Invalid support interval')
    start, stop = ordered[0]
    union = 0
    for a, b in ordered[1:]:
        if a > stop:
            union += stop-start
            start, stop = a, b
        else:
            stop = max(stop, b)
    union += stop-start
    hull = max(b for _, b in ordered)-ordered[0][0]
    return union, hull, hull-union


@njit(cache=True)
def _matches(train, starts, ancestry, target, begin, end):
    coordinate, typed, unique = 0, 0, -1
    first = ancestry[begin, 1]
    candidate = np.searchsorted(starts, first)
    width = end-begin
    while candidate < len(train) and starts[candidate] == first:
        same_coords = candidate+width <= len(train)
        same_types = same_coords
        if same_coords:
            for offset in range(width):
                for col in range(4):
                    if train[candidate+offset, col] != ancestry[begin+offset, col+1]:
                        same_coords = False
                if (train[candidate+offset, 4] != target[begin+offset, 4]
                        or train[candidate+offset, 5] != target[begin+offset, 5]):
                    same_types = False
        if same_coords:
            coordinate += 1
            if same_types:
                typed += 1
                unique = candidate
        candidate += 1
    return coordinate, typed, unique if typed == 1 else -1


@njit(cache=True)
def _diagnostics(train, target, ancestry, ids, lengths, warmup=128):
    result = np.zeros((max(0, len(target)-warmup), 17), dtype=np.int64)
    starts = np.ascontiguousarray(train[:, 0])
    char_prefix, bit_prefix = np.zeros(len(target)+1, np.int64), np.zeros(len(target)+1, np.int64)
    for i in range(len(target)):
        char_prefix[i+1] = char_prefix[i]+target[i, 1]-target[i, 0]
        bit_prefix[i+1] = bit_prefix[i]+target[i, 3]-target[i, 2]
    # Validated B5 supports are ordered and disjoint: prefix sums are exact unions.
    for i in range(warmup, len(target)):
        r = result[i-warmup]
        cid = ids[i]
        length = lengths[cid] if cid >= 0 else 0
        begin = i-(length if cid >= 0 else 1)
        region = ancestry[i, 0]
        for j in range(begin, i):
            if ancestry[j, 0] != region:
                region = 0
        r[0], r[1], r[2], r[3] = i, cid, length, region
        r[4:8] = -1
        r[16] = -1
        if ancestry[i, 0]:
            r[4], r[5], _ = _matches(train, starts, ancestry, target, i, i+1)
        if region:
            r[8] = 1
            if cid >= 0:
                r[6], r[7], r[16] = _matches(train, starts, ancestry, target, begin, i+1)
                if r[7] > 0:
                    r[8] = 2
                    r[9] = int(r[7] > 1)
        r[10] = char_prefix[i+1]-char_prefix[begin]
        r[11] = target[i, 1]-target[begin, 0]
        r[12] = r[11]-r[10]
        r[13] = bit_prefix[i+1]-bit_prefix[begin]
        r[14] = target[i, 3]-target[begin, 2]
        r[15] = r[14]-r[13]
    return result


@njit(cache=True)
def _verify_words(sequence, ids, words, lengths):
    for i in range(len(sequence)):
        cid = ids[i]
        if cid >= 0:
            length = lengths[cid]
            if length > i:
                return False
            for j in range(length):
                if sequence[i-length+j] != words[cid, j]:
                    return False
    return True


def diagnostics(train, target, ancestry, sequence, model, groups):
    core = source.core
    core.validate_model(model)
    n = len(sequence)
    if (groups.shape != (n, 2) or groups.dtype != np.dtype('int64')
            or np.any(groups[:, 0] < -1) or np.any(groups[:, 0] >= len(model['contexts']))):
        raise ValueError('Stored context IDs differ')
    lengths = np.array([len(c['word']) for c in model['contexts']], dtype=np.int64)
    words = np.zeros((len(lengths), core.MAX_EXPANSION), dtype=np.int64)
    for i, c in enumerate(model['contexts']):
        words[i, :lengths[i]] = c['word']
    goto, _, _, best = core.dense_recognizer(model['recognizer'])
    ids = source.context_ids(sequence, goto, best)
    if not np.array_equal(ids, groups[:, 0]) or not _verify_words(sequence, ids, words, lengths):
        raise ValueError('Saved context is not the frozen pre-answer word')
    result = _diagnostics(train, target, ancestry, ids, lengths)
    if not np.array_equal(result[:, 3], groups[128:, 1]):
        raise ValueError('Full conditioning region differs from B6')
    return result


def positions(n, q):
    a = np.arange(q, n//q*q, q, dtype=np.int64)
    return a[a >= 128]


def totals(losses, indices, diag):
    n = len(indices)
    selected = losses[indices]
    sums = selected.sum(axis=0) if n else np.zeros(4)
    gains = selected[:, 3]-selected[:, 2]
    result = dict(n=n, **{f'loss_sum_{name}': float(sums[i]) for i, name in enumerate(source.PREDICTORS)},
        raw_gain_sum=float(sums[1]-sums[2]), smoothing_gain_sum=float(sums[1]-sums[3]),
        context_gain_sum=float(sums[3]-sums[2]),
        context_gain=float((sums[3]-sums[2])/n) if n else None,
        gain_positive=int(np.count_nonzero(gains > accounting.EPS)),
        gain_negative=int(np.count_nonzero(gains < -accounting.EPS)),
        gain_zero=int(np.count_nonzero(np.abs(gains) <= accounting.EPS)))
    for name in DIAGNOSTICS[10:16]:
        values = diag[indices-128, COL[name]]
        result.update({name+'_min': int(values.min()) if n else None,
                       name+'_max': int(values.max()) if n else None,
                       name+'_sum': int(values.sum()) if n else 0})
    return result


def conservation(parts, whole):
    if sum(p['n'] for p in parts) != whole['n']:
        raise ValueError('Partition lost scored answers')
    for name in source.PREDICTORS:
        key = 'loss_sum_'+name
        if not np.isclose(sum(p[key] for p in parts), whole[key], rtol=1e-12, atol=1e-9):
            raise ValueError('Partition lost paired losses')


def ledgers(model, losses, groups, diag, rows, common, guard=lambda: None):
    result = {name: [] for name in ('words', 'lengths', 'ancestry', 'rows')}
    lengths = np.array([len(c['word']) for c in model['contexts']]+[0], dtype=np.int64)
    for r in rows:
        guard()
        q = r['q']
        ix = positions(len(losses), q)
        accounting.score_check(r['original'], accounting.reduce(losses, ix))
        whole = totals(losses, ix, diag)
        base = dict(common, q=q)
        result['rows'].append(dict(base, **whole))
        ids = groups[ix, 0]
        parts = []
        for cid in range(-1, len(model['contexts'])):
            selected = ix[ids == cid]
            c = model['contexts'][cid] if cid >= 0 else None
            word = c['word'] if c else []
            record = dict(base, context_id=cid, context_tokens=len(word),
                word=' '.join(map(str, word)),
                decoded_word=' '.join(f'{t//12}:{(t//2)%6}:{t%2}' for t in word),
                training_mass=sum(c['counts']) if c else None,
                **totals(losses, selected, diag))
            result['words'].append(record)
            parts.append(record)
        conservation(parts, whole)
        parts = []
        for length in sorted(set(lengths.tolist())):
            record = dict(base, context_tokens=int(length), **totals(losses, ix[lengths[ids] == length], diag))
            result['lengths'].append(record)
            parts.append(record)
        conservation(parts, whole)
        parts = []
        local = diag[ix-128]
        for region in range(3):
            for partition in range(3):
                selected = ix[(local[:, 3] == region) & (local[:, 8] == partition)]
                record = dict(base, region=source.COPY_GROUPS[region], partition=PARTITIONS[partition],
                    **totals(losses, selected, diag))
                result['ancestry'].append(record)
                parts.append(record)
        conservation(parts, whole)
    return result


def checkpoint(folder, identity, binding):
    folder = Path(folder)
    path = folder/'checkpoint.json'
    if not path.exists():
        return None
    record = read(path)
    if (record.get('stage') != STAGE or record.get('identity_sha256') != identity
            or record.get('binding') != binding or record.get('payload_sha256') != digest(record.get('payload'))):
        raise ValueError('Cartography checkpoint identity differs')
    actual = {p.name for p in folder.iterdir() if p.is_file() and p.name != path.name
              and not p.name.endswith('.partial')}
    if actual != set(record['artifacts']):
        raise ValueError('Cartography checkpoint inventory differs')
    for name, value in record['artifacts'].items():
        source.member(folder, dict(path=name, sha256=value))
    return record


def panel(task):
    from hsi_v2_b_dependency_grammar_source import RunBudget
    folder, b = Path(task['folder']), task['binding']
    if checkpoint(folder, task['identity'], b) is not None:
        return b['key']
    folder.mkdir(parents=True, exist_ok=True)
    clock = RunBudget(folder, seconds=task['seconds'], rss_limit=20*2**30)
    pre, eva = Path(task['prepared'])/'panels'/b['key'], Path(task['evaluated'])/'panels'/b['key']
    for root, expected in ((pre, task['prepared_checkpoint']), (eva, task['evaluated_checkpoint'])):
        if sha(root/'checkpoint.json') != expected:
            raise ValueError('Frozen B6 checkpoint differs')
    training, target = read(pre/'checkpoint.json'), read(eva/'checkpoint.json')
    for record, stage in ((training, 'prepare'), (target, 'evaluate')):
        if (record['binding'] != b or record['stage'] != stage
                or record['payload_sha256'] != digest(record['payload'])):
            raise ValueError('Frozen B6 panel binding differs')
    t, p = training['payload'], target['payload']
    a, _, _ = source.load_events(task['source'], b, 23, task['parent_identity'])
    z, _, lineage = source.load_events(task['source'], b, 24, task['parent_identity'], True, t)
    old, new = source.event_tokens(a, b['panel']['ell']), source.event_tokens(z, b['panel']['ell'])
    if (source.token_digest(old) != t['training_token_sha256']
            or source.token_digest(new) != p['target_token_sha256']):
        raise ValueError('B5/B6 token streams differ')
    output = {name: [] for name in ('words', 'lengths', 'ancestry', 'rows')}
    for mr in t['models']:
        clock.sample()
        budget = mr['budget_bytes']
        model_path = source.member(pre, dict(path=mr['filename'], sha256=training['artifacts'][mr['filename']]))
        model = read(model_path)
        if model['training_tokens'] != len(old):
            raise ValueError('Frozen model training size differs')
        arrays = []
        for name in (f'losses-{budget}.npy', f'contexts-groups-{budget}.npy'):
            path = source.member(eva, dict(path=name, sha256=target['artifacts'][name]))
            arrays.append(np.load(path, mmap_mode='r', allow_pickle=False))
        losses, groups = arrays
        if losses.shape != (len(new), 4) or not np.isfinite(losses).all() or np.any(losses < 0):
            raise ValueError('Paired loss trace differs')
        diag = diagnostics(a, z, lineage, new, model, groups)
        stream = io.BytesIO()
        np.savez_compressed(stream, diagnostics=diag, columns=np.array(DIAGNOSTICS))
        atomic(folder/f'diagnostics-{budget}.npz', stream.getvalue())
        common = dict(key=b['key'], **b['panel'], budget_bytes=budget,
                      training_tokens=len(old), target_tokens=len(new))
        rows = [r for r in p['rows'] if r['budget_bytes'] == budget]
        if [r['q'] for r in rows] != [1, 4, 16, 64]:
            raise ValueError('Frozen scoring domain differs')
        tables = ledgers(model, losses, groups, diag, rows, common, clock.sample)
        for name in output:
            output[name].extend(tables[name])
    for name, rows in output.items():
        atomic(folder/(name+'.csv'), csv_data(rows))
    clock.sample()
    atomic(folder/'budget.json', dict(status='completed', active_seconds=clock.elapsed,
                                     sampled_peak_rss_bytes=clock.peak))
    payload = dict(key=b['key'], panel=b['panel'], rows=len(output['rows']),
        scored_rows=sum(r['n'] > 0 for r in output['rows']),
        training_token_sha256=t['training_token_sha256'], target_token_sha256=p['target_token_sha256'])
    files = [f for f in folder.iterdir() if f.is_file() and f.name != 'checkpoint.json'
             and not f.name.endswith('.partial')]
    atomic(folder/'checkpoint.json', dict(stage=STAGE, identity_sha256=task['identity'], binding=b,
        payload=payload, payload_sha256=digest(payload), artifacts={f.name: sha(f) for f in files}))
    print(f'[checkpoint] {b["key"]}: word/length/support/copy ledgers conserved', flush=True)
    return b['key']


def merge_tables(run, bindings):
    for name in ('words', 'lengths', 'ancestry', 'rows'):
        stream = io.StringIO(newline='')
        writer, header = None, None
        for binding in bindings:
            with (run/'panels'/binding['key']/(name+'.csv')).open(newline='', encoding='utf-8') as source_file:
                reader = csv.DictReader(source_file)
                if writer is None:
                    header = reader.fieldnames
                    writer = csv.DictWriter(stream, header, lineterminator='\n')
                    writer.writeheader()
                if reader.fieldnames != header:
                    raise ValueError('Panel ledger schemas differ')
                writer.writerows(reader)
        atomic(run/(name+'.csv'), stream.getvalue().encode())
