"""B6 adapter for saved B5 events; no source constructors or snapshot readers."""
import hashlib
import io
from pathlib import Path

import numpy as np
from numba import njit

from . import dependency_grammar as core
from . import dependency_grammar_oracle as oracle
from .runtime import atomic, digest, read, sha


EVENT_FIELDS = ['start', 'stop', 'bit_start', 'bit_stop', 'rank', 'value',
                'crossed_cuts', 'gap_chars', 'gap_bits']
LINEAGE_FIELDS = ['copy_kind', 'B23_start', 'B23_stop', 'B23_bit_start', 'B23_bit_stop']
COPY_GROUPS = ('unknown-or-mixed', 'retained-prefix', 'first-frame-copy')
PREDICTORS = ['M0', 'M1', 'MG', 'QA']


def registry():
    return [dict(horizon=h, ell=1 << k, phase_quarters=p, ownership=o)
            for h in (16, 32) for k in range(20, 37, 2)
            for p in range(4) for o in ('left', 'right')]


def panel_key(panel):
    return (f'e{panel["ell"].bit_length()-1}-p{panel["phase_quarters"]}-'
            f'{panel["ownership"]}-h{panel["horizon"]:02}')


def member(root, record, limit=64 << 20):
    root = Path(root).resolve()
    path = (root/record['path']).resolve()
    if root not in path.parents or not path.is_file() or path.stat().st_size > limit:
        raise ValueError(f'Input path/size outside contract: {path}')
    if sha(path) != record['sha256']:
        raise ValueError(f'Input digest differs: {path}')
    return path


def parent(root, expected):
    path = Path(root)/'manifest.json'
    if path.stat().st_size > 8 << 20 or sha(path) != expected:
        raise ValueError('B5 parent manifest identity/size differs')
    data = read(path)
    if data.get('outcome') != 'descriptive-whole-source-ordered-composition-completed':
        raise ValueError('Expected a completed B5 whole-source run')
    return data


def bindings(manifest, panels):
    result = []
    for panel in panels:
        row = dict(panel=panel, key=panel_key(panel))
        for depth in (23, 24):
            prefix = f'rows/B{depth}-{row["key"]}'
            names = {name: f'{prefix}/{filename}' for name, filename in (
                ('receipt', 'receipt.json'), ('events', 'events.npy'),
                ('lineage', 'event_lineage.npy'))}
            if any(name not in manifest['artifacts'] for name in names.values()):
                raise ValueError(f'Missing fixed input panel B{depth}-{row["key"]}')
            row[f'B{depth}'] = {name: dict(path=path, sha256=manifest['artifacts'][path])
                               for name, path in names.items()}
        result.append(row)
    return result


def load_events(root, binding, depth, parent_identity, lineage=False, predecessor=None):
    records, panel = binding[f'B{depth}'], binding['panel']
    receipt = read(member(root, records['receipt'], 8 << 20))
    p = receipt['payload']
    if receipt.get('identity') != parent_identity or receipt.get('payload_sha256') != digest(p):
        raise ValueError('B5 receipt identity/payload differs')
    expected = dict(depth=depth, key=f'B{depth}-{binding["key"]}', **panel)
    if any(p.get(k) != v for k, v in expected.items()) or p.get('event_fields') != EVENT_FIELDS:
        raise ValueError('B5 event schema/grid differs')
    for name, filename in (('events', 'events.npy'), ('lineage', 'event_lineage.npy')):
        if receipt['artifacts'].get(filename) != records[name]['sha256']:
            raise ValueError('B5 receipt/member binding differs')
    a = np.load(member(root, records['events']), mmap_mode='r', allow_pickle=False)
    if a.dtype != np.dtype('int64') or a.ndim != 2 or a.shape != (p['events'], 9):
        raise ValueError('Invalid B5 event array shape/dtype')
    if len(a) > 1 << 22:
        raise RuntimeError('Explicit token ceiling; no truncation or new sampling')
    chars, bits = p['source_chars'], p['source_bits']
    if (type(chars) is not int or type(bits) is not int or not 0 <= bits <= chars < 2**63
            or np.any(a[:, :4] < 0) or np.any(a[:, 0] >= a[:, 1])
            or np.any(a[:, 2] >= a[:, 3]) or np.any(a[:, 1] > chars)
            or np.any(a[:, 3] > bits) or np.any(a[:, 1]-a[:, 0] < a[:, 3]-a[:, 2])
            or np.any(a[1:, 0] < a[:-1, 1]) or np.any(a[1:, 2] < a[:-1, 3])
            or np.any(a[:, 4] < 1) or np.any(a[:, 4] > panel['horizon'])
            or np.any((a[:, 5] != 0) & (a[:, 5] != 1)) or np.any(a[:, 6] < 1)):
        raise ValueError('Invalid event support/rank/value/order')
    if len(a) and (a[0, 7] != a[0, 0] or a[0, 8] != a[0, 2]
                  or np.any(a[1:, 7] != a[1:, 0]-a[:-1, 1])
                  or np.any(a[1:, 8] != a[1:, 2]-a[:-1, 3])):
        raise ValueError('Event gaps disagree with original supports')
    ancestry = None
    if lineage:
        if p.get('lineage_fields') != LINEAGE_FIELDS or depth != 24 or predecessor is None:
            raise ValueError('Missing bounded lineage schema/predecessor')
        ancestry = np.load(member(root, records['lineage']), mmap_mode='r', allow_pickle=False)
        validate_lineage(a, ancestry, predecessor)
    return a, p, ancestry


def validate_lineage(events, lineage, predecessor):
    if lineage.dtype != np.dtype('int64') or lineage.shape != (len(events), 5):
        raise ValueError('Invalid lineage shape/dtype')
    chars, bits = predecessor['source_chars'], predecessor['source_bits']
    kinds = lineage[:, 0]
    if np.any((kinds < 0) | (kinds > 2)) or np.any(lineage[kinds == 0, 1:] != -1):
        raise ValueError('Invalid unknown lineage sentinel')
    for kind, shifts in ((1, (0, 0, 0, 0)), (2, (chars+2, chars+2, bits+1, bits+1))):
        rows = kinds == kind
        mapped = events[rows, :4]-np.array(shifts, dtype=np.int64)
        if (not np.array_equal(mapped, lineage[rows, 1:]) or np.any(mapped < 0)
                or np.any(mapped[:, :2] > chars) or np.any(mapped[:, 2:] > bits)):
            raise ValueError('Certified copy translation/support differs')


@njit(cache=True)
def event_tokens(events, ell):
    out = np.empty(len(events), dtype=np.int64)
    bounds = (1, 2, 4, 8, 16, 32)
    for i in range(len(events)):
        rank = 0
        while events[i, 4] > bounds[rank]:
            rank += 1
        d = events[i, 3]-events[i, 2]
        span = (0 if 4*d < ell else 1 if 2*d < ell else 2 if d < ell
                else 3 if d < 2*ell else 4 if d < 4*ell else 5)
        out[i] = (rank*6+span)*2+events[i, 5]
    return out


@njit(cache=True)
def context_ids(sequence, goto, best):
    result = np.empty(len(sequence), dtype=np.int64)
    state = 0
    for i in range(len(sequence)):
        result[i] = best[state]
        state = goto[state, sequence[i]]
    return result


@njit(cache=True)
def conditioning_groups(contexts, lengths, kinds):
    groups = np.zeros(len(kinds), dtype=np.int64)
    first = 0
    for i in range(len(kinds)):
        if i == 0 or kinds[i] != kinds[i-1]:
            first = i
        lookback = lengths[contexts[i]] if contexts[i] >= 0 else int(i > 0)
        if kinds[i] and i-lookback >= first:
            groups[i] = kinds[i]
    return groups


def token_digest(sequence):
    return hashlib.sha256(np.asarray(sequence, dtype=np.uint8).tobytes()).hexdigest().upper()


def save_array(path, value):
    stream = io.BytesIO()
    np.save(stream, value, allow_pickle=False)
    atomic(path, stream.getvalue())


def reduce_losses(losses, positions, tail=0):
    if not len(positions):
        return dict(status='no-scored-boundaries', n=0, losses=None, loss_sums=None,
                    gain=None, smoothing_gain=None, context_gain=None, tail_tokens=tail)
    selected = losses[positions]
    sums, means = selected.sum(axis=0), selected.mean(axis=0)
    return dict(status='scored', n=len(positions), losses=means.tolist(), loss_sums=sums.tolist(),
                gain=float(means[1]-means[2]), smoothing_gain=float(means[1]-means[3]),
                context_gain=float(means[3]-means[2]), tail_tokens=tail)


def literal_check(model, sequence, losses):
    probe = min(256, len(sequence))
    expected = np.asarray(oracle.losses(model, sequence[:probe].tolist(), ablation=True)).reshape(-1, 4)
    error = float(np.max(np.abs(expected-losses[:probe]))) if probe else 0.
    if error > 1e-11:
        raise AssertionError('Compiled/literal probability mismatch')
    return error


def train_panel(root, binding, parent_identity, folder, guard=lambda: None):
    events, meta, _ = load_events(root, binding, 23, parent_identity)
    sequence = event_tokens(events, binding['panel']['ell'])
    models = []
    for budget in core.BUDGETS:
        guard()
        model = core.fit(sequence, budget, guard)
        compiled, qa = core.compile_model(model), core.compile_ablation(model)
        error = literal_check(model, sequence[:256], core.loss_trace(sequence[:256], compiled, qa))
        name = f'model-{budget}.json'
        atomic(Path(folder)/name, model)
        models.append(dict(budget_bytes=budget, filename=name, retained_bytes=len(core.canonical(model)),
            contexts=len(model['contexts']), rules=len(model['rules']), literal_max_error=error,
            runtime_table_bytes=sum(a.nbytes for a in compiled)+qa.nbytes))
    return dict(key=binding['key'], panel=binding['panel'], training_tokens=len(sequence),
                training_token_sha256=token_digest(sequence), models=models,
                source_chars=meta['source_chars'], source_bits=meta['source_bits'],
                target_payload_reads=0)


def evaluate_panel(root, binding, parent_identity, prepared, folder, guard=lambda: None):
    prepared = Path(prepared)
    frozen = read(prepared/'checkpoint.json')['payload']
    events, meta, lineage = load_events(root, binding, 24, parent_identity, True, frozen)
    sequence = event_tokens(events, binding['panel']['ell'])
    rows = []
    for record in frozen['models']:
        guard()
        model = read(prepared/record['filename'])
        before = digest(model)
        compiled, qa = core.compile_model(model), core.compile_ablation(model)
        losses = core.loss_trace(sequence, compiled, qa)
        error = literal_check(model, sequence, losses)
        contexts = context_ids(sequence, compiled[3], compiled[4])
        lengths = np.array([len(c['word']) for c in model['contexts']], dtype=np.int64)
        groups = conditioning_groups(contexts, lengths, lineage[:, 0])
        budget = record['budget_bytes']
        save_array(Path(folder)/f'losses-{budget}.npy', losses)
        save_array(Path(folder)/f'contexts-groups-{budget}.npy', np.column_stack((contexts, groups)))
        for q in core.QS:
            guard()
            namespace = ['B6-HSI-v1', binding['key'], budget]
            result = core.reference(sequence, compiled, q, namespace, qa=qa)
            positions = np.arange(max(q, core.WARMUP), len(sequence)//q*q, q, dtype=np.int64)
            recomputed = reduce_losses(losses, positions, len(sequence) % q)
            if result['original'] != recomputed:
                raise AssertionError('Stored paired losses and boundary scores disagree')
            categories = [dict(category=name, **reduce_losses(losses, positions[groups[positions] == kind]))
                          for kind, name in enumerate(COPY_GROUPS)]
            if sum(c['n'] for c in categories) != recomputed['n']:
                raise AssertionError('Copy categories lost scored answers')
            if len(positions):
                sums = np.sum([c['loss_sums'] for c in categories if c['n']], axis=0)
                if not np.allclose(sums, recomputed['loss_sums'], rtol=1e-12, atol=1e-9):
                    raise AssertionError('Copy-category losses do not sum to the whole row')
            spans = events[positions+q-1, 3]-events[positions, 2]
            rows.append(dict(budget_bytes=budget, q=q, namespace=namespace, literal_max_error=error,
                retained_bytes=record['retained_bytes'], contexts=record['contexts'], rules=record['rules'],
                runtime_table_bytes=record['runtime_table_bytes'], **result,
                matched_context_answers=int(np.count_nonzero(contexts[positions] >= 0)),
                conditioning_categories=categories,
                answer_copy_counts={str(k): int(np.count_nonzero(lineage[positions, 0] == k)) for k in range(3)},
                scored_package_span_bits_min=int(spans.min()) if len(spans) else None,
                scored_package_span_bits_max=int(spans.max()) if len(spans) else None,
                reference_context_empirically_flat=(max(r['context_gain'] for r in result['arrangements'])-
                    min(r['context_gain'] for r in result['arrangements']) <= 1e-12) if len(positions) else None))
        if digest(model) != before:
            raise AssertionError('Frozen model changed during evaluation')
    return dict(key=binding['key'], panel=binding['panel'], training_tokens=frozen['training_tokens'],
                target_tokens=len(sequence),
                target_token_sha256=token_digest(sequence), source_chars=meta['source_chars'],
                source_bits=meta['source_bits'], rows=rows, no_statistical_inference=True,
                genealogy='bounded copy-region support, not aligned ancestral training occurrences')
