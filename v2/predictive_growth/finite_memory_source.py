"""B6b panel adapter and deterministic synthetics; saved events only for HSI."""
import csv
import hashlib
import io
import math
from pathlib import Path

import numpy as np

from . import dependency_grammar as grammar
from . import dependency_grammar_source as source
from . import finite_memory as memory
from .runtime import atomic, canonical, digest, read, sha


FAMILIES = ('iid', 'lag2', 'lag4', 'copy')
STATES = (*memory.MODELS, 'MG')


def synthetic(family, seed, n=1 << 15):
    if family not in FAMILIES or seed not in range(1, 9) or n < 128 or 2*n > 1 << 18:
        raise ValueError('Synthetic family/seed/length differs')
    material = canonical(['B6b-synthetic-v1', family, seed])
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(material).digest(), 'big')))
    if family == 'iid':
        a = rng.integers(0, 4, 2*n, dtype=np.uint8)
    elif family.startswith('lag'):
        lag = int(family[3:])
        a = rng.integers(0, 2, 2*n, dtype=np.uint8)
        noise = rng.integers(0, 8, 2*n-lag, dtype=np.uint8) == 0
        for i in range(lag, 2*n):
            a[i] = a[i-lag] ^ noise[i-lag]
    else:
        a = rng.integers(0, 2, 32, dtype=np.uint8)
        for _ in range(8):
            a = np.concatenate((a, np.array([2], np.uint8), a, np.array([3], np.uint8), a[::-1]))
        a = a[:2*n]
    return a[:n].copy(), a[n:].copy()


def write_csv(path, rows):
    if not rows:
        raise ValueError('Empty table domain')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    atomic(path, stream.getvalue().encode())


def checkpoint(folder, identity, key, stage):
    folder = Path(folder)
    path = folder/'checkpoint.json'
    if not path.exists():
        return None
    row = read(path)
    if (row.get('identity_sha256') != identity or row.get('key') != key or row.get('stage') != stage
            or digest(row['payload']) != row.get('payload_sha256')):
        raise ValueError('Checkpoint identity differs: '+str(folder))
    actual = {p.name for p in folder.iterdir() if p.is_file()
              and p.name != 'checkpoint.json' and not p.name.endswith('.partial')}
    if actual != set(row['artifacts']):
        raise ValueError('Checkpoint inventory differs: '+str(folder))
    for name, expected in row['artifacts'].items():
        if Path(name).name != name or sha(folder/name) != expected:
            raise ValueError('Checkpoint member differs: '+name)
    return row


def seal(folder, identity, key, stage, payload):
    folder = Path(folder)
    files = [p for p in sorted(folder.iterdir()) if p.is_file()
             and p.name != 'checkpoint.json' and not p.name.endswith('.partial')]
    atomic(folder/'checkpoint.json', dict(identity_sha256=identity, key=key, stage=stage,
        payload=payload, payload_sha256=digest(payload), artifacts={p.name: sha(p) for p in files}))


def check_export(original, exported, sequence):
    first = grammar.compile_model(original)
    second = memory.compile_state(exported)
    if any(not np.array_equal(a, b) for a, b in zip(first, second)):
        raise AssertionError('MG export changes a compiled probability or recognizer')
    actual, _ = memory.trace(exported, sequence)
    expected = grammar.loss_trace(sequence, first)[:, 2]
    if not np.array_equal(actual, expected):
        raise AssertionError('MG exported predictions differ')


def train(folder, sequence, original_models, guard=lambda: None):
    folder = Path(folder)
    pool = memory.candidates(sequence, guard=guard)
    atomic(folder/'candidates.json', pool)
    source.save_array(folder/'train.npy', np.asarray(sequence, np.uint8))
    base = memory.base(sequence)
    records = []
    for budget in grammar.BUDGETS:
        original = original_models[budget]
        if (original['unigram'] != base['unigram'] or original['transitions'] != base['transitions']):
            raise ValueError('Frozen grammar base counts differ from the B23 training tokens')
        exported = memory.export_grammar(original)
        check_export(original, exported, sequence[:256])
        if len(canonical(exported)) > budget:
            raise RuntimeError('Exported MG prediction-state exceeds budget')
        atomic(folder/f'MG-{budget}.json', exported)
        for name in memory.MODELS:
            guard()
            state, ledger = memory.fit(sequence, pool, name, budget, guard)
            filename = f'{name}-{budget}.json'
            atomic(folder/filename, state)
            retention = folder/f'{name}-{budget}-retention.json'
            atomic(retention, ledger)
            records.append(dict(name=name, budget_bytes=budget, filename=filename,
                retained_bytes=len(canonical(state)), contexts=len(state['contexts']),
                candidates=len(ledger), accepted=sum(r['retained'] for r in ledger),
                retention_ledger_bytes=retention.stat().st_size))
        records.append(dict(name='MG', budget_bytes=budget, filename=f'MG-{budget}.json',
            retained_bytes=len(canonical(exported)), original_retained_bytes=len(canonical(original)),
            contexts=len(exported['contexts']), candidates=None, accepted=None))
    return dict(training_tokens=len(sequence), training_token_sha256=source.token_digest(sequence),
                models=records, target_payload_reads=0,
                candidate_ledger_bytes=(folder/'candidates.json').stat().st_size,
                training_array_bytes=(folder/'train.npy').stat().st_size)


def score(folder, prepared, target, baselines, training, guard=lambda: None):
    folder, prepared = Path(folder), Path(prepared)
    source.save_array(folder/'target.npy', np.asarray(target, np.uint8))
    rows = []
    for budget in grammar.BUDGETS:
        guard()
        baseline = np.asarray(baselines[budget])
        if (baseline.shape != (len(target), 4) or not np.isfinite(baseline).all()
                or np.any(baseline < 0)):
            raise ValueError('Invalid frozen four-channel loss trace')
        exported = read(prepared/f'MG-{budget}.json')
        reproduced = memory.frozen_trace(exported, target)
        if not np.allclose(reproduced, baseline, rtol=1e-12, atol=1e-9):
            raise AssertionError('MG export does not reproduce all four frozen B24 channels')
        losses = np.empty((len(target), len(memory.MODELS)), np.float64)
        used = np.empty((len(target), len(memory.MODELS)), np.int16)
        runtime_bytes = []
        for col, name in enumerate(memory.MODELS):
            guard()
            state = read(prepared/f'{name}-{budget}.json')
            losses[:, col], used[:, col] = memory.trace(state, target)
            runtime_bytes.append(sum(a.nbytes for a in memory.compile_state(state)))
            oracle_loss, oracle_used = memory.literal_trace(state, target[:256].tolist())
            if (not np.allclose(losses[:256, col], oracle_loss, rtol=1e-12, atol=1e-9)
                    or not np.array_equal(used[:256, col], oracle_used)):
                raise AssertionError('Compiled/literal new-model predictions differ')
        if not np.array_equal(losses[:, 0], baseline[:, 1]):
            raise AssertionError('F1 does not exactly reproduce the original M1')
        source.save_array(folder/f'losses-{budget}.npy', losses)
        source.save_array(folder/f'used-{budget}.npy', used)
        source.save_array(folder/f'baselines-{budget}.npy', baseline)
        for col, name in enumerate(memory.MODELS):
            state = next(r for r in training['models'] if r['budget_bytes'] == budget and r['name'] == name)
            for q in grammar.QS:
                p = memory.positions(len(target), q)
                values = [math.fsum(a[p].tolist()) for a in (
                    losses[:, col], baseline[:, 1], baseline[:, 2], baseline[:, 3])]
                n = len(p)
                lengths = used[p, col]
                row = dict(model=name, budget_bytes=budget, q=q, n=n,
                    positions_sha256=hashlib.sha256(p.astype('<i8').tobytes()).hexdigest().upper(),
                    loss_sum=values[0], m1_loss_sum=values[1], mg_loss_sum=values[2], qa_loss_sum=values[3],
                    loss_mean=values[0]/n if n else None,
                    delta_mg=(values[0]-values[2])/n if n else None,
                    delta_qa=(values[0]-values[3])/n if n else None,
                    gain_m1=(values[1]-values[0])/n if n else None,
                    retained_bytes=state['retained_bytes'], retained_contexts=state['contexts'],
                    candidate_contexts=state['candidates'], runtime_table_bytes=runtime_bytes[col],
                    context_answers=int(np.count_nonzero(lengths)),
                    fallback_answers=int(np.count_nonzero(lengths == 0)),
                    context_tokens_sum=int(lengths.sum()),
                    context_tokens_max=int(lengths.max()) if n else None,
                    tail_tokens=len(target) % q)
                rows.append(row)
    write_csv(folder/'scores.csv', rows)
    return dict(target_tokens=len(target), target_token_sha256=source.token_digest(target),
                rows=len(rows), scored_rows=sum(r['n'] > 0 for r in rows), snapshot_reads=0)


def worker(task):
    from hsi_v2_b_finite_memory_comparison import RunBudget
    folder, key, stage = Path(task['folder']), task['key'], task['stage']
    if checkpoint(folder, task['identity'], key, stage) is not None:
        return key
    folder.mkdir(parents=True, exist_ok=True)
    clock = RunBudget(folder, seconds=task['seconds'], rss_limit=20*2**30)
    if stage == 'synthetic':
        sequence, target = synthetic(task['family'], task['seed'])
        originals = {b: grammar.fit(sequence, b, clock.sample) for b in grammar.BUDGETS}
        payload = train(folder, sequence, originals, clock.sample)
        baselines = {b: grammar.loss_trace(target, grammar.compile_model(originals[b]),
                     grammar.compile_ablation(originals[b])) for b in grammar.BUDGETS}
        payload.update(score(folder, folder, target, baselines, payload, clock.sample))
        payload.update(family=task['family'], seed=task['seed'])
    elif stage == 'prepare':
        binding, old = task['binding'], Path(task['old_prepared'])/'panels'/key
        if sha(old/'checkpoint.json') != task['old_checkpoint_sha256']:
            raise ValueError('B6 prepare checkpoint identity differs')
        frozen = read(old/'checkpoint.json')['payload']
        events, _, _ = source.load_events(task['source'], binding, 23, task['parent_identity'])
        sequence = source.event_tokens(events, binding['panel']['ell'])
        if source.token_digest(sequence) != frozen['training_token_sha256']:
            raise ValueError('Frozen B23 training-token identity differs')
        originals = {}
        for b in grammar.BUDGETS:
            name = f'model-{b}.json'
            if sha(old/name) != task['old_models'][name]:
                raise ValueError('Frozen MG model changed')
            originals[b] = read(old/name)
        payload = train(folder, sequence, originals, clock.sample)
        payload.update(panel=binding['panel'], key=key, snapshot_reads=0)
    elif stage == 'evaluate':
        prepared, old = Path(task['prepared'])/'panels'/key, Path(task['old_evaluated'])/'panels'/key
        if sha(prepared/'checkpoint.json') != task['prepared_checkpoint_sha256']:
            raise ValueError('New frozen checkpoint changed')
        previous = checkpoint(prepared, task['prepared_identity'], key, 'prepare')['payload']
        events, _, _ = source.load_events(task['source'], task['binding'], 24, task['parent_identity'])
        target = source.event_tokens(events, task['binding']['panel']['ell'])
        if sha(old/'checkpoint.json') != task['old_checkpoint_sha256']:
            raise ValueError('B6 evaluation checkpoint identity differs')
        if source.token_digest(target) != read(old/'checkpoint.json')['payload']['target_token_sha256']:
            raise ValueError('Frozen B24 target-token identity differs')
        baselines = {}
        for b in grammar.BUDGETS:
            path = old/f'losses-{b}.npy'
            if sha(path) != task['old_losses'][path.name]:
                raise ValueError('Frozen baseline trace changed')
            baselines[b] = np.load(path, mmap_mode='r', allow_pickle=False)
        payload = score(folder, prepared, target, baselines, previous, clock.sample)
        payload.update(panel=task['binding']['panel'], key=key, retrospective=True)
    else:
        raise ValueError('Unknown worker stage')
    atomic(folder/'budget.json', dict(active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak))
    seal(folder, task['identity'], key, stage, payload)
    return key
