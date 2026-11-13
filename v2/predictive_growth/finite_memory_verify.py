"""B6b independent model oracle and loss accounting; no executor/core imports."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


NAMES = ('F1', 'F2', 'F3', 'F4', 'F8', 'F16', 'F32', 'S32')
BUDGETS, QS = (65536, 262144), (1, 4, 16, 64)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest().upper()


def inventory(root, expected=None):
    root = Path(root).resolve()
    if expected is not None:
        require(sha(root/'manifest.json') == expected, 'Manifest identity differs')
    data = read(root/'manifest.json')
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
              if p.is_file() and p != root/'manifest.json'}
    require(actual == set(data['artifacts']), 'Inventory differs')
    for name, expected_sha in data['artifacts'].items():
        path = (root/name).resolve()
        require(root in path.parents and sha(path) == expected_sha, 'Artifact differs: '+name)
    return data


def oracle(state, sequence):
    """Plain suffix search; no automaton, compiled probabilities or learner."""
    require((state['alphabet'], state['alpha'], state['backoff'], state['warmup']) == (72, .5, 8., 128),
            'Prediction parameters differ')
    uni, table = state['unigram'], state['transitions']
    words = {}
    for c in state['contexts']:
        word = tuple(c['word'])
        require(2 <= len(word) <= 128 and word not in words and all(0 <= a < 72 for a in word),
                'Context content differs')
        require(len(c['counts']) == 72 and all(type(n) is int and n >= 0 for n in c['counts']),
                'Context count differs')
        words[word] = c['counts']
    require(len(uni) == 72 and len(table) == 72 and all(len(row) == 72 for row in table),
            'Base count shape differs')
    require(all(type(n) is int and n >= 0 for row in [uni, *table] for n in row), 'Base count differs')
    totals, unigram_total = [sum(row) for row in table], sum(uni)
    for word, counts in words.items():
        mass, row = sum(counts), table[word[-1]]
        require(mass >= 4 and all(a <= b for a, b in zip(counts, row)), 'Invalid following mass')
        probs = [(counts[a]+8*(row[a]+.5)/(totals[word[-1]]+36))/(mass+8) for a in range(72)]
        require(min(probs) > 0 and math.isclose(math.fsum(probs), 1., abs_tol=1e-12),
                'Context probabilities are not normalized')
    losses, used = [], []
    lengths = sorted({len(w) for w in words}, reverse=True)
    for i, a in enumerate(sequence):
        require(0 <= a < 72, 'Target token outside alphabet')
        row = table[sequence[i-1]] if i else uni
        total = totals[sequence[i-1]] if i else unigram_total
        p = (row[a]+.5)/(total+36)
        hit = ()
        for n in lengths:
            if n <= i:
                word = tuple(sequence[i-n:i])
                if word in words:
                    hit = word
                    break
        if hit:
            counts = words[hit]
            p = (counts[a]+8*p)/(sum(counts)+8)
        losses.append(-math.log2(p))
        used.append(len(hit))
    return np.asarray(losses), np.asarray(used, np.int16)


def table(path):
    with Path(path).open(encoding='utf-8', newline='') as stream:
        return list(csv.DictReader(stream))


def near(actual, expected, field):
    require(math.isclose(float(actual), expected, rel_tol=1e-12, abs_tol=1e-9), field+' differs')


def verify(root, expected=None):
    root = Path(root).resolve()
    manifest = inventory(root, expected)
    identity, summary = read(root/'identity.json'), read(root/'summary.json')
    raw = (root/'identity.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest().upper() == manifest['identity_sha256'], 'Identity differs')
    stage = identity['stage']
    prepared = root if stage in ('prepare', 'synthetic') else Path(identity['prepared_run'])
    if stage == 'evaluate':
        inventory(prepared, identity['prepared_manifest_sha256'])
    panels, rows_checked, oracle_tokens = 0, 0, 0
    all_rows = []
    for key in identity['keys']:
        folder, trained = root/'panels'/key, prepared/'panels'/key
        training = read(trained/'checkpoint.json')['payload']
        require(len(training['models']) == 18 and
            {(r['name'], r['budget_bytes']) for r in training['models']} ==
            {(name, budget) for name in (*NAMES, 'MG') for budget in BUDGETS}, 'Model domain differs')
        for record in training['models']:
            state_path = trained/record['filename']
            require(state_path.stat().st_size == record['retained_bytes'] <= record['budget_bytes'],
                    'Canonical state cost differs')
            state = read(state_path)
            encoded = (json.dumps(state, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()
            require(state_path.read_bytes() == encoded, 'Prediction state is not canonical')
            if record['name'] != 'MG':
                retention = trained/f'{record["name"]}-{record["budget_bytes"]}-retention.json'
                require(retention.stat().st_size == record['retention_ledger_bytes'], 'Retention provenance size differs')
        require((trained/'candidates.json').stat().st_size == training['candidate_ledger_bytes']
            and (trained/'train.npy').stat().st_size == training['training_array_bytes'], 'Training provenance size differs')
        if stage == 'prepare':
            panels += 1
            continue
        target = np.load(folder/'target.npy', allow_pickle=False)
        require(target.dtype == np.uint8 and target.ndim == 1, 'Target dtype/shape differs')
        scores = table(folder/'scores.csv')
        require(len(scores) == 64, 'Score row domain differs')
        indexed = {(r['model'], int(r['budget_bytes']), int(r['q'])): r for r in scores}
        require(len(indexed) == 64, 'Duplicated score rows')
        for budget in BUDGETS:
            losses = np.load(folder/f'losses-{budget}.npy', mmap_mode='r', allow_pickle=False)
            used = np.load(folder/f'used-{budget}.npy', mmap_mode='r', allow_pickle=False)
            baseline = np.load(folder/f'baselines-{budget}.npy', mmap_mode='r', allow_pickle=False)
            require(losses.shape == used.shape == (len(target), 8) and baseline.shape == (len(target), 4),
                    'Trace shapes differ')
            require(np.isfinite(losses).all() and np.isfinite(baseline).all() and np.all(losses >= 0),
                    'Non-finite/negative loss')
            require(np.array_equal(losses[:, 0], baseline[:, 1]), 'F1 baseline differs')
            mg, _ = oracle(read(trained/f'MG-{budget}.json'), target[:256].tolist())
            require(np.allclose(mg, baseline[:256, 2], rtol=1e-12, atol=1e-9), 'MG literal oracle differs')
            for col, name in enumerate(NAMES):
                state = read(trained/f'{name}-{budget}.json')
                loss, length = oracle(state, target[:256].tolist())
                require(np.allclose(loss, losses[:256, col], rtol=1e-12, atol=1e-9)
                        and np.array_equal(length, used[:256, col]), 'Independent suffix oracle differs')
                if name.startswith('F') and name != 'F1':
                    require(all(len(c['word']) == int(name[1:]) for c in state['contexts']), 'Fk length differs')
                require(all(2 <= len(c['word']) <= 32 for c in state['contexts']), 'Comparator cap differs')
                oracle_tokens += len(loss)
                for q in QS:
                    p = np.asarray([i for i in range(128, len(target)//q*q) if i % q == 0], dtype='<i8')
                    row = indexed[name, budget, q]
                    n = len(p)
                    require(int(row['n']) == n and row['positions_sha256'] ==
                        hashlib.sha256(p.tobytes()).hexdigest().upper(), 'Scored positions differ')
                    sums = [math.fsum(a[p].tolist()) for a in (
                        losses[:, col], baseline[:, 1], baseline[:, 2], baseline[:, 3])]
                    for field, value in zip(('loss_sum', 'm1_loss_sum', 'mg_loss_sum', 'qa_loss_sum'), sums):
                        near(row[field], value, field)
                    values = (sums[0], sums[0]-sums[2], sums[0]-sums[3], sums[1]-sums[0])
                    for field, value in zip(('loss_mean', 'delta_mg', 'delta_qa', 'gain_m1'), values):
                        if n:
                            near(row[field], value/n, field)
                        else:
                            require(row[field] == '', 'Empty mean coerced to a number')
                    require(int(row['context_answers']) == np.count_nonzero(used[p, col])
                        and int(row['fallback_answers'])+int(row['context_answers']) == n
                        and int(row['context_tokens_sum']) == int(used[p, col].sum()), 'Use counts differ')
                    require(int(row['tail_tokens']) == len(target) % q, 'Unscored tail differs')
                    if n:
                        require(int(row['context_tokens_max']) == int(used[p, col].max()), 'Used context maximum differs')
                    else:
                        require(row['context_tokens_max'] == '', 'Empty context maximum coerced to a number')
                    rows_checked += 1
        all_rows.extend(dict(panel=key, **r) for r in scores)
        panels += 1
    if stage != 'prepare':
        require(table(root/'scores.csv') == all_rows, 'Merged score table differs')
    require(summary['panels'] == panels and summary['rows'] == rows_checked, 'Summary domain differs')
    return dict(status='verified', stage=stage, panels=panels, rows=rows_checked,
        independent_oracle_tokens=oracle_tokens, production_oracle_prefix=256,
        full_loss_reductions=True, no_statistical_inference=True,
        manifest_sha256=sha(root/'manifest.json'))
