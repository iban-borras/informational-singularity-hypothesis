"""Fixed B6 synthetic capability cases. No HSI paths or input loading."""
from collections import defaultdict
import hashlib
import random

import numpy as np

from . import dependency_grammar as core
from . import dependency_grammar_oracle as oracle


FAMILIES = ('independent', 'markov1', 'long-context', 'rare-shared', 'copied-blocks')


def registry():
    rows = [dict(family=family, seed=seed, length=8192, resources=False)
            for family in FAMILIES for seed in range(1, 5)]
    rows += [dict(family=family, seed=1, length=length, resources=False)
             for family, length in (('empty', 0), ('singleton', 1), ('constant', 8192))]
    rows += [dict(family='long-context', seed=1, length=1 << k, resources=True)
             for k in (14, 16, 18)]
    return rows


def sequence(case, split):
    seed = int.from_bytes(hashlib.sha256(core.canonical(['B6-fixture-v1', case, split])).digest(), 'big')
    rng = random.Random(seed)
    family, length = case['family'], case['length']
    if family == 'empty':
        return []
    if family in ('singleton', 'constant'):
        return [0]*length
    if family == 'independent':
        return [rng.randrange(4) for _ in range(length)]
    if family == 'markov1':
        a, out = rng.randrange(4), []
        for _ in range(length):
            out.append(a)
            a = a if rng.random() < .7 else (a+1) % 4
        return out
    out, index = [], 0
    while len(out) < length:
        if family == 'copied-blocks':
            marker = rng.randrange(2)
            out.extend([marker]+[2]*62+[marker+4])
        else:
            if family == 'rare-shared':
                # Unique base-four prefixes; shared subunits remain usable.
                key = index+(4096 if split == 'target' else 0)
                out.extend(3+(key//4**i) % 4 for i in range(8))
            marker = rng.randrange(2)
            out.extend([marker]+[2]*7+[marker+4])
        index += 1
    return out[:length]


def execute_case(case, guard=lambda: None, ablation=False):
    training, target = sequence(case, 'training'), sequence(case, 'target')
    rows, models = [], []
    for budget in core.BUDGETS:
        guard()
        model = core.fit(training, budget, guard)
        compiled = core.compile_model(model)
        qa = core.compile_ablation(model) if ablation else None
        # The literal path sees only the retained model and the revealed prefix.
        probe = target[:256]
        direct = np.array(oracle.losses(model, probe, ablation)).reshape(-1, 4 if ablation else 3)
        native = core.loss_trace(probe, compiled, qa)
        error = float(np.max(np.abs(direct-native))) if len(probe) else 0.
        if error > 1e-11:
            raise AssertionError('Literal/native prediction mismatch')
        for q in ((64,) if case['resources'] else core.QS):
            guard()
            seeds = (1,) if case['resources'] else range(1, 32)
            namespace = ['B6-synthetic', case, budget]
            result = core.reference(target, compiled, q, namespace, seeds, qa)
            for seed in seeds:
                oracle.check_inventory(target, core.arrange(target, q, namespace, seed), q)
            rows.append(dict(budget_bytes=budget, q=q, retained_bytes=len(core.canonical(model)),
                             contexts=len(model['contexts']), rules=len(model['rules']),
                             runtime_table_bytes=sum(a.nbytes for a in compiled)+(qa.nbytes if qa is not None else 0),
                             literal_max_error=error, **result))
        models.append(model)
    result = dict(case=case, training_sha256=hashlib.sha256(bytes(training)).hexdigest().upper(),
                  target_sha256=hashlib.sha256(bytes(target)).hexdigest().upper(),
                  models=models, rows=rows, hsi_payload_reads=0)
    if ablation:
        result['predictors'] = ['M0', 'M1', 'MG', 'QA']
    return result


def compare_legacy(current, previous):
    """Reconcile stored original channels, not a replay of the old executor."""
    for key in ('case', 'training_sha256', 'target_sha256', 'models', 'hsi_payload_reads'):
        if current[key] != previous[key]:
            raise AssertionError(f'Legacy identity/model changed: {key}')
    if len(current['rows']) != len(previous['rows']):
        raise AssertionError('Legacy row coverage changed')
    maximum = 0.
    for row, old in zip(current['rows'], previous['rows']):
        for key in ('budget_bytes', 'q', 'retained_bytes', 'contexts', 'rules',
                    'movable', 'distinct_arrangements'):
            if row[key] != old[key]:
                raise AssertionError(f'Legacy row changed: {key}')
        if [r['seed'] for r in row['arrangements']] != [r['seed'] for r in old['arrangements']]:
            raise AssertionError('Legacy arrangement seeds changed')
        for key in ('reference_gain_min', 'reference_gain_median', 'reference_gain_max'):
            if old[key] is None:
                if row[key] is not None:
                    raise AssertionError('Empty legacy reference became scored')
            else:
                maximum = max(maximum, abs(row[key]-old[key]))
        for new_score, old_score in zip([row['original'], *row['arrangements']],
                                         [old['original'], *old['arrangements']]):
            for key in ('status', 'n', 'tail_tokens'):
                if new_score[key] != old_score[key]:
                    raise AssertionError(f'Legacy scoring domain changed: {key}')
            if not old_score['n']:
                if new_score['losses'] is not None or new_score['gain'] is not None:
                    raise AssertionError('Empty legacy result became scored')
                continue
            if (len(new_score['losses']) != 4 or len(new_score['loss_sums']) != 4
                    or len(old_score['losses']) != 3 or len(old_score['loss_sums']) != 3):
                raise AssertionError('Legacy predictor channel shape changed')
            difference = max(abs(a-b) for a, b in zip(new_score['losses'][:3], old_score['losses']))
            sum_difference = max(abs(a-b)/old_score['n'] for a, b in zip(
                new_score['loss_sums'][:3], old_score['loss_sums']))
            maximum = max(maximum, difference, sum_difference, abs(new_score['gain']-old_score['gain']))
    if maximum > 1e-11:
        raise AssertionError(f'Legacy per-token score changed: {maximum}')
    return dict(models_identical=True, maximum_per_token_error=maximum, tolerance=1e-11,
                scope='stored original score channels and exact retained models')


def capability_matrix(payloads):
    groups = defaultdict(list)
    for payload in payloads:
        case = payload['case']
        if case['resources']:
            continue
        for row in payload['rows']:
            groups[case['family'], row['budget_bytes'], row['q']].append(row)
    checks = []
    for budget in core.BUDGETS:
        for family, q, direction, limit in (
                ('independent', 1, 'upper', .03), ('markov1', 1, 'upper', .03),
                ('long-context', 1, 'lower', .04), ('long-context', 4, 'lower', .02),
                ('rare-shared', 1, 'lower', .02), ('copied-blocks', 64, 'gap-upper', .08)):
            rows = groups[family, budget, q]
            values = [r['original']['gain'] for r in rows]
            if direction == 'gap-upper':
                values = [abs(r['original']['gain']-r['reference_gain_median']) for r in rows]
            value = sum(values)/len(values) if len(values) == 4 and all(v is not None for v in values) else None
            passed = value is not None and (value >= limit if direction == 'lower' else value <= limit)
            checks.append(dict(family=family, budget_bytes=budget, q=q, direction=direction,
                               threshold=limit, value=value, cases=len(rows), passed=passed))
    return dict(passed=all(c['passed'] for c in checks), checks=checks,
                not_a_general_null_calibration=True, no_hsi_execution_authorized=True)
