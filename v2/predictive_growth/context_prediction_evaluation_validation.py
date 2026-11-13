"""Separate B6dr result reconstruction; run only after the evaluation gate opens."""
from datetime import datetime
from fractions import Fraction as Q
import hashlib
import json
from pathlib import Path
import re
import sys
import time


def verify():
    sys.set_int_max_str_digits(20000)
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[3]
    results = root/'hsi_agents_project/results/hsi_v2'
    base = results/'context_prediction_evaluation'
    run = base/'B23_B24_frozen_forecasts_20261106'
    fixed = results/'balanced_context_forecasts/B22_train_B23_B24_balanced_two1024_20261106'
    forecast_run = results/'context_forecast_completion/two_pending_balanced_two4096_20261106'
    package = results/'context_forecast_completion/readout_20261106/package_index.json'
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest().upper()
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    manifest = read(run/'manifest.json')
    assert manifest['status'] == 'completed' and manifest['failure'] is None
    approved = read(base/'validation_20261106.json')
    assert approved['auditor_verdict'] == 'APPROVE' and manifest['code'] == approved['code']
    for name, digest in manifest['code'].items():
        assert sha(root/name) == digest
    for entries, relative in ((manifest['inputs'], root), (manifest['artifacts'], run)):
        for name, entry in entries.items():
            p = relative/name
            assert p.stat().st_size == entry['bytes'] and sha(p) == entry['sha256']
    assert {p.name for p in run.iterdir()} == set(manifest['artifacts']) | {'manifest.json'}
    lock = read(run/'forecast_lock.json')
    assert lock['package_sha256'] == sha(package) == '17E80BBE0F310E6AB1C95C250A8BD6D3F3144768D94DD42363F52C91F7176511'
    inherited = {e['path']: e for e in read(package)['entries']}
    def inherited_read(p):
        entry = inherited[p.relative_to(root).as_posix()]
        assert sha(p) == entry['sha256'] and p.stat().st_size == entry['bytes']
        return read(p)
    forecasts = inherited_read(forecast_run/'forecasts.json')
    receipt = inherited_read(results/'context_forecast_completion/result_validation_receipt_20261106.json')
    assert receipt['status'] == 'validated' and receipt['manifest_sha256'] == sha(forecast_run/'manifest.json')
    assert lock['forecasts_sha256'] == sha(forecast_run/'forecasts.json')
    assert lock['manifest_sha256'] == receipt['manifest_sha256']
    assert lock['validation_receipt_sha256'] == sha(results/'context_forecast_completion/result_validation_receipt_20261106.json')
    assert lock['target_scores_opened'] is False and lock['code'] == manifest['code']
    assert datetime.fromisoformat(lock['created_utc']) <= datetime.fromisoformat(manifest['created_utc'])
    expected = {f'{bank}:copy{copy}:{depth}' for bank in ('old', 'new') for copy in (1, 2) for depth in (22, 23, 24)}
    targets = sorted(k for k in expected if not k.endswith(':22'))
    assert forecasts['status'] == 'forecasts-ready' and set(forecasts['cells']) == expected
    assert forecasts['target_original_scores_computed'] == 0
    assert (forecasts['cohorts'], forecasts['development_cohorts'], forecasts['target_cohorts']) == (12, 4, 8)
    for key, cell in forecasts['cells'].items():
        assert len(cell['batches']) == 2
        assert cell['status'] == ('qualified-development' if key.endswith(':22') else 'qualified-forecast')
        for batch_index, b in enumerate(cell['batches']):
            assert b['quality'] and b['null']['quality'] and b['null']['full_support'] >= 32
            if key.endswith(':22'):
                assert Q(b['constant']) == Q(cell['original']) - Q(b['null']['mean'])
            else:
                assert cell['target_original_computed'] is False and not {'original', 'original_bins'} & cell.keys()
                assert cell['coverage']['seen_path_sites'] > 0 and cell['coverage']['seen_content_sites'] > 0
                m = b['model']
                assert m['quality'] and m['full_support'] >= 32 and Q(m['ess']) >= 32 and Q(m['max_normalized_weight']) <= Q(1, 10)
                assert Q(b['prediction']) == Q(m['mean']) - Q(b['null']['mean'])
                dev = ':'.join(key.split(':')[:2]) + ':22'
                assert cell['development'] == dev and b['development_constant'] == forecasts['cells'][dev]['batches'][batch_index]['constant']
    graph = inherited_read(fixed/'dependency_graph.json')
    assert graph == forecasts['dependency_graph'] == lock['dependency_graph']
    components = graph['components']
    assert sorted(k for group in components for k in group) == targets and all(components)
    weights = {k: Q(1, len(components) * len(group)) for group in components for k in group}
    assert sum(weights.values()) == 1
    assert {k: str(v) for k, v in weights.items()} == graph['weights'] == lock['weights']
    assert lock['targets'] == targets
    cohorts = inherited_read(fixed/'cohorts.json')
    inventories = inherited_read(fixed/'inventories.json')
    assert sum(len(c['retained_ids']) for c in cohorts.values()) == 922 and len(inventories) == 20
    # Only here, after completed production and locked forecast/gate checks, read assignments.
    catalog = inherited_read(results/'context_certificate_coverage/B22_B23_B24_fixed922_20261106/cohort_catalogs.json')
    originals = read(run/'originals.json'); evaluation = read(run/'evaluation.json')
    assert set(originals) == set(evaluation['cohorts']) == set(targets)
    words = sorted({word for inv in inventories for word in inv['words']})
    paths = sorted({tuple(map(tuple, path)) for inv in inventories for path in inv['paths']})
    word_weights = []
    for word in words:
        match = re.fullmatch(r'\(([01]*)\(([01]+)\)([01]*)\)', word)
        assert match and '0' in match[2]
        word_weights.append(len(match[1]) + len(match[3]) + 1)
    specs = [dict(id=x['id'], contents=sorted(words.index(w) for w in x['words']), paths=sorted(paths.index(tuple(map(tuple, p))) for p in x['paths'])) for x in inventories]
    scores = {}; cells = {}; pair_checks = 0
    for key in targets:
        bank, region, depth = key.split(':')
        source_rows = catalog[bank]['by_depth'][depth]['rows']
        lookup = {r['id']: r for r in source_rows}; assert len(lookup) == len(source_rows)
        rows = [lookup[i] for i in cohorts[key]['retained_ids']]
        recipe = [words.index(r['word']) for r in rows]
        row_paths = [paths.index(tuple((s['child']['rank'], s['parent']['rank'], s['other_max_rank'], s['unique']) for s in r['context']['path'])) for r in rows]
        parents = [r['context']['stop_parent'] for r in rows]
        adjacent = [[i != j and (a['stop'] <= b['start'] or b['stop'] <= a['start']) for j, b in enumerate(parents)] for i, a in enumerate(parents)]
        v = dict(schema='b6dm-view-v1', contents=words, paths=[[list(s) for s in p] for p in paths], weights=word_weights, inventories=specs, site_paths=row_paths, counts=[recipe.count(c) for c in range(len(words))], adjacency=adjacent)
        assert v == inherited_read(fixed/(key.replace(':', '_')+'_view.json'))
        bins = []
        for inv in specs:
            counts = [0, 0]; g, h = inv['paths']; c, d = inv['contents']
            for i, pi in enumerate(row_paths):
                if pi != g: continue
                for j, pj in enumerate(row_paths):
                    if pj != h or {recipe[i], recipe[j]} != {c, d}: continue
                    pair_checks += 1
                    a, b = parents[i], parents[j]
                    if max(a['start'], b['start']) < min(a['stop'], b['stop']): continue
                    counts[int((word_weights[recipe[i]] - word_weights[recipe[j]]) * (len(paths[g]) - len(paths[h])) > 0)] += 1
            bins.extend(counts)
        denominators = {str(inv['id']): bins[2*i]+bins[2*i+1] for i, inv in enumerate(specs)}
        lost = [inv['id'] for inv in specs if denominators[str(inv['id'])] == 0]
        score = None if lost else sum((Q(bins[2*i+1], denominators[str(inv['id'])]) for i, inv in enumerate(specs)), Q()) / 20
        scores[key] = score
        detail = dict(ids=[r['id'] for r in rows], recipe=recipe, bins=bins, score=None if score is None else str(score), denominators=denominators, lost=lost)
        assert originals[key] == detail
        out = evaluation['cohorts'][key]
        assert out['original'] == detail['score'] and out['weight'] == str(weights[key]) and len(out['batches']) == 2
        cells[key] = []
        for number, b in enumerate(forecasts['cells'][key]['batches']):
            mu0, mum = Q(b['null']['mean']), Q(b['model']['mean'])
            prediction, constant = mum-mu0, Q(b['development_constant'])
            delta = None if score is None else score-mu0
            errors = None if score is None else dict(model=abs(score-mum), zero=abs(score-mu0), development=abs(score-mu0-constant))
            cells[key].append(errors)
            sign = lambda q: (q > 0)-(q < 0)
            expected_row = dict(observed_deviation=None if delta is None else str(delta), prediction=str(prediction), development_constant=str(constant), uniform_mean=str(mu0), model_mean=str(mum), observed_sign=None if delta is None else sign(delta), prediction_sign=sign(prediction), absolute_errors=None if errors is None else {k: str(x) for k, x in errors.items()})
            assert out['batches'][number] == expected_row
        print('Reconstructed original and errors:', key, flush=True)
    missing = [k for k in targets if scores[k] is None]
    assert evaluation['missing_support_cohorts'] == missing and evaluation['subsets_dropped'] is False
    flags = []; failures = []
    if missing:
        assert evaluation['status'] == 'not-evaluable' and evaluation['criterion_met'] is None and evaluation['batches'] == []
    else:
        assert len(evaluation['batches']) == 2
        groups = {'all': targets, **{b: [k for k in targets if k.split(':')[0] == b] for b in ('old', 'new')}, **{c: [k for k in targets if k.split(':')[1] == c] for c in ('copy1', 'copy2')}}
        for number, batch in enumerate(evaluation['batches']):
            passes = []; assert set(batch['aggregates']) == set(groups)
            for group, keys in groups.items():
                normalized = {k: weights[k]/sum(weights[t] for t in keys) for k in keys}
                maes = {m: sum(normalized[k]*cells[k][number][m] for k in keys) for m in ('model', 'zero', 'development')}
                gains = {m: maes[m]-maes['model'] for m in ('zero', 'development')}
                relative = {m: None if maes[m] == 0 else gains[m]/maes[m] for m in gains}
                decision = {m: (maes[m] > 0 and 10*maes['model'] <= 9*maes[m]) if group == 'all' else maes['model'] < maes[m] for m in gains}
                out = dict(keys=keys, normalized_weights={k: str(x) for k, x in normalized.items()}, mae={k: str(x) for k, x in maes.items()}, absolute_gains={k: str(x) for k, x in gains.items()}, relative_gains={k: None if x is None else str(x) for k, x in relative.items()}, passes=decision)
                assert batch['aggregates'][group] == out
                passes.extend(decision.values()); failures.extend([dict(batch=number, group=group, comparator=m) for m, ok in decision.items() if not ok])
            assert batch['criterion_met'] == all(passes); flags.append(all(passes))
        assert evaluation['criterion_met'] == all(flags)
        assert evaluation['status'] == ('criterion-met' if all(flags) else 'criterion-not-met')
    assert evaluation['target_original_scores_computed'] == 8 and evaluation['new_draws'] == 0 and evaluation['refit'] is False
    assert evaluation['retrospective'] is True and evaluation['independent_historical_validation'] is False and evaluation['quality_is_error_guarantee'] is False
    assert evaluation['forecasts_sha256'] == lock['forecasts_sha256'] and evaluation['forecast_lock_sha256'] == sha(run/'forecast_lock.json')
    report = dict(status='reconstructed', manifest_sha256=sha(run/'manifest.json'), verifier_sha256=sha(Path(__file__)), code_identities=len(manifest['code']), artifact_files=len(manifest['artifacts']), bound_inputs=len(manifest['inputs']), original_cohorts=8, original_bins=320, original_pair_checks=pair_checks, missing_support_cohorts=missing, criterion_status=evaluation['status'], criterion_met=evaluation['criterion_met'], failed_comparisons=failures, new_draws=0, refit=False, measured_validation_seconds=time.perf_counter()-started)
    with (base/'result_reconstruction_20261106.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    verify()
