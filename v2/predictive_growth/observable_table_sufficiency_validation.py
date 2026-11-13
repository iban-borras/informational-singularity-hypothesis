"""Separate B6ds reconstruction; no production census or bin counter imported."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
import hashlib
import json
from pathlib import Path
import time


def census(view):
    paths = view['site_paths']
    possible, excluded = Counter(), defaultdict(list)
    for i, j in combinations(range(len(paths)), 2):
        g, h = paths[i], paths[j]
        if g == h:
            continue
        key = tuple(sorted((g, h)))
        possible[key] += 1
        if not view['adjacency'][i][j]:
            excluded[key].append((i, j) if g < h else (j, i))
    blocks = []
    for inv in view['inventories']:
        g, h = inv['paths']; key = tuple(sorted((g, h)))
        missing = excluded[key] if g < h else [(j, i) for i, j in excluded[key]]
        blocks.append(dict(inventory=inv['id'], paths=[g, h],
                           left_sites=paths.count(g), right_sites=paths.count(h),
                           possible_pairs=possible[key], excluded_pairs=len(missing),
                           first_excluded=list(min(missing)) if missing else None,
                           complete=not missing))
    complete = all(b['complete'] for b in blocks)
    return dict(status='table-sufficient-certified' if complete else 'not-certified-by-complete-block-test',
                complete=complete, blocks=blocks, site_count=len(paths),
                table_shape=[len(view['paths']), len(view['contents'])],
                checked_inventory_blocks=len(blocks), all_assignments_claim=complete,
                sensitivity_demonstrated=False)


def original_check(view, saved):
    recipe = saved['recipe']; paths = view['site_paths']
    assert len(recipe) == len(paths)
    assert all(type(c) is int and 0 <= c < 8 for c in recipe)
    assert [recipe.count(c) for c in range(8)] == view['counts']
    table = [[sum(g == group and c == content for g, c in zip(paths, recipe))
              for content in range(8)] for group in range(5)]
    bins = [0] * 40
    # Direct physical pairs, then all matching inventory definitions.
    for i, j in combinations(range(len(paths)), 2):
        if not view['adjacency'][i][j] or paths[i] == paths[j] or recipe[i] == recipe[j]:
            continue
        for k, inv in enumerate(view['inventories']):
            if set(inv['paths']) != {paths[i], paths[j]} or set(inv['contents']) != {recipe[i], recipe[j]}:
                continue
            aligned = ((view['weights'][recipe[i]] > view['weights'][recipe[j]]) ==
                       (len(view['paths'][paths[i]]) > len(view['paths'][paths[j]])))
            bins[2*k + int(aligned)] += 1
    products = []
    for inv in view['inventories']:
        low_g, high_g = sorted(inv['paths'], key=lambda g: len(view['paths'][g]))
        low_c, high_c = sorted(inv['contents'], key=lambda c: view['weights'][c])
        products.extend([table[low_g][high_c] * table[high_g][low_c],
                         table[low_g][low_c] * table[high_g][high_c]])
    assert products == bins == saved['bins']
    denominators = {str(inv['id']): sum(bins[2*k:2*k+2]) for k, inv in enumerate(view['inventories'])}
    lost = [inv['id'] for inv in view['inventories'] if not denominators[str(inv['id'])]]
    score = None if lost else sum((Fraction(bins[2*k+1], sum(bins[2*k:2*k+2])) for k in range(20)), Fraction()) / 20
    assert denominators == saved['denominators'] and lost == saved['lost']
    assert (None if score is None else str(score)) == saved['score']
    return dict(status='checked', table=table, bins=bins, score=saved['score'])


def verify():
    started = time.perf_counter()
    root = Path(__file__).resolve().parents[3]
    results = root / 'hsi_agents_project/results/hsi_v2'
    base = results / 'observable_table_sufficiency'
    run = base / 'twelve_views_20261106'
    predecessor = results / 'context_prediction_evaluation'
    fixed = results / 'balanced_context_forecasts/B22_train_B23_B24_balanced_two1024_20261106'
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest().upper()
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    def guard():
        assert time.perf_counter() - started < 120, 'Checker time cap'
        assert datetime.now(timezone.utc) < datetime.fromisoformat('2026-11-06T13:06:00+01:00'), 'Block checkpoint'
    manifest = read(run / 'manifest.json')
    assert manifest['status'] == 'completed' and manifest['failure'] is None
    approved = read(base / 'validation_20261106.json')
    assert approved['status'] == 'passed' and approved['auditor_verdict'] == 'APPROVE'
    assert approved['code'] == manifest['code']
    for name, expected in manifest['code'].items():
        guard(); assert sha(root / name) == expected
    for entries, anchor in ((manifest['inputs'], root), (manifest['artifacts'], run)):
        for name, entry in entries.items():
            guard(); p = anchor / name
            assert p.stat().st_size == entry['bytes'] and sha(p) == entry['sha256']
    assert {p.name for p in run.iterdir()} == set(manifest['artifacts']) | {'manifest.json'}
    package = predecessor / 'readout_20261106/package_index.json'
    assert sha(package) == 'AA9070F49DEBDED351ED03FEDF8C6ACF251E883EA82E72EA41829BC40FFC44AC'
    inherited = {e['path']: e for e in read(package)['entries']}
    def bound_read(p):
        guard(); relative = p.relative_to(root).as_posix(); entry = inherited[relative]
        assert sha(p) == entry['sha256'] and p.stat().st_size == entry['bytes']
        assert manifest['inputs'][relative] == dict(sha256=entry['sha256'], bytes=entry['bytes'])
        return read(p)
    old_manifest = bound_read(predecessor / 'B23_B24_frozen_forecasts_20261106/manifest.json')
    old_receipt = bound_read(predecessor / 'result_validation_receipt_20261106.json')
    assert old_manifest['status'] == 'completed' and old_manifest['failure'] is None
    assert old_receipt['status'] == 'validated'
    assert old_receipt['manifest_sha256'] == sha(predecessor / 'B23_B24_frozen_forecasts_20261106/manifest.json')
    originals = bound_read(predecessor / 'B23_B24_frozen_forecasts_20261106/originals.json')
    result = read(run / 'certificates.json')
    expected = {f'{b}:copy{c}:{d}' for b in ('old', 'new') for c in (1, 2) for d in (22, 23, 24)}
    targets = {k for k in expected if not k.endswith(':22')}
    assert set(result['cells']) == expected and set(result['original_checks']) == set(originals) == targets
    blocks = certified = checked_bins = 0
    failed = []; site_total = 0
    for key in sorted(expected):
        view = bound_read(fixed / (key.replace(':', '_') + '_view.json'))
        assert len(view['paths']) == 5 and len(view['contents']) == 8 and len(view['inventories']) == 20
        rebuilt = census(view)
        assert rebuilt == result['cells'][key]
        blocks += len(rebuilt['blocks']); certified += rebuilt['complete']; site_total += rebuilt['site_count']
        failed.extend(dict(cohort=key, **b) for b in rebuilt['blocks'] if not b['complete'])
        if key in targets:
            if rebuilt['complete']:
                assert original_check(view, originals[key]) == result['original_checks'][key]
                checked_bins += 40
            else:
                assert result['original_checks'][key] == dict(status='not-checked-certificate-incomplete')
        print('Reconstructed crosspath blocks and permitted original:', key, flush=True)
    assert blocks == 240 and site_total == 922
    assert result['status'] == ('table-sufficient-certified' if certified == 12 else 'not-certified-by-complete-block-test')
    assert result['retrospective_diagnostic'] and result['known_domain_only']
    assert result['causal_attribution_of_prediction_failure'] is False and result['model_changed'] is False
    assert (result['new_draws'], result['new_target_original_scores'], result['new_payload_reads']) == (0, 0, 0)
    guard()
    report = dict(status='reconstructed', manifest_sha256=sha(run / 'manifest.json'),
                  verifier_sha256=sha(Path(__file__)), code_identities=len(manifest['code']),
                  bound_inputs=len(manifest['inputs']), artifacts=len(manifest['artifacts']),
                  cohorts=12, sites=site_total, certified_cohorts=certified,
                  inventory_blocks=blocks, failed_inventory_blocks=failed,
                  original_bins_checked=checked_bins, scientific_status=result['status'],
                  new_payload_reads=0, new_draws=0, measured_validation_seconds=time.perf_counter()-started)
    with (base / 'result_reconstruction_20261106.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2); stream.write('\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    verify()
