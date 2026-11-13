"""B6du saved-output validation and declared post-hoc complete lag comparisons."""
import hashlib
import json
from pathlib import Path
import time


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
BASE = REPO / 'results/hsi_v2/global_type_census'
RUN = BASE / 'B22_B23_B24_fixed40_patch1_20261106'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run():
    start = time.monotonic()
    manifest = read(RUN / 'manifest.json')
    validation = read(BASE / 'validation_patch1_20261106.json')
    assert manifest['status'] == 'completed' and manifest['failure'] is None
    assert validation['status'] == 'passed' and validation['auditor_verdict'] == 'APPROVE'
    assert manifest['code'] == validation['code']
    identities = 0
    for name, expected in manifest['code'].items():
        assert sha(ROOT / name) == expected
        identities += 1
    for name, expected in validation['evidence'].items():
        assert sha(ROOT / name) == expected
        identities += 1
    for name, entry in manifest['inputs'].items():
        path = ROOT / name
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
        identities += 1
    for name, entry in manifest['artifacts'].items():
        path = RUN / name
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256']
        identities += 1
    assert manifest['prior_compute_seconds'] == validation['prior_compute_seconds'] == 330
    assert manifest['aggregate_compute_seconds'] < 750
    assert manifest['sampled_peak_rss_bytes'] <= 4 << 30
    comparison = read(RUN / 'comparison.json')
    vocab = read(RUN / 'vocabulary.json')
    assert len(vocab['contents']) == 8 and len(vocab['paths']) == 5
    assert comparison['status'] == 'completed-global-fixed-type-census'
    assert comparison['controls_unchanged'] and comparison['predictor_verdict_unchanged']
    assert comparison['new_H_calls'] == comparison['new_P_calls'] == comparison['new_sources'] == 0
    assert not comparison['global_S_computed'] and not comparison['independent_historical_validation']
    counts = comparison['counts']
    assert set(counts) == {'22', '23', '24'}
    cells = 0
    for depth, c in counts.items():
        artifact = read(RUN / f'B{depth}_census.json')
        assert artifact['counts'] == c and artifact['depth'] == int(depth)
        assert artifact['checks'] == dict(alternative_assembly=True, old_rank2_LWZ=True)
        assert artifact['shared_parser'] is True
        assert artifact['cost'] == comparison['costs'][depth]
        assert artifact['source'] == vocab['source_bindings']['bindings'][depth]
        old = read(REPO / f'results/hsi_v2/compressed_chains/B22_B24_feasibility_20261102/B{depth}_census.json')
        rank = next(row for row in old['ranks'] if row['rank'] == 2)
        assert c['rank2'] == {k: rank[k] for k in ('L', 'W', 'Z')}
        assert artifact['initial'] == old['initial']
        t, p, w = c['table'], c['path_counts'], c['content_counts']
        assert len(t) == len(p) == 5 and len(w) == 8
        assert all(len(row) == 8 for row in t)
        assert all(type(v) is int and v >= 0 for row in t for v in row)
        columns = [sum(t[g][j] for g in range(5)) for j in range(8)]
        coverage = dict(outside_vocabulary_by_path=[p[g]-sum(t[g]) for g in range(5)],
                        outside_paths_by_content=[w[j]-columns[j] for j in range(8)],
                        eligible_outside_paths=c['eligible_rank2']-sum(p),
                        eligible_outside_vocabulary=c['eligible_rank2']-sum(w),
                        rank2_outside_class=c['rank2']['L']-c['eligible_rank2'])
        assert coverage == artifact['coverage']
        assert all(x >= 0 for value in coverage.values()
                   for x in (value if isinstance(value, list) else [value]))
        cells += 40

    def difference(before, after):
        if isinstance(before, dict):
            assert before.keys() == after.keys()
            return {k: difference(before[k], after[k]) for k in before}
        if isinstance(before, list):
            assert len(before) == len(after)
            return [difference(x, y) for x, y in zip(before, after)]
        assert type(before) is int and type(after) is int and after >= 2 * before
        return after - 2 * before

    for depth in ('23', '24'):
        t = comparison['transitions'][depth]
        assert t['remainder'] == difference(counts[str(int(depth)-1)], counts[depth])
        assert t['copy_multiplier'] == 2 and t['all_intrinsic_cells_nonnegative']
        assert not t['remainder_is_independent_information'] and not t['remainder_is_exclusively_H']

    lag = []
    for depth in ('22', '23'):
        before, after = counts[depth], counts[str(int(depth)+1)]
        rows = []
        for source_path in range(5):
            for target_path in range(5):
                x, y = before['table'][source_path], after['table'][target_path]
                delta = [b-a for a, b in zip(x, y)]
                source_total, target_total = sum(x), sum(y)
                l1 = sum(map(abs, delta))
                a, b = before['path_counts'][source_path], after['path_counts'][target_path]
                rows.append(dict(source_path=source_path, target_path=target_path,
                    literal_differences_target_minus_source=delta,
                    literal_source_total=source_total, literal_target_total=target_total,
                    literal_L1=l1, literal_L1_over_source=dict(numerator=l1, denominator=source_total),
                    literal_signed_sum=target_total-source_total,
                    literal_exact_matches=sum(d == 0 for d in delta),
                    literal_max_absolute_difference=max(map(abs, delta)),
                    class_source_count=a, class_target_count=b, class_difference=b-a,
                    class_absolute_relative_difference=dict(numerator=abs(b-a), denominator=a),
                    outside_vocabulary_difference=(b-target_total)-(a-source_total)))
        assert len(rows) == 25
        lag.append(dict(source_depth=int(depth), target_depth=int(depth)+1, pairs=rows))
    output = dict(status='validated', manifest_sha256=sha(RUN / 'manifest.json'),
        code_sha256=sha(Path(__file__)), identities_checked=identities,
        table_cells_checked=cells, residual_transitions_checked=2, coverage_sources_checked=3,
        parser_rerun=False, payload_hashes_checked_without_parsing=True,
        historical_independence_claim=False, global_S_computed=False,
        lag_scope='post-hoc complete 5x5 comparisons; target minus unscaled predecessor; no lineage or predictive claim',
        lag=lag, validation_process_seconds=time.monotonic()-start)
    target = BASE / 'independent_result_validation_20261106.json'
    assert not target.exists(), 'Immutable result validation output already exists'
    target.write_text(json.dumps(output, sort_keys=True, separators=(',', ':'))+'\n', encoding='utf-8')
    print('VALIDATED', identities, 'identities;', cells, 'matrix cells; 2 residual transitions; 50 lag pairs')
    print('Receipt', target)
    for transition in lag:
        print('Transition', transition['source_depth'], transition['target_depth'])
        for target_path in range(5):
            selected = min((r for r in transition['pairs'] if r['target_path'] == target_path),
                           key=lambda r: r['literal_L1'])
            print('L1-nearest', selected['source_path'], '->', target_path,
                  'literal_delta', selected['literal_differences_target_minus_source'],
                  'L1', selected['literal_L1'], 'source_total', selected['literal_source_total'],
                  'class_delta', selected['class_difference'], 'source_class', selected['class_source_count'])


if __name__ == '__main__':
    run()
