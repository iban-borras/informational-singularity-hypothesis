"""B6dv saved-output validation; no source parse or new scientific hypothesis."""
import hashlib
import json
from pathlib import Path
import time

from .path_rule_extension_validation import validate_evaluation

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
BASE = REPO/'results/hsi_v2/path_rule_extension'
RUN = BASE/'B22_B23_B24_two_new_paths_20261106'
OLD = REPO/'results/hsi_v2/global_type_census/B22_B23_B24_fixed40_patch1_20261106'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def run():
    started = time.monotonic(); identities = 0
    manifest = read(RUN/'manifest.json'); validation = read(BASE/'validation_20261106.json')
    assert manifest['status'] == 'completed' and manifest['failure'] is None
    assert validation['status'] == 'passed' and validation['auditor_verdict'] == 'APPROVE'
    assert manifest['code'] == validation['code']
    for name, digest in manifest['code'].items():
        assert sha(ROOT/name) == digest; identities += 1
    for name, digest in validation['evidence'].items():
        assert sha(ROOT/name) == digest; identities += 1
    for name, entry in manifest['inputs'].items():
        p = ROOT/name; assert p.stat().st_size == entry['bytes'] and sha(p) == entry['sha256']; identities += 1
    for name, entry in manifest['artifacts'].items():
        p = RUN/name; assert p.stat().st_size == entry['bytes'] and sha(p) == entry['sha256']; identities += 1
    assert manifest['prior_compute_seconds'] == validation['prior_compute_seconds'] == 245
    assert manifest['aggregate_compute_seconds'] < 750 and manifest['sampled_peak_rss_bytes'] < 4 << 30

    contract = read(BASE/'prediction_contract_20261106.json'); vocab = read(RUN/'vocabulary.json')
    old_vocab = read(OLD/'vocabulary.json'); old_counts = read(OLD/'comparison.json')['counts']
    assert sha(BASE/'prediction_contract_20261106.json') == validation['prediction_contract_sha256']
    assert contract == read(RUN/'prediction_contract.json')
    transform = lambda path: [[2,3,1,True]] + [[a+1,b+1,c+1,u] for a,b,c,u in path]
    paths = old_vocab['paths'] + [transform(old_vocab['paths'][i]) for i in (0,2)]
    assert vocab['paths'] == contract['paths'] == paths and vocab['old_paths'] == old_vocab['paths']
    assert vocab['contents'] == contract['contents'] == old_vocab['contents']
    assert vocab['class_definition'] == old_vocab['class_definition']
    assert vocab['source_bindings'] == old_vocab['source_bindings']
    expected_keys = [(str(d-1),str(d),g,h) for d in (23,24) for g,h in ((0,5),(2,6))]
    assert len(contract['cases']) == 4
    for case, (source,target,g,h) in zip(contract['cases'], expected_keys):
        assert (case['source_depth'],case['target_depth'],case['source_path'],case['target_path']) == (source,target,g,h)
        assert case['prediction'] == old_counts[source]['table'][g]
        assert case['class_prediction'] == old_counts[source]['path_counts'][g]
    assert contract['primary'] == dict(relative_L1_numerator=1,relative_L1_denominator=10000,strictly_beat_two_copy_baseline=True,required_cases=4)
    assert contract['direction'] == dict(all_target_minus_prediction_nonpositive=True,required_cells=32)

    comparison = read(RUN/'comparison.json'); counts = comparison['counts']
    assert comparison['status'] == 'completed-path-rule-extension' and set(counts) == {'22','23','24'}
    assert comparison['controls_unchanged'] and comparison['predictor_verdict_unchanged']
    assert comparison['new_H_calls'] == comparison['new_P_calls'] == comparison['new_sources'] == 0
    assert comparison['global_S_computed'] is False and comparison['independent_historical_validation'] is False
    assert comparison['prediction_contract_sha256'] == validation['prediction_contract_sha256'] and comparison['predictions_precommitted']
    for depth, c in counts.items():
        artifact = read(RUN/f'B{depth}_census.json'); old = read(OLD/f'B{depth}_census.json')
        assert artifact['counts'] == c and artifact['depth'] == int(depth)
        assert artifact['checks'] == dict(alternative_assembly=True, old_rank2_LWZ=True, old40_reproduced=True)
        assert artifact['shared_parser'] and artifact['cost'] == comparison['costs'][depth]
        assert artifact['source'] == vocab['source_bindings']['bindings'][depth] == old['source']
        assert artifact['initial'] == old['initial']
        for key in ('rank2','eligible_rank2','content_counts'):
            assert c[key] == old_counts[depth][key]
        assert c['table'][:5] == old_counts[depth]['table'] and c['path_counts'][:5] == old_counts[depth]['path_counts']
        t,p,w = c['table'],c['path_counts'],c['content_counts']
        assert len(t) == len(p) == 7 and len(w) == 8 and all(len(row) == 8 for row in t)
        assert all(type(value) is int and value >= 0 for row in t for value in row)
        columns = [sum(t[g][j] for g in range(7)) for j in range(8)]
        coverage = dict(outside_vocabulary_by_path=[p[g]-sum(t[g]) for g in range(7)],
                        outside_paths_by_content=[w[j]-columns[j] for j in range(8)],
                        eligible_outside_paths=c['eligible_rank2']-sum(p),
                        eligible_outside_vocabulary=c['eligible_rank2']-sum(w),
                        rank2_outside_class=c['rank2']['L']-c['eligible_rank2'])
        assert coverage == artifact['coverage']
        assert all(value >= 0 for row in coverage.values() for value in (row if isinstance(row,list) else [row]))

    def difference(a,b):
        if isinstance(a,dict):
            assert a.keys() == b.keys()
            return {key:difference(a[key],b[key]) for key in a}
        if isinstance(a,list):
            assert len(a) == len(b)
            return [difference(x,y) for x,y in zip(a,b)]
        assert type(a) is int and type(b) is int and b >= 2*a
        return b-2*a

    for depth in ('23','24'):
        t = comparison['transitions'][depth]
        assert t['remainder'] == difference(counts[str(int(depth)-1)], counts[depth])
        assert t['copy_multiplier'] == 2 and t['all_intrinsic_cells_nonnegative']
        assert not t['remainder_is_independent_information'] and not t['remainder_is_exclusively_H']

    evaluation = read(RUN/'evaluation.json')
    assert validate_evaluation(contract,counts,evaluation) == read(RUN/'evaluation_verification.json')
    assert comparison['primary_verdict'] == evaluation['primary_verdict']
    assert comparison['directional_verdict'] == evaluation['directional_verdict']
    cases = []
    for row in evaluation['cases']:
        cases.append({key:row[key] for key in ('id','delta','L1_error','copy_L1_error','relative_L1','copy_relative_L1_same_denominator','precision_pass','strictly_beats_copy','primary_pass','class_diagnostic')})
    report = dict(status='validated',manifest_sha256=sha(RUN/'manifest.json'),
        code_sha256=sha(Path(__file__)),evaluation_checker_sha256=sha(Path(__file__).with_name('path_rule_extension_validation.py')),
        identities_checked=identities,table_cells_checked=168,old_cells_reproduced=120,new_cells_checked=48,
        intrinsic_cell_residuals_checked=112,coverage_sources_checked=3,frozen_literal_predictions_checked=32,
        primary_cases_checked=4,primary_pass_count=evaluation['primary_pass_count'],primary_verdict=evaluation['primary_verdict'],
        directional_verdict=evaluation['directional_verdict'],direction_counts=evaluation['direction_counts'],cases=cases,
        parser_rerun=False,payload_hashes_checked_without_parsing=True,historical_independence_claim=False,
        new_hypothesis_computation=False,global_S_computed=False,validation_process_seconds=time.monotonic()-started)
    target = BASE/'independent_result_validation_20261106.json'
    assert not target.exists(), 'Immutable validation already exists'
    target.write_text(json.dumps(report,sort_keys=True,separators=(',',':'))+'\n',encoding='utf-8')
    print('VALIDATED',identities,'identities;168cells;112copyresiduals;32predictions;4cases')
    print('Primary',report['primary_pass_count'],'/4;',report['primary_verdict'])
    print('Direction',report['direction_counts']); print('Receipt',target)


if __name__ == '__main__':run()
