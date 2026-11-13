"""B6dw saved-output validation without source parsing or new hypotheses."""
import hashlib
import json
from pathlib import Path
import time

from .signed_path_balance_validation import verify, MAPS

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO.parent
BASE = REPO/'results/hsi_v2/signed_path_balance'
RUN = BASE/'five_maps_saved_counts_20261106'
OLD = REPO/'results/hsi_v2/path_rule_extension/B22_B23_B24_two_new_paths_20261106'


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
    assert manifest['prior_compute_seconds'] == validation['prior_compute_seconds'] == 190
    assert manifest['aggregate_compute_seconds'] < 750 and manifest['sampled_peak_rss_bytes'] < 4 << 30
    assert manifest['limits']['new_source_parses'] == 0

    source = read(RUN/'source_counts.json'); old = read(OLD/'comparison.json')
    assert source == old['counts']
    vocab = read(RUN/'vocabulary.json')
    assert vocab == read(OLD/'vocabulary.json')
    for g, h, _ in MAPS:
        assert vocab['paths'][h] == [[2,3,1,True]] + [[a+1,b+1,c+1,u] for a,b,c,u in vocab['paths'][g]]
    for depth in ('22', '23', '24'):
        assert source[depth] == read(OLD/f'B{depth}_census.json')['counts']
    prior = read(RUN/'prior_verdicts.json'); evaluation = read(OLD/'evaluation.json')
    assert prior == dict(primary=evaluation['primary_verdict'],direction=evaluation['directional_verdict'],
                         threshold_changed=False,new_predictor=False,new_source_parses=0)
    assert evaluation['primary_pass_count'] == 2 and evaluation['direction_counts'] == dict(negative=30,zero=0,positive=2)
    assert prior['primary'] == old['primary_verdict'] == 'does-not-pass-prespecified-criterion'
    assert prior['direction'] == old['directional_verdict'] == 'nonpositive-direction-does-not-hold'

    result = read(RUN/'balance.json')
    receipt = verify(source,result)
    assert receipt == read(RUN/'verification.json')
    oppositions, positive_finals = [], []
    for row in result['maps']:
        for content, cell in enumerate(row['cells']):
            record = dict(source_path=row['source_path'],target_path=row['target_path'],
                          provenance=row['provenance'],content=content,**cell)
            if cell['classification'] == 'opposite-sign':
                oppositions.append(record)
            if cell['final_delta'] > 0:
                positive_finals.append(record)
    report = dict(status='validated',manifest_sha256=sha(RUN/'manifest.json'),
                  code_sha256=sha(Path(__file__)),checker_sha256=sha(Path(__file__).with_name('signed_path_balance_validation.py')),
                  identities_checked=identities,scalar_balances_checked=45,summaries_checked=11,
                  literal_summary=result['literal_summary'],allclass_summary=result['allclass_summary'],
                  strata=result['strata'],opposite_sign_literal_cells=oppositions,positive_final_literal_cells=positive_finals,
                  prior_primary_verdict=prior['primary'],prior_directional_verdict=prior['direction'],
                  historical_independence_claim=False,new_payload_parses=0,new_scientific_queries=0,
                  validation_process_seconds=time.monotonic()-started)
    target = BASE/'independent_result_validation_20261106.json'
    assert not target.exists(), 'Immutable validation already exists'
    target.write_text(json.dumps(report,sort_keys=True,separators=(',',':'))+'\n',encoding='utf-8')
    print('VALIDATED',identities,'identities;45scalar balances;11 summaries')
    print('Literal totals',report['literal_summary'])
    print('Opposite-sign cells',len(oppositions),'positive final cells',len(positive_finals))
    print('Receipt',target)


if __name__ == '__main__':run()
