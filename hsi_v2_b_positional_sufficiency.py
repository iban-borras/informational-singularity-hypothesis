"""B6fn exact positional-support relaxation on six frozen certificates."""
import argparse
import datetime
import json
from pathlib import Path
import re
import sys
import time
from hsi_v2_b_constraint_sufficiency import Budget, ROOT, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['fixtures', 'produce', 'check'], required=True)
    a = p.parse_args(); cfg = json.loads(a.validation.read_text(encoding='utf-8'))
    assert cfg['status'] == 'approved'
    b = Budget(a.output, a.phase, cfg['checkpoint'], sha(a.validation)); status = 'stopped-invalid'
    print('B6fn | six fixed certificates | exact coefficient counts |900s cumulative computation/4GiB/128MiB | no automatic retry', flush=True)
    try:
        b.guard()
        for e in cfg['inputs']:
            assert sha(ROOT/e['path']) == e['sha256'], 'Frozen input mismatch: '+e['path']
        from v2.predictive_growth import positional_sufficiency as study
        from v2.predictive_growth import positional_sufficiency_check as checker
        if a.phase == 'fixtures':
            b.log('synthetic weighted-count and support fixtures')
            b.save('fixtures.json', checker.fixture_checks(study, b.guard))
        else:
            summary = []
            for index, name in enumerate(cfg['cases']):
                b.guard(); b.log(f'{index+1}/6 {name}; position supports, copies and total ones')
                cert = json.loads((ROOT/cfg['bank']/(name+'_prepared.json')).read_text())['certificate']
                prior = json.loads((ROOT/cfg['prior']/(name+'.json')).read_text())
                if a.phase == 'produce':
                    result = study.analyse(cert, b.guard)
                    b.save(name+'.json', result)
                else:
                    result = json.loads((a.output/'produce'/(name+'.json')).read_text())
                    b.save(name+'_check.json', checker.verify(cert, result, b.guard))
                vk, vkt = [r['outcome']['compatible_words'] for r in prior['models']]
                assert vk is not None and vkt is not None
                assert result['SK_words'] >= vk and result['SKT_words'] >= vkt
                vocabulary = set(re.findall('[01]+', cert['source']))
                novel = sorted({word for witness in result['SKT_witnesses']
                                for word in re.findall('[01]+', witness) if word not in vocabulary})
                summary.append(dict(case=name, chars=len(cert['source']), origins=len(result['origins']),
                                    free_origins=result['free_origins'], VK_words=vk, VKT_words=vkt,
                                    SK_words=result['SK_words'], SKT_words=result['SKT_words'],
                                    fixed_ones=result['fixed_ones'], target_ones=result['target_ones'],
                                    residual_ones=result['residual_ones'], novel_SKT_witness_runs=novel,
                                    coefficient_cells=result['coefficient_cells']))
            if a.phase == 'check':
                assert summary == json.loads((a.output/'produce/summary.json').read_text())
            b.save('summary.json', summary)
        b.guard(); status = 'completed'; b.log('completed; exact counts saved')
    except Exception as exc:
        b.save('error.json', dict(error=str(exc)[:2000], type=type(exc).__name__), closure=True)
        raise
    finally:
        b.save('events.json', b.events, closure=True)
        b.save('manifest.json', dict(status=status, validation_sha256=sha(a.validation), inputs=cfg['inputs'],
                                    invocation=[sys.executable, *sys.argv],
                                    artifacts={q.name:dict(bytes=q.stat().st_size, sha256=sha(q))
                                               for q in b.folder.iterdir() if q.is_file()}), closure=True)
        b.save('receipt.json', dict(status=status, phase=a.phase, elapsed_seconds=time.monotonic()-b.start,
                                   prior_computation_seconds=b.prior, peak_RSS_bytes=b.peak,
                                   validation_sha256=sha(a.validation), manifest_sha256=sha(b.folder/'manifest.json'),
                                   created_at=datetime.datetime.now().astimezone().isoformat(),
                                   documentation_time_charged=False), closure=True)


if __name__ == '__main__':
    main()
