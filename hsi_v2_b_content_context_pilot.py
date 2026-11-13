"""B6fp fixed synthetic pilot with shared cumulative phase budgets."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from hsi_v2_b_constraint_sufficiency import Budget, ROOT, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['fixtures', 'produce', 'check'], required=True)
    a = p.parse_args()
    if sys.flags.optimize:
        raise RuntimeError('Assertions required; use Python without -O')
    cfg = json.loads(a.validation.read_text(encoding='utf-8'))
    assert cfg['status'] == 'approved' and a.output.resolve() == (ROOT/cfg['run_output']).resolve()
    b = Budget(a.output, a.phase, cfg['checkpoint'], sha(a.validation))
    status = 'stopped-invalid'
    print(f'B6fp | 14 fixed synthetic cases | phase {a.phase} | 900s cumulative /4GiB /128MiB total | workers1\n'
          f'Output: {a.output.resolve()} | no resume or automatic retry; partial output retained on failure\n'
          'ETA unavailable: tiny heterogeneous exact domains; no historical source', flush=True)
    try:
        b.guard()
        for entry in cfg['inputs']:
            assert sha(ROOT/entry['path']) == entry['sha256'], 'Frozen identity mismatch: '+entry['path']
        from v2.predictive_growth import content_context_pilot as study
        from v2.predictive_growth import content_context_pilot_check as checker
        cases = json.loads((ROOT/cfg['cases']).read_text(encoding='utf-8'))['cases']
        assert len(cases) == 14 and len({c['id'] for c in cases}) == 14
        if a.phase == 'fixtures':
            b.log('fixture agreement and corruption rejections')
            b.save('fixtures.json', checker.fixtures(study, b.guard))
        else:
            results, summary = {}, []
            for index, case in enumerate(cases, 1):
                b.guard(); b.log(f'{index}/14 {case["id"]}; complete A/B assignment enumeration')
                if a.phase == 'produce':
                    result = study.analyse(case, b.guard)
                    b.save(case['id']+'.json', result)
                else:
                    result = json.loads((a.output/'produce'/(case['id']+'.json')).read_text(encoding='utf-8'))
                    b.save(case['id']+'_check.json', checker.verify(case, result, b.guard))
                results[case['id']] = result
                summary.append(dict(case=case['id'], kind=case['kind'], A=result['A'], B=result['B'],
                                    output_bits=len(result['prepared']['mapping']['outputs']),
                                    distinct_supports=len(result['prepared']['supports'])))
            b.save('summary.json', summary)
            if a.phase == 'check':
                assert summary == json.loads((a.output/'produce/summary.json').read_text(encoding='utf-8'))
                b.save('replication_checks.json', checker.replication_checks(cases, results))
        b.guard(); status = 'completed'
        b.log(f'completed {a.phase}; artifacts in {b.folder}; next: '+('independent check' if a.phase == 'produce' else 'producer' if a.phase == 'fixtures' else 'internal readout validation'))
    except Exception as exc:
        b.log(f'stopped in {a.phase}: {type(exc).__name__}: {str(exc)[:200]}; retain partial results, correct/account before retry')
        b.save('error.json', dict(error=str(exc)[:2000], type=type(exc).__name__), closure=True)
        raise
    finally:
        b.save('events.json', b.events, closure=True)
        b.save('manifest.json', dict(status=status, validation_sha256=sha(a.validation), inputs=cfg['inputs'],
                                    invocation=[sys.executable, *sys.argv],
                                    metadata=dict(stage='B6fp', variant='synthetic AND H', historical_iteration=None,
                                                  sampling='complete finite enumeration', controls=['A','B'], workers=1),
                                    artifacts={q.name:dict(bytes=q.stat().st_size, sha256=sha(q)) for q in b.folder.iterdir() if q.is_file()}), closure=True)
        b.save('receipt.json', dict(status=status, phase=a.phase, elapsed_seconds=time.monotonic()-b.start,
                                   prior_computation_seconds=b.prior, peak_RSS_bytes=b.peak,
                                   validation_sha256=sha(a.validation), manifest_sha256=sha(b.folder/'manifest.json'),
                                   created_at=datetime.datetime.now().astimezone().isoformat(), documentation_time_charged=False), closure=True)


if __name__ == '__main__':
    main()
