"""B6fq fixed saved boundary incidence and indicator feasibility."""
import argparse
import datetime
import json
from pathlib import Path
import sys
import time
from hsi_v2_b_constraint_sufficiency import Budget,ROOT,sha


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--validation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--phase',choices=['fixtures','produce','check'],required=True)
    a=parser.parse_args()
    if sys.flags.optimize:raise RuntimeError('Use Python without -O')
    cfg=json.loads(a.validation.read_text(encoding='utf-8'))
    assert cfg['status']=='approved' and a.output.resolve()==(ROOT/cfg['run_output']).resolve()
    b=Budget(a.output,a.phase,cfg['checkpoint'],sha(a.validation));status='stopped-invalid'
    print(f'B6fq | 6 saved small states | {a.phase} |900s cumulative/4GiB/128MiB total | workers1\n'
          f'Output: {a.output.resolve()} | no resume/automatic retry; partial artifacts preserved\n'
          'ETA unavailable: exact moment and certificate costs depend on incidence; no B22/B23/B24 payload',flush=True)
    try:
        b.guard()
        for entry in cfg['inputs']:
            assert sha(ROOT/entry['path'])==entry['sha256'],'Frozen input mismatch: '+entry['path']
        from v2.predictive_growth import copy_incidence as study
        from v2.predictive_growth import copy_incidence_check as checker
        if a.phase=='fixtures':
            b.log('fixed synthetic moments, linear certificates, fallback and corruption fixtures')
            b.save('fixtures.json',checker.fixtures(study,b.guard))
        else:
            selection=json.loads((ROOT/cfg['bank']/'selection_before_costs.json').read_text())['selected']
            assert [s['case'] for s in selection]==cfg['cases']
            summary=[]
            for i,s in enumerate(selection,1):
                b.guard();b.log(f'{i}/6 {s["case"]}; one-step map, moments and B certificates')
                cert=json.loads((ROOT/cfg['bank']/(s['case']+'_prepared.json')).read_text())['certificate']
                root,bits,ids=study.boundary(cert)
                if a.phase=='produce':
                    result=study.analyse(root,bits,s['geometry'],b.guard)
                    result.update(case=s['case'],saved_origin_ids=ids,geometry=s['geometry'])
                    b.save(s['case']+'.json',result)
                else:
                    # Independently check the boundary relabeling and frozen event-copy certificate.
                    assert len(set(ids))==len(ids) and ids==sorted(ids)
                    assert [cert['root'][p] for p,t in enumerate(root) if type(t)is int]==[ids[t] for t in root if type(t)is int]
                    assert checker.text(root,bits)==cert['source']
                    assert all(bits[i]==cert['nodes'][o]['value'] for i,o in enumerate(ids))
                    classes={c['origin']:c['positions'] for c in cert['copy_classes']}
                    assert len(classes)==len(cert['copy_classes'])==len(ids)
                    assert all(classes[o]==[p for p,t in enumerate(root) if type(t)is int and t==i] for i,o in enumerate(ids))
                    result=json.loads((a.output/'produce'/(s['case']+'.json')).read_text())
                    assert result['case']==s['case'] and result['saved_origin_ids']==ids and result['geometry']==s['geometry']
                    b.save(s['case']+'_check.json',checker.verify(root,bits,s['geometry'],result,b.guard))
                data=result['structure']
                summary.append(dict(case=s['case'],chars=len(cert['source']),origins=len(ids),
                                    retained_ANDs=len(data['profiles']),uniform_ANDs=sum(p['uniform'] for p in data['profiles']),
                                    distinct_supports=len(data['supports']),fixed_origins=len(result['fixed_origins']),
                                    certified_supports=sum(c is not None for c in result['support_certificates']),
                                    original_C=result['original_C'],A=result['A'],B=result['B']))
            b.save('summary.json',summary)
            if a.phase=='check':assert summary==json.loads((a.output/'produce/summary.json').read_text())
        b.guard();status='completed';b.log('completed; exact certificates saved; next: '+('readout validation' if a.phase=='check' else 'next audited phase'))
    except Exception as exc:
        b.log('stopped: '+str(exc)[:240]+'; preserve partial results, no automatic retry')
        b.save('error.json',dict(type=type(exc).__name__,error=str(exc)[:2000]),closure=True)
        raise
    finally:
        b.save('events.json',b.events,closure=True)
        b.save('manifest.json',dict(status=status,validation_sha256=sha(a.validation),inputs=cfg['inputs'],
                                    invocation=[sys.executable,*sys.argv],
                                    metadata=dict(stage='B6fq',source_kind='six exposed small constructed post-H certificates',workers=1),
                                    artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in b.folder.iterdir() if p.is_file()}),closure=True)
        b.save('receipt.json',dict(status=status,phase=a.phase,elapsed_seconds=time.monotonic()-b.start,
                                   prior_computation_seconds=b.prior,peak_RSS_bytes=b.peak,validation_sha256=sha(a.validation),
                                   manifest_sha256=sha(b.folder/'manifest.json'),created_at=datetime.datetime.now().astimezone().isoformat(),
                                   documentation_time_charged=False),closure=True)


if __name__=='__main__':main()
