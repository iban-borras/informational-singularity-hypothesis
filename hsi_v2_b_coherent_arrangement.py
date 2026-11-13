"""B6ef: exact synthetic sensitivity and coherent-assignment feasibility pilot."""
import argparse
from collections import Counter
import datetime
from fractions import Fraction
import json
from pathlib import Path
import sys
import time
from hsi_v2_b_seam_repair import Budget, ROOT, sha
from v2.predictive_growth import coherent_arrangement as study
from v2.predictive_growth.historical_bridge_certificate import Limit


def neutral_signature(word, sites):
    nodes, starts = study.parse(word)
    physical = Counter((study.context_path(nodes, starts[s['start']]), word[s['start']:s['stop']]) for s in sites)
    return study.mask(word), Counter(n['rank'] for n in nodes), word.count('1'), physical


def execute(b):
    b.save('criteria_before_enumeration.json',dict(expected_orbits=study.EXPECTED, fixtures=study.FIXTURES,
        copies=study.COPIES, lags=study.LAGS, primary='same content fraction at lag1 on distinct ordered origin-pair edges',
        balanced_witness=dict(clustered=[0,0,1,1]*2, alternating=[0,1,0,1]*2,
                             lag1=['2/3','0'],lag2=['0','1']), historical_queries=0,
        reference_measure='Uniform distinct content assignments to origin slots, descriptive only'))
    all_cases = {}; replication = []
    for name, weights in study.FIXTURES.items():
        first = None
        for copies in study.COPIES:
            b.log('enumeration', f'{name}; {copies} whole-unit copies; 70 origin assignments, fixed physical-slot lags1/2')
            result = study.run_case(weights, copies, b.guard)
            b.save(f'{name}_copies{copies}.json',result)
            study.require(result['candidates']==70 and result['feasible']==study.EXPECTED[name],'Preregistered orbit size')
            if first is not None:
                study.require(result['spectrum']==first['spectrum'] and result['mean']==first['mean'],'Replication-invariant quotient')
                for a,c in zip(first['records'],result['records']):
                    study.require(a['assignment']==c['assignment'],'Same origin assignment support')
                    for x,y in zip(a['observations'],c['observations']):
                        study.require({k:v for k,v in x.items() if k!='physical_cells'}=={k:v for k,v in y.items() if k!='physical_cells'},'Exact distinct-edge table invariance')
                        study.require(y['physical_cells']==[copies*v for v in x['physical_cells']],'Physical occurrence counts scale')
                replication.append(dict(fixture=name,copies=copies,verified=True))
            else:
                first=result
            all_cases[name,copies] = result
            b.log('case-complete',f'{name}/{copies}: {result["feasible"]}/70 admissible; {len(result["spectrum"])} primary values; {result["status"]}')
    balanced = all_cases['balanced',1]
    wanted = ([0,0,1,1]*2,[0,1,0,1]*2)
    selected = [next(r for r in balanced['records'] if r['assignment']==a) for a in wanted]
    for row, expected in zip(selected, ((Fraction(2,3),Fraction()),(Fraction(),Fraction(1)))):
        study.require(tuple(study.fraction(x) for x in row['observations'])==expected,'Preregistered sensitive witness')
    b.save('sensitivity_witness.json',dict(shared_invariants=balanced['baseline'],arrangements=selected,
                                           invariant_scope='Selected module inventories, not all ancestor texts'))
    reverse=study.run_case(study.FIXTURES['balanced'],1,b.guard,reverse=True)
    canonical=lambda rows:sorted(rows,key=lambda x:x['assignment'])
    study.require(canonical(reverse['records'])==canonical(balanced['records']) and reverse['spectrum']==balanced['spectrum'],'Enumeration-order invariance')
    b.save('enumeration_order_check.json',dict(verified=True,assignments=36,reverse_candidates=70))
    b.save('replication_checks.json',replication)
    # Swap two occurrences only in copy2: neutral inventories still match.
    base=all_cases['balanced',2];seed=study.original(4)
    word,sites=study.construct(study.FIXTURES['balanced'],2,seed)
    picks=[s for s in sites if s['copy']==1 and s['context']==0 and s['origin'] in (0,1)]
    study.require(len(picks)==2,'Fixed incoherence intervention')
    chars=list(word)
    for s in picks:
        chars[s['start']:s['stop']]=study.MODULES[1-seed[s['origin']]]
    bad=''.join(chars)
    study.require(neutral_signature(word,sites)==neutral_signature(bad,sites),'Incoherent control preserves neutral invariants')
    reason=None
    try:
        study.certify(bad,sites)
    except ValueError as exc:
        reason=str(exc)
    study.require(reason=='Incoherent copy content','Rejection must isolate copy coherence')
    b.save('incoherent_control.json',dict(word=word,changed_word=bad,sites=sites,rejected=True,reason=reason,
                                        neutral_tree_ranks_bits_physical_inventory_equal=True))
    return dict(status='completed',synthetic_only=True,unique_orbits=study.EXPECTED,whole_copy_multipliers=list(study.COPIES),
                main_cases=9,origin_assignments_tested=630,extra_reverse_order_candidates=70,
                copy_coherence_rejection=True,sensitivity_witness_verified=True,replication_invariant=True,
                locked_fixture_is_inconclusive_for_sensitivity=True,independent_replicas=False,
                historical_organisation_tested=False,historical_queries=0,H_P_passes=0,
                spectra={name:all_cases[name,1]['spectrum'] for name in study.FIXTURES})


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();cfg=json.loads(args.validation.read_text(encoding='utf8'))
    study.require(cfg['status']=='approved','Concrete auditor gate')
    for row in cfg['inputs']:
        study.require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print(f'B6ef | synthetic coherent copies | 9 cases | 900s/4GiB/128MiB | output {args.output} | no resume; completed cases retained',flush=True)
    try:
        result=execute(b);b.save('summary.json',result);status=result['status']
        b.log('completed','Sensitivity/feasibility saved; result validation before scientific interpretation')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid'
        b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events)
        b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(args.validation),
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),invocation=[sys.executable,*sys.argv],
            elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,
            rss_peak_bytes=b.peak,workers=1,limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),
            artifacts={f.name:dict(bytes=f.stat().st_size,sha256=sha(f)) for f in args.output.iterdir() if f.is_file()}))


if __name__=='__main__':
    main()
