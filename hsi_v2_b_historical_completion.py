"""B6u: complete the fixed three-member series without repeating its two audited runs."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_global_h_core_certificate as old
from v2.predictive_growth import copy_reactivation as response, historical_completion as core


PLAN = old.ROOT/'docs/prereg/HSI_v2_B6u_Historical_Completion_v0.1.md'
AUTH = old.ROOT/'msgs/20261027T0834_iban_to-ariadna_b6u-historical-completion-go.md'
VALIDATION = old.BASE/'b6u_validation_20261027.json'
INVENTORY = old.REPO/'results/hsi_v2/minimal_predictive_state/inventory_20261026'
CODE = [*old.CODE,Path(__file__),*(old.REPO/'v2/predictive_growth'/f'{n}.py' for n in
        ('copy_reactivation','historical_completion','cut_survival','ordered_provenance_oracle')),
        *(old.REPO/'tests'/f'test_{n}.py' for n in ('historical_completion','copy_reactivation','cut_survival'))]
PRIOR = [
    (core.MEMBERS[0],'global_h_20261026','0CB194CE17AA480D3D5F44CD545EA6806046ECA3CEA8981E2540724D2D7C0B5D',
     'global_h_20261026_verify_absolute','E27117A7C5C597D34370455EA4137C897DE2A1FC6686F84D63DC9D435C8C958A'),
    (core.MEMBERS[1],'copy_reactivation_20261026','B4936F4C0865D09161418A3FE908A07E2F155E18027F9AF0449AA529F417EA9B',
     'copy_reactivation_20261026_verify','04712B75BCDB9CE252F1822C13611D311D0D93A3E0D1FA1D2A73B4CCD4B529FD')]


def code():
    return {p.relative_to(old.ROOT).as_posix():old.sha(p.read_bytes()) for p in CODE}


def selection(budget):
    m=json.loads(budget.read(INVENTORY/'manifest.json','3FE386F5C31BF64B75980C59CBCE3EE8510DB56F65DBE36995F23A4C73A3BEED'))
    rows=list(csv.DictReader(budget.read(INVENTORY/'exception_occurrences.csv',
        m['output_hashes']['exception_occurrences.csv']).decode('utf-8').splitlines()))
    q=json.loads(budget.read(old.Q/'manifest.json','932FDA48F8BB3B85EB7AABB24B361BA4A906303DCDED9DF6745720A054858A29'))
    reference=json.loads(budget.read(old.Q/'selection.json',q['artifacts']['selection.json']))['occurrence']
    leaf,=json.loads(budget.read(old.Q/'exception_certificate.json',q['artifacts']['exception_certificate.json']))['cores']
    return core.selection(rows,reference,leaf)


def priors(budget):
    rows=[]
    for member,run,rh,verify,vh in PRIOR:
        summaries=[]
        for name,h in ((run,rh),(verify,vh)):
            folder=old.BASE/name
            m=json.loads(budget.read(folder/'manifest.json',h))
            old.require(m['status']=='completed','Prior manifest is not completed')
            summaries.append(json.loads(budget.read(folder/'summary.json',m['artifacts']['summary.json'])))
        rows.extend(core.prior_rows(member,*summaries))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['run','verify'],required=True)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--verify-dir',type=Path)
    p.add_argument('--plan-sha256',required=True)
    p.add_argument('--validation-sha256',required=True)
    p.add_argument('--manifest-sha256')
    p.add_argument('--execute',action='store_true')
    a=p.parse_args();a.run_dir=a.run_dir.resolve()
    old.require(a.execute,'Explicit --execute required')
    if a.stage=='verify':old.require(a.verify_dir and a.manifest_sha256,'Verify folder and run identity required')
    folder=old.fresh(a.run_dir if a.stage=='run' else a.verify_dir)
    budget=old.Budget();results=[]
    print(f'B6u {a.stage}: retained B23, one remaining occurrence, three contexts | workers 1 | no resume\n'
          f'Limits: 120 s, 512 MiB | previous six results are receipt-only\nOutput: {folder}',flush=True)
    try:
        budget.read(PLAN,a.plan_sha256.upper())
        validation=json.loads(budget.read(VALIDATION,a.validation_sha256.upper()))
        old.require(validation['status']=='validated' and validation['code']==code(),'Validated code differs')
        for rel,h in validation['inputs'].items():budget.read(old.ROOT/rel,h)
        if a.stage=='verify':
            m=json.loads(budget.read(a.run_dir/'manifest.json',a.manifest_sha256.upper()))
            old.require(m['status']=='completed' and m['code']==code(),'Run identity/status differs')
            for rel,item in m['inputs'].items():budget.read(old.ROOT/rel,item['sha256'])
            for name,h in m['artifacts'].items():
                old.require(Path(name).name==name,'Artifact path')
                budget.read(a.run_dir/name,h)
        chosen=selection(budget);previous=priors(budget)
        if a.stage=='verify':old.require(json.loads((a.run_dir/'selection.json').read_text())==chosen,'Selection replay differs')
        old.dump(folder/'selection.json',chosen)
        print('Fixed set saved: b24:m1419, b24:m3111, b24:m3581; evaluating only b24:m3581.',flush=True)
        payload,receipt,actual,ideal,_,_=old.inputs(budget)
        start,bit=chosen['core_start_char'],chosen['core_start_bit']
        if a.stage=='run':
            g=old.graph.decode(payload,16 << 20);budget.graph=g;budget.guard()
            old.require(asdict(g.summaries[g.root])==receipt['summary'],'Source receipt differs')
            old.require(all(tag!=old.graph.OPAQUE and (tag!=old.graph.RUN or data[1] in (0,data[0]))
                            for tag,data in g.nodes),'Source is not exact')
            old.require(g.summaries[g.sub(g.root,0,start)].bits==bit,'Selected bit rank differs')
        else:
            source=old.Source(payload,budget.guard)
            old.require(source.sums[source.root]==tuple(receipt['summary'][k] for k in ('chars','bits','ones')),'Replay receipt')
            old.require(source.bit_rank(start)==bit,'Replay selected bit rank')
        for label,terminal in old.CONTEXTS:
            print(f'{a.stage}: b24:m3581 / {label} | ETA unavailable: compressed navigation cost varies',flush=True)
            if a.stage=='run':
                root,shift=old.core.embedding(g,g.root,terminal)
                c=response.certify(g,root,start+shift,actual,ideal,old.GEOMETRY,budget.guard)
                old.dump(folder/(label+'.json'),dict(context=label,**c))
                result=dict(outcome=c['outcome'],output_difference_count=c['output_difference_count'],
                            blocks=len(c['coverage']['blocks']),affected_chunks=len(c['coverage']['affected_chunks']))
            else:
                c=json.loads((a.run_dir/(label+'.json')).read_text());old.require(c.pop('context')==label,'Context binding')
                result=response.verify(old.oracle.embed(source,terminal),c,actual,ideal,
                                       start+(terminal is not None),old.GEOMETRY,budget.guard)
            results.append(dict(context=label,**result));budget.guard()
            print(f'{len(results)}/3 contexts | {time.monotonic()-budget.start:.2f} s | '
                  f'peak {budget.peak/(1<<20):.1f} MiB | workers 1 | {result["outcome"]}',flush=True)
        aggregate=dict(schema='b6u-fixed-inventory-series-v1',members=list(core.MEMBERS),
            scope=chosen['scope'],rows=previous+[dict(member=core.MEMBERS[2],context=x['context'],
                outcome=x['outcome'],output_difference_count=x['output_difference_count'],evidence='new-B6u-certificate') for x in results])
        if a.stage=='verify':old.require(aggregate==json.loads((a.run_dir/'aggregate.json').read_text()),'Aggregate replay differs')
        old.dump(folder/'aggregate.json',aggregate)
        budget.guard();status,error='completed',None
    except (ValueError,OSError,KeyError,old.Limit,old.graph.Unresolved) as exc:
        status='resource-unresolved' if isinstance(exc,old.Limit) else 'stopped-invalid';error=str(exc)
    summary=dict(stage=a.stage,status=status,error=error,results=results,active_seconds=time.monotonic()-budget.start,
        sampled_peak_rss_bytes=budget.peak,new_occurrences=1,prior_occurrences_recomputed=0,
        raw_snapshot_reads=0,sqlite_queries=0,B24_state_reads=0,full_H_outputs_computed=0,
        source_claim='retained B23; fixed class inventory; separate single-occurrence counterfactuals')
    old.dump(folder/'summary.json',summary)
    old.dump(folder/'manifest.json',dict(schema='b6u-historical-completion-v1',status=status,command=sys.argv,
        created_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,limits=old.LIMITS,inputs=budget.inputs,code=code(),
        artifacts={f.name:old.sha(f.read_bytes()) for f in folder.iterdir() if f.is_file()}))
    print(f'{status} | {summary["active_seconds"]:.3f} s | peak {budget.peak/(1<<20):.1f} MiB\n'
          f'Report: {folder/"summary.json"}\nSTOP: {error or "fixed series complete; no additional search"}',flush=True)
    return 0 if status=='completed' else 2


if __name__=='__main__':
    raise SystemExit(main())
