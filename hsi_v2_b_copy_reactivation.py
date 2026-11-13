"""B6s: one next retained occurrence, directed H response, separate verify."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_global_h_core_certificate as old
from v2.predictive_growth import copy_reactivation as core


PLAN = old.ROOT/'docs/prereg/HSI_v2_B6s_Copy_Reactivation_v0.1.md'
AUTH = old.ROOT/'msgs/20261026T2312_iban_to-ariadna_b6s-copy-reactivation-go.md'
VALIDATION = old.BASE/'b6s_validation_20261026.json'
INVENTORY = old.REPO/'results/hsi_v2/minimal_predictive_state/inventory_20261026'
CODE = [*old.CODE,Path(__file__),old.REPO/'v2/predictive_growth/copy_reactivation.py',
        old.REPO/'tests/test_copy_reactivation.py']


def code():
    return {p.relative_to(old.ROOT).as_posix():old.sha(p.read_bytes()) for p in CODE}


def selection(budget):
    manifest = json.loads(budget.read(INVENTORY/'manifest.json',
        '3FE386F5C31BF64B75980C59CBCE3EE8510DB56F65DBE36995F23A4C73A3BEED'))
    rows = list(csv.DictReader(budget.read(INVENTORY/'exception_occurrences.csv',
        manifest['output_hashes']['exception_occurrences.csv']).decode('utf-8').splitlines()))
    qm = json.loads(budget.read(old.Q/'manifest.json',
        '932FDA48F8BB3B85EB7AABB24B361BA4A906303DCDED9DF6745720A054858A29'))
    base = json.loads(budget.read(old.Q/'selection.json',qm['artifacts']['selection.json']))['occurrence']
    leaf, = json.loads(budget.read(old.Q/'exception_certificate.json',
        qm['artifacts']['exception_certificate.json']))['cores']
    chosen = core.select(rows,base)
    old.require(chosen['member'] == 'b24:m3111', 'Fixed successor differs')
    start,bit = int(chosen['start_char'])+leaf['start_char'],int(chosen['start_bit'])+leaf['start_bit']
    old.require(start+leaf['witness']['offset_char'] == int(chosen['first_difference_global_char']), 'Witness locator')
    return dict(rule='least (start_char,member) in same class strictly after B6q baseline',
        baseline_member=base['member'],selected=chosen,core_start_char=start,core_start_bit=bit,
        core_stop_char=start+leaf['chars'],source_scope='retained content identity, not certified genealogy')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['run','verify'],required=True)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--verify-dir',type=Path)
    parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--validation-sha256',required=True)
    parser.add_argument('--manifest-sha256')
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();args.run_dir=args.run_dir.resolve()
    old.require(args.execute,'Explicit --execute required')
    if args.stage=='verify':old.require(args.verify_dir and args.manifest_sha256,'Verify destination and run identity required')
    folder=old.fresh(args.run_dir if args.stage=='run' else args.verify_dir)
    budget=old.Budget();results=[]
    print(f'B6s {args.stage}: one fixed next occurrence, three global contexts | workers 1 | no resume\n'
          f'Limits: 120 s, 512 MiB, 500,000 nodes | no complete H output\nOutput: {folder}',flush=True)
    try:
        budget.read(PLAN,args.plan_sha256.upper())
        validation=json.loads(budget.read(VALIDATION,args.validation_sha256.upper()))
        old.require(validation['status']=='validated' and validation['code']==code(),'Validated code differs')
        for name,h in validation['inputs'].items():budget.read(old.ROOT/name,h)
        if args.stage=='verify':
            m=json.loads(budget.read(args.run_dir/'manifest.json',args.manifest_sha256.upper()))
            old.require(m['status']=='completed' and m['code']==code(),'Run/code identity differs')
            for name,item in m['inputs'].items():budget.read(old.ROOT/name,item['sha256'])
            for name,h in m['artifacts'].items():
                old.require(Path(name).name==name,'Artifact path')
                budget.read(args.run_dir/name,h)
        chosen=selection(budget)
        if args.stage=='verify':
            old.require(json.loads((args.run_dir/'selection.json').read_text())==chosen,'Saved selection differs')
        old.dump(folder/'selection.json',chosen)
        print(f'Selected {chosen["selected"]["member"]}; binding its 129-character core to retained B23.',flush=True)
        payload,receipt,actual,ideal,_,_=old.inputs(budget)
        start,bit=chosen['core_start_char'],chosen['core_start_bit']
        if args.stage=='run':
            g=old.graph.decode(payload,16 << 20);budget.graph=g;budget.guard()
            old.require(asdict(g.summaries[g.root])==receipt['summary'],'Source receipt')
            old.require(all(tag!=old.graph.OPAQUE and (tag!=old.graph.RUN or data[1] in (0,data[0]))
                            for tag,data in g.nodes),'Source is not exact')
            old.require(g.summaries[g.sub(g.root,0,start)].bits==bit,'Selected bit rank')
            for label,terminal in old.CONTEXTS:
                print(f'Global cuts and retained images: {label} | ETA unavailable: compressed work varies',flush=True)
                root,shift=old.core.embedding(g,g.root,terminal)
                c=core.certify(g,root,start+shift,actual,ideal,old.GEOMETRY,budget.guard)
                c['context']=label;old.dump(folder/(label+'.json'),c)
                results.append(dict(context=label,outcome=c['outcome'],output_difference_count=c['output_difference_count'],
                    blocks=len(c['coverage']['blocks']),affected_chunks=len(c['coverage']['affected_chunks'])))
        else:
            source=old.Source(payload,budget.guard)
            old.require(source.sums[source.root]==tuple(receipt['summary'][k] for k in ('chars','bits','ones')),'Replay receipt')
            old.require(source.bit_rank(start)==bit,'Replay selected bit rank')
            for label,terminal in old.CONTEXTS:
                print(f'Independent replay: {label} | covers, arithmetic cuts and regex-length summaries',flush=True)
                c=json.loads((args.run_dir/(label+'.json')).read_text());old.require(c.pop('context')==label,'Context')
                result=core.verify(old.oracle.embed(source,terminal),c,actual,ideal,start+(terminal is not None),old.GEOMETRY,budget.guard)
                results.append(dict(context=label,**result))
        budget.guard();status,error='completed',None
    except (ValueError,OSError,KeyError,old.Limit,old.graph.Unresolved) as exc:
        status='resource-unresolved' if isinstance(exc,old.Limit) else 'stopped-invalid';error=str(exc)
    summary=dict(stage=args.stage,status=status,error=error,results=results,active_seconds=time.monotonic()-budget.start,
        sampled_peak_rss_bytes=budget.peak,raw_snapshot_reads=0,sqlite_queries=0,B24_state_reads=0,
        full_H_outputs_computed=0,source_claim='retained B23; one selected content-identical occurrence, genealogy unclaimed')
    old.dump(folder/'summary.json',summary)
    old.dump(folder/'manifest.json',dict(schema='b6s-copy-reactivation-v1',status=status,command=sys.argv,
        created_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,limits=old.LIMITS,inputs=budget.inputs,code=code(),
        artifacts={f.name:old.sha(f.read_bytes()) for f in folder.iterdir() if f.is_file()}))
    print(f'{status} | {summary["active_seconds"]:.3f} s | peak {budget.peak/(1<<20):.1f} MiB',flush=True)
    for r in results:print(f'{r["context"]}: {r["outcome"]} | {r["output_difference_count"]} differing output images | {r["blocks"]} blocks',flush=True)
    print(f'Report: {folder/"summary.json"}\nSTOP: {error or "fixed case complete; no additional occurrence or phase search"}',flush=True)
    return 0 if status=='completed' else 2


if __name__=='__main__':
    raise SystemExit(main())
