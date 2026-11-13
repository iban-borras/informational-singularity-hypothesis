"""B6ce A: saved common-bank feasibility, reused certificates and 15 bounded lots."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_inversion_sensitivity as previous
import hsi_v2_b_inversion_sensitivity_readout as certificates
from v2.predictive_growth import assignment_distribution_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/assignment_distribution_feasibility'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='8D8A403F31F69B348F202A391311C076FA173120B7BBD752FA5B4DED18AE06E5'
BANK,SOURCE=previous.BANK,previous.SOURCE
PLAN=ROOT/'docs/prereg/HSI_v2_B6ce_Assignment_Distribution_Feasibility_v0.1.md'
AUTH=ROOT/'msgs/20261103T1031_iban_to-ariadna_b6ce-bounded-certificate-lots-a.md'
VALIDATION=BASE/'validation_20261103.json'
COVERAGE=BASE/'preparation_20261103/coverage.json'
COVERAGE_SHA='4C8FF0F88573CC4AB8501CD48CE6FA1DE45ABB08901A31B5DC26176053F6DF19'
RUNS=(('common_support_bank','B22_B23_B24_fixed_bank_20261102'),('representative_sensitivity','B22_B23_B24_all_representatives_20261102'),
      ('inventory_sensitivity','B22_B23_B24_eight_inventories_20261103'),('inversion_sensitivity','B22_B23_B24_panel7_all_representatives_20261103'))
LOTS=tuple(f'cert{d}_{i:02d}' for d in study.DEPTHS for i in range(1,6))
PHASES=('prepare',*LOTS,'verify')
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_assignment_distribution_feasibility.py',*previous.CODE]))
LIMITS=dict(seconds_per_phase=900,rss_bytes=4<<30,output_bytes_per_phase=128<<20,workers=1,source_payload_bytes=128<<20,
    groups_per_lot=150,parent_chars_per_lot=4<<20,parent_chars_per_group=65536,groups_total=2589,new_certificates=2168,reused_certificates=421,
    lots=15,metadata_pair_work=400000,nodes_per_store=8000000,directed_queries_per_context=250000,
    new_candidates=0,new_H_calls=0,global_P_calls=0,assignment_scores=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def indexed(b,deep=False):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2511,'Unchanged predecessor package')
    if deep:
        b.begin('Prior package integrity',2511)
        for i,e in enumerate(p['entries'],1):
            f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,2511);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    return lambda p,binary=False:b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)


def bind(lookup,literal,paths,summary):
    require(summary['status']=='completed' and literal['status']=='certified-original-cohort' and not literal['historical_exchange_executed'],'Completed original certificates')
    slots={r['id']:r for r in literal['slots']};traces={r['id']:r for r in paths}
    require(len(slots)==len(literal['slots']) and len(traces)==len(paths) and set(slots)==set(traces)==set(summary['certified_ids']),'Complete unique certificate set')
    require(len(summary['certified_ids'])==len(slots),'No duplicate summary ID')
    for i,slot in slots.items():study.certificate(lookup[i],slot,traces[i])
    require(literal['literal_context_bytes']==sum(s['context_chars'] for s in slots.values())==summary['literal_context_bytes'],'Literal byte accounting')
    return slots


def reuse(banks,read):
    out={}
    for d in study.DEPTHS:
        lookup={r['id']:r for r in banks[d]['rows']};found={}
        _,lengths,_=SOURCE.source_info(read,d)
        for r in lookup.values():
            require(study.support.ancestry(r,int(d),lengths)==r['ancestry'] and study.support.selection.provenance(r['source'],r['context'],lengths[d])==r['provenance'],'Recorded direct-copy context and anchor')
        for name,run in RUNS:
            folder=REPO/'results/hsi_v2'/name/run/f'cert{d}';manifest=read(folder/'manifest.json')
            require(manifest['status']=='completed','Completed prior certificate phase')
            files=('literal_certificates.json','path_certificates.json','summary.json')
            for f in files:require(sha(folder/f)==manifest['artifacts'][f],'Prior phase artifact binding')
            slots=bind(lookup,*(read(folder/f) for f in files))
            for i in slots:found.setdefault(i,[]).append(folder.relative_to(ROOT).as_posix())
        out[d]=found
    return out


def parents(b,root,phase,expected):
    index=PHASES.index(phase)
    if not index:return {}
    prior=PHASES[index-1];m=b.read(root/prior/'manifest.json',expected.upper());chain=dict(m['stage_manifests']);chain[prior]=expected.upper()
    require(set(chain)==set(PHASES[:index]),'Complete preceding phase chain')
    for p,h in chain.items():
        m=b.read(root/p/'manifest.json',h);require(m['status']=='completed' and m['code']==code(),'Completed frozen phase '+p)
        for name,digest in m['artifacts'].items():require(sha(root/p/name)==digest,'Phase artifact '+p+'/'+name)
    return chain


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--phase',choices=PHASES,required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='prepare' else root.is_dir()),'New phase directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan and validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen implementation')
    for f,h in v['evidence'].items():require(sha(ROOT/f)==h,'Validation evidence')
    require(a.phase=='prepare' or a.parent_manifest_sha256,'Preceding phase identity required')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None;chain={}
    print(f'B6ce A | {a.phase} | common-bank certificate feasibility\nOutput: {folder}\n900 s / 4 GiB / 128 MiB per phase, one worker. 150 groups and 4 MiB literal context per lot.\nCompleted lots retained; no automatic retry or partial-lot resume. Assignment scores deferred.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        chain=parents(b,root,a.phase,a.parent_manifest_sha256);read=indexed(b,a.phase=='prepare')
        def stage(phase,name):
            m=b.read(root/phase/'manifest.json',chain[phase]);return b.read(root/phase/name,m['artifacts'][name])
        if a.phase=='prepare':
            coverage=b.read(COVERAGE,COVERAGE_SHA);banks={d:read(BANK/f'bank{d}/bank.json') for d in study.DEPTHS};matched=read(BANK/'match/matching.json')
            require(read(BANK/'verify/verification.json')['verdict']=='verified-common-pair-search','Verified saved common bank')
            reusable=reuse(banks,read);b.begin('Common pairs and complete certificate coverage',36)
            catalog=study.prepare(banks,matched,reusable,b.guard,b.progress);result=study.verify(banks,matched,catalog,reusable,b.guard)
            for d,c in catalog['by_depth'].items():
                old=coverage['catalog'][d];require(sorted(r['id'] for r in c['rows'])==old['used_ids'],'Same prepared scope')
                require(c['reused_ids']==sorted(old['certificates']) and c['batches']==old['proposed_batches'] and len(c['batches'])==5,'Unchanged selected batch plan')
            require(result['physical_pairs_checked']==76291 and result['common_signatures']==1741,'Complete planned support')
            b.save('catalog.json',catalog);b.save('reused_certificates.json',reusable);b.save('coverage.json',result)
        elif a.phase in LOTS:
            d=a.phase[4:6];index=int(a.phase[-2:])-1;c=stage('prepare','catalog.json')['by_depth'][d];lookup={r['id']:r for r in c['rows']};batch=c['batches'][index]
            rows=[lookup[i] for i in batch['ids']];require(sum(map(study.parent_size,rows))==batch['parent_chars']<=4<<20 and len(rows)<=150,'Fixed lot limits')
            census,lengths,_=SOURCE.source_info(read,d)
            result=certificates.certify(b,read(SOURCE.SOURCES/f'baseline_B{d}.bin',True),rows,census,lengths,d)
            require(result['certified_ids']==batch['ids'] and result['literal_context_bytes']==batch['parent_chars'],'Every fixed lot ID and byte verified')
        else:
            banks={d:read(BANK/f'bank{d}/bank.json') for d in study.DEPTHS};matched=read(BANK/'match/matching.json');catalog=stage('prepare','catalog.json')
            reusable=reuse(banks,read);require(reusable==stage('prepare','reused_certificates.json'),'Reused certificate bindings intact')
            result=study.verify(banks,matched,catalog,reusable,b.guard);costs={};covered={d:set(c['reused_ids']) for d,c in catalog['by_depth'].items()}
            for phase in LOTS:
                d=phase[4:6];lookup={r['id']:r for r in catalog['by_depth'][d]['rows']};s=stage(phase,'summary.json')
                slots=bind(lookup,stage(phase,'literal_certificates.json'),stage(phase,'path_certificates.json'),s)
                batch=catalog['by_depth'][d]['batches'][int(phase[-2:])-1];require(s['certified_ids']==batch['ids'] and not covered[d]&set(slots),'Exact nonduplicated lot')
                covered[d].update(slots);costs[phase]={k:s[k] for k in ('elapsed_seconds','sampled_peak_rss_bytes','literal_context_bytes','literal_P_calls','checked_source_queries')}
            for d,c in catalog['by_depth'].items():require(covered[d]=={r['id'] for r in c['rows']},'Every common-bank group has a directed certificate')
            result.update(verdict='verified-assignment-distribution-feasibility',certified_groups={d:len(ids) for d,ids in covered.items()},new_certificates=2168,reused_certificates=421,lot_costs=costs,
                independent_cores='complete content/context type joins; existing separate source reader and literal P certificates',shared_helpers='path extraction, certificate binding and batch metadata')
            b.save('verification.json',result)
        require(code()==v['code'],'Frozen core remains unchanged')
        result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,external_review=False,new_candidates=0,new_H_calls=0,global_P_calls=0,assignment_scores=0)
        b.save('summary.json',result);status='completed';print('Completed: '+result['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. Completed lots retained; unresolved remainder; no automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6ce-assignment-distribution-feasibility-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,stage_manifests=chain,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after feasibility and readout; distribution comparison remains a separate decision.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
