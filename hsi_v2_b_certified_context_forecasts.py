"""B6do: unchanged B6dm forecasts with certified fixed cohorts."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time
import hsi_v2_b_context_prediction_preparation as preparation
import hsi_v2_b_context_certificate_coverage as coverage

ROOT,REPO=preparation.ROOT,preparation.REPO
BASE=REPO/'results/hsi_v2/certified_context_forecasts'
PLAN=ROOT/'docs/prereg/HSI_v2_B6do_Certified_Context_Forecasts_v0.1.md'
AUTH=preparation.AUTH
PACKAGE=coverage.BASE/'readout_20261106/package_index.json'
PACKAGE_SHA='54A27763C94822CAB997A74123AD00A3DA4DEC4848977ADE0D7CC92001C798F0'
REFERENCE=coverage.BASE/'B22_B23_B24_fixed922_20261106'
VALIDATION=BASE/'validation_20261106.json'
RESULT_AUDIT=ROOT/'docs/HSI_v2_B6dn_Result_Validation_20261106.md'
CODE=list(dict.fromkeys([Path(__file__),REPO/'tests/test_certified_context_forecasts.py',*coverage.CODE]))
study,F,require=preparation.study,preparation.F,preparation.require
sha=preparation.sha
LIMITS={**preparation.LIMITS,'estimated_execution_seconds':250,'new_source_queries':0,'new_group_certificates':0}


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(preparation.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior);self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify complete B6dn package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    identities={e['path']:e['sha256'] for e in package['entries']}
    read=lambda p:b.read(p,identities[p.relative_to(ROOT).as_posix()])
    require(RESULT_AUDIT.relative_to(ROOT).as_posix() in identities,'Result audit included in frozen package')
    m=read(REFERENCE/'manifest.json');summary=read(REFERENCE/'summary.json')
    checked=read(coverage.BASE/'result_validation_receipt_20261106.json')
    require(checked['status']=='validated' and checked['manifest_sha256']==sha(REFERENCE/'manifest.json') and checked['cohort_entries_checked']==922,'Validated exact predecessor manifest')
    require(m['status']=='completed' and m['failure'] is None and m['code']==coverage.code(),'Frozen completed certificate stage')
    require(summary['verdict']=='all922-fixed-cohort-sites-certified' and summary['cohort_sites']==922 and summary['original_scores']==summary['forecasts']==0,'Coverage-only completed predecessor')
    catalogs=read(REFERENCE/'cohort_catalogs.json');proofs=read(REFERENCE/'coverage.json')
    banks,_,inventories,lengths=preparation.inputs(b)
    original=read(coverage.REFERENCE/'cohorts.json');graph=read(coverage.REFERENCE/'dependency_graph.json')
    cells,new_graph=study.select(banks,catalogs,inventories,lengths,b.guard)
    verify_prefix(cells,original,graph,new_graph,proofs,summary['source_hashes'],identities,b.guard)
    return banks,catalogs,inventories,lengths


def verify_prefix(cells,original,graph,new_graph,proofs,source_hashes,identities,guard=lambda:None):
    require(len(cells)==12 and set(cells)==set(original)==set(proofs) and new_graph==graph,'Same complete cohort keys and dependence graph')
    count=0
    for key,c in cells.items():
        guard();old=original[key];ids=[r['id'] for r in c['rows']]
        require(c['selection_ok'] and not c['missing_certificates'] and c['eligible_ids']==old['eligible_ids'] and ids==old['retained_ids'] and c['purged']==old['purged'],'Unchanged cohort IDs, order and purge')
        require([x['target_id'] for x in proofs[key]]==ids,'Ordered evidence for every cohort entry')
        for row,proof in zip(c['rows'],proofs[key]):
            require(proof['depth']==str(c['depth']) and proof['physical']==list(coverage.study.physical(row,c['depth'])) and proof['evidence'],'Same physical certified target')
            for e in proof['evidence']:
                require(e['source_sha256']==source_hashes[str(c['depth'])] and e['certificate_file'] in identities,'Certificate source and package identity')
            count+=1
    require(count==922,'All922 entries; no substitutions')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);args=p.parse_args();folder=args.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New stage output directory')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved immutable forecast stage')
    for file,h in v['evidence'].items():require(sha(ROOT/file)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior and prior+250+30<=900 and (preparation.CHECKPOINT-datetime.now(timezone.utc)).total_seconds()>=900-prior,'Prior, full estimate, reserve and checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6do | unchanged922 certified sites; at most20,480 prefixed draws; target scores closed\nOutput:{folder}\n900s/4GiB/128MiB including prior{prior}s;30s/20MiB closure reserve. Same B6dm-v1 seeds/model; no retry/top-up/resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=execute(b);require(code()==v['code'],'Frozen implementation after run');b.guard();status='completed'
        print('Completed: '+result['status']+'. Target scores remain closed; audit forecasts and quality before evaluation.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid'
        print('STOP: '+failure+'. Preserve incomplete output; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-certified-context-forecasts-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),
             command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,
             elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
             artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


# The exact B6dm execute function is appended below; tests bind its AST and globals.

def execute(b):
    banks,catalogs,inventories,lengths=inputs(b); b.begin('Prefix cohorts, purge ancestry overlap',12)
    cells,graph=study.select(banks,catalogs,inventories,lengths,b.guard); b.guard()
    audit={key:{**{k:v for k,v in c.items() if k!='rows'},'retained_ids':[r['id'] for r in c['rows']]} for key,c in cells.items()}
    b.save('cohorts.json',audit); b.save('dependency_graph.json',graph); b.save('inventories.json',inventories)
    results={}; models={}; views={}; attempts=0; every=True
    for key,c in cells.items():
        b.guard(); b.progress(len(results),12)
        if not c['selection_ok']:
            results[key]=dict(status='selection-insufficient',eligible=len(c['eligible_ids']),retained=len(c['rows'])); every=False; continue
        v=study.mask(c['rows'],inventories); study.validate(v); views[key]=v; b.save(key.replace(':','_')+'_view.json',v)
        if c['depth'] != 22: continue
        a=study.fit(c['rows'],v); models[key]=a; b.save(key.replace(':','_')+'_affinities.json',a)
        # This is the only original-score call: explicitly development B22.
        require(c['depth']==22,'Development-only score gate')
        recipe=[v['contents'].index(r['word']) for r in c['rows']]
        bins=study.count_join(v,recipe); require(bins==study.count_pairs(recipe,study.compile_pairs(v),20),'Development original independent bins')
        original=study.score(bins); batches=[]
        for batch in range(2):
            label=f'{key} development batch{batch}'; b.begin(label,512)
            null=study.sample(v,[[1]*len(v['contents']) for _ in v['paths']],study.seed(c['bank'],c['region'],22,batch),512,False,b.guard,b.progress)
            attempts+=512; b.save(key.replace(':','_')+f'_batch{batch}_null.json',null)
            mu=null['summary']['mean']; qualified=original is not None and null['summary']['quality']
            batches.append(dict(null=null['summary'],constant=str(original-F(mu)) if original is not None and mu is not None else None,quality=qualified))
        ok=all(x['quality'] for x in batches); every &= ok
        results[key]=dict(status='qualified-development' if ok else 'development-insufficient',sites=len(c['rows']),original=None if original is None else str(original),original_bins=bins,batches=batches)
    # Target views have no assignments. Run each target even if another cell fails.
    for key,c in cells.items():
        if c['depth']==22 or not c['selection_ok']:continue
        dev=f'{c["bank"]}:{c["region"]}:22'
        if dev not in models:
            results[key]=dict(status='development-selection-insufficient'); every=False;continue
        v=views[key]; a=models[dev]; dev_v=views[dev]
        seen_paths={g for g in dev_v['site_paths']}; seen_contents={i for i,n in enumerate(dev_v['counts']) if n}
        coverage=dict(seen_path_sites=sum(g in seen_paths for g in v['site_paths']),unseen_path_sites=sum(g not in seen_paths for g in v['site_paths']),
                      seen_content_sites=sum(n for i,n in enumerate(v['counts']) if i in seen_contents),sites=len(v['site_paths']),
                      seen_paths=sorted(seen_paths),seen_contents=sorted(seen_contents))
        batches=[]
        for batch in range(2):
            result=study.predict(v,a,study.seed(c['bank'],c['region'],c['depth'],batch),512,b.guard,
                                 lambda name:b.begin(f'{key} batch{batch} {name}',512),b.progress)
            attempts+=512 if result['rank1'] else 1024
            for law in ('null','model'):
                if law=='model' and result['rank1']:continue
                b.save(key.replace(':','_')+f'_batch{batch}_{law}.json',result[law])
            qualified=result['quality'] and results[dev]['batches'][batch]['quality'] and coverage['seen_path_sites']>0 and coverage['seen_content_sites']>0
            batches.append(dict(null=result['null']['summary'],model=result['model']['summary'],rank1=result['rank1'],prediction=result['prediction'],
                                development_constant=results[dev]['batches'][batch]['constant'],quality=qualified))
        ok=all(x['quality'] for x in batches);every &= ok
        results[key]=dict(status='qualified-forecast' if ok else 'forecast-insufficient',sites=len(v['site_paths']),development=dev,coverage=coverage,batches=batches,target_original_computed=False)
        b.save('partial_'+key.replace(':','_')+'.json',results[key])
    require(len(results)==12 and attempts<=20480,'Whole domain accounted')
    summary=dict(status='forecasts-ready' if every else 'preparation-insufficient',cells=results,attempts=attempts,
                 target_original_scores_computed=0,cohorts=12,development_cohorts=4,target_cohorts=8,
                 independent_historical_validation=False,quality_is_error_guarantee=False,dependency_graph=graph)
    b.save('forecasts.json',summary); return summary


if __name__=='__main__':main()
