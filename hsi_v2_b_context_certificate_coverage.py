"""B6dn: complete certificates for B6dm's unchanged922 cohort sites."""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
import hsi_v2_b_context_prediction_preparation as previous
import hsi_v2_b_assignment_distribution_feasibility as certificates
from v2.predictive_growth import context_certificate_coverage as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/context_certificate_coverage'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dn_Context_Certificate_Coverage_v0.1.md'
AUTH=previous.AUTH
PACKAGE=previous.BASE/'readout_20261106/package_index.json'
PACKAGE_SHA='76DA29E5A0BFA1685ACB0FCA3B1DA7987154AE3240EF059DB959AC52442A723C'
REFERENCE=previous.BASE/'B22_train_B23_B24_forecasts_20261106'
VALIDATION=BASE/'validation_20261106.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_context_certificate_coverage.py',*previous.CODE]))
sha,require=previous.sha,study.require
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,reserve_seconds=30,reserve_bytes=20<<20,
            estimated_execution_seconds=300,
            workers=1,certificate_files=45,cohort_entries=922,missing_sites=48,max_lots=3,max_groups_per_lot=150,
            max_literal_chars_per_lot=4<<20,max_parent_chars=65536,max_source_bytes=128<<20,
            variant='B',depths=[22,23,24],new_H_calls=0,global_P_calls=0,original_scores=0,forecasts=0,
            literal_P='permitted directed two-replay certificate engine only')


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def launch_budget(prior,now=None):
    require(0<=prior<870 and prior+LIMITS['estimated_execution_seconds']+LIMITS['reserve_seconds']<=900,'Prior plus full forecast and reserve fit budget')
    require((previous.CHECKPOINT-(now or datetime.now(timezone.utc))).total_seconds()>=900-prior,'Entire remaining stage budget fits checkpoint')


class Budget(previous.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior);self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())

    def read(self,p,expected,binary=False):
        require(p.stat().st_size<=(128<<20 if binary else 32<<20),'Bounded existing input')
        raw=p.read_bytes();require(hashlib.sha256(raw).hexdigest().upper()==expected,'Frozen input '+str(p))
        self.inputs[p.relative_to(ROOT).as_posix()]=dict(sha256=expected,bytes=len(raw));self.guard()
        return raw if binary else json.loads(raw)

    def progress(self,done,total,force=False):
        if total is not None:return super().progress(done,total,force)
        self.done=done;self.total=total;now=time.monotonic()
        if not force and now-self.last<15:return
        self.last=now;event=dict(phase=self.phase,done=done,total=None,elapsed_seconds=now-self.start,phase_seconds=now-self.phase_start,
             eta_reason='compressed decode or literal query work not known in advance',rss_bytes=self.process.memory_info().rss,workers=1,resume=False)
        raw=(json.dumps(event)+'\n').encode();require(self.bytes+len(raw)<108<<20,'Events output ceiling')
        with (self.folder/'events.jsonl').open('ab') as f:f.write(raw)
        self.bytes+=len(raw)
        print(f'{self.phase} | {done} units | {event["elapsed_seconds"]:.1f}s global | ETA unavailable: compressed work | RAM {event["rss_bytes"]/(1<<20):.1f} MiB | workers1 | no resume',flush=True)


def execute(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify B6dm immutable package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    identities={e['path']:e['sha256'] for e in package['entries']}
    read=lambda p,binary=False:b.read(p,identities[p.relative_to(ROOT).as_posix()],binary)
    m=read(REFERENCE/'manifest.json');require(m['status']=='completed' and m['failure'] is None and m['code']==previous.code(),'Frozen complete B6dm')
    result=read(REFERENCE/'forecasts.json');saved=read(REFERENCE/'cohorts.json')
    require(result['status']=='preparation-insufficient' and result['attempts']==0 and result['target_original_scores_computed']==0,'Coverage-only predecessor')
    roots=dict(old=REPO/'results/hsi_v2/common_support_bank/B22_B23_B24_fixed_bank_20261102',new=REPO/'results/hsi_v2/second_assignment_bank/B22_B23_B24_second_bank_20261103')
    banks={bank:{str(d):read(root/f'bank{d}/bank.json') for d in (22,23,24)} for bank,root in roots.items()}
    original={};by_depth={d:{} for d in ('22','23','24')}
    for bank in banks:
        for d,bankdata in banks[bank].items():
            for row in bankdata['rows']:
                require(row['id'] not in original,'Unique bank-prefixed ID');original[row['id']]=(d,row);by_depth[d][row['id']]=row
    cells={};initial_missing=[]
    for key,c in saved.items():
        rows=[original[i][1] for i in c['eligible_ids']]
        require(c['eligible_ids']==c['retained_ids'] and not c['purged'],'Exact unchanged B6dm cohort')
        require(all(original[r['id']][0]==str(c['depth']) for r in rows),'Cohort depth')
        cells[key]=dict(bank=c['bank'],depth=c['depth'],rows=rows)
        initial_missing.extend((str(c['depth']),original[i][1]) for i in c['missing_certificates'])
    require(sum(len(c['rows']) for c in cells.values())==922 and len(initial_missing)==48,'Fixed922/48 domain')
    source=certificates.SOURCE;info={d:source.source_info(read,d) for d in ('22','23','24')}
    source_paths={d:source.SOURCES/f'baseline_B{d}.bin' for d in info}
    source_hashes={d:identities[p.relative_to(ROOT).as_posix()] for d,p in source_paths.items()}
    study.verify_source_bindings(source_hashes,{d:info[d][2] for d in info})
    files=sorted(ROOT/p for p in identities if p.endswith('/literal_certificates.json'));require(len(files)==45,'Fixed45 saved certificate files')
    index={};searched=[];b.begin('Bind all saved physical certificates',45)
    for number,file in enumerate(files,1):
        b.guard();folder=file.parent;manifest=read(folder/'manifest.json');literal=read(file);paths=read(folder/'path_certificates.json');summary=read(folder/'summary.json')
        require(manifest['status']=='completed','Completed saved certificate phase')
        for name in ('literal_certificates.json','path_certificates.json','summary.json'):
            expected=manifest['artifacts'][name];expected=expected['sha256'] if isinstance(expected,dict) else expected
            require(expected==identities[(folder/name).relative_to(ROOT).as_posix()],'Certificate manifest binding')
        bound=[]
        for d,p in source_paths.items():
            matches=[entry for name,entry in manifest['inputs'].items() if Path(name).resolve()==p.resolve()]
            if matches:
                require(len(matches)==1 and matches[0]['sha256']==source_hashes[d],'Exact saved certificate source');bound.append(d)
        require(len(bound)==1,'One known source per certificate');d=bound[0]
        slots=certificates.bind(by_depth[d],literal,paths,summary);traces={x['id']:x for x in paths}
        for id,slot in slots.items():
            row=original[id][1];require(original[id][0]==d,'Certificate source depth')
            study.bind_row(row,slot,traces[id],d,info[d][1])
            study.add(index,row,d,dict(kind='reused',certificate_file=file.relative_to(ROOT).as_posix(),source_sha256=source_hashes[d],context_sha256=slot['context_sha256'],original_id=id))
        searched.append(dict(path=file.relative_to(ROOT).as_posix(),depth=d,certified_rows=len(slots)));b.progress(number,45)
    pending=[(d,r) for d,r in initial_missing if study.cover(index,r,d) is None]
    # Previously covered922-48 sites must also have concrete certificate evidence.
    missing_ids={r['id'] for _,r in initial_missing}
    for c in cells.values():
        for r in c['rows']:
            if r['id'] not in missing_ids:require(study.cover(index,r,c['depth']) is not None,'Old874 coverage has physical evidence')
    batches=study.lots(pending);b.save('saved_search.json',dict(files=searched,initial_missing=48,recovered=48-len(pending),pending=[dict(depth=d,id=r['id']) for d,r in pending],
                planned_lots={d:dict(ids=[r['id'] for r in rows],parent_chars=sum(study.legacy.parent_size(r) for r in rows)) for d,rows in batches.items()}))
    run_folder=b.folder;new_groups=0;local_p=0;new_summaries={}
    for d,rows in batches.items():
        b.guard();gc.collect();folder=run_folder/f'cert{d}';folder.mkdir();b.folder=folder
        census,lengths,binding=info[d];b.save('source_binding.json',binding)
        try:
            cert=certificates.certificates.certify(b,read(source_paths[d],True),rows,census,lengths,d)
            b.save('summary.json',cert)
            literal=json.loads((folder/'literal_certificates.json').read_text());paths=json.loads((folder/'path_certificates.json').read_text())
            slots=certificates.bind({r['id']:r for r in rows},literal,paths,cert);traces={x['id']:x for x in paths}
            require(set(slots)=={r['id'] for r in rows},'Every pending directed site certified')
            for row in rows:
                study.bind_row(row,slots[row['id']],traces[row['id']],d,lengths)
                study.add(index,row,d,dict(kind='new',certificate_file=(folder/'literal_certificates.json').relative_to(ROOT).as_posix(),source_sha256=source_hashes[d],context_sha256=slots[row['id']]['context_sha256'],original_id=row['id']))
            new_groups+=len(rows);local_p+=cert['literal_P_calls'];new_summaries[d]=cert
        finally:b.folder=run_folder
    b.begin('Verify full fixed cohort coverage',922);catalogs,coverage=study.cohort_catalogs(cells,index);b.guard()
    require(sum(len(v) for v in coverage.values())==922 and new_groups==len(pending),'Complete coverage and exact complement')
    b.save('cohort_catalogs.json',catalogs);b.save('coverage.json',coverage);b.progress(922,922)
    summary=dict(status='completed',verdict='all922-fixed-cohort-sites-certified',cohort_sites=922,initial_catalog_covered=874,
                 initial_missing=48,recovered_saved=48-len(pending),new_certified=new_groups,lots=len(batches),literal_P_calls=local_p,
                 new_certificate_summaries=new_summaries,source_hashes=source_hashes,original_scores=0,forecasts=0,new_H_calls=0,global_P_calls=0)
    b.save('summary.json',summary);return summary


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New stage folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved frozen coverage stage')
    for file,h in v['evidence'].items():require(sha(ROOT/file)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];launch_budget(prior)
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dn | exact922 sites; saved45 certificates then directed complement<=48\nOutput:{folder}\n900s/4GiB/128MiB including prior{prior}s;30s/20MiB closure reserve. Literal P permitted; zero H/global P/scores. No retry/resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        summary=execute(b);require(code()==v['code'],'Frozen code after execution');b.guard();status='completed'
        print(f'Completed: saved recovery{summary["recovered_saved"]}; new certificates{summary["new_certified"]}; all922 covered. Audit outputs before forecasts.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid'
        print('STOP: '+failure+'. Preserve partial evidence; no automatic retry.',flush=True);raise
    finally:
        b.folder=folder;b.save('manifest.json',dict(schema='hsi-v2-context-certificate-coverage-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),
             command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,
             elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
             artifacts={p.relative_to(folder).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.rglob('*') if p.is_file() and p.name!='manifest.json'}),closure=True)


if __name__=='__main__':main()
