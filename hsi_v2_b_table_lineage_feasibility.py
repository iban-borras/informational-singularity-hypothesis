"""B6dt: saved exact-copy lineage feasibility before table-dynamics claims."""
import argparse
from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
import sys,time
import hsi_v2_b_observable_table_sufficiency as previous
from v2.predictive_growth import table_lineage_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/table_lineage_feasibility'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dt_Table_Lineage_Feasibility_v0.1.md'
AUTH=ROOT/'msgs/20261106T1208_iban_to-ariadna_table-dynamics-block.md'
PACKAGE=previous.BASE/'readout_20261106/package_index.json'
PACKAGE_SHA='24D2120875FEB9E6CDD8BFD802433B43FBFC1D5EF861A30E58A1FAFB73033072'
REFERENCE=previous.BASE/'twelve_views_20261106'
VALIDATION=BASE/'validation_20261106.json'
CHECKPOINT=datetime.fromisoformat('2026-11-06T14:08:00+01:00')
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_table_lineage_feasibility.py',*previous.CODE]))
sha,require=previous.sha,previous.require
LIMITS={**previous.LIMITS,'estimated_execution_seconds':180,'checkpoint':CHECKPOINT.isoformat(),'opened_originals_rechecked':12,'new_original_scores':0}


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior);self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())

    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        require(datetime.now(timezone.utc)<CHECKPOINT,'Block checkpoint reached; report to Iban')
        require(time.monotonic()-self.start<870 and self.peak<=4<<30,'Time/RSS ceiling (closure reserved)')
        require(self.bytes<108<<20,'Output ceiling (closure reserved)')
        if time.monotonic()-self.last>15:self.progress(self.done,self.total,True)


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify immutable table certificate package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    ids={e['path']:e for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()]['sha256'])
    m=read(REFERENCE/'manifest.json');receipt=read(previous.BASE/'result_validation_receipt_20261106.json');cert=read(REFERENCE/'certificates.json')
    require(m['status']=='completed' and m['failure'] is None and m['code']==previous.code(),'Frozen complete B6ds')
    require(receipt['status']=='validated' and receipt['manifest_sha256']==sha(REFERENCE/'manifest.json') and cert['status']=='table-sufficient-certified','Validated complete-block certificate')
    masked=previous.previous.MASKED;cohorts=read(masked/'cohorts.json');inventory=read(masked/'inventories.json')
    dn=previous.previous.CATALOG.parent;catalogs=read(dn/'cohort_catalogs.json');coverage=read(dn/'coverage.json')
    dnreceipt=read(dn.parent/'result_validation_receipt_20261106.json');require(dnreceipt['status']=='validated' and dnreceipt['manifest_sha256']==sha(dn/'manifest.json'),'Certified full rows')
    roots=dict(old=REPO/'results/hsi_v2/common_support_bank/B22_B23_B24_fixed_bank_20261102',new=REPO/'results/hsi_v2/second_assignment_bank/B22_B23_B24_second_bank_20261103')
    banks={};bindings=None;lengths=None
    for bank,root in roots.items():
        banks[bank]={}
        for d in ('22','23','24'):
            banks[bank][d]=read(root/f'bank{d}/bank.json');binding=read(root/f'bank{d}/source_binding.json');ls=read(root/f'bank{d}/lengths.json')
            if bindings is None:bindings,lengths=binding,ls
            require(binding==bindings and ls==lengths,'Both banks share exact sources/copy bindings/lengths')
    for d,source in bindings['bindings'].items():
        require(ids[source['path']]['sha256']==source['sha256'] and ids[source['path']]['bytes']==source['bytes'],'Source identity in frozen package')
    for d in ('23','24'):
        c=bindings['copies'][d];parent=bindings['bindings'][str(int(d)-1)];source=bindings['bindings'][d];n=lengths[d]
        require(c['status']=='certified' and c['source_sha256']==source['sha256'] and c['predecessor_sha256']==parent['sha256'] and n==c['predecessor_chars']==parent['summary']['chars'],'Actual predecessor copy binding')
        require([(p['start'],p['stop']) for p in c['copies']]==[(0,n),(n+2,2*n+2)] and source['summary']['chars']>=2*n+2,'Two disjoint complete copies')
    prefix=REPO/'results/hsi_v2/historical_cohort_feasibility/B22_fixed_provenance_20261102';p=read(prefix/'copy_certificate.json');pm=read(prefix/'manifest.json')
    require(p==bindings['copy22'] and p['status']=='exact-two-source-intervals-equal' and p['predecessor_chars']==lengths['22'],'B22 derived prefix certificate')
    require(p['intervals']==[[0,lengths['22']],[lengths['22']+2,2*lengths['22']+2]] and 'no independently recovered B21' in p['anchor'],'Only B22-derived prefix')
    b22=bindings['bindings']['22'];sources=[v['sha256'] for k,v in pm['inputs'].items() if k.endswith('baseline_B22.bin')]
    require(pm['status']=='completed' and pm['artifacts']['copy_certificate.json']==sha(prefix/'copy_certificate.json') and sources==[b22['sha256']] and pm['artifacts']['reference.bin']==b22['sha256'],'Prefix certificate bound to actual B22')
    rows={};views={}
    for key,c in cohorts.items():
        bank,region,d=key.split(':');index={r['id']:r for r in banks[bank][d]['rows']};proof={r['id']:r for r in catalogs[bank]['by_depth'][d]['rows']}
        rs=[index[i] for i in c['retained_ids']];require([e['target_id'] for e in coverage[key]]==c['retained_ids'],'Coverage order')
        for r,e in zip(rs,coverage[key]):
            require(r==proof[r['id']],'Full certified row identity');s=r['source'];p=r['context']['stop_parent'];require(0<=p['start']<p['stop']<=bindings['bindings'][d]['summary']['chars'],'Stopping parent source domain')
            require(e['physical']==[d,s['start'],s['stop'],p['start'],p['stop']] and e['evidence'],'Coverage physical identity')
            require(all(a['source_sha256']==bindings['bindings'][d]['sha256'] for a in e['evidence']) and len({a['context_sha256'] for a in e['evidence']})==1,'Coverage source/context digest')
            require(hashlib.sha256(r['word'].encode('ascii')).hexdigest().upper()==r['features']['source_sha256'],'Literal identity')
        v=read(masked/(key.replace(':','_')+'_view.json'));require(previous.previous.study.mask(rs,inventory)==v and cert['cells'][key]['complete'],'Frozen view and complete adjacency')
        rows[key]=rs;views[key]=v
        expected=[[x-1 for x in row] for row in read(masked/(key.replace(':','_')+'_affinities.json'))] if d=='22' else cert['original_checks'][key]['table']
        require(study.table(v,rs)==expected,'Exact frozen original table')
    require(len(rows)==12 and sum(map(len,rows.values()))==922,'Whole fixed domain')
    b.save('source_bindings.json',dict(bindings=bindings,lengths=lengths,prefix_manifest_sha256=sha(prefix/'manifest.json'),prefix_is_independent_B21=False))
    return rows,views,lengths


def execute(b):
    rows,views,lengths=inputs(b);b.begin('Certify922 through-stop lineages and all matches',922)
    result=study.analyse(rows,views,lengths,b.guard);b.progress(922,922)
    result.update(status='completed-lineage-feasibility',controls_unchanged=True,prior_predictor_verdict_unchanged=True)
    b.save('lineages.json',result);return result


def main():
    sys.set_int_max_str_digits(20000)
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',required=True,action='store_true');p.add_argument('--root-dir',required=True,type=Path);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New lineage output directory')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation');v=json.loads(VALIDATION.read_text())
    require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved stage')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior and prior+180+30<=900 and (CHECKPOINT-datetime.now(timezone.utc)).total_seconds()>=900-prior,'Full estimate/checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dt |922 fixed entries, saved copy identities, no H/P or new draws\nOutput:{folder}\n900s/4GiB/128MiB incl prior{prior}s;30s/20MiBreserved;one worker;no resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=execute(b);require(code()==v['code'],'Frozen code after run');b.guard();status='completed';print('Completed: lineage feasibility; validate identity and coverage before interpreting transformation.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid';print('STOP: '+failure+'. Preserve partial outputs; no retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-table-lineage-feasibility-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


if __name__=='__main__':main()
