"""B6cc A: eight predetermined alternative inventory panels from saved banks."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_representative_sensitivity as previous
from v2.predictive_growth import inventory_sensitivity as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/inventory_sensitivity'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='44680F2A9E5919553B94ACFC1D4A4822018B2DFF4C19E6801936343576319183'
BANK=previous.BANK
SOURCE=previous.previous.previous
PLAN=ROOT/'docs/prereg/HSI_v2_B6cc_Inventory_Sensitivity_v0.1.md'
AUTH=ROOT/'msgs/20261103T0808_iban_to-ariadna_b6cc-eight-inventory-panels-a.md'
VALIDATION=BASE/'validation_20261103.json'
PHASES=('prepare','cert22','cert23','cert24','analyze','verify')
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_inventory_sensitivity_readout.py',REPO/'tests/test_inventory_sensitivity.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,source_payload_bytes=128<<20,groups_per_depth=96,total_groups=288,
    panels=8,selected_signatures=48,selected_pairs=144,pair_attempts=1000000,labelled_assignments=1536,context_literal_bytes_per_depth=4<<20,
    nodes_per_store=8000000,directed_queries_per_context=250000,new_candidates=0,new_H_calls=0,global_P_calls=0,historical_interventions=0)
sha,require=previous.sha,previous.require

def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6cc phase time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def indexed(b):
    b.begin('Immutable B6cb package',2398);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2398,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2398,2398);ids={e['path']:e['sha256'] for e in p['entries']}
    return lambda p,binary=False:b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)


def prepare(b,read):
    require(read(BANK/'verify/verification.json')['verdict']=='verified-common-pair-search','Certified bank')
    matched=read(BANK/'match/matching.json');banks={d:read(BANK/f'bank{d}/bank.json') for d in study.DEPTHS}
    require([len(x['common_signatures']) for x in matched['blocks'] if x['common_signatures']]==[540,135,220,434,9,403],'Frozen signature coverage')
    b.begin('Eight fixed panels / coordinate-ordered representatives',8);selection=study.select(banks,matched,b.guard);b.progress(8,8);b.save('selection.json',selection)
    return dict(status='completed',verdict='eight-inventory-panels-fixed',coverage={d:len(rows) for d,rows in selection['rows'].items()},
        compatible_panels=sum(p['status']=='compatible' for p in selection['panels']),pair_attempts=selection['selection_pair_attempts'])


def parents(b,root,phase,expected):
    i=PHASES.index(phase)
    if not i:return {}
    prior=PHASES[i-1];m=b.read(root/prior/'manifest.json',expected.upper());chain=dict(m['stage_manifests']);chain[prior]=expected.upper()
    require(set(chain)==set(PHASES[:i]),'Complete prior phase chain')
    for p,h in chain.items():
        m=b.read(root/p/'manifest.json',h);require(m['status']=='completed' and m['code']==code(),'Completed frozen phase '+p)
        for name,digest in m['artifacts'].items():require(sha(root/p/name)==digest,'Phase artifact '+p+'/'+name)
    return chain


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--phase',choices=PHASES,required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='prepare' else root.is_dir()),'New bounded phase folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for f,h in v['evidence'].items():require(sha(ROOT/f)==h,'Validation evidence')
    require(a.phase=='prepare' or a.parent_manifest_sha256,'Exact preceding phase')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None;chain={}
    print(f'B6cc A | {a.phase} | eight predetermined alternative inventory panels\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker. No retry, resume, new candidates or H/global P.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        chain=parents(b,root,a.phase,a.parent_manifest_sha256);read=indexed(b)
        def stage(phase,name):
            m=b.read(root/phase/'manifest.json',chain[phase]);return b.read(root/phase/name,m['artifacts'][name])
        if a.phase=='prepare':result=prepare(b,read)
        elif a.phase.startswith('cert'):
            import hsi_v2_b_representative_sensitivity_readout as checker
            d=a.phase[-2:];selection=stage('prepare','selection.json');census,lengths,_=SOURCE.source_info(read,d)
            result=checker.certify(b,read(SOURCE.SOURCES/f'baseline_B{d}.bin',True),selection['rows'][d],census,lengths,d)
        elif a.phase=='analyze':
            selection=stage('prepare','selection.json');certs={};paths={};analyses={};cohorts={}
            for d,rows in selection['rows'].items():
                cert=stage('cert'+d,'summary.json');require(cert['status']=='completed' and cert['certified_ids']==[r['id'] for r in rows],'Every selected group certified')
                certs[d]=stage('cert'+d,'literal_certificates.json');paths[d]=stage('cert'+d,'path_certificates.json')
            for panel in selection['panels']:
                label=str(panel['panel'])
                if panel['status']=='incompatible':analyses[label]=dict(status='incompatible',conflicts=panel['conflicts']);continue
                cohorts[label]=study.extract(panel,certs,paths)
                def notify(d,done,total):
                    phase=f'Panel {label}/8, B{d}, exact assignments'
                    if b.phase!=phase:b.begin(phase,total)
                    b.progress(done,total)
                analyses[label]=study.prior.analyze(cohorts[label],b.guard,notify)
            b.save('cohorts.json',cohorts);b.save('analyses.json',analyses);summary=study.summarize(selection,analyses);b.save('panel_summary.json',summary)
            result=dict(status='completed',verdict='eight-inventory-contrast-completed',planned=8,evaluable=summary['evaluable'],incompatible=summary['incompatible'],labelled_assignments=summary['evaluable']*192)
        else:
            import hsi_v2_b_inventory_sensitivity_readout as checker
            banks={d:read(BANK/f'bank{d}/bank.json') for d in study.DEPTHS};matched=read(BANK/'match/matching.json')
            selection=stage('prepare','selection.json');certs={d:stage('cert'+d,'literal_certificates.json') for d in study.DEPTHS};paths={d:stage('cert'+d,'path_certificates.json') for d in study.DEPTHS}
            b.begin('Independent selection and physical permutations',8)
            result=checker.verify(banks,matched,selection,certs,paths,stage('analyze','cohorts.json'),stage('analyze','analyses.json'),stage('analyze','panel_summary.json'),b.guard,b.progress)
            b.save('verification.json',result)
        require(code()==v['code'],'Frozen core unchanged');result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,
            external_review=False,new_candidates=0,new_H_calls=0,global_P_calls=0,historical_interventions=0)
        b.save('summary.json',result);status='completed';print('Completed: '+result['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. Partial evidence retained; no automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cc-inventory-sensitivity-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,stage_manifests=chain,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after the authorized eight-panel contrast and readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
