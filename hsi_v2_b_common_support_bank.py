"""B6bz A: fixed B22/B23/B24 candidate banks and directed common-pair certificates."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_common_inventory_comparison as previous
from v2.predictive_growth import common_support_bank as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/common_support_bank'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='4570CEC84490EB7D745DE774389CE426948CB57BD40D949F8B9E1215C051AB4F'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bz_Common_Support_Bank_v0.1.md'
AUTH=ROOT/'msgs/20261102T2225_iban_to-ariadna_b6bz-fixed-bank-a.md'
VALIDATION=BASE/'validation_20261102.json'
SOURCES,CENSUS=previous.previous.SOURCES,previous.previous.CENSUS
PHASES=('bank22','bank23','bank24','match','cert22','cert23','cert24','verify')
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_common_support_bank_readout.py',REPO/'tests/test_common_support_bank.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,payload_bytes=128<<20,workers=1,strata=32,attempts_per_stratum=32,
    index_work=8000000,nodes_per_store=8000000,target_chars=8192,parent_chars=65536,directed_queries_per_context=250000,
    candidate_literal_bytes=64<<20,certificate_literal_bytes_per_depth=4<<20,pair_work=400000,witnesses_per_depth=24,
    global_P_calls=0,new_H_calls=0,historical_interventions=0,association_scores=0)
sha,require=previous.sha,previous.require

def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6bz phase time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)

    def read(self,path,expected,binary=False):
        raw=super().read(path,expected,True)
        return raw if binary else json.loads(raw)


def indexed(b):
    b.begin('Immutable previous package',2237);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2237,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2237,2237);ids={e['path']:e['sha256'] for e in p['entries']}
    return lambda p,binary=False:b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)


def source_info(read,depth):
    bindings=read(CENSUS/'source_bindings.json');census=read(CENSUS/f'B{depth}_census.json')
    require(census['initial']=={k:bindings[depth]['summary'][k] for k in ('chars','bits','ones')},'Bound original census')
    lengths={d:bindings[str(int(d)-1)]['summary']['chars'] for d in ('23','24')}
    copy22=read(REPO/'results/hsi_v2/historical_cohort_feasibility/B22_fixed_provenance_20261102/copy_certificate.json')
    lengths['22']=copy22['predecessor_chars'];require(copy22['status']=='exact-two-source-intervals-equal','B22 derived-prefix certificate')
    copies=read(CENSUS/'copy_bindings.json')
    for d in ('23','24'):
        require(copies[d]['status']=='certified' and copies[d]['predecessor_chars']==lengths[d] and
            copies[d]['source_sha256']==bindings[d]['sha256'] and copies[d]['predecessor_sha256']==bindings[str(int(d)-1)]['sha256'],'Certified retained direct-copy identities')
    return census,lengths,dict(bindings=bindings,copies=copies,copy22=copy22)


def produce(b,raw,census,lengths,depth):
    s=study.selection;b.begin(f'B{depth} compressed forest',None)
    c=s.coordinates.prior.Census(b.guard,notify=lambda phase,done,total:b.progress(done,total));fragment,initial,nodes=c.parse(raw)
    require(initial==census['initial'],'Same original source');b.save('parse.json',dict(initial=initial,source_nodes=nodes,forest_nodes=len(c.nodes),boundary_nodes=len(c.seq)))
    b.begin(f'B{depth} full compatible occurrence index',len(c.nodes)+len(c.seq)-1)
    index=s.Occurrences(c,fragment,lambda node,size:s.compatible(c,node,size),b.guard);b.progress(len(c.nodes)+len(c.seq)-1,len(c.nodes)+len(c.seq)-1)
    g=s.cohort.codec.decode(raw,128<<20,b.guard);b.begin(f'B{depth} fixed bank / all 1024 attempts',1024)
    result=study.bank(g,index,census['T'],lengths[depth],int(depth),b.guard,b.progress)
    for r in result['rows']:r['ancestry']=study.ancestry(r,int(depth),lengths)
    b.save('bank.json',result)
    return dict(status='completed',verdict='bounded-bank-complete',depth=depth,coverage=result['coverage'],index_work=result['index_work'],
        literal_search_bytes=result['literal_search_bytes'],directed_queries=result['directed_queries'],graph_nodes=len(g.nodes))


def parents(b,root,phase,expected):
    position=PHASES.index(phase)
    if not position:return {}
    name=PHASES[position-1];m=b.read(root/name/'manifest.json',expected.upper());chain=dict(m['stage_manifests']);chain[name]=expected.upper()
    require(set(chain)==set(PHASES[:position]),'Complete preceding phase chain')
    for p,h in chain.items():
        manifest=b.read(root/p/'manifest.json',h)
        require(manifest['status']=='completed' and manifest['code']==code(),'Completed frozen phase '+p)
        for f,digest in manifest['artifacts'].items():require(sha(root/p/f)==digest,'Phase artifact '+p+'/'+f)
    return chain


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--phase',choices=PHASES,required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='bank22' else root.is_dir()),'New bounded phase folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated core and authority')
    for f,h in v['evidence'].items():require(sha(ROOT/f)==h,'Validation evidence')
    require(a.phase=='bank22' or a.parent_manifest_sha256,'Exact preceding phase identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None;chain={}
    print(f'B6bz A | {a.phase} | fixed candidate bank / common pair support\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker. No checkpoint/resume, retry or enlargement. No scores, H or global P.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        chain=parents(b,root,a.phase,a.parent_manifest_sha256)
        read=indexed(b)
        def stage(phase,name):
            m=b.read(root/phase/'manifest.json',chain[phase]);return b.read(root/phase/name,m['artifacts'][name])
        if a.phase.startswith('bank'):
            d=a.phase[-2:];census,lengths,binding=source_info(read,d);b.save('source_binding.json',binding);b.save('lengths.json',lengths)
            result=produce(b,read(SOURCES/f'baseline_B{d}.bin',True),census,lengths,d)
        elif a.phase=='match':
            banks={d:stage('bank'+d,'bank.json')['rows'] for d in study.DEPTHS};b.begin('All candidate pairs / 12 quarter-provenance blocks',12)
            matched=study.match(banks,b.guard,b.progress);b.save('matching.json',matched)
            result=dict(status='completed',verdict=matched['status'],informative_blocks=matched['informative_blocks'],examined_pairs=matched['examined_pairs'])
        elif a.phase.startswith('cert'):
            import hsi_v2_b_common_support_bank_readout as checker
            d=a.phase[-2:];matched=stage('match','matching.json');census,lengths,binding=source_info(read,d)
            result=checker.certify(b,read(SOURCES/f'baseline_B{d}.bin',True),matched['selected'][d],census,lengths,d)
        else:
            import hsi_v2_b_common_support_bank_readout as checker
            banks={d:stage('bank'+d,'bank.json') for d in study.DEPTHS};matched=stage('match','matching.json')
            b.begin('Independent all-pair enumeration and fixed-attempt checks',12)
            result=checker.verify(banks,matched,b.guard);certs={d:stage('cert'+d,'summary.json') for d in study.DEPTHS}
            require(all(c['status']=='completed' and c['certified_ids']==[r['id'] for r in matched['selected'][d]] for d,c in certs.items()),'Every selected witness certified')
            result['certificates']=certs;b.save('verification.json',result);b.progress(12,12)
        require(code()==v['code'],'Frozen core unchanged');result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,
            external_review=False,new_H_calls=0,global_P_calls=0,historical_interventions=0,association_scores=0)
        b.save('summary.json',result);status='completed';print('Completed: '+result.get('verdict',result['status']),flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. Partial evidence retained. No automatic retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bz-common-support-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,stage_manifests=chain,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after the authorized feasibility phases and readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
