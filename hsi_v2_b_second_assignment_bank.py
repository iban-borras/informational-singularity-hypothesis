"""B6cg A: second fixed bank, common six-source support, bounded certificates."""
import argparse,json,re,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_assignment_distributions as previous
from v2.predictive_growth import second_assignment_bank as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/second_assignment_bank'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='CC5CC0832F6FED5885F89FFEA9B5E5EC8495DD58CDFC9C0DA453EDF132A49343'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cg_Second_Assignment_Bank_v0.1.md'
AUTH=ROOT/'msgs/20261103T1129_iban_to-ariadna_b6cg-shared-second-bank-a.md'
VALIDATION=BASE/'validation_20261103.json'
FEAS=previous.previous;SOURCE=FEAS.SOURCE
OLD_RUN=previous.BASE/'B22_B23_B24_common_assignments_20261103'
PREFIX=('bank22','bank23','bank24','prepare')
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'v2/predictive_growth/second_assignment_bank_figure.py',REPO/'tests/test_second_assignment_bank.py',*previous.CODE]))
LIMITS=dict(seconds_per_phase=900,rss_bytes=4<<30,output_bytes_per_phase=128<<20,source_bytes=128<<20,workers=1,
    strata=32,attempts_per_stratum=32,groups_per_lot=150,literal_bytes_per_lot=4<<20,lots_per_depth=24,
    candidates_per_depth=1024,pair_work=400000,nodes_per_store=8000000,index_work=8000000,global_P_calls=0,new_H_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def indexed(b,deep=False):
    p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2669,'Complete previous package')
    if deep:
        b.begin('Prior package integrity',2669)
        for i,e in enumerate(p['entries'],1):
            f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,2669);b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    return lambda p,binary=False:b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)


def sequence(catalog):
    lots=[]
    for d in study.DEPTHS:
        require(len(catalog['by_depth'][d]['batches'])<=24,'Bounded lots per depth')
        lots.extend(f'cert{d}_{i+1:02d}' for i in range(len(catalog['by_depth'][d]['batches'])))
    return [*PREFIX,*lots,'analyze','verify']


def parents(b,root,phase,expected):
    if phase=='bank22':return {}
    require(expected is not None,'Previous manifest required')
    last=b.read(root/previous_phase(root,expected)/'manifest.json',expected.upper())
    chain=dict(last['stage_manifests']);chain[last['phase']]=expected.upper()
    for name,h in chain.items():
        m=b.read(root/name/'manifest.json',h);require(m['status']=='completed' and m['code']==code(),'Frozen completed phase '+name)
        for f,digest in m['artifacts'].items():require(sha(root/name/f)==digest,'Phase artifact '+name+'/'+f)
    order=list(PREFIX)
    if phase not in PREFIX:
        require('prepare' in chain,'Prepared dynamic batch plan')
        m=b.read(root/'prepare/manifest.json',chain['prepare']);c=b.read(root/'prepare/new_catalog.json',m['artifacts']['new_catalog.json']);order=sequence(c)
    i=order.index(phase);require(set(chain)==set(order[:i]) and last['phase']==order[i-1],'Exact preceding dynamic phase chain')
    return chain


def previous_phase(root,expected):
    matches=[p.parent.name for p in root.glob('*/manifest.json') if sha(p)==expected.upper()]
    require(len(matches)==1,'Unique preceding manifest identity');return matches[0]


def produce(b,raw,census,lengths,depth):
    s=study.selection;b.begin(f'B{depth} compressed forest',None)
    c=s.coordinates.prior.Census(b.guard,notify=lambda phase,done,total:b.progress(done,total));fragment,initial,nodes=c.parse(raw)
    require(initial==census['initial'],'Same original source');b.save('parse.json',dict(initial=initial,source_nodes=nodes,forest_nodes=len(c.nodes),boundary_nodes=len(c.seq)))
    b.begin(f'B{depth} compatible occurrence index',len(c.nodes)+len(c.seq)-1)
    index=s.Occurrences(c,fragment,lambda node,size:s.compatible(c,node,size),b.guard)
    g=s.cohort.codec.decode(raw,128<<20,b.guard);b.begin(f'B{depth} second fixed bank / all attempts',1024)
    result=study.bank(g,index,census['T'],lengths[depth],int(depth),b.guard,b.progress)
    for r in result['rows']:r['ancestry']=study.ancestry(r,int(depth),lengths)
    b.save('bank.json',result)
    return dict(status='completed',verdict='second-fixed-bank-complete',depth=depth,coverage=result['coverage'],index_work=result['index_work'],
        literal_search_bytes=result['literal_search_bytes'],directed_queries=result['directed_queries'],graph_nodes=len(g.nodes))


def certified(stage,catalog,b):
    total=0
    for d,c in catalog['by_depth'].items():
        lookup={r['id']:r for r in c['rows']};covered=set(c['reused_ids'])
        for i,batch in enumerate(c['batches'],1):
            phase=f'cert{d}_{i:02d}';summary=stage(phase,'summary.json')
            slots=FEAS.bind(lookup,stage(phase,'literal_certificates.json'),stage(phase,'path_certificates.json'),summary)
            require(set(slots)==set(batch['ids']) and not covered&set(slots),'Unique exact certificate lot')
            covered.update(slots);b.guard()
        require(covered==set(lookup),'Every used new target certified');total+=len(covered)
    return total


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--phase',required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(a.phase in (*PREFIX,'analyze','verify') or re.fullmatch(r'cert(22|23|24)_[0-9]{2}',a.phase),'Valid phase name')
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='bank22' else root.is_dir()),'New phase folder only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen implementation')
    for f,h in v['evidence'].items():require(sha(ROOT/f)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);chain={};failure=None;status='stopped-invalid'
    print(f'B6cg A | {a.phase} | second fixed bank and six-source shared support\nOutput: {folder}\n900 s / 4 GiB / 128 MiB per phase, one worker; no retry or partial resume.\nNew selector B6cg-v1; all 1024 attempts per depth. Certificate lots <=150 groups / 4 MiB.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        chain=parents(b,root,a.phase,a.parent_manifest_sha256);read=indexed(b,a.phase=='bank22')
        def stage(phase,name):
            m=b.read(root/phase/'manifest.json',chain[phase]);return b.read(root/phase/name,m['artifacts'][name])
        if a.phase.startswith('bank'):
            d=a.phase[-2:];census,lengths,bindings=SOURCE.source_info(read,d);b.save('lengths.json',lengths);b.save('source_binding.json',bindings)
            result=produce(b,read(SOURCE.SOURCES/f'baseline_B{d}.bin',True),census,lengths,d)
        else:
            banks={d:stage('bank'+d,'bank.json') for d in study.DEPTHS}
            oldbanks={d:read(SOURCE.BASE/f'B22_B23_B24_fixed_bank_20261102/bank{d}/bank.json') for d in study.DEPTHS}
            oldmatching=read(SOURCE.BASE/'B22_B23_B24_fixed_bank_20261102/match/matching.json')
            oldcert=read(previous.CERTIFIED/'prepare/catalog.json');oldverified=read(previous.CERTIFIED/'verify/verification.json')
            require(oldverified['verdict']=='verified-assignment-distribution-feasibility','Certified predecessor groups')
            reuse=study.reusable(banks,oldcert)
            if a.phase=='prepare':
                b.begin('Second-bank complete inventory matching',12);matching=study.support.match({d:x['rows'] for d,x in banks.items()},b.guard,b.progress)
                check=study.verify_bank(banks,matching,b.guard);om,nm,coverage=study.common_support(oldmatching,matching)
                oldknown={d:{r['id']:['B6ce'] for r in oldcert['by_depth'][d]['rows']} for d in study.DEPTHS}
                oc=study.feasibility.prepare(oldbanks,om,oldknown,b.guard);nc=study.feasibility.prepare(banks,nm,reuse,b.guard)
                study.feasibility.verify(oldbanks,om,oc,oldknown,b.guard);nv=study.feasibility.verify(banks,nm,nc,reuse,b.guard)
                require(all(not x['batches'] for x in oc['by_depth'].values()),'Old retained groups already certified')
                order=sequence(nc)
                for name,value in [('new_matching.json',matching),('old_matched.json',om),('new_matched.json',nm),('coverage.json',coverage),('old_catalog.json',oc),('new_catalog.json',nc),('reused_coordinates.json',reuse),('phase_plan.json',order),('bank_verification.json',check)]:b.save(name,value)
                result=dict(status='completed',verdict='second-bank-shared-support-prepared',coverage=coverage,new_coverage=nv,
                    certificate_lots=len(order)-6,reused=sum(len(x['reused_ids']) for x in nc['by_depth'].values()))
            elif a.phase.startswith('cert'):
                d=a.phase[4:6];c=stage('prepare','new_catalog.json')['by_depth'][d];lookup={r['id']:r for r in c['rows']};batch=c['batches'][int(a.phase[-2:])-1]
                rows=[lookup[i] for i in batch['ids']];require(len(rows)<=150 and sum(study.feasibility.parent_size(r) for r in rows)==batch['parent_chars']<=4<<20,'Fixed certificate lot')
                census,lengths,_=SOURCE.source_info(read,d);result=FEAS.certificates.certify(b,read(SOURCE.SOURCES/f'baseline_B{d}.bin',True),rows,census,lengths,d)
                require(result['certified_ids']==batch['ids'],'Complete fixed lot')
            else:
                nc=stage('prepare','new_catalog.json');om=stage('prepare','old_matched.json');nm=stage('prepare','new_matched.json');coverage=stage('prepare','coverage.json')
                require(reuse==stage('prepare','reused_coordinates.json'),'Physical certificate reuse binding intact');groups=certified(stage,nc,b)
                oldfull=read(OLD_RUN/'analyze/analysis.json');oldcounts=study.subset_counts(read(OLD_RUN/'analyze/distributions.json'),coverage)
                if a.phase=='analyze':
                    b.begin('Second bank conditional distributions',sum(x['retained'] for x in coverage))
                    newcounts=study.distributions.count_pairs(nc,banks,nm,b.guard,b.progress);comparison=study.compare(oldfull,oldcounts,newcounts,coverage)
                    b.save('old_counts.json',oldcounts);b.save('new_counts.json',newcounts);b.save('comparison.json',comparison)
                    result=dict(status='completed',verdict='second-bank-distributions-compared',support=comparison['support_totals'])
                else:
                    bankcheck=study.verify_bank(banks,stage('prepare','new_matching.json'),b.guard)
                    x,y,c=study.common_support(oldmatching,stage('prepare','new_matching.json'));require((x,y,c)==(om,nm,coverage),'Literal common support and all losses reconstructed')
                    require(oldcounts==stage('analyze','old_counts.json'),'Exact old distribution subset')
                    newcounts=stage('analyze','new_counts.json');comparison=stage('analyze','comparison.json')
                    require(comparison==study.compare(oldfull,oldcounts,newcounts,coverage),'Exact bank comparison and shapes')
                    ov=study.distributions.verify(oldbanks,om,oldcounts,comparison['old_retained_analysis'],b.guard)
                    nv=study.distributions.verify(banks,nm,newcounts,comparison['new_retained_analysis'],b.guard)
                    for d in study.DEPTHS:
                        lengths=stage('bank'+d,'lengths.json')
                        for r in banks[d]['rows']:require(study.ancestry(r,int(d),lengths)==r['ancestry'] and study.selection.provenance(r['source'],r['context'],lengths[d])==r['provenance'],'Recorded full-context copy anchoring')
                    result=dict(status='completed',verdict='verified-second-bank-assignment-comparison',bank_check=bankcheck,old_check=ov,new_check=nv,certified_new_bank_groups=groups,
                        shared_helpers='matched support, rational summary and path metadata; selector/index core reused')
                    b.save('verification.json',result)
        b.guard();require(code()==v['code'],'Frozen code intact')
        result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,external_review=False,new_H_calls=0,global_P_calls=0)
        b.save('summary.json',result);status='completed';print('Completed: '+result['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid';failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase)
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. No retry or expansion.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6cg-second-assignment-bank-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,stage_manifests=chain,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after comparison and readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
