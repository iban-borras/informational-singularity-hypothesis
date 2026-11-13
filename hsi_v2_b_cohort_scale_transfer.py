"""B6bw: transfer the frozen cohort selector and Q/QP laws to retained B23."""
import argparse,gc,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_provenance_weight_permutation as previous
from v2.predictive_growth import cohort_scale_transfer as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/cohort_scale_transfer'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='3941F00024A6516121E501D37BA53A75C7258C8F4CAA7E5BAA9E4F348CCE395F'
SOURCES=REPO/'results/hsi_v2/interiteration_lineages/B22_B24_128MiB_20261028'
CENSUS=REPO/'results/hsi_v2/compressed_chains/B22_B24_feasibility_20261102'
SOURCE_SHA='CBA4ADED7BA503EB3957986D49DFE1091E7FBEFA3F2922735A083E46F06D6B26'
PREDECESSOR_SHA='379EC2A89E3524C557B1BC3623D087395CB74AD9B0E46F5F0F12E60F5595318D'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bw_Cohort_Scale_Transfer_v0.1.md'
AUTH=ROOT/'msgs/20261102T2050_iban_to-ariadna_b6bw-b23-transfer-go.md'
VALIDATION=BASE/'validation_20261102.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_cohort_scale_transfer_readout.py',REPO/'tests/test_cohort_scale_transfer.py',*previous.CODE]))
LIMITS=dict(previous.LIMITS,depth=23,selection_strata=32,attempts_per_slot=64,index_work=8000000,nodes_per_store=8000000,
    target_chars=8192,parent_chars=65536,candidate_literal_bytes=64<<20,certificate_literal_bytes_per_cohort=4<<20,
    directed_queries_per_context=250000,source_payload_bytes=128<<20,independent_payload_bytes=16<<20,
    new_P_calls='bounded local certificate P only',source_decodings='bounded source certificates only',phases=['select','certify','laws','verify'])
sha,require=previous.sha,previous.require
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6bw phase time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def indexed(b):
    b.begin('Immutable predecessor package',2089);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2089,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2089,2089);ids={e['path']:e['sha256'] for e in p['entries']}
    return lambda p,binary=False:b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)


def select(b,raw,predecessor,census,n):
    s=study.selection;b.save('reference.bin',raw);b.save('predecessor.bin',predecessor);b.save('reference_census.json',census);b.save('predecessor_length.json',dict(depth=23,n=n))
    b.begin('Exact copies against retained B22',2);copy,arena,word=study.copies(raw,predecessor,n,b.guard);b.save('copy_certificate.json',copy);b.progress(2,2)
    del arena;gc.collect()
    b.begin('Parse B23 compressed global forest',None)
    c=s.coordinates.prior.Census(b.guard,notify=lambda phase,done,total:b.progress(done,total));fragment,initial,nodes=c.parse(raw)
    require(initial==census['initial'],'Same B23 census source');b.save('parse.json',dict(initial=initial,source_nodes=nodes,forest_nodes=len(c.nodes),boundary_nodes=len(c.seq)))
    b.begin('Full compatible-occurrence index',len(c.nodes)+len(c.seq)-1)
    index=s.Occurrences(c,fragment,lambda node,size:s.compatible(c,node,size),b.guard);b.progress(len(c.nodes)+len(c.seq)-1,len(c.nodes)+len(c.seq)-1)
    g=s.cohort.codec.decode(raw,128<<20,b.guard);b.begin('B23 namespace / 64 fixed admission slots',64)
    chosen=s.select(g,index,census['T'],n,depth=23,guard=b.guard,notify=b.progress);b.save('selection.json',chosen);coverage=s.describe(chosen);b.save('coverage.json',coverage)
    ready=all(r['complete'] and r['nondegenerate'] for r in coverage['cohorts'])
    return dict(status='completed',verdict='feasible-two-cohorts' if ready else 'bounded-partial-or-degenerate',eligible_for_laws=ready,
        coverage=coverage,attempts=chosen['coverage'],global_P_calls=0,new_H_calls=0,historical_interventions=0)


def select_source(b):
    read=indexed(b);bindings=read(CENSUS/'source_bindings.json');copies=read(CENSUS/'copy_bindings.json')['23'];census=read(CENSUS/'B23_census.json')
    require(bindings['23']['sha256']==SOURCE_SHA and bindings['22']['sha256']==PREDECESSOR_SHA,'Fixed B23 and B22')
    n=bindings['22']['summary']['chars'];history=read(previous.previous.HISTORY);frame=next(r for r in history if r['depth']==23)['passes'][0]['input_chars']
    require(frame-4==n==copies['predecessor_chars'] and copies['predecessor_sha256']==PREDECESSOR_SHA and copies['source_sha256']==SOURCE_SHA,'Historical copy length and identities')
    require(census['initial']=={k:bindings['23']['summary'][k] for k in ('chars','bits','ones')},'Prior census identity')
    b.save('source_bindings.json',bindings);b.save('prior_copy_certificate.json',copies)
    return select(b,read(SOURCES/'baseline_B23.bin',True),read(SOURCES/'baseline_B22.bin',True),census,n)


def stage_read(b,root,phase,expected):
    folder=root/phase;m=b.read(folder/'manifest.json',expected);require(m['status']=='completed' and m['code']==code(),'Completed frozen '+phase)
    for name,h in m['artifacts'].items():require(sha(folder/name)==h,'Stage artifact '+phase+'/'+name)
    return lambda name,binary=False:b.read(folder/name,m['artifacts'][name],binary)


def laws(b,cohorts):
    b.save('cohorts.json',cohorts);summaries=[];count=0
    for k,rows in enumerate(cohorts):
        cases={}
        for name in study.laws.LAWS:
            def notify(phase,done,total):
                label=f'B23 cohort {k+1}/2 / {name} / {phase}'
                if label!=b.phase:b.begin(label,total)
                b.progress(done,total)
            result=study.laws.law(rows,name,b.guard,notify);cases[name]=result;count+=len(result['blocks']);b.save(f'cohort{k}_{name}.json',result)
        summary=study.laws.summarize(rows,cases);summaries.append(summary);b.save(f'cohort{k}_analysis.json',summary)
    b.save('analysis.json',dict(depth=23,cohorts=summaries,primary='W',secondary='Z',pooled_inference=False,historical_p_values=False,new_P_calls=0,new_H_calls=0))
    return dict(status='completed',verdict='four-exact-conditional-laws',cohort_sizes=[len(c) for c in cohorts],block_histogram_pairs=count,
        new_P_calls=0,new_H_calls=0,source_decodings=0,historical_interventions=0)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--phase',choices=LIMITS['phases'],required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='select' else root.is_dir()),'New bounded stage output')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['authority_sha256']==sha(AUTH) and v['plan_sha256']==sha(PLAN),'Validated code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    require(a.phase=='select' or a.parent_manifest_sha256,'Exact preceding stage identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bw B23 | phase {a.phase}\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker per phase; no checkpoint/resume, retry or relaxation. No H or global P.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        if a.phase=='select':result=select_source(b)
        else:
            parent={'certify':'select','laws':'certify','verify':'laws'}[a.phase];read=stage_read(b,root,parent,a.parent_manifest_sha256.upper())
            if a.phase=='certify':
                result=study.certify(b,read('reference.bin',True),read('predecessor.bin',True),read('selection.json'),read('reference_census.json'),read('predecessor_length.json')['n'])
                require(read('copy_certificate.json')==json.loads((folder/'copy_certificate.json').read_text()),'Reproduced exact source copies')
            elif a.phase=='laws':
                require(read('summary.json')['eligible_for_laws'],'Both complete nondegenerate cohorts required; no subset or replacement')
                result=laws(b,read('cohorts.json'))
            else:
                import hsi_v2_b_cohort_scale_transfer_readout as checker
                verified=checker.check(root/'laws',b);b.save('verification.json',verified);result=dict(status='completed',verdict='verified-four-laws',verification=verified)
        require(code()==v['code'],'Frozen core unchanged');result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,external_review=False)
        b.save('summary.json',result);status='completed';print(f'Completed {a.phase}: {result["verdict"]}.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. Partial evidence retained; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bw-transfer-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
        code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after the authorized B23 phases and readout; no B24.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
