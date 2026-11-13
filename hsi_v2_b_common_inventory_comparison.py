"""B6by A: exact marginal matching of saved B22/B23/B24 cohorts."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_cohort_b24_transfer as previous
from v2.predictive_growth import common_inventory_comparison as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/common_inventory_comparison'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='FF8806C08418A388964127D411406FE983DD031161A53B3565EC585C8D1DC332'
PLAN=ROOT/'docs/prereg/HSI_v2_B6by_Common_Inventory_Comparison_v0.1.md'
AUTH=ROOT/'msgs/20261102T2155_iban_to-ariadna_b6by-common-inventories-a.md'
VALIDATION=BASE/'validation_20261102.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_common_inventory_comparison_readout.py',REPO/'tests/test_common_inventory_comparison.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,depths=[22,23,24],cohorts_per_depth=2,original_slots=32,
    max_block_slots=8,max_subsets_per_block=256,new_P_calls=0,new_H_calls=0,source_decodings=0,historical_interventions=0)
sha,require=previous.sha,previous.require

def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6by time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def inputs(b):
    b.begin('Immutable previous package',2201);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2201,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2201,2201);ids={e['path']:e['sha256'] for e in p['entries']}
    read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    b22=previous.previous.previous
    locations={'22':(b22.SOURCE,b22.CERTIFICATES,b22.BASE/'B22_Q_QP_20261102')}
    for depth,base in [('23',previous.previous.BASE),('24',previous.BASE)]:
        root=base/f'B{depth}_Q_QP_20261102'
        require(read(root/'verify/verification.json')['status']=='verified' and read(root/'certify/summary.json')['eligible_for_laws'],'Prior positive certificates and laws')
        locations[depth]=(root/'select',root/'certify',root/'laws')
    require(read(b22.CERTIFICATES/'verification.json')['status']=='verified','B22 independent certificates')
    data={};reference={};evidence={}
    b.begin('Bind six original cohorts and structural paths',6)
    for i,(d,(source,cert,law)) in enumerate(locations.items()):
        chosen=read(source/'selection.json');certs=[read(cert/f'cohort{k}_certificate.json') for k in range(2)];copy=read(source/'copy_certificate.json');saved=read(law/'cohorts.json')
        data[d]=study.enrich(chosen,certs,copy,saved);reference[d]=read(law/'analysis.json')
        evidence[d]=dict(selection=chosen,certificates=certs,copy=copy);b.progress(2*(i+1),6)
    b.save('source_certificates.json',evidence);b.save('cohorts.json',data);b.save('reference_analyses.json',reference)
    return data


def run(b):
    data=inputs(b);summaries=[]
    for c in range(2):
        b.begin(f'Cohort {c+1}/2 common inventories; all block subsets',None)
        matched=study.match({d:data[d][c] for d in study.DEPTHS},b.guard);b.save(f'cohort{c}_match.json',matched)
        def notify(phase,done,total):
            label=f'Cohort {c+1}/2 common law / {phase}'
            if b.phase!=label:b.begin(label,total)
            b.progress(done,total)
        analysis=study.analyze(matched,b.guard,notify);b.save(f'cohort{c}_analysis.json',analysis)
        summaries.append(dict(cohort=c,selected=matched['selected_size'],status=analysis['status'],
            any_maximal_signature_informative_W_QP=matched['any_maximal_signature_informative_W_QP'],
            maximal_signature_combinations=matched['maximal_signature_combinations'],fixed_signature_subset_combinations=matched['fixed_signature_subset_combinations']))
    return dict(status='completed',verdict='bounded-common-inventory-comparison',cohorts=summaries,new_P_calls=0,new_H_calls=0,source_decodings=0,
        historical_interventions=0,external_review=False)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--phase',choices=('match','verify'),required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='match' else root.is_dir()),'New bounded phase folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated core and authority')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    require(a.phase=='match' or a.parent_manifest_sha256,'Exact producer identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6by A | {a.phase} | six saved cohorts / separate material and rank-path margins\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker. No checkpoint/resume or retry. No new P/H or source decoding.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        if a.phase=='match':result=run(b)
        else:
            require(sha(root/'match/manifest.json')==a.parent_manifest_sha256.upper(),'Bound completed producer')
            import hsi_v2_b_common_inventory_comparison_readout as checker
            result=checker.check(root/'match',b);b.save('verification.json',result)
        require(code()==v['code'],'Frozen code unchanged');result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)
        b.save('summary.json',result);status='completed';print('Completed: '+result.get('verdict',result['status']),flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. Partial outputs retained; no adaptive retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6by-common-inventories-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
        code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after verification and full readout; no new cohort search.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
