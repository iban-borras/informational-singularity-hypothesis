"""B6ca: exact 64-assignment contrast on the unchanged B6bz witnesses."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_common_support_bank as previous
from v2.predictive_growth import matched_pair_assignments as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/matched_pair_assignments'
SOURCE=previous.BASE/'B22_B23_B24_fixed_bank_20261102'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='35A7DE6FE56CAFA4A500F652C11FE3D81C84D7A93749AECA426C085A8D0C0C3E'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ca_Matched_Pair_Assignments_v0.1.md'
AUTH=ROOT/'msgs/20261102T2318_iban_to-ariadna_b6ca-64-fixed-assignments-go.md'
VALIDATION=BASE/'validation_20261102.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_matched_pair_assignments_readout.py',REPO/'tests/test_matched_pair_assignments.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,depths=[22,23,24],slots_per_depth=12,blocks_per_depth=6,
    labelled_assignments_per_depth=64,new_candidates=0,source_decodings=0,new_P_calls=0,new_H_calls=0,historical_interventions=0)
sha,require=previous.sha,previous.require
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6ca phase time/RSS ceiling; unresolved remainder')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def inputs(b):
    b.begin('Immutable B6bz package',2309);package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==2309,'Prior package size')
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2309,2309);ids={e['path']:e['sha256'] for e in package['entries']}
    read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    verification=read(SOURCE/'verify/verification.json');require(verification['verdict']=='verified-common-pair-search' and verification['informative_blocks']==6,'Prior completed search verification')
    matched=read(SOURCE/'match/matching.json');certs={};paths={}
    for d in study.DEPTHS:
        summary=read(SOURCE/f'cert{d}/summary.json');require(summary['status']=='completed' and summary['certified_ids']==[r['id'] for r in matched['selected'][d]],'Every fixed witness certified')
        certs[d]=read(SOURCE/f'cert{d}/literal_certificates.json');paths[d]=read(SOURCE/f'cert{d}/path_certificates.json')
    evidence=dict(matched=matched,certificates=certs,paths=paths,verification=verification);b.save('source_certificates.json',evidence)
    cohorts=study.extract(matched,certs,paths);b.save('cohorts.json',cohorts);return cohorts


def run(b):
    cohorts=inputs(b)
    def notify(d,done,total):
        label=f'B{d} exact canonical assignments'
        if b.phase!=label:b.begin(label,total)
        b.progress(done,total)
    analysis=study.analyze(cohorts,b.guard,notify);b.save('analysis.json',analysis)
    return dict(status='completed',verdict=analysis['verdict'],labelled_assignments=192,same_reference_law=analysis['same_reference_law'],
        same_original_orientations=analysis['same_original_orientations'],same_original_scores=analysis['same_original_scores'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--phase',choices=('enumerate','verify'),required=True)
    p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='enumerate' else root.is_dir()),'New bounded phase directory')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen contract and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    require(a.phase=='enumerate' or a.parent_manifest_sha256,'Exact producer identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6ca | {a.phase} | 12 unchanged witnesses x 3 depths / 64 assignments each\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker. No checkpoint/resume, retry, new source decoding or P/H.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        if a.phase=='enumerate':result=run(b)
        else:
            require(sha(root/'enumerate/manifest.json')==a.parent_manifest_sha256.upper(),'Bound completed producer')
            import hsi_v2_b_matched_pair_assignments_readout as checker
            result=checker.check(root/'enumerate',b);b.save('verification.json',result)
        require(code()==v['code'],'Frozen code unchanged');result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,
            external_review=False,source_decodings=0,new_P_calls=0,new_H_calls=0,historical_interventions=0)
        b.save('summary.json',result);status='completed';print('Completed: '+result['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. Partial evidence retained; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6ca-matched-assignments-v1',phase=a.phase,status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after the authorized contrast and readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
