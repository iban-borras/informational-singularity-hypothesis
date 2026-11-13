"""B6bm: unchanged B23 joint census, B22 comparison and protected copy remainder."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path

import hsi_v2_b_joint_chain_weights as previous
from v2.predictive_growth import joint_weight_growth as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/joint_weight_growth'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='82BD75529D0351DA556CDE27997C73DD1DB442B1C6ADC7B7D96C6968DA890F72'
OLD_RUN=previous.OLD_RUN
B22_RUN=previous.BASE/'B22_joint_totals_20261102'
OLD_REACH=previous.OLD_REACH
COPY_CERT=REPO/'results/hsi_v2/reduction_profile_scales/B23_B24_inherited_20261101/B23_copy_certificate.json'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bm_Joint_Weight_Growth_v0.1.md'
AUTH=ROOT/'msgs/20261102T1353_iban_to-ariadna_b6bm-b23-go.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(previous.LIMITS,source_depth=23)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_joint_weight_growth_readout.py',
    REPO/'tests/test_joint_weight_growth.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise study.joint.Limit('B6bm time/RSS ceiling; remaining comparison unresolved')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def measure(b,raw,verify=False):
    def notify(phase,done,total):
        name=f'B23 / {phase} / {total} records'
        if name!=b.phase or done==total:b.event(name,done)
        else:b.done=done
    return study.joint.measure(raw,b.guard,notify=notify,verify=verify)


def pilot(b,raw,before,reference,reach,old_copy):
    for name,value in (('predecessor_joint.json',before),('reference_census.json',reference),('reference_reach.json',reach),('reference_copy.json',old_copy)):
        b.save(name,value)
    result=measure(b,raw);checks=0
    def ck(ok,label):
        nonlocal checks
        require(ok,label);checks+=1;b.guard()
    ck(result['initial']==reference['initial'],'Original B23 source counts')
    study.joint.bind(result['cells'],reference,ck)
    ck(reach==study.joint.distribution(reference['histogram']),'Frozen B23 reach marginal')
    b.save('B23_joint.json',result);b.save('marginal_agreement.json',dict(status='verified',checks=checks))
    b.save('descriptive.json',study.joint.analyze(result['cells']))
    b.event('B22 -> B23 / exact joint category means and intrinsic copies',0)
    comparison=study.analyze(before['cells'],result['cells'],old_copy,b.guard);b.save('comparison.json',comparison)
    return dict(status='completed',source_depth=23,joint_cells=len(result['cells']),finite_groups=reference['T'],structural_targets=reach['targets'],
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_P_calls=0,new_H_calls=0,
        historical_interventions=0,external_review=False,protected_joint_copies=True,full_joint_copy_subtraction=False)


def run(b):
    b.event('Prior package integrity / 1585 entries / bytes only',0);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==1585,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    def indexed(f,binary=False):return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    bindings=indexed(OLD_RUN/'source_bindings.json');bindings={k:bindings[k] for k in ('22','23')}
    cert=indexed(COPY_CERT);study.certificate(cert,bindings['22'],bindings['23'])
    for d in ('22','23'):require(bindings[d]['sha256']==ids[bindings[d]['path']],'Bound historical source '+d)
    before=indexed(B22_RUN/'B22_joint.json');reference=indexed(OLD_RUN/'B23_census.json')
    require(before['initial']=={k:bindings['22']['summary'][k] for k in ('chars','bits','ones')} and
        reference['initial']=={k:bindings['23']['summary'][k] for k in ('chars','bits','ones')},'Original sources and censuses')
    old_copy=indexed(OLD_RUN/'copies_22_23.json');reach=indexed(OLD_REACH)['depths']['23']['full']
    b.save('source_bindings.json',bindings);b.save('copy_certificate.json',cert)
    source=ROOT/bindings['23']['path'];require(source.stat().st_size==bindings['23']['bytes'],'B23 source size')
    b.event('Read certified B23 compressed source / 4946254 bytes',0)
    return pilot(b,indexed(source,True),before,reference,reach,old_copy)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated authority/code')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bm | one B23 source | unchanged joint totals; B22 comparison; protected intrinsic copies\nOutput: {folder}\n'
          '900s total | 4GiB RSS | 8M nodes/contexts/descent work | 128MiB output | one worker\n'
          'No checkpoint/resume or retry; no expansion, P/H, intervention or B24.\nETA unavailable: boundary folds and context multiplicities vary.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        s=run(b);require(code()==v['code'],'Frozen code unchanged');status=s['status'];b.save('summary.json',s)
        print(f'Completed B23: {s["joint_cells"]} joint cells; {s["elapsed_seconds"]:.3f}s; protected copy remainder saved.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(MemoryError,study.joint.Limit)) else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,failure=failure,remaining='unresolved'))
        print(f'{status}: {error}. Partial evidence retained; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bm-joint-growth-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),limits=LIMITS,inputs=b.inputs,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: separate verification/readout only.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
