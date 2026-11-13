"""B6bl A: one bounded B22 census of joint chain structure and L/W/Z totals."""
import argparse, json, sys, time
from datetime import datetime, timezone
from pathlib import Path

import hsi_v2_b_propagation_distributions as previous
from v2.predictive_growth import joint_chain_weights as study

ROOT, REPO = previous.ROOT, previous.REPO
BASE = REPO/'results/hsi_v2/joint_chain_weights'
PACKAGE = previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA = '78705C5ACDC9923032AD5088FBCF6C5521324EED364DDCE16BEAB8842E432CA8'
OLD_RUN = previous.OLD_RUN
OLD_REACH = previous.BASE/'readout_20261102/analysis.json'
PLAN = ROOT/'docs/prereg/HSI_v2_B6bl_Joint_Weights_v0.1.md'
AUTH = ROOT/'msgs/20261102T1328_iban_to-ariadna_b6bl-joint-totals-a.md'
VALIDATION = BASE/'validation_20261102.json'
LIMITS = dict(seconds=900,rss_bytes=4<<30,payload_bytes=128<<20,output_bytes=128<<20,
    nodes_per_store=8000000,processed_contexts=8000000,live_contexts=8000000,chain_descent_work=8000000,
    rank_ceiling=64,source_depth=22,workers=1,new_P_calls=0,new_H_calls=0,historical_interventions=0)
CODE = list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_joint_chain_weights_readout.py',
    REPO/'tests/test_joint_chain_weights.py',*previous.CODE]))
sha, require = previous.sha, previous.require


def code(): return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>900 or rss>4<<30: raise study.Limit('B6bl time/RSS ceiling; joint census unresolved')
        if time.monotonic()-self.last>15: self.event(self.phase,self.done,True)


def measure(b,raw,verify=False):
    def notify(phase,done,total):
        name=f'B22 / {phase} / {total} records'
        if name!=b.phase or done==total: b.event(name,done)
        else: b.done=done
    return study.measure(raw,b.guard,notify=notify,verify=verify)


def pilot(b,raw,reference,reach):
    b.save('reference_census.json',reference); b.save('reference_reach.json',reach)
    result=measure(b,raw); checks=0
    def ck(ok,label):
        nonlocal checks
        require(ok,label);checks+=1;b.guard()
    ck(result['initial']==reference['initial'],'Original source summary')
    study.bind(result['cells'],reference,ck)
    ck(reach==study.distribution(reference['histogram']),'Complete frozen B6bk reach marginal')
    b.save('B22_joint.json',result)
    b.save('marginal_agreement.json',dict(status='verified',checks=checks,all_LWZ_chain_and_reach_cells=True,
        joint_association_independently_verified=False))
    b.save('descriptive.json',study.analyze(result['cells']))
    return dict(status='completed',source_depth=22,joint_cells=len(result['cells']),finite_groups=reference['T'],
        structural_targets=reach['targets'],elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
        workers=1,new_P_calls=0,new_H_calls=0,historical_interventions=0,external_review=False)


def run(b):
    b.event('Prior package integrity / 1552 entries / bytes only',0); p=b.read(PACKAGE,PACKAGE_SHA)
    require(len(p['entries'])==1552,'Prior package cardinality')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    def indexed(f,binary=False): return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    binding=indexed(OLD_RUN/'source_bindings.json')['22']; source=ROOT/binding['path']
    require(binding['sha256']==ids[binding['path']] and binding['bytes']==source.stat().st_size,'Certified B22 source')
    reference=indexed(OLD_RUN/'B22_census.json'); reach=indexed(OLD_REACH)['depths']['22']['full']
    require(reference['initial']=={k:binding['summary'][k] for k in ('chars','bits','ones')},'Source/census initial binding')
    b.save('source_binding.json',binding);b.event('Read certified B22 compressed source / 584880 bytes',0)
    return pilot(b,indexed(source,True),reference,reach)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated authority/code')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validated evidence')
    folder.mkdir(parents=True);b=Budget(folder);failure=None;status='stopped-invalid'
    print(f'B6bl A | one B22 source | joint counts and W/Z totals; no weight histogram\nOutput: {folder}\n'
          '900s total | 4GiB RSS | 8M nodes/contexts/descent work | 128MiB output | one worker\n'
          'No expansion, P/H, interventions, B23/B24 census or automatic retry. No checkpoint/resume.\n'
          'ETA unavailable: source boundary composition and context multiplicities vary.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        s=run(b);require(code()==v['code'],'Frozen code unchanged');status=s['status'];b.save('summary.json',s)
        print(f'Completed B22: {s["joint_cells"]} joint cells; {s["elapsed_seconds"]:.3f}s.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(MemoryError,study.Limit)) else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,failure=failure,remaining='unresolved'))
        print(f'{status}: {error}. Preserve partial output; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bl-joint-totals-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv,python=sys.version,code=code(),limits=LIMITS,inputs=b.inputs,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: separate verification and readout only.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
