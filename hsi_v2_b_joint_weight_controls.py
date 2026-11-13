"""B6bo A: bounded exact synthetic weight/reach controls on fixed forests."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_joint_weight_growth_b24 as previous
import hsi_v2_b_profile_intensity as engines
from v2.predictive_growth import joint_weight_controls as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/joint_weight_controls'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='5EE32DF5E095D646A727ABC58C814C39E32045DAC71998EA632EB72499614DD6'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bo_Joint_Weight_Controls_v0.1.md'
AUTH=ROOT/'msgs/20261102T1526_iban_to-ariadna_b6bo-fixed-tree-a.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,synthetic_word_chars=4096,
    families=15,assignments_per_family=120,rank_ceiling=64,nodes_per_store=8000000,processed_contexts=8000000,
    live_contexts=8000000,chain_descent_work=8000000,historical_payloads_decoded=0,new_H_calls=0,historical_interventions=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_joint_weight_controls_readout.py',
    REPO/'tests/test_joint_weight_controls.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise study.joint.Limit('B6bo time/RSS ceiling')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,specs=None):
    specs=study.plan() if specs is None else specs;b.save('plan.json',specs);summaries=[]
    for i,case in enumerate(specs,1):
        b.event(f'Family {i}/{len(specs)} {case["label"]} / 120 exact assignments',0)
        def notify(done):b.done=done
        data=study.family(case,lambda s:engines.literal_graph(s,b.guard).encode(128<<20),b.guard,notify)
        b.save(case['label']+'.json',data);summaries.append(dict(label=case['label'],rank=case['rank'],stop=case['stop'],**data['summary']))
        b.event(f'Family {i}/{len(specs)} completed / 120 assignments',120)
    b.save('comparison.json',dict(families=summaries,exact_enumeration=True,p_value=False,historical_distribution_matched=False))
    return dict(status='completed',families=len(specs),synthetic_words=sum(s['assignments'] for s in summaries),workers=1,
        historical_payloads_decoded=0,historical_interventions=0,new_H_calls=0,producer_P_calls=0,external_review=False,
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak)


def run(b):
    b.event('Prior package / 1658 entries / integrity only',0);package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==1658,'Prior package cardinality')
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    return pilot(b)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated authority/code')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bo A | 15 synthetic families x 120 exact assignments | fixed trees / exact weight inventories\nOutput: {folder}\n'
          '900s | 4GiB | 128MiB output | one worker | max4096chars per word\n'
          'No historical decoding/interventions/H; no checkpoint/resume or retry.\nETA unavailable: family sizes and exact arithmetic vary.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        s=run(b);require(code()==v['code'],'Frozen code unchanged');status=s['status'];b.save('summary.json',s)
        print(f'Completed {s["families"]} families / {s["synthetic_words"]} words; {s["elapsed_seconds"]:.3f}s.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(MemoryError,study.joint.Limit)) else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,failure=failure,remaining='unresolved'))
        print(f'{status}: {error}. Partial evidence retained; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bo-fixed-tree-controls-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),limits=LIMITS,inputs=b.inputs,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: separate verification/readout only.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
