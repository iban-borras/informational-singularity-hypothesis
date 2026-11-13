"""B6bk A: structural reach and separate weight marginals from saved censuses."""
import argparse,json,sys,time
from pathlib import Path
from datetime import datetime,timezone
import hsi_v2_b_global_pair_interventions as previous
import hsi_v2_b_compressed_chains_readout as legacy
from v2.predictive_growth import propagation_distributions as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/propagation_distributions'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='201F00B671A6F11D12D7DC3383A451560875F883A0CB3D5FCBBC25983A0445B3'
OLD_RUN=legacy.BASE/'B22_B24_feasibility_20261102'
OLD_ANALYSIS=legacy.BASE/'readout_20261102/analysis.json'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bk_Propagation_Distributions_v0.1.md'
AUTH=ROOT/'msgs/20261102T1240_iban_to-ariadna_b6bk-saved-censuses-a.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,rank_ceiling=64,historical_payloads_decoded=0,new_P_calls=0,new_H_calls=0,historical_interventions=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_propagation_distributions_readout.py',REPO/'tests/test_propagation_distributions.py',*previous.CODE]))
sha,require=previous.sha,previous.require
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise previous.engines.profile.Limit('B6bk total time/RSS ceiling')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,inputs):
    b.save('inputs.json',inputs);b.event('Transform complete chain cells / B22,B23,B24 / exact fractions',0)
    data=study.analyze(inputs['censuses'],inputs['copies'],b.guard);b.save('distributions.json',data);b.guard()
    return dict(status='completed',source_depths=[22,23,24],targets={d:v['full']['targets'] for d,v in data['depths'].items()},
        joint_weight_reach_identified=False,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
        workers=1,historical_payloads_decoded=0,new_P_calls=0,new_H_calls=0,historical_interventions=0,external_review=False)


def run(b):
    b.event('Prior immutable package / 1519 entries / integrity hashes only',0);package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==1519,'Prior package size')
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in package['entries']};saved=b.read(OLD_ANALYSIS,ids[OLD_ANALYSIS.relative_to(ROOT).as_posix()])
    b.event('Reconcile original saved census, profile and copy certificates',0);checks=0
    def ck(ok,label):
        nonlocal checks
        require(ok,label);checks+=1;b.guard()
    actual=legacy.check_run(OLD_RUN,ck)
    require(actual['status']=='completed' and actual['verified_depths']==[22,23,24] and all(saved[k]==v for k,v in actual.items()),'Complete original saved-analysis replay')
    b.save('input_validation.json',dict(status='verified-saved-census-profile-copies',checks=checks,source_census_recomputed=False))
    return pilot(b,{k:saved[k] for k in ('censuses','copies')})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code/authority')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bk A | saved B22/B23/B24 cells only | full structural reach; separate W/Z marginals\nOutput: {folder}\n900s | 4GiB | 128MiB output | one worker\n'
        'No payload decode, P/H, intervention, new census, resume or retry. ETA unavailable during heterogeneous integrity checks.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        s=run(b);require(code()==v['code'],'Frozen code unchanged');status=s['status'];b.save('summary.json',s)
        print(f'Completed: target groups {s["targets"]}; {s["elapsed_seconds"]:.3f}s.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(MemoryError,previous.engines.profile.Limit)) or 'ceiling' in str(error).lower() else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,failure=failure,remaining='unresolved'));print(f'{status}: {error}',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bk-saved-distributions-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: saved verification/readout only.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
