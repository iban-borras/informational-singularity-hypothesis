"""B6bt A: global and quarter-conditioned exact permutation distributions."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_historical_weight_cohort as previous
from v2.predictive_growth import conditional_weight_permutation as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/conditional_weight_permutation'
OLD_RUN=previous.BASE/'B22_fixed_cohort_20261102'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='03CCB6141E7FB6C8C790F10BA3D5D68DA29108710E22F20F1D6B39D0D861633C'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bt_Conditional_Weight_Permutation_v0.1.md'
AUTH=ROOT/'msgs/20261102T1909_iban_to-ariadna_b6bt-two-exact-laws-a.md'
VALIDATION=BASE/'validation_20261102.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_conditional_weight_permutation_readout.py',REPO/'tests/test_conditional_weight_permutation.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,max_slots=16,reach_partitions_per_case=1000000,new_P_calls=0,new_H_calls=0,new_sources=0)
sha,require=previous.sha,previous.require
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6bt time/RSS ceiling; remainder unresolved')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)

    def event(self,phase,done,heartbeat=False):
        now=time.monotonic()
        if phase!=self.phase:self.phase_start=now
        self.phase,self.done,self.last=phase,done,now;self.peak=max(self.peak,self.process.memory_info().rss)
        dt=now-self.phase_start;rate=done/dt if dt else 0;total=getattr(self,'total',None);remaining=(total-done)/rate if total is not None and rate else None
        self.save('events.jsonl',dict(phase=phase,done=done,total=total,phase_seconds=dt,elapsed_seconds=now-self.start,rate=rate,eta_seconds=remaining,sampled_peak_rss_bytes=self.peak,workers=1),append=True)
        eta=f'{remaining:.1f}s' if remaining is not None else 'unavailable until throughput is measured'
        print(f'{phase} | {done}/{total if total is not None else "?"} cases | {rate:.1f}/s | elapsed {now-self.start:.1f}s | RAM peak {self.peak/(1<<20):.1f}MiB | 1 worker | ETA {eta}',flush=True)

    def begin(self,phase,total):self.total=total;self.event(phase,0)

    def progress(self,done,total):
        self.total,self.done=total,done
        if done==total or time.monotonic()-self.last>15:self.event(self.phase,done)


def pilot(b,certificate):
    rows=study.extract(certificate);b.save('cohort.json',rows);b.save('source_certificate.json',certificate)
    b.begin('Global donor partitions / exact W and Z histograms',study.cardinality(rows)['reach_partitions'])
    global_result=study.enumerate_reaches(rows,b.guard,b.progress);b.save('global.json',global_result)
    quarters=[]
    for q,group in enumerate(study.groups(rows)):
        b.begin(f'Quarter {q+1}/4 / exact donor partitions',study.cardinality(group)['reach_partitions'])
        result=study.enumerate_reaches(group,b.guard,b.progress);quarters.append(result);b.save(f'quarter{q}.json',result)
    b.begin('Convolve four regional distributions',2)
    blocked={k:study.convolve([r['histograms'][k] for r in quarters],b.guard) for k in ('W','Z')};b.progress(2,2);b.save('within_quarters.json',blocked)
    analysis=study.analyze(rows,global_result,quarters,blocked);b.save('analysis.json',analysis)
    from math import prod
    counts={name:prod(r['cardinality'][name] for r in quarters) for name in ('labelled_permutations','distinct_content_assignments','reach_partitions','content_alias_factor','reach_alias_factor')}
    b.save('cardinality.json',dict(global_law=global_result['cardinality'],within_quarters=counts))
    return dict(status='completed',verdict='exact-conditional-reference-distributions',laws=2,quarter_histograms=4,scalar_statistics=['W','Z'],
        global_reach_partitions=global_result['cardinality']['reach_partitions'],within_quarters_reach_partitions=counts['reach_partitions'],
        new_P_calls=0,new_H_calls=0,source_decodings=0,external_review=False,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def run(b):
    b.begin('Prior immutable package integrity',1979);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==1979,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(1979,1979);ids={e['path']:e['sha256'] for e in p['entries']}
    cert=OLD_RUN/'reference_certificate.json';return pilot(b,b.read(cert,ids[cert.relative_to(ROOT).as_posix()]))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code/authority')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bt A | two exact conditional laws / 16 fixed sites\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker; no checkpoint/resume or automatic retry. No source decoding, P or H.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
        print('Completed both exact reference distributions. Next: separate combinatorial verification and readout.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) else 'stopped-invalid';failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase)
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure));print(f'{status}: {e}. Partial evidence retained; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bt-exact-permutation-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
        code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after B6bt verification/readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
