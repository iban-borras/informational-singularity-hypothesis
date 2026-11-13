"""B6bv A: exact quarter and quarter/provenance laws for both frozen B6bu cohorts."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_historical_cohort_feasibility as previous
from v2.predictive_growth import provenance_weight_permutation as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/provenance_weight_permutation'
SOURCE=previous.BASE/'B22_fixed_provenance_20261102'
CERTIFICATES=previous.BASE/'readout_20261102'
PACKAGE=CERTIFICATES/'package_index.json'
PACKAGE_SHA='E17E6B2064578B9E40A2DA7A50E1C18CE988FECAAF19E6806CD33C10C2D545D8'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bv_Provenance_Weight_Permutation_v0.1.md'
AUTH=ROOT/'msgs/20261102T2009_iban_to-ariadna_b6bv-two-conditional-laws-a.md'
VALIDATION=BASE/'validation_20261102.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_provenance_weight_permutation_readout.py',REPO/'tests/test_provenance_weight_permutation.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,cohorts=2,slots_per_cohort=32,laws_per_cohort=2,
    max_block_slots=8,reach_partitions_per_block=1000000,oracle_polynomial_bits=16000000,new_P_calls=0,new_H_calls=0,source_decodings=0,historical_interventions=0)
sha,require=previous.sha,previous.require
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6bv time/RSS ceiling; remainder unresolved')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,cohorts):
    b.save('cohorts.json',cohorts);summaries=[]
    for k,rows in enumerate(cohorts):
        cases={}
        for name in study.LAWS:
            def notify(phase,done,total):
                label=f'Cohort {k+1}/2 / {name} / {phase}'
                if b.phase!=label:b.begin(label,total)
                b.progress(done,total)
            result=study.law(rows,name,b.guard,notify);cases[name]=result;b.save(f'cohort{k}_{name}.json',result)
        summary=study.summarize(rows,cases);summaries.append(summary);b.save(f'cohort{k}_analysis.json',summary)
    b.save('analysis.json',dict(cohorts=summaries,primary='W',secondary='Z',historical_p_values=False,pooled_inference=False,
        selection='two B6bu cohorts unchanged; source/mate certificates reused',new_P_calls=0,new_H_calls=0))
    return dict(status='completed',verdict='four-exact-conditional-reference-laws',cohort_sizes=[len(r) for r in cohorts],laws=4,
        block_histogram_pairs=20,primary='W',secondary='Z',new_P_calls=0,new_H_calls=0,source_decodings=0,historical_interventions=0,
        external_review=False,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def run(b):
    b.begin('Prior immutable package integrity',2054);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2054,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2054,2054);ids={e['path']:e['sha256'] for e in p['entries']}
    def read(p):return b.read(p,ids[p.relative_to(ROOT).as_posix()])
    verification=read(CERTIFICATES/'verification.json');require(verification['status']=='verified' and verification['cohort_sizes']==[32,32],'B6bu positive certificates verified')
    selection=read(SOURCE/'selection.json');certs=[read(CERTIFICATES/f'cohort{k}_certificate.json') for k in range(2)];copy=read(SOURCE/'copy_certificate.json')
    cohorts=study.extract(selection,certs,copy)
    b.save('source_certificates.json',dict(selection=selection,certificates=certs,copy=copy,verification=verification))
    prior=REPO/'results/hsi_v2/conditional_weight_permutation/B22_conditional_20261102/analysis.json'
    b.save('B6bt_reference_analysis.json',read(prior))
    return pilot(b,cohorts)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code/authority')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bv A | two fixed 32-site cohorts / four exact laws\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker; no checkpoint/resume or retry. No new sources decoded, P, H or intervention.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
        print('Completed four exact conditional laws. Next: raw block permutations and integer-polynomial verification.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. Partial evidence retained; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bv-provenance-laws-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
        code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after B6bv verification/readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
