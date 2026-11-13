"""B6bu A: two new fixed spatial B22 cohorts with explicit direct-copy ancestry."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_conditional_weight_permutation as previous
from v2.predictive_growth import historical_cohort_feasibility as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/historical_cohort_feasibility'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='0285DA5B61C014BCC1F18E2A193AB7E4C6D8FCB1D5A2BD8D9E0D0D15E22847F2'
SOURCE,SOURCE_SHA=previous.previous.SOURCE,previous.previous.SOURCE_SHA
HISTORY=REPO/'results/hsi_v2/growth_blocks/historical_reconstruction_20260921_v2/predictions_before_log.json'
HISTORY_SHA='9011AEA58F13815D5E013729BBC842D987DFA5FDA21EBAF4304E4BBB8205C291'
OLD_RUN=previous.previous.BASE/'B22_fixed_cohort_20261102'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bu_Historical_Cohort_Feasibility_v0.1.md'
AUTH=ROOT/'msgs/20261102T1949_iban_to-ariadna_b6bu-new-occurrences-a.md'
VALIDATION=BASE/'validation_20261102.json'
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_historical_cohort_feasibility_readout.py',REPO/'tests/test_historical_cohort_feasibility.py',*previous.CODE]))
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,strata=32,cohorts=2,attempts_per_slot=64,
    nodes_per_store=8000000,index_work=8000000,parent_chars=65536,target_chars=8192,directed_queries_per_context=250000,
    candidate_literal_bytes=64<<20,certificate_literal_bytes_per_cohort=4<<20,global_P_calls=0,new_H_calls=0,historical_interventions=0)
sha,require=previous.sha,previous.require
def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if time.monotonic()-self.start>900 or self.peak>4<<30:raise study.Limit('B6bu time/RSS ceiling; remainder unresolved')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,raw,reference,n):
    b.save('reference.bin',raw);b.save('reference_census.json',reference)
    b.begin('Exact whole direct-copy equality',1);copy=study.copy_certificate(raw,n,b.guard);b.save('copy_certificate.json',copy);b.progress(1,1)
    b.begin('Parse compressed global forest',None)
    c=study.coordinates.prior.Census(b.guard,notify=lambda phase,done,total:b.progress(done,total));fragment,initial,nodes=c.parse(raw)
    require(initial==reference['initial'],'Original source summary');b.save('parse.json',dict(initial=initial,source_nodes=nodes,forest_nodes=len(c.nodes),boundary_nodes=len(c.seq)))
    b.begin('Build full compatible-occurrence index',len(c.nodes)+len(c.seq)-1)
    index=study.Occurrences(c,fragment,lambda node,size:study.compatible(c,node,size),b.guard);b.progress(len(c.nodes)+len(c.seq)-1,len(c.nodes)+len(c.seq)-1)
    g=study.cohort.codec.decode(raw,128<<20,b.guard)
    b.begin('Two fixed cohorts / bounded admission slots',64)
    selection=study.select(g,index,reference['T'],n,guard=b.guard,notify=b.progress);b.save('selection.json',selection)
    description=study.describe(selection);b.save('coverage.json',description)
    # Separate checker replays complete-parent literal P and independent source queries.
    good=all(r['complete'] and r['nondegenerate'] for r in description['cohorts'])
    return dict(status='completed',verdict='feasible-two-fixed-cohorts' if good else 'bounded-partial-or-degenerate',
        coverage=selection['coverage'],cohorts=description['cohorts'],new_H_calls=0,global_P_calls=0,historical_interventions=0,
        external_review=False,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def run(b):
    b.begin('Prior immutable package integrity',2017);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==2017,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    b.progress(2017,2017);ids={e['path']:e['sha256'] for e in p['entries']}
    def read(p,binary=False):return b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)
    binding=read(OLD_RUN/'source_binding.json');require(binding['sha256']==SOURCE_SHA,'Original retained-construction source')
    b.save('source_binding.json',binding);history=b.read(HISTORY,HISTORY_SHA);row=next(r for r in history if r['depth']==22)
    n=row['passes'][0]['input_chars']-4;b.save('predecessor_length.json',dict(n=n,depth=22,rule='first pre-H frame input_chars minus four symbols',history_sha256=HISTORY_SHA))
    return pilot(b,read(SOURCE,True),read(OLD_RUN/'reference_census.json'),n)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code/authority')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bu A | B22 | 2 x 32 fixed spatial slots\nOutput: {folder}\n900s / 4GiB / 128MiB / one worker; no checkpoint/resume or automatic retry. No global P, H or interventions.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(code()==v['code'],'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
        print('Completed bounded selection. Next: literal parent certificates and exact source-query verification.',flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure);b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. Partial evidence retained; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bu-fixed-cohort-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
        code=code(),inputs=b.inputs,limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after B6bu verification/readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
