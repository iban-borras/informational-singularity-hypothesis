"""B6bq A: bounded saved B22 candidates, ordered direct-gap vector compatibility; no swap."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_historical_weight_pair as previous
import hsi_v2_b_matched_global_pair as legacy
from v2.predictive_growth import historical_weight_vectors as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/historical_weight_vectors'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='78CB9D9F6E5FDAB11C7D1273F4EEEB686311A61842842E63AED92528FB51E24B'
OLD_RUN=legacy.BASE/'B22_directed_20261102'
JOINT=REPO/'results/hsi_v2/joint_chain_weights/B22_joint_totals_20261102/B22_joint.json'
SOURCE,SOURCE_SHA=legacy.SOURCE,legacy.SOURCE_SHA
PLAN=ROOT/'docs/prereg/HSI_v2_B6bq_Historical_Weight_Vectors_v0.1.md'
AUTH=ROOT/'msgs/20261102T1721_iban_to-ariadna_b6bq-ordered-gaps-go.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,workers=1,source_depth=22,nodes=8000000,
    target_chars=8192,context_chars=1<<20,literal_search_bytes=64<<20,literal_certificate_bytes=4<<20,
    directed_queries=250000,pair_trials_per_rank=250000,historical_swaps=0,global_P_calls=0,new_H_calls=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_historical_weight_vectors_readout.py',
    REPO/'tests/test_historical_weight_vectors.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise study.Limit('B6bq time/RSS ceiling')
        if hasattr(self,'graph') and len(self.graph.nodes)>8000000:raise study.Limit('Source query graph node ceiling')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,raw,planning,census,joint):
    b.save('reference_census.json',census);b.save('reference_joint.json',joint)
    b.event('Decode certified B22 for bounded original-source queries',0)
    g=legacy.codec.decode(raw,128<<20,b.guard);b.graph=g
    s=g.summaries[g.root];require(joint['initial']==census['initial']==dict(chars=s.chars,bits=s.bits,ones=s.ones),'Same original source counts')
    b.event(f'Saved B22 candidates / {len(study.pool(planning))} groups / ordered gaps and global reach',0)
    def notify(done):b.done=done
    result=study.search(g,planning,census['T'],b.guard,notify);b.save('planning.json',result)
    certificate=None
    if result['pair']:
        b.event('Independent literal stopping-parent certificates / no swap',0)
        certificate=study.certify(g,result['pair'],census['T'],b.guard);b.save('certificate.json',certificate)
        b.save('prediction.json',study.prediction(result['pair'],joint['cells']))
        for role,word in result['pair']['words'].items():b.save(role+'.txt',word.encode('ascii'))
    return dict(status='completed',verdict=result['status'],source_depth=22,coverage=result['coverage'],
        literal_search_bytes=result['literal_search_bytes'],directed_queries=result['directed_queries'],
        literal_certificate_bytes=certificate['literal_context_bytes'] if certificate else 0,literal_P_calls=certificate['literal_P_calls'] if certificate else 0,
        original_query_graph_nodes=len(g.nodes),workers=1,historical_swaps=0,global_P_calls=0,new_H_calls=0,external_review=False,
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak)


def run(b):
    b.event('Prior package / 1732 entries / byte integrity',0);p=b.read(PACKAGE,PACKAGE_SHA);require(len(p['entries'])==1732,'Prior package size')
    for i,e in enumerate(p['entries'],1):
        f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.done=i;b.guard()
    ids={e['path']:e['sha256'] for e in p['entries']}
    def read(f,binary=False):return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    binding=read(OLD_RUN/'source_binding.json');require(binding['sha256']==SOURCE_SHA==ids[binding['path']] and binding['path']==SOURCE.relative_to(ROOT).as_posix(),'Original B22 binding')
    census=read(OLD_RUN/'source_census.json');profile=read(OLD_RUN/'reference_profile.json');legacy.previous.profile_binding(census,profile)
    joint=read(JOINT);study.joint.bind(joint['cells'],census,require)
    b.save('source_binding.json',binding);b.save('reference_profile.json',profile)
    planning=read(OLD_RUN/'planning.json');b.save('saved_pools.json',planning)
    return pilot(b,read(SOURCE,True),planning,census,joint)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated authority/code')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None
    print(f'B6bq A | saved B22 candidates / ordered d+1 gaps | feasibility, NO historical swap\nOutput: {folder}\n'
          '900s | 4GiB | 128MiB | one worker | 64MiB target literals / 1MiB stopping parent\n'
          'No checkpoint/resume, retry, changed source or next stage. ETA unavailable: candidate context costs vary.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        s=run(b);require(code()==v['code'],'Frozen code unchanged');status=s['status'];b.save('summary.json',s)
        print(f'Completed: {s["verdict"]}; {s["coverage"]["processed"]}/{s["coverage"]["total_saved_candidates"]} saved candidates; {s["elapsed_seconds"]:.3f}s.',flush=True)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase)
        status='stopped-resource' if isinstance(error,(MemoryError,study.Limit)) else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,failure=failure,remaining='unresolved'))
        print(f'{status}: {error}. Partial evidence retained; no retry.',flush=True)
    finally:b.save('manifest.json',dict(schema='b6bq-historical-weight-pair-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),limits=LIMITS,inputs=b.inputs,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP: separate verification/readout only.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
