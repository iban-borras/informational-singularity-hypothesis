"""B6bl: verify every joint cell by chain-top descent, sharing the forest parser."""
import json,time
from pathlib import Path
import hsi_v2_b_joint_chain_weights as runner

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
sha=runner.sha


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def check(run,b,raw,ck):
    source=read(run/'B22_joint.json'); reference=read(run/'reference_census.json');reach=read(run/'reference_reach.json')
    second=runner.measure(b,raw,verify=True)
    ck(second['initial']==source['initial']==reference['initial'],'Original source initial counts')
    ck(second['cells']==source['cells'],'Every joint cell via distinct chain-top weight assembly')
    runner.study.bind(second['cells'],reference,ck)
    ck(reach==runner.study.distribution(reference['histogram']),'Complete saved reach')
    result=runner.study.analyze(second['cells']);ck(result==read(run/'descriptive.json'),'Every descriptive ratio reproduced')
    return dict(**result,method_agreement=True,shared_forest_parser=True,shared_frontier_traversal=True,
        independent_literal_validation=True,independent_historical_parser=False,verifier_cost=second['cost'])


def main():
    run=BASE/'B22_joint_totals_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False)
    b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bl verifier | B22 source | chain tops -> unique descendants\n900s / 4GiB / 128MiB / one worker; shared parser, distinct joint assembly.',flush=True)
    try:
        m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status']=='completed','Complete producer')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Frozen code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Saved artifact '+name)
        for path,r in m['inputs'].items():ck(Path(path).stat().st_size==r['bytes'] and sha(Path(path))==r['sha256'],'Original input '+path)
        binding=read(run/'source_binding.json');p=ROOT/binding['path'];ck(sha(p)==binding['sha256'] and p.stat().st_size==binding['bytes'],'Same B22 source')
        ck(read(run/'reference_census.json')==read(runner.OLD_RUN/'B22_census.json'),'Original census preserved')
        ck(read(run/'reference_reach.json')==read(runner.OLD_REACH)['depths']['22']['full'],'Original B6bk reach preserved')
        a=check(run,b,p.read_bytes(),ck)
        ck(s['source_depth']==22 and s['new_P_calls']==s['new_H_calls']==s['historical_interventions']==0,'Bounded scientific scope')
        ck(s['joint_cells']==a['joint_cells'] and s['finite_groups']==a['all_finite']['L'] and s['structural_targets']==a['domains']['full']['L'],'Complete output population')
        ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Producer ceilings')
        b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-joint-cell-assembly',checks=checks,external_review=False,shared_parser=True));status='completed'
        print(f'Verified {checks} checks; all joint cells agree. STOP: readout only.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bl-readout-v1',status=status,run_manifest_sha256=sha(run/'manifest.json'),checker_sha256=sha(Path(__file__)),
        artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
