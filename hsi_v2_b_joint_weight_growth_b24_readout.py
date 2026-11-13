"""B6bn separate B24 joint assembly and complete protected-copy reconciliation."""
import json,time
from pathlib import Path
from fractions import Fraction

import hsi_v2_b_joint_weight_growth_b24 as runner

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
sha=runner.sha


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def fraction(x):return Fraction(x['numerator'],x['denominator'])


def check_comparison(c,before,after,old_copy,ck):
    # Per-cell inherited W/Z and counts are checked directly, not just as marginals.
    aa,bb=runner.study.indexed(before),runner.study.indexed(after)
    protected=c['protected_copies'];expected_keys={k for k in aa.keys()|bb.keys() if k[3] in runner.study.joint.INTERNAL}
    ck({runner.study.key(r) for r in protected['cells']}==expected_keys,'All intrinsic copy keys')
    for r in protected['cells']:
        key=runner.study.key(r)
        for field in runner.study.FIELDS:
            inherited=2*aa.get(key,{}).get(field,0);total=bb.get(key,{}).get(field,0)
            ck((r['inherited'][field],r['total'][field],r['remainder'][field])==(inherited,total,total-inherited),'Every exact joint copy component')
    for r in protected['rank_boundary_balance']:
        for field in runner.study.FIELDS:
            ck(r['boundary_net'][field]==r['successor_boundary'][field]-2*r['predecessor_boundary'][field] and
               r['intrinsic_remainder'][field]+r['boundary_net'][field]==r['all_finite_remainder'][field],
               'Signed boundary balance reconciles distinct remainder domains')
    for domain in c['domains'].values():
        for record in [domain,*domain['ranks']]:
            for field in ('W','Z'):
                value=record['mean_changes'][field]
                if value is not None:
                    delta=Fraction(record['after'][field],record['after']['L'])-Fraction(record['before'][field],record['before']['L'])
                    ck(fraction(value['delta'])==delta==sum(fraction(value[k]) for k in ('within_common','composition_common','gained_support','lost_support')),'Exact four-term accounting')
            for cell in record['cells']:
                a,b=cell['before'],cell['after']
                for field in ('W','Z'):
                    ck((fraction(cell['delta_mean_'+field]) if cell['delta_mean_'+field] is not None else None)==
                       (Fraction(b[field],b['L'])-Fraction(a[field],a['L']) if a and b else None),'Every common-cell mean delta')
    ck(c==runner.study.analyze(before,after,old_copy),'All saved comparisons and explicit domains reproduced')


def check(run,b,raw,ck):
    data=read(run/'B24_joint.json');reference=read(run/'reference_census.json');reach=read(run/'reference_reach.json')
    second=runner.measure(b,raw,verify=True)
    ck(second['initial']==data['initial']==reference['initial'],'Original B24 counts')
    ck(second['cells']==data['cells'],'Every B24 joint cell via chain-top descent')
    runner.study.joint.bind(second['cells'],reference,ck)
    ck(reach==runner.study.joint.distribution(reference['histogram']),'Complete B24 reach projection')
    descriptive=runner.study.joint.analyze(second['cells']);ck(descriptive==read(run/'descriptive.json'),'Every B24 descriptive ratio')
    c=read(run/'comparison.json');before=read(run/'predecessor_joint.json')['cells'];old_copy=read(run/'reference_copy.json')
    check_comparison(c,before,second['cells'],old_copy,ck)
    return dict(B24=descriptive,comparison=c,method_agreement=True,shared_forest_parser=True,shared_frontier_traversal=True,
        independent_historical_parser=False,verifier_cost=second['cost'])


def main():
    run=BASE/'B24_joint_comparison_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bn B24 verifier | frozen chain-top assembly; every cell/copy/mean delta\n900s / 4GiB / 128MiB / one worker; shared parser, distinct assembly.',flush=True)
    try:
        m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status']=='completed','Complete producer')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,v in m['inputs'].items():ck(Path(path).stat().st_size==v['bytes'] and sha(Path(path))==v['sha256'],'Input '+path)
        bindings=read(run/'source_bindings.json');cert=read(run/'copy_certificate.json')
        runner.study.certificate(cert,bindings['23'],bindings['24']);ck(cert==read(runner.COPY_CERT),'Original copy certificate')
        ck(read(run/'predecessor_joint.json')==read(runner.B23_RUN/'B23_joint.json'),'Frozen B23 joint cells')
        ck(read(run/'reference_census.json')==read(runner.OLD_RUN/'B24_census.json') and read(run/'reference_copy.json')==read(runner.OLD_RUN/'copies_23_24.json'),'Original marginal censuses/copies')
        ck(read(run/'reference_reach.json')==read(runner.OLD_REACH)['depths']['24']['full'],'Original B24 reach')
        source=ROOT/bindings['24']['path'];ck(sha(source)==bindings['24']['sha256'] and source.stat().st_size==bindings['24']['bytes'],'Same B24 bytes')
        a=check(run,b,source.read_bytes(),ck)
        ck(s['source_depth']==24 and s['new_P_calls']==s['new_H_calls']==s['historical_interventions']==0,'Bounded scope')
        ck(s['joint_cells']==a['B24']['joint_cells'] and s['finite_groups']==a['B24']['all_finite']['L'] and s['structural_targets']==a['B24']['domains']['full']['L'],'Complete B24 population')
        ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and sum(p.stat().st_size for p in run.iterdir() if p.is_file())<=128<<20,'Producer ceilings')
        b.save('analysis.json',dict(**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-B24-joint-and-protected-copies',checks=checks,external_review=False,shared_parser=True));status='completed'
        print(f'Verified {checks} checks; joint cells, protected copies and all comparisons agree. STOP.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bn-readout-v1',status=status,run_manifest_sha256=sha(run/'manifest.json'),checker_sha256=sha(Path(__file__)),
        artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':main()
