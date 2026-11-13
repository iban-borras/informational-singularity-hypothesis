"""B6cf A: conditional assignment distributions, equal/common/own weights."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_assignment_distribution_feasibility as previous
from v2.predictive_growth import assignment_distributions as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/assignment_distributions'
PACKAGE=previous.BASE/'readout_20261103/package_index.json'
PACKAGE_SHA='08C32E395F46E7B2B43CECF5DEBB88B558B08E33DAB1ED92B0F80DAA5BF75AEE'
CERTIFIED=previous.BASE/'B22_B23_B24_all_common_certificates_20261103'
PLAN=ROOT/'docs/prereg/HSI_v2_B6cf_Assignment_Distributions_v0.1.md'
AUTH=ROOT/'msgs/20261103T1103_iban_to-ariadna_b6cf-assignment-distributions-a.md'
VALIDATION=BASE/'validation_20261103.json'
PHASES=('analyze','verify')
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'v2/predictive_growth/assignment_distributions_figure.py',REPO/'tests/test_assignment_distributions.py',*previous.CODE]))
LIMITS=dict(seconds_per_phase=900,rss_bytes=4<<30,output_bytes_per_phase=128<<20,workers=1,
    fixed_signatures=1741,physical_pairs=76291,groups=2589,new_candidates=0,new_certificates=0,new_H_calls=0,global_P_calls=0)
Budget,sha,require=previous.Budget,previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def inputs(b,deep=False):
    package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==2635,'Complete predecessor package')
    if deep:
        b.begin('Prior package integrity',2635)
        for i,e in enumerate(package['entries'],1):
            f=ROOT/e['path'];require(f.stat().st_size==e['bytes'] and sha(f)==e['sha256'],'Prior '+e['path']);b.progress(i,2635);b.guard()
    ids={e['path']:e['sha256'] for e in package['entries']}
    read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    v=read(CERTIFIED/'verify/verification.json')
    require(v['verdict']=='verified-assignment-distribution-feasibility' and sum(v['certified_groups'].values())==2589 and v['physical_pairs_checked']==76291,'Complete certified support')
    manifest=read(CERTIFIED/'verify/manifest.json');require(manifest['status']=='completed','Completed certificate verification')
    require(sha(CERTIFIED/'verify/verification.json')==manifest['artifacts']['verification.json'],'Certificate phase binding')
    banks={d:read(previous.BANK/f'bank{d}/bank.json') for d in study.DEPTHS}
    return banks,read(previous.BANK/'match/matching.json'),read(CERTIFIED/'prepare/catalog.json')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--phase',choices=PHASES,required=True);p.add_argument('--root-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--parent-manifest-sha256')
    a=p.parse_args();root=a.root_dir.resolve();folder=root/a.phase
    require(root.is_relative_to(BASE.resolve()) and not folder.exists() and (not root.exists() if a.phase=='analyze' else root.is_dir()),'New phase directory only')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen implementation')
    for f,h in v['evidence'].items():require(sha(ROOT/f)==h,'Validation evidence')
    require(a.phase=='analyze' or a.parent_manifest_sha256,'Prior analysis manifest required')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';failure=None;chain={}
    print(f'B6cf A | {a.phase} | exact assignment distributions on the certified bank\nOutput: {folder}\n900 s / 4 GiB / 128 MiB per phase, one worker. No retry or partial resume.\nEqual inventory weights, pooled physical weights, own physical weights; all blocks retained.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        banks,matched,catalog=inputs(b,a.phase=='analyze')
        if a.phase=='analyze':
            b.begin('Conditional orientation counts',1741)
            counts=study.count_pairs(catalog,banks,matched,b.guard,b.progress);analysis=study.summarize(counts)
            require(counts['common_signatures']==1741,'All common inventories')
            b.save('distributions.json',counts);b.save('analysis.json',analysis)
            result=dict(status='completed',verdict='assignment-distributions-computed',common_signatures=1741)
        else:
            m=b.read(root/'analyze/manifest.json',a.parent_manifest_sha256.upper())
            require(m['status']=='completed' and m['code']==code(),'Completed frozen analysis')
            chain['analyze']=a.parent_manifest_sha256.upper()
            for name,h in m['artifacts'].items():require(sha(root/'analyze'/name)==h,'Analysis artifact '+name)
            counts=b.read(root/'analyze/distributions.json',m['artifacts']['distributions.json'])
            analysis=b.read(root/'analyze/analysis.json',m['artifacts']['analysis.json'])
            b.begin('Independent type-interval counts and exact moments',1741)
            result=study.verify(banks,matched,counts,analysis,b.guard);b.progress(1741,1741)
            require(result['common_signatures']==1741 and result['physical_pairs_checked']==76291,'Complete fixed support verified')
            b.save('verification.json',result)
        b.guard();require(code()==v['code'],'Frozen code intact')
        result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,external_review=False,
            new_candidates=0,new_certificates=0,new_H_calls=0,global_P_calls=0,historical_p_values=False,independent_samples=False)
        b.save('summary.json',result);status='completed';print('Completed: '+result['verdict'],flush=True)
    except Exception as e:
        status='stopped-resource' if isinstance(e,(study.Limit,MemoryError)) or 'ceiling' in str(e).lower() else 'stopped-invalid'
        failure=dict(error=type(e).__name__,reason=str(e),phase=b.phase);b.save('error.json',failure)
        b.save('summary.json',dict(status=status,verdict='unresolved',failure=failure))
        print(f'{status}: {e}. No retry or ceiling expansion; comparison unresolved.',flush=True)
    finally:
        b.save('manifest.json',dict(schema='b6cf-assignment-distributions-v1',phase=a.phase,status=status,
            created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,
            limits=LIMITS,stage_manifests=chain,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'Manifest: {folder / "manifest.json"}\nSTOP after verified comparison and readout.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
