"""B6dw: exact balance of saved path discrepancies, with cancellation explicit."""
import argparse,json,sys,time
from datetime import datetime,timezone
from pathlib import Path
import hsi_v2_b_path_rule_extension as previous
from v2.predictive_growth import signed_path_balance as study
from v2.predictive_growth import signed_path_balance_validation as checker

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/signed_path_balance'
PLAN=ROOT/'docs/prereg/HSI_v2_B6dw_Signed_Path_Balance_v0.1.md'
AUTH=previous.AUTH
PACKAGE=previous.BASE/'readout_final_20261106/package_index.json'
PACKAGE_SHA='05B50EBA295B8EA2621C6C03889793CFF63666345465E0941DF7D9C0B5E83D70'
REFERENCE=previous.BASE/'B22_B23_B24_two_new_paths_20261106'
VALIDATION=BASE/'validation_20261106.json'
CHECKPOINT=previous.CHECKPOINT
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),Path(checker.__file__),REPO/'tests/test_signed_path_balance.py',*previous.CODE]))
sha,require=previous.sha,previous.require
LIMITS={**previous.LIMITS,'estimated_execution_seconds':60,'new_source_parses':0,'literal_balances':40,'allclass_balances':5}


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def __init__(self,folder,prior):
        super().__init__(folder,prior);self.bytes=sum(p.stat().st_size for p in BASE.rglob('*') if p.is_file())


def inputs(b):
    package=b.read(PACKAGE,PACKAGE_SHA);b.begin('Verify validated fixed-prediction package',len(package['entries']))
    for i,e in enumerate(package['entries'],1):
        p=ROOT/e['path'];require(p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],'Inherited '+e['path']);b.guard();b.progress(i,len(package['entries']))
    ids={e['path']:e['sha256'] for e in package['entries']};read=lambda p:b.read(p,ids[p.relative_to(ROOT).as_posix()])
    m=read(REFERENCE/'manifest.json');receipt=read(previous.BASE/'result_validation_receipt_20261106.json')
    require(m['status']=='completed' and m['failure'] is None and m['code']==previous.code(),'Frozen completed B6dv')
    require(receipt['status']=='validated' and receipt['manifest_sha256']==sha(REFERENCE/'manifest.json'),'Validated fixed-criterion result')
    for name,e in m['artifacts'].items():require(sha(REFERENCE/name)==e['sha256'],'Bound result artifact '+name)
    comparison=read(REFERENCE/'comparison.json');counts=comparison['counts'];evaluation=read(REFERENCE/'evaluation.json');vocab=read(REFERENCE/'vocabulary.json')
    require(evaluation['primary_verdict']==comparison['primary_verdict']=='does-not-pass-prespecified-criterion' and evaluation['primary_pass_count']==2,'Original primary failure retained')
    require(evaluation['directional_verdict']==comparison['directional_verdict']=='nonpositive-direction-does-not-hold' and evaluation['direction_counts']==dict(negative=30,positive=2,zero=0),'Original direction failure retained')
    for d in ('22','23','24'):
        census=read(REFERENCE/f'B{d}_census.json');source=census['source']
        require(census['counts']==counts[d] and m['inputs'][source['path']]==dict(sha256=source['sha256'],bytes=source['bytes']),'Saved counts bound to exact source and manifest')
    paths=vocab['paths'];require(len(paths)==7 and len(vocab['contents'])==8,'Fixed vocabulary')
    for g,h,_ in study.MAPS:
        require(paths[h]==[[2,3,1,True]]+[[r+1,p+1,s+1,u] for r,p,s,u in paths[g]],'Same five T maps')
    b.save('source_counts.json',counts);b.save('vocabulary.json',vocab)
    b.save('prior_verdicts.json',dict(primary=evaluation['primary_verdict'],direction=evaluation['directional_verdict'],threshold_changed=False,new_predictor=False,new_source_parses=0))
    return counts


def execute(b):
    counts=inputs(b);b.begin('Forty literal and five separate class balances',45)
    result=study.analyse(counts);b.guard();verified=checker.verify(counts,result);b.guard()
    b.save('balance.json',result);b.save('verification.json',verified);b.progress(45,45)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true',required=True);p.add_argument('--root-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.root_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New balance directory')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan and validation');v=json.loads(VALIDATION.read_text())
    require(v['status']=='passed' and v['auditor_verdict']=='APPROVE' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Approved saved-count balance')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    prior=v['prior_compute_seconds'];require(0<=prior and prior+60+120+30<=900 and (CHECKPOINT-datetime.now(timezone.utc)).total_seconds()>=900-prior,'Whole estimate and checkpoint')
    folder.mkdir(parents=True);b=Budget(folder,prior);start=time.monotonic();status='stopped-invalid';failure=None
    print(f'B6dw | five fixed maps,40literal+5class balances, saved counts only\nOutput:{folder}\n900s/4GiB/128MiB incl prior{prior}s;120s review+30s closure reserved;one worker,no resume.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[path.relative_to(ROOT).as_posix()]=dict(sha256=sha(path),bytes=path.stat().st_size)
        execute(b);require(code()==v['code'],'Frozen code after balance');b.guard();status='completed'
        print('Completed:45 signed balances reconstructed; cancellation explicit; original failed criteria unchanged.',flush=True)
    except Exception as e:
        failure=f'{type(e).__name__}: {e}';status='stopped-resource' if 'ceiling' in str(e).lower() else 'stopped-invalid';print('STOP: '+failure+'. Preserve outputs; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='hsi-v2-signed-path-balance-v1',status=status,failure=failure,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,limits=LIMITS,code=code(),inputs=b.inputs,prior_compute_seconds=prior,elapsed_seconds=time.monotonic()-start,aggregate_compute_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,artifacts={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in folder.iterdir() if p.is_file() and p.name!='manifest.json'}),closure=True)


if __name__=='__main__':main()
