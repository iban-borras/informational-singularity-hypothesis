"""Post-hoc exact common-pass/tail decomposition of the saved B6ah effects."""
import argparse
from datetime import datetime,timezone
from fractions import Fraction
import hashlib
import json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rat(x):return dict(numerator=x.numerator,denominator=x.denominator,decimal=float(x))
def require(ok,reason):
    if not ok:raise ValueError(reason)


def analyse(run,digest,numeric,numeric_digest):
    require(sha(run/'manifest.json')==digest.upper() and sha(numeric)==numeric_digest.upper(),'Input identities')
    manifest=read(run/'manifest.json');data=read(numeric)
    require(manifest['status']=='completed' and data['run_manifest_sha256']==digest.upper() and
            data['scientific_status']=='completed-descriptive','Full case coverage')
    indexed={(e['cohort'],e['control'],e['depth']):e for e in data['effects']};out=[]
    for cohort in ('A','B'):
        for control in ('rotate','reverse'):
            for policy in ('original','shifted'):
                case=f'{cohort}_{control}_{policy}_result.json'
                reference='baseline_original_reused.json' if policy=='original' else 'baseline_shifted_result.json'
                for name in (case,reference):require(sha(run/name)==manifest['artifacts'][name],'Saved source: '+name)
                test=read(run/case)['observations'];base=read(run/reference)['observations']
                for o,b in zip(test,base):
                    a=[r['output_bits'] for r in o['pass_curve'][:-1]];z=[r['output_bits'] for r in b['pass_curve'][:-1]]
                    k=min(len(a),len(z));da=o['predecessor_bits'];db=b['predecessor_bits']
                    require(da>0 and db>0,'Undefined normalized gain')
                    common=Fraction(sum(a[:k]),da)-Fraction(sum(z[:k]),db)
                    tail=Fraction(sum(a[k:]),da)-Fraction(sum(z[k:]),db)
                    total=Fraction(sum(a),da)-Fraction(sum(z),db)
                    declared=indexed[cohort,control,o['depth']][policy]['gain_difference']
                    require(common+tail==total==Fraction(declared['numerator'],declared['denominator']),'Exact decomposition')
                    out.append(dict(cohort=cohort,control=control,policy=policy,depth=o['depth'],
                        control_included_passes=len(a),baseline_included_passes=len(z),common_included_passes=k,
                        common_effect=rat(common),tail_effect=rat(tail),total_effect=rat(total)))
    require(len(out)==16,'Unexpected comparison count')
    return dict(schema='b6ah-pass-decomposition-v1',status='verified-post-hoc-arithmetic',
        interpretation='Common pass indices and unmatched stopping tails; exact accounting, not a causal attribution to a specific cut',
        run_manifest_sha256=digest.upper(),numeric_reconciliation_sha256=numeric_digest.upper(),rows=out,
        new_H_trajectories=0,created_utc=datetime.now(timezone.utc).isoformat())


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--numeric',required=True,type=Path)
    p.add_argument('--numeric-sha256',required=True);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    require(not a.output.exists(),'Preserve existing analysis');result=analyse(a.run_dir,a.manifest_sha256,a.numeric,a.numeric_sha256)
    with a.output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print(f'Post-hoc exact accounting | {len(result["rows"])} policy/horizon comparisons | {a.output}')


if __name__=='__main__':main()
