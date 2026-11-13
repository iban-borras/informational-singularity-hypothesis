"""B6bb A: three saved F3 words, full global P profiles with collected Graph and Rope."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_rank_mixed_trim as previous
import hsi_v2_b_reduction_profile_compact as compact
from v2.predictive_growth import profile_policy_robustness as study

profile=compact.prior
ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/profile_policy_robustness'
PACKAGE=previous.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA='553F32FE2E37851EC8DBBD84B9A616F5122106C4CF52F6C5633ED87AD7FB5586'
PREPARATION=BASE/'preparation_20261101/preparation.json'
PREPARATION_SHA='3EB5023BC6C88E543C6921B5ACC2FC6D666B562356F539A19A23DE80D93DBD04'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bb_Profile_Policy_Robustness_v0.1.md'
AUTH=ROOT/'msgs/20261101T2117_iban_to-ariadna_b6bb-three-global-profiles-a.md'
VALIDATION=BASE/'validation_20261101.json'
LIMITS=dict(profile.LIMITS,source_words=3,engine_cases=6,new_H_calls=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_profile_policy_robustness.py',
    REPO/'hsi_v2_b_profile_policy_robustness_readout.py',*compact.CODE,*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {f.relative_to(ROOT).as_posix():sha(f) for f in CODE}


class Budget(profile.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        self.case_peak=max(getattr(self,'case_peak',0),rss)
        if time.monotonic()-self.start>LIMITS['seconds'] or rss>LIMITS['rss_bytes']:
            raise profile.Limit('B6bb time/RSS ceiling; remaining profile unresolved')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def measure_cases(b,cases,read_raw,verified,expected_tail=None,expected_max=None):
    require([r['label'] for r in cases]==['factual','keep_mixed','remove_mixed'],'Fixed three-word order')
    profiles={};costs=[]
    for case in cases:
        label=case['label'];b.event('Load saved '+label+' / 1 payload',0);raw=read_raw(case)
        def load():
            g=compact.previous.study.decode(raw,LIMITS['payload_bytes'],b.guard)
            require(all(getattr(g.summaries[g.root],k)==v for k,v in case['initial'].items()),'Certified initial counts '+label)
            return g
        expected=dict(initial=case['initial'])
        graph,gcost=compact.cell(b,label,load,expected)
        require(graph['fixed_point_certified'],'Graph fixed point unresolved '+label)
        rope,rcost=profile.cell(b,label,'Rope',load,expected)
        require(rope['fixed_point_certified'] and graph==rope,'Complete Graph/Rope profile equality '+label)
        if label=='factual' and expected_tail is not None:
            observed={r['rank']:r['L'] for r in graph['ranks'] if r['rank']>=28}
            require(observed=={int(k):v for k,v in expected_tail.items()} and
                    graph['last_reducing_rank']==expected_max,'Factual B6ax high-rank regression')
        profiles[label]=graph;costs.extend([gcost,rcost]);verified.append(label)
        b.save(label+'_agreement.json',dict(status='verified',full_profile_equal=True,
            graph_profile_sha256=sha(b.folder/(label+'_Graph_profile.json')),
            rope_profile_sha256=sha(b.folder/(label+'_Rope_profile.json'))))
        del raw;b.guard()
    comparison=study.compare(profiles)
    b.save('comparison.json',comparison);b.save('measurements.json',costs)
    return dict(status='completed',verified_words=list(verified),engine_cases=len(costs),
        maximum_ranks={label:p['last_reducing_rank'] for label,p in profiles.items()},
        all_treated_rank32_or_above_absent=comparison['all_treated_rank32_or_above_absent'],
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_H_calls=0,
        new_source_interventions=False,ancestry_localization=False,external_review=False)


def run(b,verified):
    b.event('Prior delivery integrity / 929 files',0)
    package=b.read(PACKAGE,PACKAGE_SHA);ids={r['path']:r for r in package['entries']}
    require(len(ids)==929,'Prior delivery cardinality')
    for i,row in enumerate(ids.values(),1):
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'Prior artifact '+row['path'])
        b.done=i;b.guard()
    prep=b.read(PREPARATION,PREPARATION_SHA)
    for case in prep['cases']:
        require(all(ids[case['path']][k]==case[k] for k in ('bytes','sha256')),'Bound input identity')
    return measure_cases(b,prep['cases'],lambda case:b.read(ROOT/case['path'],case['sha256'],True),verified,
                         prep['factual_expected_high_rank_counts'],prep['factual_known_max_rank'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True)
    parser.add_argument('--execute',action='store_true',required=True);args=parser.parse_args();folder=args.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run directory')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Contract/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and
        v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid';verified=[]
    print(f'B6bb A | 3 saved F3 words x 2 engines | exact full global P profiles\nOutput: {folder}\n'
          '900 seconds TOTAL | 4 GiB sampled RSS | 8M nodes/store | 64 calls/case | 128 MiB outputs | one worker.\n'
          'No H, new source or resume/retry. Incomplete tails remain unresolved.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b,verified);require(code()==v['code'],'Frozen code unchanged during run')
        status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(profile.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget','unresolved')) else 'stopped-invalid'
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase,remaining_tail='unresolved')
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verified_words=verified,failure=failure))
        print(f'{status}: {error}\nSTOP: inspect preserved evidence; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='b6bb-profile-policy-robustness-v1',status=status,
            created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,
            limits=LIMITS,artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'{status} | maxima: {result["maximum_ranks"]}\nManifest: {folder / "manifest.json"}\n'
          'STOP: saved readout; no later evolution or localization.',flush=True)


if __name__=='__main__':main()
