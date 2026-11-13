"""B6be A: maximal unique-maximum paths in the fixed crop; control preparation only."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_rank_redundancy as previous
from v2.predictive_growth import maximum_chains as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/maximum_chains'
PACKAGE=previous.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA='A8BE906F690079EBF279B3D2919BF86E5CE7F85D8B817191F4FEC55B48AD891F'
SOURCE,SOURCE_SHA=previous.SOURCE,previous.SOURCE_SHA
COVERAGE=previous.BASE/'readout_20261101/coverage/coverage.json'
PROFILE=previous.previous.BASE/'central_1MiB_20261101/reference_Graph_profile.json'
PLAN=ROOT/'docs/prereg/HSI_v2_B6be_Maximum_Chains_v0.1.md'
AUTH=ROOT/'msgs/20261101T2336_iban_to-ariadna_b6be-complete-chains-a.md'
VALIDATION=BASE/'validation_20261101.json'
LIMITS=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20,source_chars=1<<20,parsed_opens=400000,
            control_cap_per_stratum=250000,workers=1,historical_interventions=0,new_H_calls=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_maximum_chains_readout.py',
                         REPO/'tests/test_maximum_chains.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise previous.profile.Limit('B6be time/RSS ceiling; remaining census/preparation unresolved')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def pilot(b,text,anchors=(),expected=None):
    b.event('Complete finite source forest / <=1 MiB',0);groups=study.prior.forest(text,b.guard)
    b.save('reference.txt',text.encode('ascii'))
    b.event('Maximal unique-maximum paths / all finite groups',0);c=study.census(groups,anchors,b.guard)
    if expected:
        require(study.prior.counts(text)==expected['initial'],'Prior source initial binding')
        require([(r['rank'],r['L']) for r in c['summary']['ranks']]==[(r['rank'],r['L']) for r in expected['ranks']],
                'Complete prior rank inventory reconstructed by paths')
        for r in expected['ranks']:
            require(all(sum(n[k] for n in c['nodes'] if n['rank']==r['rank'])==r[k] for k in ('W','Z')),'Prior weighted profile')
    b.save('census.json',c);b.done=len(c['nodes']);b.guard()
    s=c['summary'];print(f'Partition: {s["T"]} groups = {s["C"]} paths + {s["E"]} edges; max {s["max_edges"]} edges/path',flush=True)
    b.event('Prepare one comparable short/long control / ranks 2..5; no intervention',0)
    control=study.prepare(text,groups,c,b.guard);b.save('control_preparation.json',control)
    print('Control preparation: '+control['status'],flush=True)
    return dict(status='completed',finite_groups=s['T'],paths=s['C'],edges=s['E'],max_edges=s['max_edges'],
        anchor_suffixes=len(c['anchor_suffixes']),boundary_paths=sum(r['paths'] for r in s['terminations'] if r['kind'].endswith('boundary')),
        control_status=control['status'],historical_interventions=0,new_H_calls=0,workers=1,
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,external_review=False)


def run(b):
    b.event('Prior immutable package / 1188 entries',0);p=b.read(PACKAGE,PACKAGE_SHA)
    require(len(p['entries'])==1188,'Prior package cardinality');ids={r['path']:r for r in p['entries']}
    for i,row in enumerate(p['entries'],1):
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'Prior '+row['path']);b.done=i;b.guard()
    coverage=b.read(COVERAGE,ids[COVERAGE.relative_to(ROOT).as_posix()]['sha256'])
    require(coverage['status']=='verified-complete-parent-coverage' and coverage['total_parents']==993,'Prior certified anchors')
    anchors=[k for row in coverage['rows'] for k in row['parent_positions']]
    reference=b.read(PROFILE,ids[PROFILE.relative_to(ROOT).as_posix()]['sha256'])
    b.event('Read certified fixed crop / 1 MiB',0);text=b.read(SOURCE,SOURCE_SHA,True).decode('ascii')
    require(len(text)==1<<20,'Exact source width')
    return pilot(b,text,anchors,reference)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN)
        and v['authority_sha256']==sha(AUTH),'Validated frozen code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6be A | complete maximal paths | one saved1MiB crop | control PREPARATION only\nOutput: {folder}\n'
          '900s total | 4GiB sampled RSS | 128MiB outputs | one worker | no resume/retry\n'
          'Crop boundaries remain unresolved outside the word; no historical intervention/H.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);require(v['code']==code(),'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(previous.profile.Limit,MemoryError)) or any(k in str(error).lower() for k in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase))
        b.save('summary.json',dict(status=status,remaining='unresolved'));print(f'{status}: {error}\nSTOP: no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='b6be-maximum-chains-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Completed census; {result["control_status"]}. Manifest: {folder / "manifest.json"}\nSTOP: independent readout; control execution awaits a later decision.',flush=True)


if __name__=='__main__':main()
