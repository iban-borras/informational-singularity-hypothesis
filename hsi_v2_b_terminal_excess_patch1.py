"""B6ak: account for terminal reference and excess using saved B6aj JSON only."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil

from v2.predictive_growth import terminal_excess as core


REPO=Path(__file__).resolve().parent
ROOT=REPO.parent
SOURCE=REPO/'results/hsi_v2/inherited_current_policy/B23_B24_crossed_20261028'
SOURCE_SHA='B47FCCFB2A0FB525901F2D7D55668C6BBF6240609005FCC7D5CDBEDA5BAC5EAB'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ak_Terminal_Excess_v0.2.md'
AUTH=ROOT/'msgs/20261029T0957_iban_to-ariadna_b6ak-terminal-excess-a.md'
BASE=REPO/'results/hsi_v2/terminal_excess'
VALIDATION=BASE/'validation_patch1_20261029.json'
CODE=[Path(__file__),REPO/'hsi_v2_b_terminal_excess.py',REPO/'tests/test_terminal_excess_patch1.py',REPO/'v2/predictive_growth/terminal_excess.py',REPO/'tests/test_terminal_excess.py',
      REPO/'v2/predictive_growth/policy_cross.py',REPO/'v2/predictive_growth/equal_pass.py']


def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest().upper()


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def identities():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def load_cells():
    core.require(sha(SOURCE/'manifest.json')==SOURCE_SHA,'Source manifest identity')
    m=read(SOURCE/'manifest.json'); core.require(m['status']=='completed','Incomplete source')
    inputs={str(SOURCE/'manifest.json'):SOURCE_SHA}
    for p in CODE[-2:]:core.require(sha(p)==m['code'][p.relative_to(ROOT).as_posix()],'Frozen dependency changed')
    def bound(name):
        path=SOURCE/name; core.require(sha(path)==m['artifacts'][name],'Source JSON identity: '+name)
        inputs[str(path)]=sha(path)
        return read(path)
    cells=bound('diagonal_reused.json')
    inventory=bound('source_inventory.json')
    for source in inventory:
        name=f"{source['subject']}_{source['inherited']}_to_{source['current']}_result.json"
        cells.append(bound(name))
    return cells,bound('factorial.json'),inputs


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True)
    p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args(); destination=a.run_dir.resolve()
    core.require(destination.is_relative_to(BASE.resolve()) and not destination.exists(),'New result directory required')
    core.require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    validation=read(VALIDATION)
    core.require(validation['status']=='passed' and validation['code']==identities() and
                 validation['plan_sha256']==sha(PLAN) and validation['authority_sha256']==sha(AUTH),'Validation binding')
    for name,digest in validation['evidence'].items():core.require(sha(ROOT/name)==digest,'Validation evidence')
    destination.mkdir(parents=True); start=time.monotonic(); process=psutil.Process(); peak=0
    events=[]; inputs={str(PLAN):sha(PLAN),str(VALIDATION):sha(VALIDATION),str(AUTH):sha(AUTH)}
    def event(phase,done,total):
        nonlocal peak
        peak=max(peak,process.memory_info().rss); elapsed=time.monotonic()-start
        row=dict(phase=phase,completed=done,total=total,elapsed_seconds=elapsed,sampled_peak_rss_bytes=peak,workers=1)
        events.append(row)
        print(f'{phase} | {done}/{total} | {elapsed:.3f}s | RAM peak {peak/(1<<20):.1f} MiB | workers 1',flush=True)
        core.require(elapsed<=60 and peak<=512*(1<<20),'Diagnostic resource ceiling')
    def save(name,value):
        with (destination/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2);f.write('\n')
        core.require(sum(q.stat().st_size for q in destination.iterdir())<=16*(1<<20),'Output ceiling')
    print(f'B6ak | 20 saved cells; all common prefixes and own stopping counts | output {destination}\n'
          'No new H. No resume; preserve a failed directory and inspect its error before any new run.\n'
          'ETA unavailable: short integrity and exact-arithmetic phases; 60s / 512 MiB / 16 MiB limits.',flush=True)
    try:
        event('Source JSON integrity',0,20)
        cells,previous,source_inputs=load_cells(); inputs.update(source_inputs)
        event('Source JSON integrity',20,20)
        report=core.analyse(cells,previous); event('Exact component calculation',len(report['rows']),len(report['rows']))
        count=core.verify(report,cells,previous); event('Separate arithmetic verification',count,count)
        save('decomposition.json',report)
        save('verification.json',dict(status='verified',scalar_fractions_checked=count,source_cells=20,
             rows=len(report['rows']),new_H_trajectories=0,independence='Direct arithmetic; same certified observations'))
        save('events.json',events)
        save('summary.json',dict(status='completed',elapsed_seconds=time.monotonic()-start,sampled_peak_rss_bytes=peak,
             workers=1,new_H_trajectories=0,cells=20,rows=len(report['rows']),verified_fractions=count))
        status='completed'
    except Exception as error:
        save('error.json',dict(status='stopped',error=type(error).__name__,reason=str(error),events=events))
        status='stopped'
        raise
    finally:
        save('manifest.json',dict(schema='b6ak-terminal-excess-run-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=identities(),inputs=inputs,
            artifacts={q.name:sha(q) for q in sorted(destination.iterdir()) if q.is_file()},
            limits=dict(seconds=60,sampled_rss_bytes=512*(1<<20),output_bytes=16*(1<<20)),
            scientific_scope='Retrospective B6aj mass accounting; future terminal values; no causal/predictive claim'))
    print(f'Completed and verified | {count} fractions | {destination / "manifest.json"}\nSTOP: no new controls follow.',flush=True)


if __name__=='__main__':main()
