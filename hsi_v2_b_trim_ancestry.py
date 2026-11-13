"""B6ar: certify immediate ancestry of historical trims on fixed B6ap cells."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_certified_trim as previous
from v2.predictive_growth import trim_ancestry as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/trim_ancestry'
SOURCE=previous.BASE/'B23_fixed_inputs_schedules_20261031'
HISTORY=previous.SOURCE
PACKAGE=previous.BASE/'readout_20261031/package_index.json'
PACKAGE_SHA='FC6B7F430DBC2D9B23983BE75D01B7F19129055A4EF0600131D48B1A1FA2FD84'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ar_Trim_Ancestry_v0.1.md'
AUTH=ROOT/'msgs/20261031T1824_iban_to-ariadna_b6ar-trim-ancestry-go.md'
VALIDATION=BASE/'validation_20261031.json'
CODE=[Path(__file__),Path(study.__file__),REPO/'tests/test_trim_ancestry.py',*previous.CODE]
GEOMETRIES=previous.GEOMETRIES
LIMITS=dict(previous.LIMITS,ancestry_cells=22)
sha,require,Budget=previous.sha,previous.require,previous.Budget
trace=study.trace


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def run(b):
    package=b.read(PACKAGE,PACKAGE_SHA);ids={e['path']:e['sha256'] for e in package['entries']}
    for row in package['entries']:
        p=ROOT/row['path'];require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Prior package identity: '+row['path']);b.guard()
    def read(p,binary=False):return b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)
    ap=previous.previous;distance=ap.previous
    binding=read(HISTORY/'source_binding.json');old_rows=read(HISTORY/'factorials.json')
    cert=read(ap.SOURCE/'source_certificate.json');payload=read(Path(cert['source']['path']),True)
    require(cert['source']['terminal_state']==0,'Source state 0')
    initial=read(distance.previous.SOURCE_AL/'admission.json');g=trace.core.graph.decode(payload,128<<20)
    admission=distance.study.admit(g,GEOMETRIES,initial['baseline_descriptors'],read(distance.OLD_BASE/'B23_four_families_20261031/admission.json'),
        read(ap.SOURCE/'fixed_proposal.json'),b.guard,lambda p,n:b.event(p,n))
    require(admission==read(ap.SOURCE/'admission.json'),'Exact prior source admission')
    inputs={'baseline':payload}
    for item in admission['accepted']:
        if item['label'] in study.CONTROLS:inputs[item['label']]=g.encode(128<<20,item['root'])
    for c,raw in inputs.items():require(distance.study.prior.digest(raw)==binding['payload_sha256'][c],'Exact source payload')
    del g;gc.collect()
    profiles={(c,p):read(ap.SOURCE/f'{c}_{p}_profile.json') for c in inputs for p in GEOMETRIES}
    require(all(profiles[c,p]['first']['output']==profiles['baseline',p]['first']['output'] for c in study.CONTROLS for p in GEOMETRIES),'Equal-count cohort')
    b.save('source_binding.json',dict(prior_package_sha256=PACKAGE_SHA,payload_sha256=binding['payload_sha256'],controls=list(study.CONTROLS),
        old_factorials_sha256=sha(HISTORY/'factorials.json'),ancestry='H2 input character intervals, one simultaneous P pass',operator='Unchanged historical H; count-only restoration diagnostic'))
    cells={};unique=0
    for policy in GEOMETRIES:
        selected=[r for r in old_rows if r['policy']==policy]
        require([r['control'] for r in selected]==list(study.CONTROLS),'Fixed control order')
        for engine in ('Graph','Rope'):
            cache={}
            def calculate(e,root,name):
                nonlocal unique
                if name in cache:return cache[name]
                old=read(HISTORY/name);aq=read(SOURCE/name);total=len(old['chunks']);phase=name[:-5]+f' ancestry chunks / {total}';b.event(phase,0)
                def notify(n,total):
                    if time.monotonic()-b.last>15 or n==total:b.event(phase,n)
                result=study.census(e,root,old,aq,b.guard,notify)
                result.update(historical_report_sha256=sha(HISTORY/name),b6aq_report_sha256=sha(SOURCE/name))
                b.save(name,result);cache[name]=result
                if engine=='Graph':unique+=1
                return result
            be,br=ap.prepare(b,payload,policy,engine,'baseline_'+policy,profiles['baseline',policy])
            base=calculate(be,br,selected[0]['files'][engine]['00'])
            for index,oldrow in enumerate(selected,1):
                c=oldrow['control'];label=oldrow['label'];names=oldrow['files'][engine]
                b.event(f'{policy} {engine} control {index}/4 {c}',0)
                ce,cr=ap.prepare(b,inputs[c],policy,engine,label,profiles[c,policy])
                reports={'00':base,'11':calculate(ce,cr,names['11'])}
                reports['01']=calculate(be,br,names['01']);reports['10']=calculate(ce,cr,names['10'])
                result=study.factorial(reports)
                for effect,v in result['effects'].items():require(v['historical_output']=={k:oldrow['effects'][effect][k]['T'] for k in trace.FIELDS},'Historical effect binding')
                if engine=='Graph':cells[label]=dict(control=c,policy=policy,files={engine:names},**result)
                else:
                    require({k:cells[label][k] for k in result}==result,'Factorial ancestry replay')
                    for key,name in names.items():require(json.loads((b.folder/cells[label]['files']['Graph'][key]).read_text())==cache[name],'Complete Graph/Rope ancestry replay')
                    cells[label]['files'][engine]=names
                del ce;gc.collect();b.event(f'Completed {policy} {engine} controls / 4',index)
            del be;gc.collect()
    rows=[dict(label=label,**r) for label,r in sorted(cells.items())];scores=study.score(rows)
    b.save('factorials.json',rows);b.save('scores.json',scores);require(unique==22,'Unique census cells')
    return dict(status='completed',factorials=8,unique_ancestry_cells=unique,aliases=4,all_Graph_Rope_reports_equal=True,
        new_fits=0,new_operator_trajectories=0,gates=scores,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args();folder=a.run_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validation binding')
    for name,d in v['evidence'].items():require(sha(ROOT/name)==d,'Test evidence identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6ar | same inputs/plans | 22 ancestry cells + 4 aliases, Graph/Rope\nOutput: {folder}\n'
        'One worker | 3600 s | 4 GiB RAM | 128 MiB output | no resume/automatic retry.\n'
        'Overlap / outside / mixed ancestry. Historical H unchanged.\n'
        'Interruption preserves incomplete evidence. ETA unavailable: compressed costs vary.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));raise
    finally:b.save('manifest.json',dict(schema='b6ar-trim-ancestry-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,geometries=GEOMETRIES,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: readout only; no next study automatic.',flush=True)


if __name__=='__main__':main()
