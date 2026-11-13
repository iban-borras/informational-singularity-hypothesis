"""B6aq: fixed B6ap factorials with certified overlap-image trim adjustment."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_partition_crossover as previous
from v2.predictive_growth import certified_trim as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/certified_trim'
SOURCE=previous.BASE/'B23_four_controls_20261031'
PACKAGE=previous.BASE/'readout_20261031/package_index.json'
PACKAGE_SHA='6F9539B1B7D229F4E3B928DA01BC0839CE312740FDF6C0776E76824D92CA39F3'
PLAN=ROOT/'docs/prereg/HSI_v2_B6aq_Certified_Trim_Contrast_v0.1.md'
AUTH=ROOT/'msgs/20261031T1602_iban_to-ariadna_b6aq-trim-contrast-go.md'
VALIDATION=BASE/'validation_20261031.json'
CODE=[Path(__file__),Path(study.__file__),REPO/'tests/test_certified_trim.py',*previous.CODE]
GEOMETRIES=previous.GEOMETRIES
LIMITS=dict(previous.LIMITS,image_chars=10000,unique_adjusted_H2_cells=22)
sha,require,Budget=previous.sha,previous.require,previous.Budget
trace=study.trace


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def run(b):
    package=b.read(PACKAGE,PACKAGE_SHA);ids={e['path']:e['sha256'] for e in package['entries']}
    for row in package['entries']:
        p=ROOT/row['path'];require(p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],'Prior package identity: '+row['path']);b.guard()
    def read(p,binary=False):return b.read(p,ids[p.relative_to(ROOT).as_posix()],binary)
    distance=previous.previous;old_binding=read(SOURCE/'source_binding.json');old_rows=read(SOURCE/'factorials.json')
    cert=read(previous.SOURCE/'source_certificate.json');payload=read(Path(cert['source']['path']),True)
    require(cert['source']['terminal_state']==0,'Source state 0')
    initial=read(distance.previous.SOURCE_AL/'admission.json');g=trace.core.graph.decode(payload,128<<20)
    admission=distance.study.admit(g,GEOMETRIES,initial['baseline_descriptors'],read(distance.OLD_BASE/'B23_four_families_20261031/admission.json'),
        read(previous.SOURCE/'fixed_proposal.json'),b.guard,lambda p,n:b.event(p,n))
    require(admission==read(previous.SOURCE/'admission.json'),'Full saved source admission')
    inputs={'baseline':payload}
    for item in admission['accepted']:
        if item['label'] in study.CONTROLS:inputs[item['label']]=g.encode(128<<20,item['root'])
    for c,raw in inputs.items():require(distance.study.prior.digest(raw)==old_binding['payload_sha256'][c],'Exact B6ap source payload')
    del g;gc.collect()
    profiles={(c,p):read(previous.SOURCE/f'{c}_{p}_profile.json') for c in inputs for p in GEOMETRIES}
    require(all(profiles[c,p]['first']['output']==profiles['baseline',p]['first']['output'] for c in study.CONTROLS for p in GEOMETRIES),'Fixed equal-count cohort')
    b.save('source_binding.json',dict(prior_package_sha256=PACKAGE_SHA,payload_sha256=old_binding['payload_sha256'],controls=list(study.CONTROLS),
        old_factorials_sha256=sha(SOURCE/'factorials.json'),operator='certified-unions-only trim; unchanged reduction, input and schedules'))
    cells={};unique=0
    for policy in GEOMETRIES:
        selected=[r for r in old_rows if r['policy']==policy]
        require([r['control'] for r in selected]==list(study.CONTROLS),'Fixed control order')
        for engine in ('Graph','Rope'):
            cache={}
            def calculate(e,root,name):
                nonlocal unique
                if name in cache:return cache[name]
                old=read(SOURCE/name);total=len(old['chunks']);phase=name[:-5]+f' certified trim chunks / {total}';b.event(phase,0)
                def notify(n,total):
                    if time.monotonic()-b.last>15 or n==total:b.event(phase,n)
                result=study.contrast(e,root,old,b.guard,notify);result['historical_report_sha256']=sha(SOURCE/name)
                b.save(name,result);cache[name]=result
                if engine=='Graph':unique+=1
                return result
            be,br=previous.prepare(b,payload,policy,engine,'baseline_'+policy,profiles['baseline',policy])
            baseline_name=selected[0]['files'][engine]['00'];base=calculate(be,br,baseline_name)
            for index,oldrow in enumerate(selected,1):
                c=oldrow['control'];label=oldrow['label'];names=oldrow['files'][engine]
                b.event(f'{policy} {engine} control {index}/4 {c}',0)
                ce,cr=previous.prepare(b,inputs[c],policy,engine,label,profiles[c,policy])
                reports={'00':base,'11':calculate(ce,cr,names['11'])}
                reports['01']=calculate(be,br,names['01']);reports['10']=calculate(ce,cr,names['10'])
                result=study.factorial(reports)
                for effect,v in result['effects'].items():
                    require(v['historical_output']=={k:oldrow['effects'][effect][k]['T'] for k in trace.FIELDS},'B6ap effect binding')
                coverage={k:{field:r[field] for field in ('eligible_unions','historically_trimmed_unions','complete_trim_coverage','failure_counts','restored')} for k,r in reports.items()}
                if engine=='Graph':cells[label]=dict(control=c,policy=policy,files={engine:names},coverage=coverage,**result)
                else:
                    require({k:cells[label][k] for k in result}==result and cells[label]['coverage']==coverage,'Factorial/certificate replay')
                    for key,name in names.items():require(json.loads((b.folder/cells[label]['files']['Graph'][key]).read_text())==cache[name],'Complete Graph/Rope trim report')
                    cells[label]['files'][engine]=names
                del ce;gc.collect();b.event(f'Completed {policy} {engine} controls / 4',index)
            del be;gc.collect()
    rows=[dict(label=label,**r) for label,r in sorted(cells.items())];scores=study.score(rows)
    b.save('factorials.json',rows);b.save('scores.json',scores);require(unique==22,'Unique adjusted cells')
    return dict(status='completed',factorials=8,unique_adjusted_cells=unique,aliases=4,all_Graph_Rope_reports_equal=True,new_fits=0,
        gates=scores,elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args();folder=a.run_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validation binding')
    for name,d in v['evidence'].items():require(sha(ROOT/name)==d,'Test evidence identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6aq | fixed B6ap inputs/schedules | 22 adjusted H2 cells + 4 aliases, Graph/Rope\nOutput: {folder}\n'
        'One worker | 3600 s | 4 GiB RAM | 128 MiB output | no resume/automatic retry.\n'
        'Only certified duplicate images change the trim. Interruption preserves incomplete evidence. ETA unavailable: compressed costs vary.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));raise
    finally:b.save('manifest.json',dict(schema='b6aq-certified-trim-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,
        python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,geometries=GEOMETRIES,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: readout only; no next study automatic.',flush=True)


if __name__=='__main__':main()
