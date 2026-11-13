"""B6am: source-bound two-pass diagnosis of the B6al interior pair."""
import argparse
from datetime import datetime,timezone
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_inventory_cut_context as prior
from v2.predictive_growth import first_divergence as study


ROOT,REPO=prior.ROOT,prior.REPO
BASE=REPO/'results/hsi_v2/first_divergence'
SOURCE=prior.BASE/'B23_two_swaps_20261030'
PACKAGE=prior.BASE/'readout_20261030/package_index.json'
PACKAGE_SHA='CD3E342880562BC222C579ED7360EF24ABA9D65E608F2A15F8A508297F65DD58'
PLAN=ROOT/'docs/prereg/HSI_v2_B6am_First_Divergence_v0.1.md'
AUTH=ROOT/'msgs/20261031T1006_iban_to-ariadna_b6am-first-divergence-go.md'
VALIDATION=BASE/'validation_20261031.json'
CODE=[Path(__file__),Path(study.__file__),REPO/'tests/test_first_divergence.py',*prior.CODE]
LIMITS={k:prior.LIMITS[k] for k in ('seconds','rss_bytes','nodes','payload_bytes','output_bytes','workers')}
LIMITS.update(metadata_input_bytes=16<<20,passes_per_cell=2,factual_cells=4,halo=512,rope_seconds_per_cell=900)
sha,require=prior.sha,prior.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(prior.Budget):
    def read(self,path,expected,binary=False):
        require(path.stat().st_size<=(LIMITS['payload_bytes'] if binary else LIMITS['metadata_input_bytes']),'Input size ceiling')
        raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest().upper()==expected,'Input identity: '+str(path))
        self.inputs[str(path)]=dict(sha256=expected,bytes=len(raw));self.guard()
        return raw if binary else json.loads(raw)

    def event(self,phase,done,heartbeat=False):
        now=time.monotonic()
        if phase!=self.phase:self.phase_start=now
        self.phase,self.done,self.last=phase,done,now;self.peak=max(self.peak,self.process.memory_info().rss)
        dt=now-self.phase_start;rate=done/dt if dt else 0
        self.save('events.jsonl',dict(phase=phase,completed_chunks=done,phase_seconds=dt,elapsed_seconds=now-self.start,
            phase_chunks_per_second=rate,sampled_peak_rss_bytes=self.peak,workers=1,heartbeat=heartbeat),append=True)
        print(f'{phase} | {done} chunks | {rate:.3f} chunks/s | {now-self.start:.1f}s | '
            f'RAM peak {self.peak/(1<<20):.1f} MiB | workers 1 | ETA unavailable: compressed chunk costs vary',flush=True)


def run(b):
    package=b.read(PACKAGE,PACKAGE_SHA)
    for entry in package['entries']:
        path=ROOT/entry['path'];require(path.stat().st_size==entry['bytes'] and sha(path)==entry['sha256'],'B6al package identity: '+entry['path']);b.guard()
    identities={e['path']:e['sha256'] for e in package['entries']}
    def read(p,binary=False):return b.read(p,identities[p.relative_to(ROOT).as_posix()],binary)
    admission=read(SOURCE/'admission.json');cert=read(SOURCE/'source_certificate.json')
    baselines=read(SOURCE/'baseline_observations.json');control_cert=read(SOURCE/'interior_certificate.json')
    require(cert['terminal_state']==control_cert['state']==0 and control_cert['descriptor_equal'],'Input certificates')
    sources={'baseline':read(Path(cert['path']),True),'interior':read(SOURCE/'interior_B23.bin',True)}
    expected={'baseline':baselines,'interior':{p:read(SOURCE/('interior_'+p+'_result.json'))['observation'] for p in prior.GEOMETRIES}}
    marks=[dict(label=f'slot-{i}-{side}',point=admission['windows'][i][side]+1)
        for i in admission['accepted']['interior']['changed_slots'] for side in ('start','stop')]
    b.save('source_binding.json',dict(package_sha256=PACKAGE_SHA,source=cert,control=control_cert,marks=marks))
    results={};counterfactuals={};cell=0
    for policy,geometry in prior.GEOMETRIES.items():
        for subject,payload in sources.items():
            cell+=1;label=subject+'_'+policy;reports={};fixed_reports={}
            for engine in ('Graph','Rope'):
                b.event(f'Cell {cell}/4 {label}: {engine} import',0)
                initial=prior.core.graph.decode(payload,128<<20)
                e,root=study.graph_engine(initial,b.guard) if engine=='Graph' else study.rope_engine(initial,prior.prior.make_rope(b))
                del initial;local_marks=marks;reports[engine]=[]
                for number in (1,2):
                    phase=f'Cell {cell}/4 {label}: {engine} pass {number}/2';b.event(phase,0)
                    previous=root
                    root,report=study.pass_report(e,root,geometry,local_marks,b.guard,lambda n,total:b.event(phase+f' ({total} chunks)',n))
                    study.bound_pass(report,expected[subject][policy]['pass_curve'][number-1])
                    reports[engine].append(report)
                    if subject=='interior' and number==2:
                        dispatch=results['baseline_'+policy][1]['dispatch']
                        if dispatch==report['dispatch']:fixed_reports[engine]=report
                        else:
                            phase=f'Cell {cell}/4 {label}: {engine} fixed baseline dispatch';b.event(phase,0)
                            _,fixed_reports[engine]=study.pass_report(e,previous,geometry,local_marks,b.guard,
                                lambda n,total:b.event(phase+f' ({total} chunks)',n),forced=dispatch)
                    local_marks=study.next_marks(report)
                b.save(label+'_'+engine+'.json',reports[engine])
                if subject=='interior':b.save(label+'_'+engine+'_fixed.json',fixed_reports[engine])
                del e;gc.collect()
            require(reports['Graph']==reports['Rope'],'Separate replay: '+label)
            results[label]=reports['Graph']
            if subject=='interior':
                require(fixed_reports['Graph']==fixed_reports['Rope'],'Fixed-dispatch replay')
                counterfactuals[policy]=fixed_reports['Graph']
            b.event(f'Completed cell {cell}/4 {label}',len(results[label][0]['chunks'])+len(results[label][1]['chunks']))
    contrasts={p:study.contrast(results['baseline_'+p],results['interior_'+p],counterfactuals[p]) for p in prior.GEOMETRIES}
    b.save('contrasts.json',contrasts)
    return dict(status='completed',factual_cells=4,factual_passes=8,separately_replayed=True,
        fixed_dispatch_additional_passes=sum(not c['fixed_dispatch_is_factual_alias'] for c in contrasts.values()),
        fixed_dispatch_aliases=sum(c['fixed_dispatch_is_factual_alias'] for c in contrasts.values()),
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',required=True,type=Path)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',action='store_true',required=True)
    a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New run directory required')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Contract/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validation binding')
    for name,digest in v['evidence'].items():require(sha(ROOT/name)==digest,'Test evidence identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6am | two sources x two policies x two factual passes; Graph + Rope\nOutput: {folder}\n'
        'Workers 1 | 1800s | 4 GiB RAM | 128 MiB outputs | no resume or automatic retry\n'
        'Phase logs persist; interruption loses current computation. No whole B24 output.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION):b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        summary=run(b);status=summary['status'];b.save('summary.json',summary)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase));raise
    finally:
        b.save('manifest.json',dict(schema='b6am-first-divergence-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,geometries=prior.GEOMETRIES,
            artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'Completed: 4/4 cells verified. Manifest: {folder / "manifest.json"}\nSTOP: readout only; no next study automatic.',flush=True)


if __name__=='__main__':main()
