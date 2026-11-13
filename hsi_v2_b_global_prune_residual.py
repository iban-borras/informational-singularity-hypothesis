"""B6as: retrospective global-P/residual readout using saved metadata only."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time
import psutil
from v2.predictive_growth import global_prune_residual as study
from v2.predictive_growth import trim_ancestry_readout as prior
from v2.predictive_growth.first_divergence_readout import read,sha,require

REPO=Path(__file__).resolve().parent;ROOT=REPO.parent
BASE=REPO/'results/hsi_v2/global_prune_residual'
AR=REPO/'results/hsi_v2/trim_ancestry/B23_fixed_inputs_schedules_20261031'
AP=REPO/'results/hsi_v2/partition_crossover/B23_four_controls_20261031'
AQ=REPO/'results/hsi_v2/certified_trim/B23_fixed_inputs_schedules_20261031'
AO=REPO/'results/hsi_v2/fixed_predictor_distance/B23_two_distance_families_20261031'
PACKAGE=AR.parent/'readout_20261031/package_index.json'
PACKAGE_SHA='81546015814796CF1E9E8A6681FB2D87B220140A9C3F768A6B1611BA1BBABB0D'
PLAN=ROOT/'docs/prereg/HSI_v2_B6as_Global_Prune_Residual_v0.1.md'
AUTH=ROOT/'msgs/20261031T1904_iban_to-ariadna_b6as-global-prune-residual-go.md'
VALIDATION=BASE/'validation_20261031.json'
CODE=[Path(__file__),Path(study.__file__),Path(prior.__file__),REPO/'v2/predictive_growth/certified_trim_readout.py',
    REPO/'v2/predictive_growth/first_divergence_readout.py',REPO/'tests/test_global_prune_residual.py']
LIMITS=dict(seconds=120,rss_bytes=1<<30,output_bytes=128<<20,workers=1)


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def figure(folder,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(11,9));labels=[r['label'].replace('_original',' O').replace('_shifted',' S') for r in rows]
    for ax,name,title in [(axes[0],'factual','Contrast factual: component global i diferència de fragmentació'),(axes[1],'input_on_reference_plan','Canvi d’entrada amb el pla D0 fix')]:
        for off,part,color,label in [(-.25,'A','#777777','A: després de restituir exterior'),(0,'G','#367f9a','G: reducció global'),(.25,'F','#c5893e','F: A − G')]:
            ax.bar([i+off for i in range(len(rows))],[r['effects'][name][part]['bits'] for r in rows],width=.24,color=color,label=label)
        ax.set_title(title);ax.set_xticks(range(len(rows)),labels);ax.set_ylabel('Diferència de bits');ax.axhline(0,color='#444',linewidth=.7);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.5,.935),ncol=3,fontsize=9)
    fig.suptitle('B6as · Mateixos recomptes d’entrada, resposta global i residu',fontsize=15)
    fig.text(.5,.025,'Lectura retrospectiva de dades guardades. G conserva la història H1; F no és informació emergent.',ha='center',fontsize=9)
    fig.subplots_adjust(left=.1,right=.98,bottom=.1,top=.85,hspace=.38)
    for suffix in ('png','svg'):fig.savefig(folder/('global_prune_residual.'+suffix),dpi=160)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',required=True,type=Path);p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);p.add_argument('--execute',required=True,action='store_true')
    a=p.parse_args();folder=a.output_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New output folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=read(VALIDATION);require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code binding')
    for name,d in v['evidence'].items():require(sha(ROOT/name)==d,'Test evidence')
    folder.mkdir(parents=True);start=time.monotonic();process=psutil.Process();peak=0;inputs={};status='stopped-invalid'
    def guard():
        nonlocal peak
        peak=max(peak,process.memory_info().rss)
        require(time.monotonic()-start<=LIMITS['seconds'] and peak<=LIMITS['rss_bytes'],'Time/RSS budget')
        require(sum(p.stat().st_size for p in folder.iterdir() if p.is_file())<=LIMITS['output_bytes'],'Output budget')
    def save(name,obj):
        with (folder/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=2);f.write('\n')
    def event(phase,done,total):
        guard();e=dict(phase=phase,completed=done,total=total,elapsed_seconds=time.monotonic()-start,sampled_peak_rss_bytes=peak,workers=1)
        with (folder/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(e)+'\n')
        print(f'{phase}: {done}/{total} records | {e["elapsed_seconds"]:.2f}s | peak {peak/(1<<20):.1f} MiB | workers 1 | ETA unavailable: short metadata phases',flush=True)
    print(f'B6as | saved counts only | 8 factorials / 22 unique cells\nOutput: {folder}\nNo H/P execution or source decoding | 120 s / 1 GiB | no resume or automatic retry.',flush=True)
    try:
        require(sha(PACKAGE)==PACKAGE_SHA,'Prior package');package=read(PACKAGE);ids={e['path']:e['sha256'] for e in package['entries']}
        event('Prior integrity',0,len(ids))
        for i,e in enumerate(package['entries'],1):
            q=ROOT/e['path'];require(q.stat().st_size==e['bytes'] and sha(q)==e['sha256'],'Prior identity: '+e['path']);guard()
            if i%100==0 or i==len(ids):event('Prior integrity',i,len(ids))
        for q in (PACKAGE,PLAN,AUTH,VALIDATION):inputs[q.relative_to(ROOT).as_posix()]=sha(q)
        def load(q):
            require(q.stat().st_size<=16<<20 and sha(q)==ids[q.relative_to(ROOT).as_posix()],'Bound metadata')
            inputs[q.relative_to(ROOT).as_posix()]=sha(q);return read(q)
        event('Reconcile saved B6ar certificates',0,8)
        checked=prior.reconcile(ROOT,AR,ids[(AR/'manifest.json').relative_to(ROOT).as_posix()],AP,AQ,AO);guard()
        event('Reconcile saved B6ar certificates',8,8)
        old_rows=load(AP/'factorials.json');ar_rows=load(AR/'factorials.json');ar_by={r['label']:r for r in ar_rows}
        history={};ancestry={};rows=[]
        for index,row in enumerate(old_rows,1):
            ar=ar_by[row['label']];require(row['files']==ar['files'],'Prior alias binding');cells={}
            for key,name in row['files']['Graph'].items():
                if name not in history:
                    history[name]=load(AP/name);ancestry[name]=load(AR/name)
                    require(history[name]==load(AP/row['files']['Rope'][key]) and ancestry[name]==load(AR/row['files']['Rope'][key]),'Saved Graph/Rope equality')
                cells[key]=study.cell(history[name],ancestry[name])
            for x,y in (('00','10'),('01','11')):require(history[row['files']['Graph'][x]]['dispatch']==history[row['files']['Graph'][y]]['dispatch'],'Fixed plan')
            rows.append(dict(label=row['label'],control=row['control'],policy=row['policy'],files=row['files'],**study.factorial(cells,row,ar)))
            event('Global/residual factorials',index,8)
        require(len(history)==22,'Unique cells')
        result=dict(status='completed',rows=rows,summary=study.summary(rows),unique_cells=len(history),new_H_passes=0,new_P_passes=0,new_fits=0,
            prior_integer_checks=checked['integer_equalities_checked'])
        save('analysis.json',result);verification=study.verify(read(folder/'analysis.json'),old_rows,ar_rows,history,ancestry)
        save('verification.json',dict(status='verified',new_integer_checks=verification,prior_integer_checks=checked['integer_equalities_checked'],factorials=8,unique_cells=22,new_evolution=0))
        figure(folder,rows);event('Readout verified',8,8);status='completed'
        save('summary.json',dict(status=status,elapsed_seconds=time.monotonic()-start,sampled_peak_rss_bytes=peak,workers=1,new_integer_checks=verification,new_H_passes=0,new_P_passes=0,new_fits=0))
    except Exception as error:save('error.json',dict(type=type(error).__name__,reason=str(error)));raise
    finally:save('manifest.json',dict(schema='b6as-saved-global-prune-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
        code=code(),inputs=inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: scientific readout only; no next experiment.',flush=True)


if __name__=='__main__':main()
