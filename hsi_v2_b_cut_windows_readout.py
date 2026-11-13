"""B6ae saved-evidence reconciliation and descriptive figure; no historical readers."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def reconcile(run,digest):
    root=Path(__file__).resolve().parent.parent
    assert sha(run/'manifest.json')==digest.upper()
    m=json.loads((run/'manifest.json').read_text());assert m['status']=='completed'
    for name,h in m['artifacts'].items():assert Path(name).name==name and sha(run/name)==h,name
    for name,h in m['code'].items():assert sha(root/name)==h,name
    read=lambda name:json.loads((run/name).read_text())
    selection=read('selection.json');windows={w['id']:w for w in read('windows.json')};summary=read('summary.json')
    packs=[json.loads(l) for l in (run/'chunk_maps.jsonl').read_text().splitlines()]
    results=[json.loads(l) for l in (run/'comparisons.jsonl').read_text().splitlines()]
    assert len(windows)==len(results)==43 and len({r['window'] for r in results})==43
    grouped=defaultdict(list);coverage=defaultdict(set)
    for pack in packs:
        for check in pack['verification']:
            assert check['status']=='verified';coverage[check['window']].add(pack['chunk']['id'])
        for g in pack['groups']:grouped[g['window']].append(g)
    family=defaultdict(list);changes=Counter();critical_AND=Counter();joint_thresholds=Counter();window_rows=[]
    sensitivity_changes=[];and_changes=[];joint_fixed=0;controls=0
    for result in results:
        w=windows[result['window']];a=w['start'];text=w['text'];groups=grouped[w['id']]
        assert coverage[w['id']]==set(w['chunk_ids'])
        assert len(text)==w['stop']-a==512 and hashlib.sha256(text.encode()).hexdigest().upper()==w['sha256']
        kind=w['labels'][0].rsplit('-',1)[0];assert len(w['labels'])==1
        refs=[]
        def evaluate(changed):
            tokens={};copies=set();ands=set();sensitive=set();types={}
            for g in groups:
                if not g['retained']:continue
                lo,hi=g['input_chars'];offset=g['pre_offset']-g['drop'];key=(g['chunk'],offset)
                if g['kind']=='and':
                    external=g['zeros']-text[lo-a:hi-a].count('0')
                    zeros=[p for p in range(lo,hi) if changed[p-a]=='0'];total=external+len(zeros)
                    tokens[key]=int(total==0);types[key]='unary_AND' if g['support'][1]-g['support'][0]==1 else 'multi_AND'
                    ands.update(range(lo,hi))
                    if total==0:sensitive.update(range(lo,hi))
                    elif total==1 and external==0:sensitive.update(zeros)
                else:
                    for p in range(g['kept_from'],hi):
                        k=(g['chunk'],offset+p-lo);tokens[k]=int(changed[p-a]);types[k]='copy';copies.add(p);sensitive.add(p)
            bits=sum(c in '01' for c in changed)
            return dict(bits=bits,retained_copy_bits=len(copies),retained_AND_only_bits=len(ands-copies),
                no_retained_image_bits=bits-len(copies|ands),sensitive_bits=len(sensitive),sensitive_offsets=sorted(p-a for p in sensitive)),tokens,types
        baseline,tokens,types=evaluate(text)
        assert all(result['reference'][k]==v for k,v in baseline.items())
        for g in groups:
            if g['kind']!='and' or not g['retained']:continue
            lo,hi=g['input_chars'];n=g['support'][1]-g['support'][0]
            if g['zeros']==0:critical_AND[n]+=hi-lo
            elif g['zeros']==1:critical_AND[n]+=text[lo-a:hi-a].count('0')
            # Post-run derived minimum flips, with outside-window bits held fixed.
            if n>1:
                external=g['zeros']-text[lo-a:hi-a].count('0')
                if external:joint_fixed+=1
                else:joint_thresholds[max(1,g['zeros'])]+=1
        for c in result['controls']:
            controls+=1;counts,out,_=evaluate(c['text'])
            assert all(c[k]==v for k,v in counts.items())
            assert out.keys()==tokens.keys()
            changed=[k for k in out if out[k]!=tokens[k]]
            assert len(changed)==c['changed_output_tokens'] and sum(x!=y for x,y in zip(text,c['text']))==c['changed_input_bits']
            changes.update(types[k] for k in changed)
            if any(types[k]!='copy' for k in changed):and_changes.append(dict(window=w['id'],control=c['label'],kinds=dict(Counter(types[k] for k in changed))))
            if counts['sensitive_bits']!=baseline['sensitive_bits']:
                sensitivity_changes.append(dict(window=w['id'],anchor=w['anchor'],control=c['label'],
                    actual=baseline['sensitive_bits'],replacement=counts['sensitive_bits']))
            refs.append(counts['sensitive_bits'])
        row=dict(window=w['id'],anchor=w['anchor'],family=kind,**baseline,
                 control_sensitive_min=min(refs),control_sensitive_max=max(refs),
                 identity_controls=sum(c['changed_input_bits']==0 for c in result['controls']))
        family[kind].append(row);window_rows.append(row)
    fields=['bits','retained_copy_bits','retained_AND_only_bits','no_retained_image_bits','sensitive_bits']
    family_rows=[dict(family=k,windows=len(v),**{f:sum(r[f] for r in v) for f in fields}) for k,v in family.items()]
    assert sum(r['bits'] for r in window_rows)==summary['selected_bits']
    for f in fields[1:]:assert sum(r[f] for r in window_rows)==summary[f]
    intervals=sorted((w['start'],w['stop']) for w in windows.values())
    assert all(x[1]<=y[0] for x,y in zip(intervals,intervals[1:]))
    assert controls==summary['controls']==344 and len(packs)==summary['verified_chunks']==54
    assert len(sensitivity_changes)==summary['controls_changing_sensitivity']
    return dict(status='saved-evidence-reconciled',manifest_sha256=digest.upper(),summary=summary,
        families=family_rows,windows=window_rows,distinct_window_words=len({w['sha256'] for w in windows.values()}),
        changed_output_token_types=dict(changes),source_sensitive_AND_input_bits_by_support_length=dict(critical_AND),
        controls_changing_sensitivity=sensitivity_changes,controls_changing_AND_tokens=and_changes,
        derived_joint_flip_thresholds_for_retained_multi_AND_images=dict(joint_thresholds),
        retained_multi_AND_images_fixed_by_external_zero=joint_fixed,
        source_payload_reads=0,sql_queries=0,readout_code_sha256=sha(Path(__file__)),
        scope='43 fixed dependent windows; joint-flip thresholds are a post-run deduction, not additional interventions')


def figure(data,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    rows={r['family']:r for r in data['families']};keys=['inner-start','inner-stop','outer']
    labels=['Inici de fragment interior\n16 finestres','Final de fragment interior\n16 finestres','Frontera entre blocs\n11 finestres']
    fig,ax=plt.subplots(figsize=(11.5,5.5));left=[0]*3
    for field,label,color in [('retained_copy_bits','Alguna còpia retinguda','#256F9B'),
                               ('retained_AND_only_bits','Només contribució a AND','#E1A438'),
                               ('no_retained_image_bits','Cap imatge retinguda','#BDC4CC')]:
        values=[rows[k][field]/rows[k]['bits'] for k in keys]
        ax.barh(labels,values,left=left,label=label,color=color,height=.57)
        for i,(v,l) in enumerate(zip(values,left)):
            if v>.08:ax.text(l+v/2,i,f'{100*v:.1f}%',ha='center',va='center',fontsize=12,color='white' if field=='retained_copy_bits' else '#202830')
        left=[x+y for x,y in zip(left,values)]
    ax.set_xlim(0,1);ax.xaxis.set_major_formatter(PercentFormatter(1));ax.invert_yaxis()
    ax.set_xlabel('Fracció dels bits seleccionats en cada família de finestres')
    ax.set_title('B6ae · Què conserva H al voltant dels talls?',loc='left',fontsize=17,pad=23)
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.19),ncol=3,frameon=False,fontsize=9)
    fig.text(.02,.025,'B23 · 43 finestres de 512 caràcters · 21.509 bits · Una H amb els talls originals.\nContribuir a un AND no implica sensibilitat individual. Les finestres no són rèpliques independents.',fontsize=9,color='#485461')
    fig.subplots_adjust(left=.25,right=.97,top=.84,bottom=.29)
    fig.savefig(folder/'survival_map.png',dpi=200,facecolor='white');fig.savefig(folder/'survival_map.svg',facecolor='white');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();assert not a.output_dir.exists();data=reconcile(a.run_dir,a.manifest_sha256)
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'numeric_reconciliation.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    figure(data,a.output_dir)
    print(json.dumps({k:data[k] for k in ['status','families','changed_output_token_types','source_sensitive_AND_input_bits_by_support_length',
        'controls_changing_sensitivity','derived_joint_flip_thresholds_for_retained_multi_AND_images','retained_multi_AND_images_fixed_by_external_zero']}))


if __name__=='__main__':main()
