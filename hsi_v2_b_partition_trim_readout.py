"""Reconcile B6af saved maps and responses without reading historical payloads."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path


CASES=['baseline','no_trim','m_plus_512','m_plus_512_no_trim']
FIELDS=['bits','retained_copy_bits','retained_AND_only_bits','no_retained_image_bits','sensitive_bits',
        'copied_image_count','retained_AND_tokens']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def evaluate(w,groups,text):
    base=w['start'];copies=set();ands=set();sensitive=set();tokens={};types={}
    for r in groups:
        lo,hi=r['input_chars'];q=r['pre_offset']-r['drop']
        assert r['kept_from']==((lo if q>=0 else hi) if r['kind']=='and' else min(hi,lo+max(0,-q)))
        assert r['retained']==(q>=0 if r['kind']=='and' else q+hi-lo>0)
        if not r['retained']:continue
        if r['kind']=='and':
            outside=r['zeros']-w['text'][lo-base:hi-base].count('0');assert outside>=0
            zeros=[p for p in range(lo,hi) if text[p-base]=='0'];n=outside+len(zeros)
            key=r['chunk'],q;assert key not in tokens
            tokens[key]=int(n==0);types[key]='unary_AND' if r['support'][1]-r['support'][0]==1 else 'multi_AND'
            ands.update(range(lo,hi))
            if n==0:sensitive.update(range(lo,hi))
            elif n==1 and outside==0:sensitive.update(zeros)
        else:
            for p in range(r['kept_from'],hi):
                key=r['chunk'],q+p-lo;assert key not in tokens
                tokens[key]=int(text[p-base]);types[key]='copy';copies.add(p);sensitive.add(p)
    signature=''.join('.' if c not in '01' else 'C' if base+i in copies else 'A' if base+i in ands else 'X'
                      for i,c in enumerate(text))
    counts=dict(bits=sum(c in '01' for c in text),retained_copy_bits=len(copies),retained_AND_only_bits=len(ands-copies),
        no_retained_image_bits=signature.count('X'),sensitive_bits=len(sensitive),
        sensitive_offsets=sorted(p-base for p in sensitive),copied_image_count=sum(t=='copy' for t in types.values()),
        retained_AND_tokens=sum(t!='copy' for t in types.values()))
    return counts,tokens,types,signature


def reconcile(run,digest):
    root=Path(__file__).resolve().parent.parent
    assert sha(run/'manifest.json')==digest.upper()
    manifest=json.loads((run/'manifest.json').read_text());assert manifest['status']=='completed'
    for name,h in manifest['artifacts'].items():assert Path(name).name==name and sha(run/name)==h,name
    for name,h in manifest['code'].items():assert sha(root/name)==h,name
    read=lambda name:json.loads((run/name).read_text())
    summary=read('summary.json');design=read('design.json');windows=read('windows.json')
    packs=[json.loads(s) for s in (run/'chunk_maps.jsonl').read_text().splitlines()]
    results=[json.loads(s) for s in (run/'comparisons.jsonl').read_text().splitlines()]
    assert len(windows)==43 and len(results)==172
    indexed={(r['case'],r['window']):r for r in results};assert len(indexed)==172
    groups=defaultdict(list);coverage=defaultdict(set);families=defaultdict(list)
    for pack in packs:
        for check in pack['verification']:
            assert check['status']=='verified';coverage[pack['case'],check['window']].add(pack['chunk']['id'])
        for row in pack['groups']:groups[pack['case'],row['window']].append(row)
    rows=[];types_by_case=defaultdict(Counter);critical=defaultdict(Counter);control_differences=[]
    invariant_bits=0;stable_sensitive=0;ever_sensitive=0
    for w in windows:
        assert len(w['text'])==w['stop']-w['start']==512
        assert hashlib.sha256(w['text'].encode()).hexdigest().upper()==w['sha256']
        baseline=indexed['baseline',w['id']];source_sets=[];signatures=[]
        assert len(w['labels'])==1;family=w['labels'][0].rsplit('-',1)[0]
        for case,m,trim in design['cases']:
            result=indexed[case,w['id']];gs=groups[case,w['id']]
            expected={c['id'] for c in design['schedules'][str(m)] if max(c['start'],w['start'])<min(c['stop'],w['stop'])}
            assert coverage[case,w['id']]==expected
            counts,tokens,types,signature=evaluate(w,gs,w['text'])
            assert result['reference']==counts and result['input_signature']==signature
            signatures.append(signature);source_sets.append(set(counts['sensitive_offsets']))
            for r in gs:
                if r['kind']!='and' or not r['retained']:continue
                lo,hi=r['input_chars'];n=r['support'][1]-r['support'][0]
                if r['zeros']==0:critical[case][n]+=hi-lo
                elif r['zeros']==1:critical[case][n]+=w['text'][lo-w['start']:hi-w['start']].count('0')
            assert len(result['controls'])==len(baseline['controls'])==8
            for c,original in zip(result['controls'],baseline['controls']):
                assert all(c[k]==original[k] for k in ('label','text','sha256','family'))
                assert hashlib.sha256(c['text'].encode()).hexdigest().upper()==c['sha256']
                checks,out,_,_=evaluate(w,gs,c['text'])
                assert all(c[k]==v for k,v in checks.items()) and tokens.keys()==out.keys()
                changed=[k for k in tokens if tokens[k]!=out[k]]
                assert len(changed)==c['changed_output_tokens']
                assert sum(x!=y for x,y in zip(w['text'],c['text']))==c['changed_input_bits']
                types_by_case[case].update(types[k] for k in changed)
                if c['sensitive_offsets']!=counts['sensitive_offsets']:
                    control_differences.append(dict(case=case,window=w['id'],label=c['label'],
                        source=counts['sensitive_bits'],control=c['sensitive_bits']))
            transition=Counter(a+b for a,b in zip(baseline['input_signature'],signature) if a!='.')
            before=set(baseline['reference']['sensitive_offsets']);after=set(counts['sensitive_offsets'])
            contrast=dict(transitions=dict(transition),sensitivity_gained=sorted(after-before),
                sensitivity_lost=sorted(before-after),same_signature=baseline['input_signature']==signature)
            assert result['contrast']==contrast
            row=dict(case=case,window=w['id'],family=family,anchor=w['anchor'],**counts,**contrast)
            rows.append(row);families[case,family].append(row)
        invariant_bits+=sum(len(set(chars))==1 and chars[0]!='.' for chars in zip(*signatures))
        stable_sensitive+=len(set.intersection(*source_sets));ever_sensitive+=len(set.union(*source_sets))
        for first,second in [('baseline','no_trim'),('m_plus_512','m_plus_512_no_trim')]:
            left=indexed[first,w['id']];right=indexed[second,w['id']]
            assert right['reference']['no_retained_image_bits']==0
            for l,r in zip([left['reference']]+left['controls'],[right['reference']]+right['controls']):
                assert set(l['sensitive_offsets'])<=set(r['sensitive_offsets'])
                if 'label' in l:assert l['changed_output_tokens']<=r['changed_output_tokens']
    aggregate={};family_rows=[]
    for case in CASES:
        rs=[r for r in rows if r['case']==case];originals=[r for r in results if r['case']==case]
        transitions=Counter()
        for r in rs:transitions.update(r['transitions'])
        total={k:sum(r[k] for r in rs) for k in FIELDS}
        total.update(windows=len(rs),controls=sum(len(r['controls']) for r in originals),
            controls_changing_output=sum(c['changed_output_tokens']>0 for r in originals for c in r['controls']),
            controls_changing_sensitivity=sum(c['sensitive_offsets']!=r['reference']['sensitive_offsets'] for r in originals for c in r['controls']),
            changed_output_tokens_sum=sum(c['changed_output_tokens'] for r in originals for c in r['controls']))
        assert total==summary['cases'][case]
        assert sum(p['case']==case for p in packs)==summary['verified_chunks_by_case'][case]
        aggregate[case]=dict(total,transitions=dict(transitions),
            gained=sum(len(r['sensitivity_gained']) for r in rs),lost=sum(len(r['sensitivity_lost']) for r in rs),
            windows_same_signature=sum(r['same_signature'] for r in rs))
    for (case,family),rs in families.items():
        family_rows.append(dict(case=case,family=family,windows=len(rs),**{k:sum(r[k] for r in rs) for k in FIELDS}))
    intervals=sorted((w['start'],w['stop']) for w in windows)
    assert all(x[1]<=y[0] for x,y in zip(intervals,intervals[1:]))
    contrasts={}
    for field in FIELDS[1:]:
        a,b,c,d=[aggregate[k][field] for k in CASES]
        contrasts[field]=dict(remove_trim_original=b-a,remove_trim_shifted=d-c,
            shift_with_trim=c-a,shift_without_trim=d-b,interaction=(d-c)-(b-a))
    return dict(status='saved-evidence-reconciled',manifest_sha256=digest.upper(),summary=summary,cases=aggregate,
        families=family_rows,windows=rows,changed_output_token_types={k:dict(v) for k,v in types_by_case.items()},
        source_sensitive_AND_input_bits_by_support_length={k:dict(v) for k,v in critical.items()},
        control_sensitivity_differences=control_differences,factorial_count_contrasts=contrasts,
        bits_with_same_category_all_cases=invariant_bits,bits_sensitive_all_cases=stable_sensitive,
        bits_sensitive_at_least_one_case=ever_sensitive,source_payload_reads=0,sql_queries=0,
        readout_code_sha256=sha(Path(__file__)))


def figure(data,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,ax=plt.subplots(figsize=(11.5,6));left=[0]*4
    labels=['M original · retall original','M original · sense retall','M + 512 · retall original','M + 512 · sense retall']
    for field,label,color in [('retained_copy_bits','Alguna còpia','#256F9B'),('retained_AND_only_bits','Només AND','#E1A438'),
                              ('no_retained_image_bits','Cap imatge','#BDC4CC')]:
        values=[data['cases'][k][field]/21509 for k in CASES]
        ax.barh(labels,values,left=left,label=label,color=color,height=.6)
        for i,(v,l) in enumerate(zip(values,left)):
            if v>.08:ax.text(l+v/2,i,f'{100*v:.1f}%',ha='center',va='center',fontsize=12,
                            color='white' if field=='retained_copy_bits' else '#202830')
        left=[x+y for x,y in zip(left,values)]
    ax.set_xlim(0,1);ax.invert_yaxis();ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_title('B6af · La supervivència depén de la partició i del retall',loc='left',fontsize=15,pad=22)
    ax.set_xlabel('Mateixos 21.509 bits d’entrada en els quatre casos')
    ax.spines[['top','right','left']].set_visible(False);ax.tick_params(axis='y',length=0)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.17),ncol=3,frameon=False)
    fig.text(.025,.035,'B23 · 43 finestres seleccionades als talls originals · Un sol horitzó, tres operadors de control.\nUna contribució a AND no implica sensibilitat individual. El contrast no estima tota la font ni altres particions.',
             fontsize=9,color='#485461')
    fig.subplots_adjust(left=.27,right=.98,top=.85,bottom=.28)
    fig.savefig(folder/'partition_trim_map.png',dpi=200,facecolor='white')
    fig.savefig(folder/'partition_trim_map.svg',facecolor='white');plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True);p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args();assert not a.output_dir.exists();data=reconcile(a.run_dir,a.manifest_sha256)
    a.output_dir.mkdir(parents=True)
    (a.output_dir/'numeric_reconciliation.json').write_text(json.dumps(data,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    figure(data,a.output_dir)
    print(json.dumps({k:data[k] for k in ['status','cases','factorial_count_contrasts','bits_with_same_category_all_cases',
        'bits_sensitive_all_cases','bits_sensitive_at_least_one_case','changed_output_token_types','control_sensitivity_differences']},indent=2))


if __name__=='__main__':main()
