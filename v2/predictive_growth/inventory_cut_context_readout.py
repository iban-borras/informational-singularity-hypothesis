"""Post-run B6al reconciliation; no H evolution or new control selection."""
from fractions import Fraction
import gc
import hashlib
import json
from pathlib import Path

from . import interiteration_lineages as core
from .historical_bridge_certificate import require


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()
def fraction(value):return Fraction(value['numerator'],value['denominator'])


def partition_check(source,control,windows,assignment,guard=lambda:None):
    """Byte equality of lossless piece encodings is a sufficient exact-word test.

    A byte mismatch is inconclusive, never interpreted as unequal words.
    No concatenation/selection routine from the producer is used here.
    """
    require(sorted(assignment)==list(range(len(windows))),'Partition assignment')
    size=source.summaries[source.root].chars
    require(control.summaries[control.root].chars==size,'Partition length')
    spans=[];cursor=0
    for i,w in enumerate(windows):
        require(cursor<=w['start']<w['stop']<=size,'Partition order')
        if cursor<w['start']:spans.append(('gap',cursor,w['start'],cursor,w['start']))
        origin=windows[assignment[i]]
        spans.append(('window',w['start'],w['stop'],origin['start'],origin['stop']))
        cursor=w['stop']
    if cursor<size:spans.append(('gap',cursor,size,cursor,size))
    evidence=[]
    for kind,a,b,x,y in spans:
        guard()
        left=source.encode(128<<20,source.sub(source.root,x,y))
        right=control.encode(128<<20,control.sub(control.root,a,b))
        require(left==right,'Exact inventory certificate unresolved: piece encodings differ')
        evidence.append(dict(kind=kind,target=[a,b],source=[x,y],encoded_bytes=len(left),
            equal_lossless_bytes=True,sha256=hashlib.sha256(left).hexdigest().upper()))
    require(sum(r['target'][1]-r['target'][0] for r in evidence)==size,'Partition coverage')
    return evidence


def comparison_check(observation,baseline,comparison):
    """Recompute targets directly from pass arrays, without design.compare."""
    n=observation['predecessor_bits'];require(n==baseline['predecessor_bits']>0,'Matched denominator')
    for o in (observation,baseline):
        curve=o['pass_curve'];require(len(curve)==o['passes'],'Pass coverage')
        require([r['pass_number'] for r in curve]==list(range(1,len(curve)+1)),'Pass order')
        require(all(a['output_chars']==b['input_chars'] for a,b in zip(curve,curve[1:])),'Pass chain')
        require(all(r['had_changes'] and r['output_chars']>1 for r in curve[:-1]),'Early stop')
        require(not curve[-1]['had_changes'] or curve[-1]['output_chars']<=1,'Missing stop')
        require((o['terminal_bits'],o['terminal_ones'])==(curve[-1]['output_bits'],curve[-1]['output_ones']),'Terminal target')
        require(o['transformed_bits']==sum(r['output_bits'] for r in curve[:-1]),'Transformed mass')
        require(o['bits']==2*n+3+o['transformed_bits'],'Total mass')
    a,b=observation['pass_curve'][:-1],baseline['pass_curve'][:-1]
    ta,tb=observation['terminal_bits'],baseline['terminal_bits'];delta=ta-tb
    require(comparison['terminal_bit_difference']==delta and fraction(comparison['terminal_rate_difference'])==Fraction(delta,n),'Terminal contrast')
    coverage=[k for k in range(1,27) if k<=min(len(a),len(b))]+['stopped']
    require([r['k'] for r in comparison['rows']]==coverage,'Target coverage')
    require(comparison['missing_prefixes']==[k for k in range(1,27) if k>min(len(a),len(b))],'Missing coverage')
    checked=1
    for row in comparison['rows']:
        k=row['k'];ka,kb=(len(a),len(b)) if k=='stopped' else (k,k)
        require((row['control_included'],row['baseline_included'])==(ka,kb),'Included pass count')
        av=[v['output_bits'] for v in a[:ka]];bv=[v['output_bits'] for v in b[:kb]]
        values=dict(total_difference=Fraction(sum(av)-sum(bv),n),
            terminal_reference_difference=Fraction(ka*ta-kb*tb,n),
            excess_difference=Fraction(sum(v-ta for v in av)-sum(v-tb for v in bv),n))
        for key,value in values.items():
            require(fraction(row[key])==value and row[key]['decimal']==float(value),'Target arithmetic: '+key);checked+=1
    same=comparison['descriptor_equal']
    require(comparison['inventory_terminal_counterexample']==(delta!=0),'D0 terminal claim')
    require(comparison['context_terminal_counterexample']==(same and delta!=0),'D1 terminal claim')
    require(comparison['context_transient_counterexample']==(same and any(
        fraction(r['excess_difference'])!=0 for r in comparison['rows'] if r['k']!='stopped')),'D1 transient claim')
    return checked


def reconcile(root,folder,digest,budget):
    require(sha(folder/'manifest.json')==digest,'Run identity')
    manifest=read(folder/'manifest.json');require(manifest['status']=='completed','Run incomplete')
    for name,value in manifest['artifacts'].items():require(sha(folder/name)==value,'Artifact identity: '+name)
    for name,value in manifest['code'].items():require(sha(root/name)==value,'Code identity: '+name)
    for name,value in manifest['inputs'].items():require(sha(name)==value['sha256'],'Input identity: '+name)
    admission=read(folder/'admission.json');baselines=read(folder/'baseline_observations.json')
    source=read(folder/'source_certificate.json');require(sha(source['path'])==source['sha256'],'Source identity')
    require(source['terminal_state']==0,'Source state')
    require(read(folder/'admission_verified.json')['status']=='both-controls-independently-admitted','Initial replay')
    require(set(admission['accepted'])=={'interior','boundary'},'Control coverage')
    g=core.graph.decode(Path(source['path']).read_bytes(),128<<20);partitions={};contexts={}
    for family in ('interior','boundary'):
        budget.event('Exact partition reconciliation '+family,0)
        cert=read(folder/(family+'_certificate.json'));entry=admission['accepted'][family]
        require(cert['input_sha256']==sha(folder/(family+'_B23.bin')) and cert['source_sha256']==source['sha256'],'Control identity')
        require(cert['state']==0 and cert['assignment']==entry['assignment'],'Control state/assignment')
        h=core.graph.decode((folder/(family+'_B23.bin')).read_bytes(),128<<20)
        require(core.summary(h)==cert['summary']==entry['summary'],'Serialized summary')
        require(all(cert['summary'][k]==source['observation'][k] for k in ('chars','bits','ones','delta')) and cert['summary']['low']>=0,'Source totals')
        partitions[family]=partition_check(g,h,admission['windows'],entry['assignment'],budget.guard)
        contexts[family]={}
        for policy,d in entry['descriptors'].items():
            base=admission['baseline_descriptors'][policy]
            require(d['schedule']==base['schedule'],'Initial schedule changed')
            require((d==base)==(family=='interior'),'Initial context class')
            contexts[family][policy]=dict(contexts=len(d['contexts']),
                changed=[x['point'] for x,y in zip(d['contexts'],base['contexts']) if x!=y],same_schedule=True)
        del h;gc.collect();budget.event('Exact partition reconciliation '+family,len(partitions[family]))
    del g;gc.collect();results=[];checked=0;pass_rows=0
    for family in ('interior','boundary'):
        for policy in ('original','shifted'):
            label=family+'_'+policy;result=read(folder/(label+'_result.json'));o=result['observation'];base=baselines[policy]
            require(result['status']=='verified-observables' and result['control']==family and result['policy']==policy,'Result binding')
            require(o==read(folder/(label+'_producer.json'))==read(folder/(label+'_replay.json')),'Separate full observable replay')
            for engine in ('Graph','Rope'):
                rows=[json.loads(s) for s in (folder/(label+'_'+engine+'_passes.jsonl')).read_text().splitlines()]
                require(rows==o['pass_curve'],'Separate saved pass rows');pass_rows+=len(rows)
            require(result['comparison']['descriptor_equal']==(family=='interior'),'Descriptor claim')
            checked+=comparison_check(o,base,result['comparison'])
            result['first_difference']={key:next((i+1 for i,(x,y) in enumerate(zip(o['pass_curve'],base['pass_curve'])) if x[key]!=y[key]),None)
                for key in ('output_chars','output_bits','output_ones','had_changes')}
            results.append(result)
    require([{k:v for k,v in r.items() if k!='first_difference'} for r in results]==read(folder/'comparisons.json'),'Complete result coverage')
    summary=read(folder/'summary.json')
    require(summary['new_trajectories']==len(results)==4,'Run trajectory count')
    for key in ('inventory_terminal','context_terminal','context_transient'):
        require(summary[key+'_counterexamples']==sum(r['comparison'][key+'_counterexample'] for r in results),'Run claims')
    return dict(status='verified-readout',manifest_sha256=digest,checked_fractions=checked,
        independently_matched_saved_pass_rows=pass_rows,exact_partition_certificates=partitions,contexts=contexts,
        results=results,run_summary=summary,new_H_trajectories=0)
