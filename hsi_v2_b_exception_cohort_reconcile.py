"""Read only saved B6ad artifacts; reconcile denominators and whole-leaf coverage."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from v2.predictive_growth.historical_bridge_certificate import require


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def reconcile(run, expected):
    root = Path(__file__).resolve().parent.parent
    require(sha(run/'manifest.json') == expected.upper(),'Run manifest identity')
    m = json.loads((run/'manifest.json').read_text())
    require(m['status'] == 'completed','Not a completed census')
    for name,digest in m['artifacts'].items():
        require(Path(name).name == name and sha(run/name) == digest,'Artifact identity: '+name)
    for name,digest in m['code'].items():
        require(sha(root/name) == digest,'Run code identity: '+name)
    read = lambda name:json.loads((run/name).read_text())
    selection, catalogue, summary, controls = (read(n) for n in ('selection.json','catalogue.json','summary.json','controls.json'))
    rows = [json.loads(line) for line in (run/'responses.jsonl').read_text().splitlines()]
    physical = {p['id']:p for p in catalogue['physical']}
    expected_keys = {(p['id'],ctx,label) for p in physical.values() for ctx,_ in summary['contexts']
        for label in ['ideal',*[r['label'] for r in controls.get(p['id'],[])]]}
    keys = [(r['physical_id'],r['context'],r['comparison']) for r in rows]
    require(len(keys)==len(set(keys)) and set(keys)==expected_keys,'Response coverage')
    historical = [r for r in rows if r['family']=='historical']
    nulls = [r for r in rows if r['family']!='historical']
    require(dict(Counter(r['outcome'] for r in historical)) == summary['historical_response_counts'],'Historical counts')
    require(dict(Counter(r['outcome'] for r in nulls)) == summary['control_response_counts'],'Control counts')
    for r in rows:
        if 'certificate' in r:
            require(r['verification']['status']=='verified' and r['outcome']==r['verification']['outcome'] and
                    r['output_difference_count']==r['verification']['output_difference_count'],'Replay receipt')
        elif r['outcome']=='identity-certified':
            replacement = next(x for x in controls[r['physical_id']] if x['label']==r['comparison'])
            require(replacement['replacement']==physical[r['physical_id']]['actual'],'Identity control')
        else:
            require(r['outcome']=='unresolved','Unknown unverified response')
    class_cores=sum(x['descriptor']['mismatched_cores'] for x in selection['cases'])
    labelled=sum(x['descriptor']['mismatched_cores']*len(x['members']) for x in selection['cases'])
    require(len(catalogue['slots'])+sum(x['count'] for x in catalogue['pending'])==labelled,'Slot coverage')
    by_type=defaultdict(list)
    for p in physical.values():by_type[tuple(p['type'])].append(p)
    type_rows=[]
    for kind,ps in sorted(by_type.items()):
        type_rows.append(dict(type=kind,physical_supports=len(ps),labelled_slots=sum(len(p['labels']) for p in ps),
            distinct_word_pairs=len({(p['actual_sha256'],p['ideal_sha256']) for p in ps}),
            chars=sorted({len(p['actual']) for p in ps}),difference_counts=sorted({len(p['differences']) for p in ps}),
            density_count_gaps=sorted({p['actual'].count('1')-p['ideal'].count('1') for p in ps})))
    # This stronger geometric diagnostic uses saved, separately checked outer blocks.
    # Enumerate ALL chunk intersections with the leaf interior, not only observed D.
    universal=[]
    for r in historical:
        if 'certificate' not in r:continue
        cert=r['certificate']['coverage'];start,stop=cert['core_chars']
        _,inner,overlap=cert['geometry']; intersections=[]
        for bi,block in enumerate(cert['blocks']):
            a,end,j=block['start'],block['process_stop'],0
            while a<end:
                b=min(a+inner,end)
                if max(a,start+1)<min(b,stop-1):
                    intersections.append(dict(block=bi,ordinal=j,start=a,stop=b,
                        contains_leaf=a<=start and stop<=b,margin=min(start-a,b-stop)))
                a=b-overlap if b<end else b;j+=1
        complete=bool(intersections) and cert['blocks'][-1]['process_stop']>=stop
        universal.append(dict(physical_id=r['physical_id'],context=r['context'],
            all_interior_images_contain_leaf=complete and all(x['contains_leaf'] for x in intersections),
            intersections=intersections))
    # Macro-scale nesting/copy edges explain repeated labels; physical cores were deduplicated.
    members=[x for case in selection['cases'] for x in case['members']]
    macro=Counter()
    for i,a in enumerate(members):
        for b in members[i+1:]:
            x,y,u,v=(int(a['start_char']),int(a['stop_char']),int(b['start_char']),int(b['stop_char']))
            if max(x,u)<min(y,v):
                kind='equal' if (x,y)==(u,v) else 'containment' if (x<=u and v<=y) or (u<=x and y<=v) else 'overlap'
                macro[kind]+=1
    context_rows=[]
    for ctx,_ in summary['contexts']:
        context_rows.append(dict(context=ctx,historical=dict(Counter(r['outcome'] for r in historical if r['context']==ctx)),
                                controls=dict(Counter(r['outcome'] for r in nulls if r['context']==ctx))))
    return dict(status='saved-artifacts-reconciled',manifest_sha256=expected.upper(),
        selected_classes=len(selection['cases']),labelled_members=len(members),class_core_slots=class_cores,
        labelled_core_slots=labelled,physical_supports=len(physical),pending=catalogue['pending'],
        distinct_word_pairs=summary['distinct_word_pairs'],types=type_rows,contexts=context_rows,
        historical_responses=dict(Counter(r['outcome'] for r in historical)),
        control_responses=dict(Counter(r['outcome'] for r in nulls)),
        comparison_count=len(rows),certificate_replays=sum('certificate' in r for r in rows),
        physical_support_overlap_edges=catalogue['support_edges'],macro_interval_edges=dict(macro),
        support_label_multiplicity=dict(Counter(len(p['labels']) for p in physical.values())),
        all_interior_image_checks=universal,
        universal_same_AND_geometric_condition_count=sum(r['all_interior_images_contain_leaf'] for r in universal),
        minimum_containing_margin=min((x['margin'] for r in universal for x in r['intersections'] if x['contains_leaf']),default=None),
        historical_partial_chunks=sum(len(r['certificate']['partial_chunks']) for r in historical if 'certificate' in r),
        observed_input_difference_bits=sum(len(p['differences']) for p in physical.values()),
        certificate_io=summary['certificate_io'],active_seconds=summary['active_seconds'],
        sampled_peak_rss_bytes=summary['sampled_peak_rss_bytes'],source_payload_reads=0,sqlite_reads=0,
        scope='Reconciliation of saved evidence, not a new historical H run or independent external audit')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--manifest-sha256',required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();require(not a.output.exists(),'Fresh reconciliation required')
    result=reconcile(a.run_dir,a.manifest_sha256)
    result['reconciliation_code_sha256']=sha(Path(__file__))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ('status','physical_supports','distinct_word_pairs','historical_responses',
        'control_responses','certificate_replays','universal_same_AND_geometric_condition_count','minimum_containing_margin')}))


if __name__=='__main__':main()
