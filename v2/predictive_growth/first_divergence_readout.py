"""Independent integer accounting of saved B6am reports, without H execution."""
import hashlib
import json
from pathlib import Path


FIELDS=('chars','bits','ones')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()
def require(value,message):
    if not value:raise ValueError(message)


def verify_report(r):
    rows=r['chunks'];offset=0;checked=0
    require(len(rows)==len(r['dispatch']['inner']),'Chunk coverage')
    for i,(row,schedule) in enumerate(zip(rows,r['dispatch']['inner'])):
        require(row['id']==i and row['input_chars']+[row['nonfirst']]==schedule,'Chunk coordinates')
        drop=r['dispatch']['geometry'][2] if row['nonfirst'] and row['pruned']['chars']>r['dispatch']['geometry'][2] else 0
        require(row['removed']['chars']==drop,'Original trim rule')
        for part in ('input','pruned','removed','retained'):
            c=row[part];require(all(type(c[k]) is int for k in FIELDS) and 0<=c['ones']<=c['bits']<=c['chars'],'Count domain')
        for k in FIELDS:
            require(row['pruned'][k]-row['removed'][k]==row['retained'][k],'Per-chunk conservation');checked+=1
        require(row['output_chars']==[offset,offset+row['retained']['chars']],'Output coverage')
        offset=row['output_chars'][1]
    for k in FIELDS:
        pre=sum(x['pruned'][k] for x in rows);removed=sum(x['removed'][k] for x in rows)
        require(pre==r['pretrim'][k] and removed==r['removed'][k],'Component sum')
        require(pre-r['whole_prune'][k]==r['partition_contribution'][k],'Partition contribution')
        require(pre-removed==r['output'][k],'Whole output conservation');checked+=3
    for image in r['landmarks']:
        row=rows[image['chunk']];require(image['drop']==row['removed']['chars'],'Landmark trim')
        q=image['pruned_offset'];require(image['retained']==(q>=image['drop']),'Landmark retention')
        if image['retained']:
            target=row['output_chars'][0]+q-image['drop'];width=int(image['kind']=='AND-token')
            require(image['output_chars']==[target,target+width] and row['output_chars'][0]<=target<=target+width<=row['output_chars'][1],'Landmark output bounds')
    return checked


def reconcile(root,folder,digest,source):
    require(sha(folder/'manifest.json')==digest,'Manifest identity');m=read(folder/'manifest.json')
    require(m['status']=='completed','Incomplete diagnostic')
    for name,d in m['artifacts'].items():require(sha(folder/name)==d,'Artifact identity')
    for name,d in m['code'].items():require(sha(root/name)==d,'Code identity')
    for name,d in m['inputs'].items():require(sha(name)==d['sha256'],'Input identity')
    a=read(source/'admission.json');old=read(source/'baseline_observations.json');contrasts=read(folder/'contrasts.json')
    checked=0;reports={};summaries=[]
    for policy in ('original','shifted'):
        for subject in ('baseline','interior'):
            label=subject+'_'+policy;r=read(folder/(label+'_Graph.json'))
            require(r==read(folder/(label+'_Rope.json')) and len(r)==2,'Separate full report replay')
            reports[label]=r
            expected=old[policy] if subject=='baseline' else read(source/('interior_'+policy+'_result.json'))['observation']
            d=a['baseline_descriptors'][policy] if subject=='baseline' else a['accepted']['interior']['descriptors'][policy]
            require(r[0]['descriptor']==d,'Original D1 binding')
            for j,report in enumerate(r):
                checked+=verify_report(report);saved=expected['pass_curve'][j]
                require(report['input']['chars']==saved['input_chars'] and report['had_changes']==saved['had_changes'] and
                    all(report['output'][k]==saved['output_'+k] for k in FIELDS),'B6al pass binding')
            require(r[0]['output']==r[1]['input'],'Two-pass chain')
        base=reports['baseline_'+policy];control=reports['interior_'+policy]
        fixed=read(folder/('interior_'+policy+'_Graph_fixed.json'))
        require(fixed==read(folder/('interior_'+policy+'_Rope_fixed.json')),'Fixed report replay')
        checked+=verify_report(fixed)
        require(fixed['dispatch']==base[1]['dispatch'] and fixed['input']==control[1]['input'],'Fixed dispatch/input')
        c=contrasts[policy];summary=dict(policy=policy,passes=[])
        for j,row in enumerate(c['passes']):
            x,y=base[j],control[j]
            for part,counts in row['delta'].items():
                for k in FIELDS:require(counts[k]==y[part][k]-x[part][k],'Contrast subtraction');checked+=1
            require(row['same_schedule']==(x['dispatch']==y['dispatch']),'Schedule equality')
            contexts=[{v['point']:v for v in q['descriptor']['contexts']} for q in (x,y)];aa,bb=contexts;common=aa.keys()&bb.keys()
            require(row['common_endpoints']==len(common) and row['baseline_only_endpoints']==sorted(aa.keys()-bb.keys()) and
                row['control_only_endpoints']==sorted(bb.keys()-aa.keys()),'Endpoint coverage')
            for field,key in [('mask','changed_masks'),('depth','changed_depths')]:
                require(row[key]==[p for p in sorted(common) if aa[p][field]!=bb[p][field]],'Context differences')
            different=[i for i,(u,v) in enumerate(zip(x['chunks'],y['chunks'])) if any(u[t]!=v[t] for t in ('pruned','removed','retained'))]
            require([v['id'] for v in row['changed_chunk_pairs']]==different,'Differing chunk coverage')
            shifts=[]
            for u,v in zip(x['landmarks'],y['landmarks']):
                require(u['label']==v['label'],'Paired landmark order')
                shifts.append(dict(label=u['label'],baseline_kind=u['kind'],control_kind=v['kind'],
                    baseline=u['output_chars'],control=v['output_chars'],
                    output_shift=v['output_chars'][0]-u['output_chars'][0] if u['retained'] and v['retained'] else None))
            leaf_counts=[]
            for q in (x,y):
                dc=q['input']['chars']-q['whole_prune']['chars'];db=q['input']['bits']-q['whole_prune']['bits']
                require(dc>=db>=0 and (dc-db)%2==0,'Whole-prune leaf counts')
                leaf_counts.append(dict(leaves=(dc-db)//2,leaf_bits=db+(dc-db)//2))
            summary['passes'].append(dict(pass_number=j+1,delta=row['delta'],same_schedule=row['same_schedule'],
                endpoint_changes=dict(common=len(common),baseline_only=len(row['baseline_only_endpoints']),control_only=len(row['control_only_endpoints']),
                    masks=len(row['changed_masks']),depths=len(row['changed_depths'])),
                changed_chunks=len(different),changed_chunks_with_join_marks=sum(bool(v['landmark_labels']) for v in row['changed_chunk_pairs']),
                changed_outer_rows=[i for i,(u,v) in enumerate(zip(x['dispatch']['outer'],y['dispatch']['outer'])) if u!=v],
                landmarks=shifts,whole_leaf_counts=leaf_counts))
        for k in FIELDS:
            require(c['second_pass_fixed_dispatch_delta'][k]==fixed['output'][k]-base[1]['output'][k] and
                c['second_pass_dispatch_selection_effect'][k]==control[1]['output'][k]-fixed['output'][k],'Fixed-dispatch contrast');checked+=2
        summary.update(fixed_dispatch_delta=c['second_pass_fixed_dispatch_delta'],dispatch_selection_effect=c['second_pass_dispatch_selection_effect'],
            second_pass_fixed_components={part:fixed[part]['bits']-base[1][part]['bits'] for part in ('whole_prune','partition_contribution','removed','output')})
        summaries.append(summary)
    return dict(status='verified-readout',manifest_sha256=digest,integer_equalities_checked=checked,policies=summaries,
        historical_H_passes_recomputed=0,run_summary=read(folder/'summary.json'))
