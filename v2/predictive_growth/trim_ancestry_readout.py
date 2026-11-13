"""Saved B6ar certificate/count verifier; does not run H or source queries."""
from .first_divergence_readout import read,sha,require,FIELDS
from .certified_trim_readout import verify_trim

KINDS=('overlap','outside','mixed')
CONTROLS=('d01','d02','d05','d09')


def verify_ancestry(old,aq,new):
    checked=verify_trim(old,aq)
    require(new['input']==old['input'] and new['dispatch']==old['dispatch'],'Historical domain')
    require(len(new['rows'])==len(old['chunks']),'Row coverage')
    total={k:{f:0 for f in FIELDS} for k in KINDS};subset={f:0 for f in FIELDS};eligible=trimmed=crossings=mixed=0
    for i,(a,b,c) in enumerate(zip(old['chunks'],new['rows'],aq['rows'])):
        require(b['id']==i and b['input_chars']==a['input_chars'] and b['nonfirst']==a['nonfirst'],'Row identity')
        r=a['removed']['chars'];require(b['drop']==r and b['was_b6aq_eligible']==c['eligible'],'Trim/subset identity')
        cats=b['categories'];require(set(cats)==set(KINDS),'Three categories')
        for v in cats.values():require(all(type(v[f]) is int for f in FIELDS) and 0<=v['ones']<=v['bits']<=v['chars'],'Count domain')
        if a['nonfirst']:
            p=old['chunks'][i-1]['input_chars'][1];proof=b['proof'];seam=proof['seam']
            require(proof['point']==p and p-a['input_chars'][0]==old['dispatch']['geometry'][2],'Overlap boundary')
            require(seam==c['proof']['right_seam'],'Prior seam binding')
            cross=seam['left_last']=='(' and seam['right_first']==')' and seam['left_tail']+seam['right_head']>0
            require(seam['crosses']==cross,'Crossing logic');q=proof['pruned_offset'];w=int(cross)
            require(type(q) is int and 0<=q<=q+w<=a['pruned']['chars'],'Output landmark bounds')
            if cross:
                support=[p-seam['left_tail']-1,p+seam['right_head']+1];leaf=proof['leaf'];lc=leaf['counts']
                require(proof['support']==support and a['input_chars'][0]<=support[0]<p<support[1]<=a['input_chars'][1],'Leaf support')
                require(lc['chars']==support[1]-support[0] and lc['bits']==seam['left_tail']+seam['right_head']>0 and 0<=lc['ones']<=lc['bits'],'Leaf counts')
                require(leaf['value']==int(lc['ones']==lc['bits']),'AND value');crossings+=1
            else:
                require(proof['support'] is None and proof['leaf'] is None and q==c['proof']['image_chars'],'Noncrossing image')
            inside=min(r,q);across=int(cross and q<r);outside=r-inside-across
            require(proof['intervals']==dict(overlap=[0,inside],mixed=[inside,inside+across],outside=[inside+across,r]),'Ordered category intervals')
            require(cats['overlap']['chars']==inside and cats['outside']['chars']==outside and cats['mixed']['chars']==cats['mixed']['bits']==across,'Category widths')
            require(cats['mixed']['ones']==(proof['leaf']['value'] if across else 0),'Mixed bit value')
            require(proof['categories']==cats,'Certificate category binding')
        else:require(b['proof'] is None and r==0,'First chunk')
        for f in FIELDS:
            require(sum(cats[k][f] for k in KINDS)==a['removed'][f],'Removed partition');checked+=1
            for k in KINDS:total[k][f]+=cats[k][f]
        if c['eligible']:
            require(cats['outside']==c['restored'] and b['proof']['support'] is None and b['proof']['pruned_offset']==c['new_drop'],'B6aq subset')
            eligible+=1
            for f in FIELDS:subset[f]+=cats['outside'][f]
        trimmed+=int(r>0);mixed+=cats['mixed']['chars']
    require(new['categories']==total and new['removed']==old['removed'] and new['historical_output']==old['output'],'Cell totals')
    require(new['trimmed_unions']==trimmed and new['crossing_unions']==crossings and new['removed_mixed_tokens']==mixed,'Union totals')
    require(new['b6aq_eligible_unions']==eligible==aq['eligible_unions'] and new['b6aq_restored_subset']==subset==aq['restored'],'Certified subset totals')
    require(new['classified_removed_chars']==sum(total[k]['chars'] for k in KINDS)==old['removed']['chars'],'Exhaustive coverage')
    for f in FIELDS:
        require(sum(total[k][f] for k in KINDS)==old['removed'][f] and new['outside_restored_counts'][f]==old['output'][f]+total['outside'][f],'Restoration diagnostic');checked+=2
    return checked


def verify_scores(rows,saved):
    require(len(rows)==8 and {(r['control'],r['policy']) for r in rows}=={(c,p) for c in CONTROLS for p in ('original','shifted')},'Fixed cohort')
    checks=[]
    for row in rows:
        if row['label'] not in ('d05_original','d09_original'):continue
        for name in ('plan_on_reference','plan_on_control'):
            old=row['effects'][name]['historical_output']['bits'];new=row['effects'][name]['outside_restored_counts']['bits'];lo,hi=row['mixed_treatment_envelopes'][name]
            require(old>0 and lo<=new<=hi,'Event domain')
            checks.append(dict(label=row['label'],path=name,historical_bits=old,outside_restored_bits=new,mixed_envelope=[lo,hi],
                attenuation_80pct=abs(new)*5<=old,all_mixed_choices_attenuate=abs(lo)*5<=old and abs(hi)*5<=old,
                no_mixed_choice_attenuates=(lo*5>old or hi*5 < -old)))
    require(saved['event_checks']==checks and saved['all_four_attenuate']==all(c['attenuation_80pct'] for c in checks) and
        saved['all_four_robust_to_mixed_treatment']==all(c['all_mixed_choices_attenuate'] for c in checks),'Diagnostic gates')


def reconcile(root,folder,digest,history,aq_source,profiles):
    require(sha(folder/'manifest.json')==digest,'Manifest identity');m=read(folder/'manifest.json');require(m['status']=='completed','Incomplete run')
    for name,d in m['artifacts'].items():require(sha(folder/name)==d,'Artifact identity')
    for name,d in m['code'].items():require(sha(root/name)==d,'Code identity')
    for name,d in m['inputs'].items():require(sha(name)==d['sha256'],'Input identity')
    binding=read(folder/'source_binding.json');rows=read(folder/'factorials.json');oldrows={r['label']:r for r in read(history/'factorials.json')}
    require(binding['old_factorials_sha256']==sha(history/'factorials.json') and binding['controls']==list(CONTROLS),'Historical cohort')
    checked=0;unique=set();inventory=[]
    links=dict(plan_on_reference=('00','01'),plan_on_control=('10','11'),input_on_reference_plan=('00','10'),input_on_control_plan=('01','11'),factual=('00','11'))
    parts=('historical_output','outside_restored_counts','overlap','outside','mixed')
    def get(r,part):return r['categories'][part] if part in KINDS else r[part]
    for row in rows:
        oldrow=oldrows[row['label']];require(row['files']==oldrow['files'],'Exact factorial/alias mapping');reports={}
        for key,name in row['files']['Graph'].items():
            new=read(folder/name);old=read(history/name);aq=read(aq_source/name)
            require(new==read(folder/row['files']['Rope'][key]),'Complete Graph/Rope replay')
            require(new['historical_report_sha256']==sha(history/name) and new['b6aq_report_sha256']==sha(aq_source/name),'Prior report bindings')
            checked+=verify_ancestry(old,aq,new);reports[key]=new
            if name not in unique:
                inventory.append(dict(file=name,**{k:new[k] for k in ('categories','removed','historical_output','outside_restored_counts','trimmed_unions','crossing_unions','removed_mixed_tokens','classified_removed_chars','b6aq_restored_subset')}));unique.add(name)
        require(reports['00']['input']==reports['01']['input']==reports['10']['input']==reports['11']['input'],'Equal counts')
        require(reports['00']['dispatch']==reports['10']['dispatch'] and reports['01']['dispatch']==reports['11']['dispatch'],'Exact crossed schedules')
        for c in ('baseline',row['control']):
            p=row['policy'];profile=read(profiles/f'{c}_{p}_profile.json')
            for engine in ('Graph','Rope'):
                h=read(folder/f'{c}_{p}_{engine}_H1_binding.json')
                require(h['source_sha256']==binding['payload_sha256'][c] and h['counts']==profile['first']['output'] and h['had_changes']==profile['first']['had_changes'] and h['descriptor']==profile['descriptor'],'H1 binding')
        for name,(a,b) in links.items():
            for part in parts:
                for f in FIELDS:
                    require(row['effects'][name][part][f]==get(reports[b],part)[f]-get(reports[a],part)[f],'Factorial effect');checked+=1
            require(row['effects'][name]['historical_output']=={f:oldrow['effects'][name][f]['T'] for f in FIELDS},'Historical effects')
            d=row['effects'][name]['outside_restored_counts']['bits']
            require(row['mixed_treatment_envelopes'][name]==[d-reports[a]['categories']['mixed']['bits'],d+reports[b]['categories']['mixed']['bits']],'Mixed envelope')
        for part in parts:
            for f in FIELDS:
                require(row['interaction'][part][f]==get(reports['11'],part)[f]-get(reports['10'],part)[f]-get(reports['01'],part)[f]+get(reports['00'],part)[f],'Interaction');checked+=1
    scores=read(folder/'scores.json');verify_scores(rows,scores);summary=read(folder/'summary.json')
    require(len(unique)==summary['unique_ancestry_cells']==22 and summary['gates']==scores,'Summary')
    return dict(status='verified-readout',integer_equalities_checked=checked,factorials_verified=len(rows),new_H_passes=0,new_fits=0,
        scores=scores,unique_cell_inventory=inventory,rows=rows,run_summary=summary)
