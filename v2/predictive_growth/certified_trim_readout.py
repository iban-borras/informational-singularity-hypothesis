"""Independent B6aq saved certificate/count reconciliation, no H execution."""
from collections import Counter
from .first_divergence_readout import read,sha,require,verify_report,FIELDS

CONTROLS=('d01','d02','d05','d09')


def verify_trim(old,new):
    checked=verify_report(old);require(new['input']==old['input'] and new['dispatch']==old['dispatch'],'Fixed input and plan')
    require(len(new['rows'])==len(old['chunks']),'Certificate coverage')
    eligible=trimmed=0;failures=Counter();o=old['dispatch']['geometry'][2]
    for i,(a,b) in enumerate(zip(old['chunks'],new['rows'])):
        require(b['id']==i and b['input_chars']==a['input_chars'] and b['nonfirst']==a['nonfirst'],'Row identity')
        require(b['old_drop']==a['removed']['chars'],'Original trim')
        if b['old_drop']:trimmed+=1
        if a['nonfirst']:
            prev=old['chunks'][i-1];proof=b['proof'];start,end=a['input_chars'];p=prev['input_chars'][1]
            require(p-start==o and start<p<end and proof['overlap']==[start,p],'Overlap source interval')
            ell=proof['image_chars'];require(type(ell) is int and 0<=ell<=o,'Image contraction domain')
            require(proof['left_pruned_chars']==prev['pruned']['chars'] and proof['left_old_drop']==prev['removed']['chars'],'Left retained suffix domain')
            safe=[]
            for s in (proof['left_seam'],proof['right_seam']):
                crossing=(s['left_last']=='(' and s['right_first']==')' and s['left_tail']+s['right_head']>0)
                require(s['crosses']==crossing,'Seam compatibility logic');safe.append(not crossing)
            cond=dict(left_factorizes=safe[0],right_factorizes=safe[1],historical_trim=a['removed']['chars']==o,
                left_image_retained=prev['pruned']['chars']-ell>=prev['removed']['chars'])
            require(proof['conditions']==cond and b['eligible']==all(cond.values()),'Eligibility certificate')
            expected_fail=[k for k,v in cond.items() if not v];require(b['failures']==expected_fail,'Failure reasons');failures.update(expected_fail)
            if b['eligible']:
                eligible+=1;require(b['new_drop']==ell and isinstance(proof['image_sha256'],str) and len(proof['image_sha256'])==64 and all(c in '0123456789ABCDEF' for c in proof['image_sha256']),'Image identity and adjusted trim')
            else:require(b['new_drop']==b['old_drop'] and proof['image_sha256'] is None,'Uncertified trim unchanged')
        else:require(b['proof'] is None and not b['eligible'] and b['new_drop']==b['old_drop']==0 and not b['failures'],'First chunk')
        r=b['restored'];require(0<=r['ones']<=r['bits']<=r['chars']==b['old_drop']-b['new_drop'],'Restoration domain')
        for k in FIELDS:require(b['adjusted_retained'][k]==a['retained'][k]+r[k],'Retained count');checked+=1
    require(new['eligible_unions']==eligible and new['historically_trimmed_unions']==trimmed and new['complete_trim_coverage']==(eligible==trimmed),'Coverage totals')
    require(new['failure_counts']==dict(failures),'Reason totals')
    for k in FIELDS:
        restored=sum(r['restored'][k] for r in new['rows']);adjusted=sum(r['adjusted_retained'][k] for r in new['rows'])
        require(new['historical_output'][k]==old['output'][k] and new['restored'][k]==restored and new['adjusted_output'][k]==adjusted==old['output'][k]+restored,'Complete restoration counts');checked+=4
    return checked


def verify_scores(rows,saved):
    require(len(rows)==8 and {(r['control'],r['policy']) for r in rows}=={(c,p) for c in CONTROLS for p in ('original','shifted')},'Fixed cohort')
    checks=[];events=[]
    for r in rows:
        if r['label'] not in ('d05_original','d09_original'):continue
        events.append(r)
        for name in ('plan_on_reference','plan_on_control'):
            e=r['effects'][name];a=e['historical_output']['bits'];b=e['adjusted_output']['bits'];require(a>0,'Positive known event')
            checks.append(dict(label=r['label'],path=name,historical_bits=a,adjusted_bits=b,passed=abs(b)*5<=a))
    require(saved['event_attenuation_checks']==checks and saved['all_four_event_effects_attenuated_80pct']==all(c['passed'] for c in checks),'Attenuation gates')
    require(saved['all_event_cells_fully_certified']==all(r['all_four_cells_fully_certified'] for r in events),'Separate coverage gate')


def reconcile(root,folder,digest,source,ao_source):
    require(sha(folder/'manifest.json')==digest,'Manifest identity');m=read(folder/'manifest.json');require(m['status']=='completed','Incomplete run')
    for name,d in m['artifacts'].items():require(sha(folder/name)==d,'Artifact identity')
    for name,d in m['code'].items():require(sha(root/name)==d,'Code identity')
    for name,d in m['inputs'].items():require(sha(name)==d['sha256'],'Input identity')
    binding=read(folder/'source_binding.json');rows=read(folder/'factorials.json');oldrows={r['label']:r for r in read(source/'factorials.json')}
    require(binding['old_factorials_sha256']==sha(source/'factorials.json') and binding['controls']==list(CONTROLS),'Old cohort identity')
    checked=0;unique=set();coverage=[]
    links=dict(plan_on_reference=('00','01'),plan_on_control=('10','11'),input_on_reference_plan=('00','10'),input_on_control_plan=('01','11'),factual=('00','11'))
    for row in rows:
        oldrow=oldrows[row['label']];require(row['files']==oldrow['files'],'Exact factorial and alias mapping')
        reports={}
        for key,name in row['files']['Graph'].items():
            new=read(folder/name);old=read(source/name);require(new==read(folder/row['files']['Rope'][key]),'Complete Graph/Rope certificate replay')
            require(new['historical_report_sha256']==sha(source/name),'Historical report binding')
            checked+=verify_trim(old,new);reports[key]=new
            require(row['coverage'][key]=={k:new[k] for k in row['coverage'][key]},'Row coverage binding')
            if name not in unique:
                coverage.append(dict(file=name,eligible=new['eligible_unions'],trimmed=new['historically_trimmed_unions'],complete=new['complete_trim_coverage'],failures=new['failure_counts'],restored=new['restored']))
                unique.add(name)
        for c in ('baseline',row['control']):
            p=row['policy'];profile=read(ao_source/f'{c}_{p}_profile.json')
            for engine in ('Graph','Rope'):
                h=read(folder/f'{c}_{p}_{engine}_H1_binding.json')
                require(h['source_sha256']==binding['payload_sha256'][c] and h['counts']==profile['first']['output'] and h['had_changes']==profile['first']['had_changes'] and h['descriptor']==profile['descriptor'],'H1 and natural descriptor binding')
        require(reports['00']['input']==reports['01']['input']==reports['10']['input']==reports['11']['input'],'Equal input counts')
        require(reports['00']['dispatch']==reports['10']['dispatch'] and reports['01']['dispatch']==reports['11']['dispatch'],'Exact crossed schedules')
        for name,(a,b) in links.items():
            for part in ('historical_output','adjusted_output','restored'):
                for k in FIELDS:
                    require(row['effects'][name][part][k]==reports[b][part][k]-reports[a][part][k],'Factorial effects');checked+=1
            require(row['effects'][name]['historical_output']=={k:oldrow['effects'][name][k]['T'] for k in FIELDS},'Prior effect identity')
        for part in ('historical_output','adjusted_output','restored'):
            for k in FIELDS:
                require(row['interaction'][part][k]==reports['11'][part][k]-reports['10'][part][k]-reports['01'][part][k]+reports['00'][part][k],'Interaction');checked+=1
        require(row['all_four_cells_fully_certified']==all(r['complete_trim_coverage'] for r in reports.values()),'Cell coverage conjunction')
    scores=read(folder/'scores.json');verify_scores(rows,scores);summary=read(folder/'summary.json')
    require(len(unique)==summary['unique_adjusted_cells']==22 and summary['gates']==scores,'Summary')
    return dict(status='verified-readout',integer_equalities_checked=checked,factorials_verified=len(rows),new_H_passes=0,new_fits=0,
        scores=scores,unique_cell_coverage=coverage,rows=rows,run_summary=summary)
