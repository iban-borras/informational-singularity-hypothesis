"""B6ec independent sweep-line support checker; no producer imports."""
from collections import defaultdict,Counter


def require(ok,message):
    if not ok:raise ValueError(message)


def diagnose(rows,source_span,output_span):
    a,b=source_span;x,y=output_span
    require(a<b and x<y,'Nonempty source/output spans')
    events=defaultdict(int);events[a]=events[b]=0;outside=0
    for row in rows:
        lo,hi=row['source'];require(lo<hi,'Nonempty source support row')
        left,right=max(a,lo),min(b,hi);inside=max(0,right-left)
        outside+=hi-lo-inside
        if inside:events[left]+=1;events[right]-=1
    points=sorted(events);active=0;missing=[];duplicate=0
    for lo,hi in zip(points,points[1:]):
        active+=events[lo]
        if active==0:
            if missing and missing[-1][1]==lo:missing[-1][1]=hi
            else:missing.append([lo,hi])
        duplicate+=max(0,active-1)*(hi-lo)
    target=[r['target'] for r in rows]
    target_exact=bool(target) and target[0][0]==x and target[-1][1]==y and all(lo<hi for lo,hi in target) and all(u[1]==v[0] for u,v in zip(target,target[1:]))
    transitions=sum(v['source'][0]<u['source'][1] for u,v in zip(rows,rows[1:]))
    source_exact=bool(rows) and not missing and duplicate==outside==transitions==0
    return dict(target_partition_exact=target_exact,ordered_source_exact=source_exact,
                missing_intervals=missing,missing_chars=sum(hi-lo for lo,hi in missing),
                duplicated_source_excess=duplicate,outside_source_mass=outside,
                source_order_violations=transitions)


def check_rows(rows,source_span,output_span,report):
    """Check target partition and support accounting against frozen H dispatch."""
    x,y=output_span;chunks={r['id']:r for r in report['chunks']}
    expected=[r['id'] for r in report['chunks'] if max(x,r['output'][0])<min(y,r['output'][1])]
    require([r['chunk'] for r in rows]==expected,'All intersecting chunks in output order')
    for r in rows:
        c=chunks[r['chunk']];a,b=r['source'];lo,hi=r['target'];s=r['local_support']
        require([lo,hi]==[max(x,c['output'][0]),min(y,c['output'][1])],'Exact target/chunk intersection')
        require(c['input'][0]<=a<b<=c['input'][1],'Source support within chunk')
        require(s['input']==[a-c['input'][0],b-c['input'][0]],'Local source interval')
        require(s['output']==[lo-c['output'][0]+c['drop'],hi-c['output'][0]+c['drop']],'Local reduced interval')
        before,after=s['input_counts'],s['output_counts'];L,W,Z=(s[k] for k in ('L','W','Z'))
        require(before['chars']==b-a and after['chars']==hi-lo,'Row lengths')
        require(all(type(v) is int and v>=0 for v in (L,W,Z)),'Nonnegative integer coefficients')
        require(before['chars']-after['chars']==W+L and before['bits']-after['bits']==W-L and before['ones']-after['ones']==Z,'Pruning coefficient identities')
        require(s['copied_input_chars']==after['chars']-L and s['collapsed_input_chars']==W+2*L,'Copied/collapsed accounting')
    result=diagnose(rows,source_span,output_span)
    require(result['target_partition_exact'],'Full ordered target partition')
    return result


def validate(selected,results,report,guard=lambda:None):
    require(len(selected)==len(results),'Complete selected domain')
    for site,result in zip(selected,results):
        guard();require(site['pair_status']=='same-source-pair','Fixed same-pair selection')
        source=[site['open_origin']['source'],site['close_origin']['source']+1]
        target=site['output_span'];rows=result['support']
        require(result['key']==site['key'] and result['source_span']==source and result['output_span']==target and result['memberships']==site['memberships'],'Fixed physical occurrence identity')
        require(len(rows)==len(site['memberships'])+1,'Membership-to-support-row demand')
        d=check_rows(rows,source,target,report)
        d['missing_source_intervals']=d.pop('missing_intervals');d['missing_source_chars']=d.pop('missing_chars')
        d.update(source_start_matches=rows[0]['source'][0]==source[0],source_end_matches=rows[-1]['source'][1]==source[1],
                 source_occurrence_chars=sum(r['source'][1]-r['source'][0] for r in rows))
        require(result['metrics']==d,'Independent support sweep and endpoint metrics')
        comparison=result['word_comparison'];status=comparison['status']
        if not d['ordered_source_exact']:
            require(comparison==dict(status='not-tested-nonexact-support'),'Nonexact support is not word inequality')
        else:
            require(status in ('equal','different','unresolved'),'Exact-support comparison outcome')
            if status=='equal':require(comparison['P_chars']==comparison['target_chars']==target[1]-target[0] and 'proof' in comparison,'Equality proof metadata')
            if status=='different':
                require(comparison['target_chars']==target[1]-target[0] and comparison['reason'] in ('length','ordered-content'),'Inequality outcome metadata')
                require((comparison['P_chars']!=comparison['target_chars'])==(comparison['reason']=='length'),'Inequality cause')
    summary=dict(status='completed',sites=len(results),support_rows=sum(len(r['support']) for r in results),
        exact_support=sum(r['metrics']['ordered_source_exact'] for r in results),
        word_comparisons=dict(Counter(r['word_comparison']['status'] for r in results)),
        missing_sites=sum(bool(r['metrics']['missing_source_intervals']) for r in results),
        duplicated_sites=sum(r['metrics']['duplicated_source_excess']>0 for r in results),
        outside_sites=sum(r['metrics']['outside_source_mass']>0 for r in results),
        order_violation_sites=sum(r['metrics']['source_order_violations']>0 for r in results),
        missing_occurrence_chars=sum(r['metrics']['missing_source_chars'] for r in results),
        independent_replicates=False,new_full_H_passes=0)
    return dict(status='verified',summary=summary,independent_interval_sweep=True,
                compressed_support_independent=False,compressed_word_oracle_independent_of_checker=False,
                missing_occurrence_chars_are_not_unique_global_mass=True)
