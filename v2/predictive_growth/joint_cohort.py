"""B6dz fixed input cohort and complete/partial physical transport certificates."""
from . import path_rule_extension as exact
from .compressed_chains import Census
from .matched_global_pair import Coordinates
from . import historical_joint_witness as prior
from . import joint_content_context_validation as tree
from . import rank_group_lineage as lineage
from .historical_bridge_certificate import require, model_text, Limit

CAP = 1 << 20


class Index(Coordinates):
    def __init__(self,c,fragment,guard=lambda:None,source=False):
        super().__init__(c,fragment,guard)
        self.source=source
        self.goal=lambda n: bool(source and n.rank==7 and c.nodes[n.a].maximum==6 and c.direct[n.a][27])
        self.counts=[]
        for n in c.nodes:
            self.counts.append(self.counts[n.a]+self.counts[n.b] if n.tag==2 else self.counts[n.a]+int(self.goal(n)) if n.tag==3 else 0)
        self.seqcounts=[0]
        for a,b,_ in c.seq[1:]:self.seqcounts.append(self.scount(a)+self.scount(b))

    def scount(self,key):return self.counts[-key-1] if key<0 else self.seqcounts[key]

    def groups(self,lo,hi,goals=False,contains=None):
        close,f,opens=self.fragment; start=self.slength(close)
        todo=[('O',opens,start+self.sizes[f],(),('top',)),('F',f,start,(),('top',)),('C',close,0,(),('top',))]
        while todo:
            kind,key,start,anc,boundary=todo.pop();self.tick()
            size=self.sizes[key] if kind=='F' else self.slength(key)
            if start>=hi or start+size<=lo:continue
            if goals and not (self.counts[key] if kind=='F' else self.scount(key)):continue
            if kind!='F':
                if key<0:todo.append(('F',-key-1,start+int(kind=='O'),(),('unmatched',start) if kind=='O' else ('top',)))
                else:
                    a,b,_=self.c.seq[key]
                    todo.extend(((kind,b,start+self.slength(a),(),boundary),(kind,a,start,(),boundary)))
                continue
            n=self.c.nodes[key]
            if n.tag==2:todo.extend((('F',n.b,start+self.sizes[n.a],anc,boundary),('F',n.a,start,anc,boundary)))
            elif n.tag==3:
                row=self.descriptor(key,start,anc,boundary)
                accepted=(start<contains<row['stop']) if contains is not None else lo<=start<hi
                if accepted and (not goals or self.goal(n)):yield row
                nextanc=anc+((start,row['stop'],n.rank),) if n.rank else ()
                nextboundary=boundary if n.rank else ('blocked',start,row['stop'])
                todo.append(('F',n.a,start+1,nextanc,nextboundary))

    def at(self,start):return next(self.groups(start,start+1),None)


def target(index,stop):
    c=index.c;chain=[];key=c.nodes[stop['node']].a;start=stop['start']+1;slot=27
    while True:
        index.tick();n=c.nodes[key];require(c.direct[key][slot]>0,'Positive selected prefix')
        if n.tag==2:
            if c.direct[n.a][slot]>0:key=n.a
            else:start+=index.sizes[n.a];key=n.b
        else:
            require(n.tag==3,'Group prefix');chain.append(dict(start=start,stop=start+index.sizes[key],rank=n.rank))
            if not slot:break
            slot-=9;start+=1;key=n.a
    require([n['rank'] for n in chain]==[5,4,3,2],'Exact unique prefix')
    return dict(status='selected',stop_group={k:stop[k] for k in ('start','stop','rank','chars')},
                chain=chain,parent=chain[-2],marked=chain[-1],within_cap=stop['chars']<=CAP)


def cohort(raw,vocabulary,schedule,guard=lambda:None,strata=64):
    c=exact.ExactCensus(vocabulary['contents'],vocabulary['paths'],guard=guard)
    fragment,initial,records=c.parse(raw);index=Index(c,fragment,guard,True)
    size=initial['chars'];selectors=[];sites={}
    points=sorted({x for row in schedule['inner'] for x in row[:2] if 0<x<size})
    require(strata+len(points)<=256,'Selector ceiling')
    queries=[dict(family='spatial',ordinal=i,interval=[i*size//strata,(i+1)*size//strata]) for i in range(strata)]
    queries += [dict(family='cut',ordinal=i,point=x) for i,x in enumerate(points)]
    for q in queries:
        guard()
        if q['family']=='spatial':row=next(index.groups(*q['interval'],goals=True),None)
        else:row=next(index.groups(q['point'],q['point']+1,goals=True,contains=q['point']),None)
        q=dict(q,id=len(selectors),site_key=None)
        if row:
            key=f"{row['start']}:{row['stop']}";q['site_key']=key
            if key not in sites:
                selected=target(index,row);a,b=row['start'],row['stop']
                hits=[i for i,(x,y,_) in enumerate(schedule['inner']) if max(a,x)<min(b,y)]
                single=len(hits)==1 and schedule['inner'][hits[0]][0]<=a<b<=schedule['inner'][hits[0]][1]
                sites[key]=dict(key=key,selection=selected,selector_ids=[],input_chunks=hits,
                                input_class='single-chunk' if single else 'cut-or-overlap')
            sites[key]['selector_ids'].append(q['id'])
        selectors.append(q)
    return dict(selectors=selectors,sites=sorted(sites.values(),key=lambda s:s['selection']['stop_group']['start']),
                source_initial=initial,source_records=records,cut_points=points,strata=strata)


def ordered_partition(rows,start,stop):
    cursor=start
    for row in rows:
        a,b=row['source']
        if a!=cursor or b<=a or b>stop:return False
        cursor=b
    return cursor==stop


def pairs(images,left,right):
    a=[r for r in images[left] if r['status']=='copied-retained']
    b=[r for r in images[right] if r['status']=='copied-retained']
    return [(x,y) for x in a for y in b if x['output']<y['output']]


def seams(report,a,b):return [row['output'][1] for row in report['chunks'][:-1] if a<row['output'][1]<b]


def output_context(g,root,index,start,stop,guard=lambda:None):
    row=index.at(start)
    if row is None or row['stop']!=stop:return dict(status='unresolved',reason='coordinate-query-disagrees')
    if not row['rank']:return dict(status='unresolved',reason='blocked-target-group')
    current=row;path=[];endpoint=None
    for a,b,rank in reversed(row['ancestors']):
        guard()
        left=g.summaries[g.sub(root,a+1,current['start'])]
        right=g.summaries[g.sub(root,current['stop'],b-1)]
        require(left.delta==left.low==right.delta==right.low==0,'Complete immediate parent flanks')
        rival=max(left.high,right.high);unique=current['rank']>rival
        require(rank==1+max(current['rank'],rival),'Target ancestor rank')
        path.append([current['rank'],rank,rival,unique]);current=dict(start=a,stop=b,rank=rank)
        if not unique:endpoint=current;break
    if endpoint is None:return dict(status='unresolved',reason='no-finite-stop-context',partial_path=path)
    if endpoint['stop']-endpoint['start']>CAP:return dict(status='unresolved',reason='target-context-over-cap',span=[endpoint['start'],endpoint['stop']])
    word=model_text(g,g.sub(root,endpoint['start'],endpoint['stop']),ceiling=CAP)
    offset=start-endpoint['start'];checked=tree.marked(word,offset)
    require(checked['path']==path and checked['content']==model_text(g,g.sub(root,start,stop),ceiling=CAP),'Actual target context literal')
    return dict(status='certified',span=[endpoint['start'],endpoint['stop']],word=word,marked_offset=offset,path=path)


def investigate(site,prediction,vocabulary,g,output_root,output_index,rope,r0,r1,report,guard=lambda:None):
    selection=site['selection'];start,stop=[selection['stop_group'][k] for k in ('start','stop')]
    if not selection['within_cap']:return dict(status='unresolved',reason='source-context-over-cap',key=site['key'])
    images={}
    for name,item in prediction['endpoints'].items():
        guard();images[name]=lineage.forward_endpoint(rope,r0,report,start+item['input_offset'],item['symbol'])
    spairs=pairs(images,'stop_open','stop_close');ppairs=pairs(images,'parent_open','parent_close')
    out=dict(key=site['key'],status='resolved',endpoint_images=images,stop_candidates=[],parent_candidates=[])
    if len(spairs)>4 or len(ppairs)>4:
        return dict(out,status='unresolved',reason='endpoint-pair-cap',stop_pair_count=len(spairs),parent_pair_count=len(ppairs))
    for left,right in spairs:
        guard();a,b=left['output'],right['output']+1
        row=dict(span=[a,b],open_chunk=left['chunk'],close_chunk=right['chunk'],seams=seams(report,a,b))
        match=lineage.matched(rope,r1,a,b);row['matching']=match['matched']
        if not match['matched']:row['status']='re-paired-or-unmatched';out['stop_candidates'].append(row);continue
        if b-a>CAP:row.update(status='unresolved',reason='stop-image-over-cap');out['stop_candidates'].append(row);continue
        word=model_text(g,g.sub(output_root,a,b),ceiling=CAP)
        support=lineage.backward(rope,r0,report,a,b)
        exact=ordered_partition(support,start,stop)
        anchored=all(any(r['status']=='copied-retained' and r['output']==a+item['output_offset']
                         for r in images[name]) for name,item in prediction['endpoints'].items())
        equal=word==prediction['predicted_stop_word']
        row.update(status='certified',word=word,backward=support,ordered_exact_support=exact,
                   equals_global_P=equal,six_anchors=anchored,P_transport=equal and exact and anchored)
        row['joint_complete']=row['P_transport'] and prediction['flank_match']
        out['stop_candidates'].append(row)
    for left,right in ppairs:
        guard();a,b=left['output'],right['output']+1
        row=dict(span=[a,b],open_chunk=left['chunk'],close_chunk=right['chunk'],seams=seams(report,a,b))
        match=lineage.matched(rope,r1,a,b);row['matching']=match['matched']
        if not match['matched']:row['status']='re-paired-or-unmatched';out['parent_candidates'].append(row);continue
        if b-a>CAP:row.update(status='unresolved',reason='parent-image-over-cap');out['parent_candidates'].append(row);continue
        word=model_text(g,g.sub(output_root,a,b),ceiling=CAP);row['word']=word;row['content_match']=word==vocabulary['contents'][1]
        if not row['content_match']:row.update(status='certified-content-mismatch',parent_joint=False)
        else:
            context=output_context(g,output_root,output_index,a,b,guard);row['context']=context
            if context['status']!='certified':row.update(status='unresolved',reason=context['reason'])
            else:row.update(status='certified',parent_joint=context['path']==vocabulary['old_paths'][0])
        out['parent_candidates'].append(row)
    out['has_unresolved']=any(r['status']=='unresolved' for r in out['stop_candidates']+out['parent_candidates'])
    return out


def aggregate(cohort,predictions,results):
    rows=[]
    for site in cohort['sites']:
        key=site['key'];r=results[key];p=predictions.get(key)
        rows.append(dict(key=key,input_class=site['input_class'],families=sorted({cohort['selectors'][i]['family'] for i in site['selector_ids']}),
                         flank_match=p['flank_match'] if p else None,unresolved=r['status']=='unresolved' or r.get('has_unresolved',False),
                         P_images=sum(bool(x.get('P_transport')) for x in r.get('stop_candidates',[])),
                         joint_images=sum(bool(x.get('joint_complete')) for x in r.get('stop_candidates',[])),
                         partial_parent_images=sum(bool(x.get('parent_joint')) for x in r.get('parent_candidates',[])),
                         crossing_stop_images=sum(bool(x['seams']) for x in r.get('stop_candidates',[])),
                         crossing_parent_images=sum(bool(x['seams']) for x in r.get('parent_candidates',[]))))
    def summary(values):
        return dict(sites=len(values),flanks_true=sum(v['flank_match'] is True for v in values),flanks_false=sum(v['flank_match'] is False for v in values),
                    flanks_unresolved=sum(v['flank_match'] is None for v in values),with_P=sum(v['P_images']>0 for v in values),
                    with_joint=sum(v['joint_images']>0 for v in values),with_parent_match=sum(v['partial_parent_images']>0 for v in values),
                    with_crossing_stop=sum(v['crossing_stop_images']>0 for v in values),with_crossing_parent=sum(v['crossing_parent_images']>0 for v in values),
                    unresolved=sum(v['unresolved'] for v in values),P_images=sum(v['P_images'] for v in values),joint_images=sum(v['joint_images'] for v in values))
    return dict(selectors=len(cohort['selectors']),empty_selectors=sum(x['site_key'] is None for x in cohort['selectors']),
                matched_selectors=sum(x['site_key'] is not None for x in cohort['selectors']),unique_sites=len(rows),
                all=summary(rows),by_input_class={k:summary([r for r in rows if r['input_class']==k]) for k in ('single-chunk','cut-or-overlap')},
                by_family={k:summary([r for r in rows if k in r['families']]) for k in ('spatial','cut')},rows=rows,
                independent_replicates=False,population_frequency_estimate=False)
