"""B6dz independent literal/certificate checks; no producer or source I/O."""
from . import joint_content_context_validation as tree
from .historical_joint_witness_validation import surviving_positions


def require(ok, message):
    if not ok:
        raise ValueError(message)


def counts(word):
    return dict(chars=len(word), bits=sum(c in '01' for c in word), ones=word.count('1'))


def paired(word):
    if len(word)<2 or word[0]!='(' or word[-1]!=')':return False
    depth=0
    for i,ch in enumerate(word):
        if ch=='(':depth+=1
        elif ch==')':depth-=1
        elif ch not in '01':return False
        if depth<=0 and i<len(word)-1:return False
    return depth==0


def fragment(word):
    """Simultaneous leaf collapse also for fragments with unmatched endpoints."""
    stack=[]; leaves=[]
    for i,ch in enumerate(word):
        if ch=='(':
            if stack: stack[-1][1]=True
            stack.append([i,False])
        elif ch==')':
            if stack:
                a,nested=stack.pop()
                if not nested and i>a+1: leaves.append((a,i+1))
        else: require(ch in '01','Binary fragment')
    leaves.sort(); pieces=[]; cursor=0
    for a,b in leaves:
        pieces.extend((word[cursor:a], '0' if '0' in word[a+1:b-1] else '1'));cursor=b
    pieces.append(word[cursor:]); reduced=''.join(pieces)
    L=len(leaves);W=sum(b-a-2 for a,b in leaves)
    Z=sum(word[a+1:b-1].count('1')-int('0' not in word[a+1:b-1]) for a,b in leaves)
    return reduced,dict(L=L,W=W,Z=Z,copied_input_chars=len(reduced)-L,collapsed_input_chars=W+2*L)


def prediction(selection,p,vocabulary):
    stop,parent,child=(selection[k] for k in ('stop_group','parent','marked'))
    word=p['input_stop_word']; origin=stop['start']; gs,roots=tree.parse(word)
    require(roots==[0] and gs[0]['rank']==stop['rank']==7,'Whole rank7 source context')
    require(len(word)==stop['chars']==stop['stop']-origin<=1<<20,'Bounded complete input')
    bystart={g['start']:i for i,g in enumerate(gs)}
    po,pe=parent['start']-origin,parent['stop']-origin
    co,ce=child['start']-origin,child['stop']-origin
    require(po in bystart and co in bystart,'Marked source identities')
    pg,cg=gs[bystart[po]],gs[bystart[co]]
    require(pg['stop']==pe and cg['stop']==ce and cg['parent']==bystart[po],'Immediate source parent')
    require(pg['rank']==parent['rank']==3 and cg['rank']==child['rank']==2,'Source parent/child ranks')
    info=tree.marked(word,co)
    require(info['content']==vocabulary['contents'][0] and info['path']==vocabulary['paths'][5],'Fixed c0,h5')
    maxima=[sorted((gs[j]['rank'] for j in g['children']),reverse=True)[:2] for g in gs]
    def path(identity):
        result=[]
        while gs[identity]['parent'] is not None:
            parent_id=gs[identity]['parent'];rank=gs[identity]['rank'];top=maxima[parent_id]
            rival=(top[1] if len(top)>1 else 0) if top[0]==rank else top[0]
            unique=rank>rival;result.append([rank,gs[parent_id]['rank'],rival,unique])
            if not unique:break
            identity=parent_id
        return result
    qualifying=[g['start'] for i,g in enumerate(gs) if g['rank']==2 and word[g['start']:g['stop']]==vocabulary['contents'][0]
                and path(i)==vocabulary['paths'][5]]
    require(qualifying and co==min(qualifying),'First eligible c0 within stop')
    left,right=word[po+1:co],word[ce:pe-1];pl,pr=tree.prune(left),tree.prune(right)
    target=vocabulary['contents'][1]; tg,_=tree.parse(target); inner=tg[tg[0]['children'][0]]
    sl,sr=target[1:inner['start']],target[inner['stop']:-1]
    require(set(pl+pr)<=set('01'),'Reduced flanks are bits')
    expected=dict(input_marked_offset=co,input_parent_offset=po,input_parent_stop=pe,input_marked_stop=ce,
                  left_flank=left,right_flank=right,reduced_left=pl,reduced_right=pr,required_left=sl,required_right=sr,
                  flank_match=pl==sl and pr==sr,predicted_parent_word=tree.prune(word[po:pe]),predicted_stop_word=tree.prune(word))
    for k,v in expected.items(): require(p[k]==v,'Independent source prediction '+k)
    require((expected['predicted_parent_word']==target)==expected['flank_match'],'Flank iff')
    positions=dict(stop_open=0,stop_close=len(word)-1,parent_open=po,parent_close=pe-1,child_open=co,child_close=ce-1)
    mapped=surviving_positions(word,positions.values())
    require(p['endpoints']=={k:dict(input_offset=v,output_offset=mapped[v],symbol=word[v]) for k,v in positions.items()},
            'Six independently mapped literal endpoints')


def ordered(rows,start,stop):
    points=[start]
    for r in rows:
        a,b=r['source']
        if a!=points[-1] or not a<b<=stop:return False
        points.append(b)
    return points[-1]==stop


def support(rows,span,source_span,source_word,output_word,report):
    chunks={r['id']:r for r in report['chunks']};cursor=span[0]; literal_rows=0
    expected=[r['id'] for r in report['chunks'] if max(span[0],r['output'][0])<min(span[1],r['output'][1])]
    require([r['chunk'] for r in rows]==expected,'Complete ordered output-chunk coverage')
    for r in rows:
        c=chunks[r['chunk']];a,b=r['source'];x,y=r['target'];local=r['local_support']
        require([x,y]==[max(span[0],c['output'][0]),min(span[1],c['output'][1])] and x==cursor,'Exact target partition')
        cursor=y
        require(c['input'][0]<=a<b<=c['input'][1],'Support within source chunk')
        require(local['input']==[a-c['input'][0],b-c['input'][0]],'Source local coordinates')
        require(local['output']==[x-c['output'][0]+c['drop'],y-c['output'][0]+c['drop']],'Output local coordinates')
        out=output_word[x-span[0]:y-span[0]]
        require(local['output_counts']==counts(out),'Output support literal counts')
        before,after=local['input_counts'],local['output_counts'];L,W,Z=(local[k] for k in ('L','W','Z'))
        require(all(type(v) is int and v>=0 for v in (L,W,Z)),'Nonnegative exact support coefficients')
        require(before['chars']-after['chars']==W+L and before['bits']-after['bits']==W-L and before['ones']-after['ones']==Z,
                'Support coefficient identities')
        require(local['copied_input_chars']==after['chars']-L and local['collapsed_input_chars']==W+2*L,
                'Copied/collapsed support identities')
        if source_span[0]<=a<b<=source_span[1]:
            inp=source_word[a-source_span[0]:b-source_span[0]];reduced,coeff=fragment(inp)
            require(reduced==out and local['input_counts']==counts(inp),'Independent local support reduction')
            for k,v in coeff.items():require(local[k]==v,'Independent local coefficient '+k)
            literal_rows+=1
    require(cursor==span[1],'Full target support coverage')
    return literal_rows


def aggregate(cohort,predictions,results):
    rows=[]
    for site in cohort['sites']:
        key=site['key'];r=results[key];p=predictions.get(key)
        rows.append(dict(key=key,input_class=site['input_class'],families=sorted({cohort['selectors'][i]['family'] for i in site['selector_ids']}),
            flank_match=p['flank_match'] if p else None,unresolved=r['status']=='unresolved' or r.get('has_unresolved',False),
            P_images=sum(x.get('P_transport',False) for x in r.get('stop_candidates',[])),
            joint_images=sum(x.get('joint_complete',False) for x in r.get('stop_candidates',[])),
            partial_parent_images=sum(x.get('parent_joint',False) for x in r.get('parent_candidates',[])),
            crossing_stop_images=sum(bool(x['seams']) for x in r.get('stop_candidates',[])),
            crossing_parent_images=sum(bool(x['seams']) for x in r.get('parent_candidates',[]))))
    def summary(values):
        return dict(sites=len(values),flanks_true=sum(v['flank_match'] is True for v in values),flanks_false=sum(v['flank_match'] is False for v in values),
            flanks_unresolved=sum(v['flank_match'] is None for v in values),with_P=sum(v['P_images']>0 for v in values),
            with_joint=sum(v['joint_images']>0 for v in values),with_parent_match=sum(v['partial_parent_images']>0 for v in values),
            with_crossing_stop=sum(v['crossing_stop_images']>0 for v in values),with_crossing_parent=sum(v['crossing_parent_images']>0 for v in values),
            unresolved=sum(v['unresolved'] for v in values),P_images=sum(v['P_images'] for v in values),joint_images=sum(v['joint_images'] for v in values))
    return dict(selectors=len(cohort['selectors']),empty_selectors=sum(x['site_key'] is None for x in cohort['selectors']),
        matched_selectors=sum(x['site_key'] is not None for x in cohort['selectors']),unique_sites=len(rows),all=summary(rows),
        by_input_class={k:summary([r for r in rows if r['input_class']==k]) for k in ('single-chunk','cut-or-overlap')},
        by_family={k:summary([r for r in rows if k in r['families']]) for k in ('spatial','cut')},rows=rows,
        independent_replicates=False,population_frequency_estimate=False)


def validate(cohort,predictions,results,vocabulary,report,guard=lambda:None):
    selectors=cohort['selectors'];sites=cohort['sites'];bykey={s['key']:s for s in sites};size=cohort['source_initial']['chars']
    require(len(selectors)<=256 and len(bykey)==len(sites)<=256,'Bounded unique physical sites')
    require(set(results)==set(bykey) and set(predictions)=={s['key'] for s in sites if s['selection']['within_cap']},'No missing or extra sites')
    points=sorted({x for c in report['chunks'] for x in c['input'] if 0<x<size})
    require(points==cohort['cut_points'],'All distinct interior input endpoints')
    queries=[dict(family='spatial',ordinal=i,interval=[i*size//cohort['strata'],(i+1)*size//cohort['strata']]) for i in range(cohort['strata'])]
    queries.extend(dict(family='cut',ordinal=i,point=x) for i,x in enumerate(points))
    require(len(queries)==len(selectors),'Complete fixed selector domain')
    for i,(q,s) in enumerate(zip(queries,selectors)):
        require(s==dict(q,id=i,site_key=s['site_key']),'Fixed selector identity')
        if s['site_key'] is not None:
            require(s['site_key'] in bykey,'Selector references physical site')
            selected=bykey[s['site_key']]['selection']['stop_group'];a,b=selected['start'],selected['stop']
            require((q['interval'][0]<=a<q['interval'][1]) if q['family']=='spatial' else a<q['point']<b,'Selector coordinate predicate')
    literal_support_rows=stop_images=parent_images=0
    for site in sites:
        guard()
        key=site['key'];selection=site['selection'];start,stop=(selection['stop_group'][k] for k in ('start','stop'));r=results[key]
        require(key==f'{start}:{stop}' and r['key']==key,'Physical stop key')
        require(site['selector_ids']==[i for i,q in enumerate(selectors) if q['site_key']==key],'All memberships retained')
        hits=[c for c in report['chunks'] if max(start,c['input'][0])<min(stop,c['input'][1])]
        single=len(hits)==1 and hits[0]['input'][0]<=start<stop<=hits[0]['input'][1]
        require(site['input_chunks']==[c['id'] for c in hits] and site['input_class']==('single-chunk' if single else 'cut-or-overlap'),'Input-only cut class')
        require(selection['within_cap']==(stop-start<=1<<20),'Source literal cap')
        if not selection['within_cap']:
            require(r==dict(status='unresolved',reason='source-context-over-cap',key=key),'Oversize source retained without replacement');continue
        p=predictions[key];prediction(selection,p,vocabulary);images=r['endpoint_images'];require(set(images)==set(p['endpoints']),'All six source anchors')
        for name,e in p['endpoints'].items():
            at=start+e['input_offset'];chunks=[c for c in report['chunks'] if c['input'][0]<=at<c['input'][1]]
            require([x['chunk'] for x in images[name]]==[c['id'] for c in chunks],'Complete endpoint occurrence images')
            for x,c in zip(images[name],chunks):
                require(x['source']==at and x['symbol']==e['symbol'],'Endpoint source identity')
                a,b=x['parent_support'];require(c['input'][0]<=a<=at<b<=c['input'][1],'Endpoint support contains source')
                require(x['status'] in ('copied-retained','copied-trimmed','collapsed-retained','collapsed-trimmed'),'Endpoint fate vocabulary')
                require(x['status'].startswith('copied')==([a,b]==[at,at+1]),'Copied endpoint iff singleton support')
                require(c['output'][0]<=x['output']<c['output'][1] if x['status'].endswith('retained') else x['output'] is None,'Endpoint retention domain')
        allpairs=[]
        for prefix in ('stop','parent'):
            allpairs.append([(a,b) for a in images[prefix+'_open'] for b in images[prefix+'_close']
                             if a['status']==b['status']=='copied-retained' and a['output']<b['output']])
        if any(len(x)>4 for x in allpairs):
            require(r['status']=='unresolved' and r['reason']=='endpoint-pair-cap' and not r['stop_candidates'] and not r['parent_candidates'], 'No truncated endpoint pairs')
            require([r['stop_pair_count'],r['parent_pair_count']]==list(map(len,allpairs)),'Complete capped pair counts');continue
        require(r['status']=='resolved','Resolved site status')
        for prefix,ps in zip(('stop','parent'),allpairs):
            candidates=r[prefix+'_candidates'];require(len(candidates)==len(ps),'All endpoint pair candidates')
            for candidate,(left,right) in zip(candidates,ps):
                guard()
                a,b=left['output'],right['output']+1;span=[a,b]
                require(candidate['span']==span and candidate['open_chunk']==left['chunk'] and candidate['close_chunk']==right['chunk'],'Candidate endpoint identities')
                require(candidate['seams']==[c['output'][1] for c in report['chunks'][:-1] if a<c['output'][1]<b],'Actual H output seams')
                if not candidate['matching']:
                    require(candidate['status']=='re-paired-or-unmatched','Failed endpoint pairing retained');continue
                if b-a>1<<20:
                    require(candidate['status']=='unresolved' and candidate['reason']==prefix+'-image-over-cap','Oversize target retained');continue
                word=candidate['word']
                require(len(word)==b-a and paired(word),'Whole matched target literal, including empty groups')
                if prefix=='stop':
                    stop_images+=1
                    require(candidate['status']=='certified','Complete candidate evidence')
                    literal_support_rows+=support(candidate['backward'],span,[start,stop],p['input_stop_word'],word,report)
                    exact=ordered(candidate['backward'],start,stop);equal=word==p['predicted_stop_word']
                    anchored=all(any(x['status']=='copied-retained' and x['output']==a+e['output_offset'] for x in images[name]) for name,e in p['endpoints'].items())
                    for k,v in dict(ordered_exact_support=exact,equals_global_P=equal,six_anchors=anchored,P_transport=exact and equal and anchored).items():
                        require(candidate[k] is v,'Independent strong predicate '+k)
                    joint=exact and equal and anchored and p['flank_match']
                    require(candidate['joint_complete'] is joint,'Conditional complete transformation')
                    if joint:
                        info=tree.marked(word,p['endpoints']['parent_open']['output_offset'])
                        require(info['content']==vocabulary['contents'][1] and info['path']==vocabulary['old_paths'][0],'Actual anchored c1,g0')
                else:
                    parent_images+=1;match=word==vocabulary['contents'][1]
                    require(candidate['content_match'] is match,'Actual parent content')
                    if not match:
                        require(candidate['status']=='certified-content-mismatch' and candidate['parent_joint'] is False,'Certified content mismatch');continue
                    context=candidate['context']
                    if context['status']!='certified':
                        require(candidate['status']=='unresolved' and candidate['reason']==context['reason'],'Actual context unresolved retained');continue
                    cs,ce=context['span'];cw=context['word'];offset=context['marked_offset'];cg,cr=tree.parse(cw)
                    require(cs<=a<b<=ce and len(cw)==ce-cs<=1<<20 and offset==a-cs and cr==[0],'Bounded actual context interval')
                    info=tree.marked(cw,offset);path=info['path']
                    require(info['content']==word and path==context['path'] and path and not path[-1][3] and all(x[3] for x in path[:-1]),'First nonunique finite actual context')
                    require(path[-1][1]==cg[0]['rank'],'Actual stop includes final path parent')
                    require(candidate['status']=='certified' and candidate['parent_joint']==(path==vocabulary['old_paths'][0]),'Actual parent context criterion')
        require(r['has_unresolved']==any(c['status']=='unresolved' for c in r['stop_candidates']+r['parent_candidates']),'Unresolved propagation')
    return dict(status='verified',sites=len(sites),literal_stop_images=stop_images,literal_parent_images=parent_images,
        independent_literal_support_rows=literal_support_rows,summary=aggregate(cohort,predictions,results),
        independent_literal_parser=True,compressed_decoder_independent=False,compressed_endpoint_primitives_independent=False,
        selector_global_firstness_recomputed_here=False,pairing_failures_recomputed_from_source_here=False)
