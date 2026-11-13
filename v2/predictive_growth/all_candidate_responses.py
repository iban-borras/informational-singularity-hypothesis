"""B6ep all frozen candidates; missing maps are explicit per-image unknowns."""
from collections import Counter
from . import fixed_pair_trim_response as prior
from .historical_bridge_certificate import require


def control(origins,pair,n):
    chosen=[origins[i] for i in pair];words=[x['word'] for x in chosen]
    require(len(pair)==2 and pair[0]<pair[1] and words[0]!=words[1] and len(words[0])==len(words[1]),'Distinct compatible pair')
    require(all(3<=len(w)<=512 and w[0]=='(' and w[-1]==')' and set(w[1:-1])<=set('01') and '0' in w for w in words),'Complete AND0 leaves')
    require(words[0].count('1')==words[1].count('1') and any(o['target'] for o in chosen),'Fixed inventory and target')
    sites=[]
    for i,o in enumerate(chosen):
        a,z=o['origin'];require(0<=a<z<=n and z-a==len(words[i]),'Frontier range')
        for seen in o['observed_sites']:
            require(seen['word']==words[i] and (seen['start'],seen['stop']) in [(a,z),(a+n+2,z+n+2)],'Observed-copy consensus')
        for copy,offset in [(1,0),(2,n+2)]:sites.append(dict(origin=i,copy=copy,start=a+offset,stop=z+offset,word=words[i]))
    ordered=sorted(sites,key=lambda s:s['start']);require(all(a['stop']<=z['start'] for a,z in zip(ordered,ordered[1:])),'Four disjoint images')
    return dict(origin_indices=pair,origins=[o['origin'] for o in chosen],words=words,sites=sites,
        differences=[i for i,(a,b) in enumerate(zip(*words)) if a!=b],assignments=[[0,1],[1,0]],inventory_per_copy={'0':1,'1':1})


def assess(selected,chunks,windows,bychunk,guard=lambda:None):
    words=selected['words'];sites=selected['sites'];differences=selected['differences'];ledger=[];points=[]
    for si,s in enumerate(sites):
        for d in differences:
            guard();position=s['start']+d;points.append(position);members=prior.memberships(position,chunks)
            require(bool(members),'All changed inputs covered')
            for c in members:
                row=dict(site=si,origin=s['origin'],copy=s['copy'],input_position=position,local_offset=d,chunk=c,
                    original=words[s['origin']][d],replacement=words[1-s['origin']][d])
                if prior.complete_leaf(s['start'],s['stop'],c):
                    row.update(mode='collapsed-same-and',leaf_and=0,post_prune_offset=None,drop=None,retained_offset=None,evidence=None)
                else:
                    pack=bychunk.get(c['id']);matches=[]
                    if pack:
                        require(pack['chunk']==c,'Same chunk geometry')
                        for g in pack['groups']:
                            a,z=g['input_chars']
                            if a<=position<z:
                                require(g['chunk']==c['id'] and g['kind']=='partial-leaf-copy','Partial copied leaf')
                                w=windows[g['window']];checks=[v for v in pack['verification'] if v['window']==w['id']]
                                require(max(c['start'],w['start'])<=a<z<=min(c['stop'],w['stop']),'Map span')
                                require(len(checks)==1 and checks[0]['status']=='verified' and checks[0]['groups']==sum(x['window']==w['id'] for x in pack['groups']),'Saved replay')
                                require(w['start']<=position<w['stop'] and w['text'][position-w['start']]==row['original'],'Cached source bit')
                                mapped=prior.copied_image(position,g,pack['pruned_chars'],c['ordinal'],10000)
                                require(mapped['drop']==pack['drop'],'Pack/group drop')
                                matches.append((mapped,dict(window=w['id'],group=g,pruned_chars=pack['pruned_chars'])))
                    if not matches:
                        row.update(mode='unresolved-map',leaf_and=None,post_prune_offset=None,drop=None,retained_offset=None,
                            evidence=None,missing_reason='chunk-not-mapped' if pack is None else 'position-not-mapped')
                    else:
                        require(all(m[0]==matches[0][0] for m in matches),'Duplicate map agreement')
                        row.update(matches[0][0],leaf_and=None,evidence=[m[1] for m in matches])
                ledger.append(row)
    require(len(points)==len(set(points))==4*len(differences),'Complete distinct physical differences')
    require(len(ledger)==len({(r['chunk']['id'],r['input_position']) for r in ledger}),'Unique image keys')
    retained=[(r['chunk']['id'],r['retained_offset']) for r in ledger if r['mode']=='retained-copy'];require(len(retained)==len(set(retained)),'Distinct output positions')
    counts=dict(Counter(r['mode'] for r in ledger));unknown=counts.get('unresolved-map',0)
    result=dict(status='unresolved' if unknown else 'response-certified' if retained else 'erasure-certified',
        changed_input_bits=len(points),image_count=len(ledger),image_counts=counts,unresolved_images=unknown,
        known_retained_images=len(retained),output_hamming_distance=None if unknown else len(retained),
        whole_H_output_equal=None if unknown else not retained,retained_output_keys=[list(k) for k in retained])
    return dict(result=result,ledger=ledger)


def fixtures():
    prior.fixtures();words=['(01)','(10)'];sites=[dict(origin=i,copy=c,start=a,stop=a+4,word=words[i]) for i,c,a in [(0,1,0),(0,2,40),(1,1,20),(1,2,60)]]
    s=dict(words=words,sites=sites,differences=[1,2]);c0=dict(id=0,start=0,stop=80,ordinal=0);c1=dict(id=1,start=2,stop=80,ordinal=1)
    assert assess(s,[c0],{}, {})['result']['status']=='erasure-certified'
    assert assess(s,[c0,c1],{}, {})['result']['status']=='unresolved'
    g=dict(window='w',chunk=1,input_chars=[2,3],kind='partial-leaf-copy',support=None,pre_offset=0,drop=0,kept_from=2,retained=True)
    pack=dict(chunk=c1,pruned_chars=60,drop=0,groups=[g],verification=[dict(window='w',status='verified',groups=1)])
    out=assess(s,[c0,c1],{'w':dict(id='w',start=0,stop=4,text='(01)')},{1:pack})
    assert out['result']['status']=='response-certified' and out['result']['output_hamming_distance']==1
    absent=dict(pack,groups=[],verification=[])
    out=assess(s,[c0,c1],{}, {1:absent})
    assert out['result']['status']=='unresolved' and any(r.get('missing_reason')=='position-not-mapped' for r in out['ledger'])
    c2=dict(id=2,start=22,stop=80,ordinal=2)
    out=assess(s,[c0,c1,c2],{'w':dict(id='w',start=0,stop=4,text='(01)')},{1:pack})
    assert out['result']['known_retained_images']==1 and out['result']['unresolved_images']==1
    assert out['result']['output_hamming_distance'] is None and out['result']['whole_H_output_equal'] is None
    return dict(status='passed',fixtures=11)
