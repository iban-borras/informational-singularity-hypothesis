"""B6eq directed exact response certificates in the actual initial frame."""
from collections import Counter
from .historical_bridge_certificate import require


def schedule(rope, root, geometry, guard=lambda: None):
    outer,inner,overlap=geometry;size=rope.nodes[root].chars;pos=0;blocks=[];chunks=[]
    while pos<size:
        guard();end=min(pos+outer,size);node=rope.sub(root,pos,end)
        cut=(rope.last_prefix_depth(node) or end-pos) if end-pos==outer else end-pos
        stop=pos+cut;blocks.append([pos,end,stop]);a=pos;j=0
        while a<stop:
            z=min(a+inner,stop);chunks.append(dict(id=len(chunks),block=len(blocks)-1,ordinal=j,start=a,stop=z))
            a=z-overlap if z<stop else z;j+=1
        pos=stop
    return dict(blocks=blocks,chunks=chunks,input_chars=size,geometry=list(geometry))


def assess(rope,frame,control,plan,cache,guard=lambda:None):
    ledger=[];overlap=plan['geometry'][2]
    for si,s in enumerate(control['sites']):
        a,z=s['start']+1,s['stop']+1
        require(rope.expand(rope.sub(frame,a,z),limit=512)==s['word'],'Actual frame leaf binding')
        for d in control['differences']:
            p=a+d;covered=0
            for c in plan['chunks']:
                if not c['start']<=p<c['stop']:continue
                guard();covered+=1
                row=dict(site=si,copy=s['copy'],origin=s['origin'],local_offset=d,input_position=p,chunk=c['id'])
                if c['start']<=a and z<=c['stop']:
                    row.update(mode='collapsed-same-and',pruned_chars=None,post_prune_offset=None,drop=None,retained_offset=None)
                else:
                    key=c['id']
                    if key not in cache:
                        pruned,_=rope.prune(rope.sub(frame,c['start'],c['stop']));cache[key]=rope.nodes[pruned].chars
                    n=cache[key];prefix,_=rope.prune(rope.sub(frame,c['start'],p));q=rope.nodes[prefix].chars
                    drop=overlap if c['ordinal'] and n>overlap else 0
                    require(0<=q<n,'Copied position inside pruned chunk')
                    row.update(mode='retained-copy' if q>=drop else 'trimmed-copy',pruned_chars=n,post_prune_offset=q,drop=drop,retained_offset=q-drop if q>=drop else None)
                ledger.append(row)
            require(covered>0,'Changed bit covered')
    retained=[(r['chunk'],r['retained_offset']) for r in ledger if r['mode']=='retained-copy']
    require(len(retained)==len(set(retained)),'Distinct output images')
    return dict(ledger=ledger,result=dict(status='response-certified' if retained else 'erasure-certified',
        output_hamming_distance=len(retained),whole_H_output_equal=not retained,unresolved_images=0,
        image_counts=dict(Counter(r['mode'] for r in ledger)),retained_output_keys=[list(x) for x in retained]))


def fixtures():
    import re
    from .historical_rope import Rope,legacy_hybrid_pass
    from .all_candidate_responses import control
    cases=0
    for word in ['(01)(10)','((01)1)(10)','(01)((10)0)']:
        a=word.index('(01)');b=word.index('(10)');n=len(word)
        ctl=control([dict(origin=[a,a+4],word='(01)',target=True,observed_sites=[]),dict(origin=[b,b+4],word='(10)',target=False,observed_sites=[])],[0,1],n)
        w=word+'0('+word+')1';changed=list(w)
        for s in ctl['sites']:changed[s['start']:s['stop']]=ctl['words'][1-s['origin']]
        f='('+w+'0)1';alt='('+''.join(changed)+'0)1'
        for geometry in [(8,5,2),(100,7,2),(100,100,2)]:
            rope=Rope();root=rope.text(f);plan=schedule(rope,root,geometry);ans=assess(rope,root,ctl,plan,{})
            def literal(text):
                out=[]
                for c in plan['chunks']:
                    p=re.sub(r'\(([01]+)\)',lambda m:str(int('0' not in m[1])),text[c['start']:c['stop']])
                    out.append(p[geometry[2]:] if c['ordinal'] and len(p)>geometry[2] else p)
                return ''.join(out)
            x,y=literal(f),literal(alt);assert len(x)==len(y)
            assert sum(a!=b for a,b in zip(x,y))==ans['result']['output_hamming_distance']
            actual,_,_=legacy_hybrid_pass(rope,root,*geometry);assert rope.expand(actual)==x
            cases+=1
    return dict(status='passed',fixtures=cases)
