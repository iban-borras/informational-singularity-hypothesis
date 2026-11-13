"""B6er bounded prefix and joint four-bit response; no complete H generation."""
from .historical_bridge_certificate import require


def prefix_certificate(rope,frame,chunks,inner=500000000,overlap=10000,cap=8,guard=lambda:None):
    prefix=0;segments=[];last_short=last_all=None
    for c in chunks[:cap]:
        guard();part,_=rope.prune(rope.sub(frame,c['start'],c['stop']));n=rope.nodes[part].chars
        drop=overlap if c['ordinal'] and n>overlap else 0
        kept=rope.sub(part,drop,n);start=rope.nodes[prefix].chars;prefix=rope.cat(prefix,kept)
        segments.append(dict(chunk=c['id'],pruned_chars=n,drop=drop,output=[start,rope.nodes[prefix].chars]))
        if rope.nodes[prefix].chars>=inner:
            last_short=rope.last_prefix_depth(rope.sub(prefix,0,inner));last_all=rope.last_prefix_depth(prefix)
            if last_short in (None,0) or (last_all is not None and last_all>=inner):
                return prefix,dict(status='certified',segments=segments,prefix_chars=rope.nodes[prefix].chars,
                    last_zero_through_inner=last_short,last_zero_in_prefix=last_all,
                    proof='no-positive-zero-through-inner' if last_short in (None,0) else 'zero-at-or-after-inner')
    return prefix,dict(status='unresolved',reason='no-outer-coverage-proof-within-eight-chunks',segments=segments,
        prefix_chars=rope.nodes[prefix].chars,last_zero_through_inner=last_short,last_zero_in_prefix=last_all)


def response(rope,prefix,changes,inner=500000000,overlap=10000,guard=lambda:None):
    require(all(0<=x['position']<inner-overlap and x['original']!=x['replacement'] for x in changes),'Only first second-pass chunk')
    root=rope.sub(prefix,0,inner);groups={}
    for change in changes:
        guard();p=change['position'];require(rope.expand(rope.sub(root,p,p+1),1)==change['original'],'First-pass actual bit')
        left=rope.nodes[rope.sub(root,0,p)];right=rope.nodes[rope.sub(root,p+1,inner)]
        leaf=left.last=='(' and right.first==')'
        a,z=(p-left.tail-1,p+right.head+2) if leaf else (p,p+1)
        key=('and' if leaf else 'copy',a,z)
        groups.setdefault(key,[]).append(change)
    ledger=[]
    for (kind,a,z),items in sorted(groups.items()):
        guard();before=after=None
        if kind=='and':
            node=rope.nodes[rope.sub(root,a+1,z-1)];require(node.bits==z-a-2,'Primitive support')
            before=node.bits-node.ones;after=before+sum(int(x['original'])-int(x['replacement']) for x in items)
            require(0<=after<=node.bits,'Joint zero count')
            old,new=int(before==0),int(after==0)
        else:
            require(len(items)==1,'Distinct copied input');old,new=int(items[0]['original']),int(items[0]['replacement'])
        pruned,_=rope.prune(rope.sub(root,0,a));q=rope.nodes[pruned].chars
        ledger.append(dict(kind=kind,input=[a,z],changes=items,zeros_original=before,zeros_replacement=after,
            original_output=old,replacement_output=new,output_position=q,changed=old!=new,drop=0))
    keys=[x['output_position'] for x in ledger if x['changed']];require(len(keys)==len(set(keys)),'Distinct changed outputs')
    return dict(status='response-certified' if keys else 'erasure-certified',distance=len(keys),whole_second_H_equal=not keys,
        changed_output_positions=keys,ledger=ledger,covering_chunks=[0])


def fixtures():
    import re
    from .historical_rope import Rope
    cases=0
    for word,points in [('(0011)1111',[1,2]),('(0011)1111',[1,3]),('(0001)1111',[1,2]),('001111111',[0,1]),('((01)11)1',[2,3]),('(0011',[1,2]),('0011)11',[0,1])]:
        rope=Rope();root=rope.text(word);changes=[dict(position=p,original=word[p],replacement=str(1-int(word[p]))) for p in points]
        actual=response(rope,root,changes,len(word),1);alt=list(word)
        for x in changes:alt[x['position']]=x['replacement']
        prune=lambda w:re.sub(r'\(([01]+)\)',lambda m:str(int('0' not in m[1])),w)
        x,y=prune(word),prune(''.join(alt));assert len(x)==len(y)
        assert actual['distance']==sum(a!=b for a,b in zip(x,y));cases+=1
    for text,inner,expected in [('(111111',5,'no-positive-zero-through-inner'),('((1111))111',3,'zero-at-or-after-inner'),('(111)',5,None)]:
        rope=Rope();root=rope.text(text)
        _,cert=prefix_certificate(rope,root,[dict(id=0,start=0,stop=len(text),ordinal=0)],inner,1,1)
        assert cert.get('proof')==expected
        assert cert['status']==('certified' if expected else 'unresolved');cases+=1
    return dict(status='passed',fixtures=cases,joint_and_cases=True,coverage_branches=True)
