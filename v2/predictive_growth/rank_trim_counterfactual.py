"""B6az: change only selected trims, after exact retained-duplicate certification."""
import hashlib
import re

from . import rank_group_lineage as lineage
from . import certified_trim
from .first_divergence import Engine
from .historical_bridge_certificate import require


def summary(rope,root):
    n=rope.nodes[root]
    return {k:getattr(n,k) for k in ('chars','bits','ones','delta','low','high')}


def digest(text):return hashlib.sha256(text.encode('ascii')).hexdigest().upper()


def admission(rope,root,report,selected,guard=lambda:None):
    require(len(set(selected))==len(selected) and list(selected)==sorted(selected), 'Unique ordered intervention targets')
    e=Engine(rope,True);rows=[]
    for index in selected:
        guard();require(0<index<len(report['chunks']),'Selected nonfirst chunk exists')
        old,previous=report['chunks'][index],report['chunks'][index-1]
        a,b=old['input'];u,p=previous['input'];overlap=p-a
        require(old['id']==index and previous['id']==index-1 and old['nonfirst'] and
                u<a<p<b and 0<overlap<=10000,'Adjacent selected overlap domain')
        left=certified_trim.seam(e,root,u,a,p);right=certified_trim.seam(e,root,a,p,b)
        lnode,_=rope.prune(rope.sub(root,u,p));rinput=rope.sub(root,a,b);rnode,_=rope.prune(rinput)
        require(rope.nodes[lnode].chars==previous['pruned_chars'] and rope.nodes[rnode].chars==old['pruned_chars'],'Factual pruned fragment binding')
        overlap_input=rope.expand(rope.sub(root,a,p),limit=10000)
        literal=re.sub(r'\(([01]+)\)',lambda m:str(int('0' not in m[1])),overlap_input)
        overlap_node,_=rope.prune(rope.sub(root,a,p));ell=rope.nodes[overlap_node].chars
        require(rope.expand(overlap_node,limit=10000)==literal,'Independent literal overlap P')
        conditions=dict(left_factorizes=not left['crosses'],right_factorizes=not right['crosses'],
            historical_trim=old['drop']==overlap,left_image_retained=rope.nodes[lnode].chars-ell>=previous['drop'],
            no_trim_increase=ell<=old['drop'])
        row=dict(chunk=index,overlap=[a,p],old_drop=old['drop'],proposed_drop=ell,
            left_seam=left,right_seam=right,conditions=conditions,eligible=all(conditions.values()),
            failure_reasons=[k for k,v in conditions.items() if not v],
            overlap_input_sha256=digest(overlap_input),overlap_image_sha256=digest(literal),
            overlap_image_chars=ell)
        if row['eligible']:
            left_text=rope.expand(rope.sub(lnode,rope.nodes[lnode].chars-ell,rope.nodes[lnode].chars),limit=10000)
            right_text=rope.expand(rope.sub(rnode,0,ell),limit=10000)
            require(left_text==right_text==literal,'Full retained duplicate-image equality')
            restored=rope.sub(rnode,ell,old['drop']);text=rope.expand(restored,limit=10000)
            source_a=a+lineage.boundary(rope,rinput,ell)
            source_b=a+lineage.boundary(rope,rinput,old['drop'])
            require(source_a==p,'Restoration starts after the duplicate input overlap')
            source_node=rope.sub(root,source_a,source_b)
            require(rope.nodes[source_node].delta==rope.nodes[restored].delta,'P preserves restored parenthesis balance')
            row.update(certified_drop=ell,inserted_text=text,inserted_sha256=digest(text),
                inserted_summary=summary(rope,restored),restored_source=[source_a,source_b],
                restored_source_summary=summary(rope,source_node),
                insertion_at_factual_output=old['output'][0],duplicate_image_literal_verified=True)
        rows.append(row)
    return dict(status='eligible' if all(r['eligible'] for r in rows) else 'ineligible',rows=rows,
                joint_only=True,partial_intervention_allowed=False)


def assemble(rope,root,report,admitted,guard=lambda:None):
    require(admitted['status']=='eligible' and all(r['eligible'] for r in admitted['rows']), 'All selected trims must be certified')
    replacements={r['chunk']:r for r in admitted['rows']};parts=[];records=[];offset=0
    for row in report['chunks']:
        guard();node,_=rope.prune(rope.sub(root,*row['input']))
        require(lineage.counts(rope,node)==row['pruned_counts'],'Identical pretrim word counts')
        drop=replacements[row['id']]['certified_drop'] if row['id'] in replacements else row['drop']
        kept=rope.sub(node,drop,rope.nodes[node].chars)
        updated=dict(row,drop=drop,removed_counts=lineage.counts(rope,node,0,drop),
                     retained_counts=lineage.counts(rope,kept),output=[offset,offset+rope.nodes[kept].chars])
        parts.append(kept);records.append(updated);offset=updated['output'][1]
    out=rope.join(parts)
    changed=[r['id'] for old,r in zip(report['chunks'],records) if old['drop']!=r['drop']]
    require(set(changed)<=set(replacements),'Only selected trims changed')
    following=dict(report,chunks=records,output_counts=lineage.counts(rope,out))
    delta={k:sum(r['inserted_summary'][k] for r in admitted['rows']) for k in ('chars','bits','ones','delta')}
    require(all(following['output_counts'][k]==report['output_counts'][k]+delta[k] for k in lineage.profile.FIELDS),'Complete insertion count balance')
    return out,following,dict(changed_chunks=changed,inserted_totals=delta)


def shifted(position,admitted):
    return position+sum(r['inserted_summary']['chars'] for r in admitted['rows'] if r['insertion_at_factual_output']<=position)


def endpoint_pair(rope,source,report,source_endpoints):
    images=[lineage.forward_endpoint(rope,source,report,pos,symbol) for pos,symbol in zip(source_endpoints,'()')]
    require(all(len(v)==1 and v[0]['status']=='copied-retained' for v in images),'Unique copied retained target endpoints')
    return images,[images[0][0]['output'],images[1][0]['output']+1]


def verify_saved_insertions(factual_raw,adjusted_raw,insertions,budget,guard=lambda:None):
    """Separate exact-word algebra: no Rope or H operation in this saved-word check."""
    from .source_provenance_verify import Arena
    from .interiteration_lineages_binary import binary
    arena=Arena(guard,limit=8000000)
    _,left,lr=binary(factual_raw,arena,budget)
    _,right,rr=binary(adjusted_raw,arena,budget)
    source,target=left[lr],right[rr];size=arena.sums[source][0];parts=[];cursor=0
    for row in insertions:
        pos=row['insertion_at_factual_output'];text=row['inserted_text']
        require(cursor<=pos<=size and set(text)<=set('01()') and len(text)<=10000,'Bounded ordered literal insertions')
        require(digest(text)==row['inserted_sha256'],'Recorded insertion identity')
        parts.append(arena.sub(source,cursor,pos))
        atoms=[arena.add(3,(1,int(c))) if c in '01' else arena.add(1 if c=='(' else 2) for c in text]
        parts.append(arena.join(atoms));cursor=pos;guard()
    parts.append(arena.sub(source,cursor,size));expected=arena.join(parts)
    arena.equal(expected,target)
    return dict(method='separate-exact-word-equality-from-literal-insertions',arena_nodes=len(arena.nodes),
        split_pairs=len(arena.equal_pairs),factual_summary=list(arena.sums[source]),adjusted_summary=list(arena.sums[target])),arena,source,target
