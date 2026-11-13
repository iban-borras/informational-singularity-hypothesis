"""B6ba: explicit keep/remove policies for one mixed overlap AND."""
import re

from . import rank_trim_counterfactual as strict

lineage,require=strict.lineage,strict.require


def policies(rope,root,report,admitted,mixed_index,guard=lambda:None):
    rows=admitted['rows'];mixed=next(r for r in rows if r['chunk']==mixed_index)
    require(admitted['status']=='ineligible' and len(rows)==3 and
            all(r['eligible'] for r in rows if r is not mixed) and
            mixed['failure_reasons']==['right_factorizes'],'Exactly one right-boundary mixed failure')
    guard();seam=mixed['right_seam'];a,p=mixed['overlap']
    require(seam['crosses'] and seam['left_last']=='(' and seam['right_first']==')','One crossing leaf')
    start,stop=p-seam['left_tail']-1,p+seam['right_head']+1
    old=report['chunks'][mixed_index];previous=report['chunks'][mixed_index-1]
    require(a<=start<p<stop<=old['input'][1] and stop-start<=10000,'Bounded mixed leaf support')
    leaf=rope.expand(rope.sub(root,start,stop),limit=10000)
    require(re.fullmatch(r'\([01]+\)',leaf) is not None,'Literal eligible mixed leaf')
    bit=str(int('0' not in leaf[1:-1]));q=mixed['overlap_image_chars']-seam['left_tail']-1
    require(0<=q<q+1<=old['drop']<=10000,'Both policies shorten the historical trim')
    chunk=rope.sub(root,*old['input']);pruned,_=rope.prune(chunk)
    require(a+lineage.boundary(rope,chunk,q)==start and a+lineage.boundary(rope,chunk,q+1)==stop,
            'One output symbol has exactly the full mixed support')
    require(rope.expand(rope.sub(pruned,q,q+1),limit=1)==bit,'Literal mixed AND equals chunk output')
    overlap,_=rope.prune(rope.sub(root,a,p));left,_=rope.prune(rope.sub(root,*previous['input']))
    overlap_text=rope.expand(overlap,limit=10000);ell=len(overlap_text)
    require(rope.nodes[left].chars-ell>=previous['drop'],'Previous overlap image fully retained')
    suffix=rope.expand(rope.sub(left,rope.nodes[left].chars-ell,rope.nodes[left].chars),limit=10000)
    prefix=rope.expand(rope.sub(pruned,0,q),limit=10000)
    require(suffix==overlap_text and prefix==overlap_text[:q] and
            overlap_text[q:]==leaf[:p-start],'Pure duplicate prefix and partial previous leaf')
    certificate=dict(chunk=mixed_index,source_leaf=[start,stop],overlap=[a,p],leaf_text=leaf,
        leaf_sha256=strict.digest(leaf),leaf_summary=strict.summary(rope,rope.sub(root,start,stop)),
        overlap_chars=p-start,outside_chars=stop-p,mixed_bit=bit,mixed_output_index=q,
        pure_duplicate_prefix_chars=q,pure_duplicate_prefix_sha256=strict.digest(prefix),
        previous_partial_leaf=overlap_text[q:],keep_drop=q,remove_drop=q+1,
        complete_third_overlap_pure_deduplication=False)
    result={}
    for name,drop in (('keep_mixed',q),('remove_mixed',q+1)):
        insertions=[]
        for row in rows:
            if row is not mixed:
                insertions.append(dict(row,new_drop=row['certified_drop'],policy='certified-pure-duplicate'))
                continue
            node=rope.sub(pruned,drop,old['drop']);text=rope.expand(node,limit=10000)
            u,v=a+lineage.boundary(rope,chunk,drop),a+lineage.boundary(rope,chunk,old['drop'])
            before=strict.summary(rope,rope.sub(root,u,v));after=strict.summary(rope,node)
            require(before['delta']==after['delta'],'Mixed-policy source/output balance')
            insertions.append(dict(chunk=mixed_index,old_drop=old['drop'],new_drop=drop,policy=name,
                inserted_text=text,inserted_sha256=strict.digest(text),inserted_summary=after,
                restored_source=[u,v],restored_source_summary=before,
                insertion_at_factual_output=old['output'][0],pure_duplicate_certified=False))
        result[name]=insertions
    keep,remove=result['keep_mixed'][-1],result['remove_mixed'][-1]
    require(keep['chunk']==remove['chunk']==mixed_index and
            keep['inserted_text']==bit+remove['inserted_text'],'Policies differ only by the leading mixed bit')
    return certificate,result


def assemble(rope,root,report,insertions,guard=lambda:None):
    replacements={r['chunk']:r for r in insertions}
    require(len(replacements)==len(insertions)==3,'Three unique joint trim replacements')
    parts=[];records=[];offset=0
    for row in report['chunks']:
        guard();node,_=rope.prune(rope.sub(root,*row['input']))
        require(lineage.counts(rope,node)==row['pruned_counts'],'Unchanged pretrim counts')
        change=replacements.get(row['id']);drop=change['new_drop'] if change else row['drop']
        if change:
            require(0<=drop<=row['drop'] and change['old_drop']==row['drop'],'Declared trim decrease')
            actual=rope.expand(rope.sub(node,drop,row['drop']),limit=10000)
            require(actual==change['inserted_text'] and strict.digest(actual)==change['inserted_sha256'],
                    'Exact declared insertion at selected trim')
        kept=rope.sub(node,drop,rope.nodes[node].chars)
        records.append(dict(row,drop=drop,removed_counts=lineage.counts(rope,node,0,drop),
            retained_counts=lineage.counts(rope,kept),output=[offset,offset+rope.nodes[kept].chars]))
        parts.append(kept);offset=records[-1]['output'][1]
    out=rope.join(parts);following=dict(report,chunks=records,output_counts=lineage.counts(rope,out))
    totals={k:sum(r['inserted_summary'][k] for r in insertions) for k in ('chars','bits','ones','delta')}
    require(all(following['output_counts'][k]==report['output_counts'][k]+totals[k]
                for k in lineage.profile.FIELDS),'Whole output insertion balance')
    changed=[r['id'] for old,r in zip(report['chunks'],records) if old['drop']!=r['drop']]
    require(set(changed)<=set(replacements),'Only the three declared trims change')
    return out,following,dict(changed_chunks=changed,inserted_totals=totals)
