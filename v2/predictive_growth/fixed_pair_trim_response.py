"""B6eo copied-position trim arithmetic, no historical I/O."""


def copied_image(position,row,pruned_chars,ordinal,overlap):
    a,z=row['input_chars'];q=row['pre_offset']
    assert a<=position<z and row['kind']=='partial-leaf-copy' and row['support'] is None
    assert 0<=q and q+z-a<=pruned_chars
    drop=overlap if ordinal>0 and pruned_chars>overlap else 0
    assert row['drop']==drop
    assert row['kept_from']==min(z,a+max(0,drop-q))
    assert row['retained']==(q+z-a>drop)
    offset=q+position-a;assert 0<=offset<pruned_chars
    return dict(post_prune_offset=offset,drop=drop,retained_offset=offset-drop if offset>=drop else None,
        mode='retained-copy' if offset>=drop else 'trimmed-copy')


def memberships(position,chunks):
    return [c for c in chunks if c['start']<=position<c['stop']]


def complete_leaf(a,z,chunk):
    return chunk['start']<=a and z<=chunk['stop']


def fixtures():
    import re
    def row(q,drop):return dict(input_chars=[100,110],pre_offset=q,kind='partial-leaf-copy',support=None,drop=drop,
        kept_from=min(110,100+max(0,drop-q)),retained=q+10>drop)
    assert copied_image(105,row(20,10),50,1,10)['retained_offset']==15
    assert copied_image(105,row(0,10),50,1,10)['mode']=='trimmed-copy'
    assert copied_image(105,row(5,10),50,1,10)['retained_offset']==0
    assert copied_image(105,row(0,0),10,1,10)['mode']=='retained-copy'
    chunks=[dict(start=0,stop=10),dict(start=8,stop=18)]
    assert len(memberships(9,chunks))==2
    prune=lambda text:re.sub(r'\(([01]+)\)',lambda m:str(int('0' not in m[1])),text)
    assert complete_leaf(2,8,chunks[0]) and prune('((001)1)')==prune('((010)1)')=='(01)'
    return dict(status='passed',fixtures=6)
