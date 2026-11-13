"""B6em sufficient simultaneous-erasure proof from saved cut prefixes."""

def images(blocks, start, stop, size, geometry):
    outer,inner,overlap=geometry
    assert outer>0 and 0<overlap<inner and 0<=start+1<stop-1<=size
    cursor=0;found=[]
    for bi,block in enumerate(blocks):
        assert block['start']==cursor
        end=min(cursor+outer,size);full=end-cursor==outer
        assert block['read_stop']==end and block['full_read']==full
        last=block['last_local_zero']
        assert (type(last) is int and 0<=last<=outer) if full else last is None
        cut=(last or end-cursor) if full else end-cursor
        assert cut>0 and block['process_stop']==cursor+cut
        a=cursor;j=0
        while a<cursor+cut:
            z=min(a+inner,cursor+cut)
            if max(a,start+1)<min(z,stop-1):
                found.append(dict(block=bi,ordinal=j,start=a,stop=z,
                    contains_leaf=a<=start and stop<=z,margin=min(start-a,z-stop)))
            a=z-overlap if z<cursor+cut else z;j+=1
        cursor+=cut
    assert cursor>=stop and found
    return found


def compatible(a,b):
    return (len(a)==len(b) and a.startswith('(') and a.endswith(')')
        and b.startswith('(') and b.endswith(')') and set(a[1:-1])<=set('01')
        and set(b[1:-1])<=set('01') and bool(a[1:-1]) and ('0' in a)==('0' in b))


def fixtures():
    block=dict(start=0,read_stop=30,process_stop=30,last_local_zero=None,full_read=False)
    assert all(x['contains_leaf'] for x in images([block],2,5,30,(40,10,2)))
    assert not all(x['contains_leaf'] for x in images([block],8,12,30,(40,10,2)))
    assert len(images([block],8,11,30,(40,10,2)))==2
    bad=dict(block,start=1)
    try:images([bad],2,5,30,(40,10,2))
    except AssertionError:pass
    else:raise AssertionError('Gap accepted')
    assert compatible('(010)','(100)')
    assert not compatible('(010)','(111)')
    return dict(status='passed',fixtures=6)
