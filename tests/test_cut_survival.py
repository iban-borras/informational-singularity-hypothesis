import re

import pytest

from v2.predictive_growth import cut_survival as core, copy_reactivation as response
from v2.predictive_growth.historical_bridge_certificate import model_text
from v2.predictive_growth.module_mobility_oracle import Source
from v2.predictive_growth.ordered_provenance_oracle import source, hybrid


D = [61,67,81,85,103,105]
A = '('+'0'*127+')'
B = ''.join('1' if i in D else x for i,x in enumerate(A))


def prune(s):
    return re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0])),s)


def mismatches(a,b,overlap,ordinal=1):
    x,y = prune(a),prune(b)
    assert len(x)==len(y)
    drop = overlap if ordinal and len(x)>overlap else 0
    return [i+drop for i,(u,v) in enumerate(zip(x[drop:],y[drop:])) if u!=v]


def test_conditional_regions_against_literal_pruning():
    O = 10000
    for row in core.cut_map(D,len(A),O)['cuts']:
        c = row['cut']
        for region in row['prefix_regions']:
            lo,hi = region['q_min'],region['q_max']
            samples = {lo,O+len(A)} if hi is None else {lo,hi,(lo+hi)//2}
            for q in samples:
                actual = mismatches('0'*q+A[:c],'0'*q+B[:c],O)
                assert actual==[q+d for d in region['retained']]
        for region in row['suffix_regions']:
            lo,hi = region['r_min'],region['r_max']
            samples = {lo,O+len(A)} if hi is None else {lo,hi,(lo+hi)//2}
            for r in samples:
                assert mismatches(A[c:]+'0'*r,B[c:]+'0'*r,O)==[d-c for d in region['retained']]
        assert mismatches(A[:c],B[:c],O,0)==row['untrimmed_prefix']
        assert mismatches(A[c:],B[c:],O,0)==[d-c for d in row['untrimmed_suffix']]


def test_every_proper_nonempty_subinterval():
    for lo in range(len(A)):
        for hi in range(lo+1,len(A)+1):
            if (lo,hi)==(0,len(A)): continue
            assert mismatches(A[lo:hi],B[lo:hi],10000)==[d-lo for d in D if lo<=d<hi]
    assert prune(A)==prune(B)=='0'


def test_all_scaled_constructions_against_complete_literal_H():
    geometry = (4096,512,150)
    specs = core.cases(len(A),geometry[2])
    assert len(specs)==643 and len({s['name'] for s in specs})==643
    for spec in specs:
        g,start = core.build(A,spec,geometry)
        text = model_text(g,g.root)
        assert text[start:start+len(A)]==A
        cert = response.certify(g,g.root,start,A,B,geometry)
        response.verify(Source(g.encode(16 << 20)),cert,A,B,start,geometry)
        core.check_prediction(cert,core.prediction(D,len(A),spec,geometry[2]),start)
        x,schedule = hybrid(source(text,'x'),geometry,'H')
        y,_ = hybrid(source(text[:start]+B+text[start+len(A):],'y'),geometry,'H')
        assert len(x)==len(y)
        differing = [i for i,(u,v) in enumerate(zip(x,y)) if u['symbol']!=v['symbol']]
        positions = []
        for image in cert['images']:
            if image['mode']!='retained-copy': continue
            chunk = next(c for c in cert['coverage']['affected_chunks']
                         if (c['block'],c['ordinal'])==(image['block'],image['chunk']))
            s = next(s for s in schedule if s[3:5]==[chunk['start'],chunk['stop']])
            p = s[6]+image['retained_offset']
            assert x[p]['kind']=='copied' and x[p]['char']==image['input_char']
            positions.append(p)
        assert differing==positions


@pytest.mark.parametrize('a,b',[('(11)','(10)'),('(00)','(00)'),('(0())','(1())')])
def test_pair_domain_rejected(a,b):
    with pytest.raises(ValueError): core.delta(a,b)
