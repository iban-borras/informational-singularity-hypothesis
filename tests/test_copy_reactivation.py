from copy import deepcopy
from itertools import product
import re
import pytest

from v2.predictive_growth import copy_reactivation as core
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.module_mobility_oracle import Source
from v2.predictive_growth.ordered_provenance_oracle import source, hybrid


def check(text,start,a,b,geometry):
    g = word(text)
    cert = core.certify(g,g.root,start,a,b,geometry)
    core.verify(Source(g.encode(16 << 20)),cert,a,b,start,geometry)
    x,schedule = hybrid(source(text,'x'),geometry,'H')
    y,_ = hybrid(source(text[:start]+b+text[start+len(a):],'y'),geometry,'H')
    assert len(x) == len(y)
    delta = [i for i,(u,v) in enumerate(zip(x,y)) if u['symbol'] != v['symbol']]
    assert cert['output_difference_count'] == len(delta)
    positions = []
    for row in cert['images']:
        if row['retained_offset'] is None: continue
        c = next(c for c in cert['coverage']['affected_chunks'] if (c['block'],c['ordinal']) == (row['block'],row['chunk']))
        s = next(s for s in schedule if s[3:5] == [c['start'],c['stop']])
        i = s[6]+row['retained_offset']
        assert x[i]['kind'] == 'copied' and x[i]['char'] == row['input_char']
        positions.append(i)
    assert positions == delta
    return cert


@pytest.mark.parametrize('geometry',[(20,10,1),(20,3,1),(4,3,2),(7,5,1),(9,6,5)])
def test_complete_small_responses(geometry):
    contexts=[('',''),('0','1'),('(','))'),(')0','(('),('(01)','(10)'),
              ('000000','11111'),('((1)','0))'),('()','()')]
    for n in (2,3):
        bits=[''.join(x) for x in product('01',repeat=n) if '0' in x]
        for a,b in product(bits,repeat=2):
            if a==b:continue
            a,b='('+a+')','('+b+')'
            for left,right in contexts:check(left+a+right,len(left),a,b,geometry)


def test_independent_length_summary_all_small_words_and_prefixes():
    for n in range(6):
        for chars in product('01()',repeat=n):
            text=''.join(chars);g=word(text);length=core.PrunedLengths(Source(g.encode(16 << 20)))
            for a in range(n+1):
                for b in range(a,n+1):
                    expected=re.sub(r'\([01]+\)',lambda m:'0' if '0' in m[0] else '1',text[a:b])
                    assert length.length(a,b)==len(expected)


def test_erasure_sensitivity_and_trim_controls():
    erased=check('(01)',0,'(01)','(10)',(20,10,1))
    active=check('(01)',0,'(01)','(10)',(20,3,1))
    assert erased['output_difference_count']==0 and active['output_difference_count']>0
    assert any(r['mode']=='trimmed-copy' for r in active['images'])
    assert any(r['mode']=='retained-copy' for r in active['images'])
    assert active['future_pure_H_equal'] is None


@pytest.mark.parametrize('field',['count','image','drop','coverage'])
def test_corruption_rejected(field):
    g=word('(01)');c=core.certify(g,g.root,0,'(01)','(10)',(20,3,1));bad=deepcopy(c)
    if field=='count':bad['output_difference_count']=0
    elif field=='image':bad['images'][0]['retained_offset']=99
    elif field=='drop':bad['partial_chunks'][0]['drop']=99
    else:bad['coverage']['affected_chunks'].pop()
    with pytest.raises(ValueError):core.verify(Source(g.encode(16 << 20)),bad,'(01)','(10)',0,(20,3,1))


def test_selector_is_fixed_and_checks_binding():
    common=dict(class_key='x',score_id='1',grammar_root='2',content_roots='[3]',first_offset_char='4',mismatched_cores='1')
    rows=[dict(common,start_char=str(i),member=str(i)) for i in (30,10,20)]
    assert core.select(rows,rows[1])==rows[2]
    with pytest.raises(ValueError):core.select([rows[1]],rows[1])
    rows[2]['score_id']='9'
    with pytest.raises(ValueError):core.select(rows,rows[1])
