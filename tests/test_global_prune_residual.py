from copy import deepcopy
from itertools import product
import re
import pytest
from v2.predictive_growth import global_prune_residual as study


def counts(s):return dict(chars=len(s),bits=sum(c in '01' for c in s),ones=s.count('1'))


def reduced(s):return re.sub(r'\([01]+\)',lambda m:str(int('0' not in m[0])),s)


def test_leaf_anatomy_literal_5461_words():
    words=[''.join(w) for n in range(7) for w in product('01()',repeat=n)]
    assert len(words)==5461
    for text in words:
        matches=list(re.finditer(r'\([01]+\)',text));a=study.leaves(counts(text),counts(reduced(text)))
        assert a==dict(leaves=len(matches),leaf_bits=sum(len(m[0])-2 for m in matches))


def test_equal_count_words_differ_under_global_prune():
    a,b='(001)1','(01)01'
    assert counts(a)==counts(b)
    ga,gb=counts(reduced(a)),counts(reduced(b))
    assert ga['bits']==2 and gb['bits']==3
    la,lb=study.leaves(counts(a),ga),study.leaves(counts(b),gb)
    assert la['leaves']==lb['leaves']==1 and la['leaf_bits']==3 and lb['leaf_bits']==2


def fixture():
    texts=['(001)1'*20,'(01)01'*20];g=[counts(reduced(t)) for t in texts]
    input_counts=counts(texts[0]);assert input_counts==counts(texts[1])
    history={};ancestry={};cells={};residual=[5,8,3,9]
    files={'Graph':{},'Rope':{}}
    for i,key in enumerate(('00','01','10','11')):
        x=int(key[0]);plan=int(key[1]);glob=g[x];f=dict(chars=residual[i],bits=residual[i],ones=0)
        outside=dict(chars=10,bits=10,ones=2);a={k:glob[k]+f[k] for k in study.FIELDS};t={k:a[k]-outside[k] for k in study.FIELDS}
        raw=dict(input=input_counts,dispatch={'plan':plan},whole_prune=glob,output=t)
        ar=dict(input=input_counts,dispatch={'plan':plan},historical_output=t,outside_restored_counts=a,categories={'outside':outside})
        name='case_'+key;files['Graph'][key]=files['Rope'][key]=name;history[name]=raw;ancestry[name]=ar;cells[key]=study.cell(raw,ar)
    old=dict(files=files,effects={});ar=dict(files=files,effects={})
    for name,(x,y) in study.LINKS.items():
        old['effects'][name]={k:{'T':cells[y]['T'][k]-cells[x]['T'][k],'B':cells[y]['G'][k]-cells[x]['G'][k]} for k in study.FIELDS}
        ar['effects'][name]={'outside_restored_counts':{k:cells[y]['A'][k]-cells[x]['A'][k] for k in study.FIELDS}}
    rows=[];olds=[];ars=[]
    for c in study.CONTROLS:
        for p in ('original','shifted'):
            label=c+'_'+p;rows.append(dict(label=label,control=c,policy=p,files=files,**study.factorial(cells,old,ar)))
            olds.append(dict(label=label,**old));ars.append(dict(label=label,**ar))
    result=dict(rows=rows,summary=study.summary(rows))
    return result,olds,ars,history,ancestry


def test_full_factorial_separates_input_and_plan():
    result,*raw=fixture();assert study.verify(result,*raw)>0
    row=result['rows'][0]
    assert row['effects']['plan_on_reference']['G']['bits']==0
    assert row['effects']['plan_on_reference']['A']['bits']==row['effects']['plan_on_reference']['F']['bits']==3
    assert row['effects']['input_on_reference_plan']['G']['bits']==20
    assert row['effects']['input_on_reference_plan']['F']['bits']==-2
    assert row['interaction']['G']['bits']==0 and row['interaction']['A']['bits']==row['interaction']['F']['bits']==3


@pytest.mark.parametrize('defect',['input','plan','historical','restored','leaf_domain'])
def test_cell_rejects_wrong_bindings(defect):
    _,_,_,history,ancestry=fixture();old=deepcopy(history['case_00']);ar=deepcopy(ancestry['case_00'])
    if defect=='input':ar['input']['chars']+=1
    elif defect=='plan':ar['dispatch']['plan']=1
    elif defect=='historical':ar['historical_output']['bits']+=1
    elif defect=='restored':ar['outside_restored_counts']['bits']+=1
    else:old['whole_prune']['chars']+=1
    with pytest.raises(ValueError):study.cell(old,ar)


@pytest.mark.parametrize('defect',['global_plan','old_effect','ar_effect'])
def test_factorial_rejects_false_global_or_prior_effect(defect):
    result,old,ar,_,_=fixture();cells=deepcopy(result['rows'][0]['cells'])
    if defect=='global_plan':cells['01']['G']['bits']+=1
    elif defect=='old_effect':old[0]['effects']['factual']['bits']['B']+=1
    else:ar[0]['effects']['factual']['outside_restored_counts']['bits']+=1
    with pytest.raises(ValueError):study.factorial(cells,old[0],ar[0])


@pytest.mark.parametrize('defect',['G','F','anatomy','effect','interaction','summary'])
def test_saved_decomposition_rejects_corruption(defect):
    result,*raw=fixture();result=deepcopy(result);r=result['rows'][0]
    if defect in ('G','F'):r['cells']['00'][defect]['bits']+=1
    elif defect=='anatomy':r['cells']['00']['anatomy']['leaves']+=1
    elif defect=='effect':r['effects']['factual']['F']['bits']+=1
    elif defect=='interaction':r['interaction']['F']['bits']+=1
    else:result['summary']['nonzero_global_pairs']-=1
    with pytest.raises(ValueError):study.verify(result,*raw)


def test_summary_distinguishes_zero_opposite_and_inherited_policies():
    result,*_=fixture();rows=deepcopy(result['rows'])
    rows[1]['effects']['factual']['G']['bits']=-20
    rows[0]['effects']['input_on_reference_plan']['A']['bits']=-1
    rows[0]['effects']['input_on_control_plan']['A']['bits']=0
    s=study.summary(rows)
    assert s['policy_pairs'][0]['opposite_sign'] and not s['policy_pairs'][0]['same_nonzero_sign']
    assert s['input_contrasts'][0]['relation']=='opposite_sign' and s['input_contrasts'][1]['relation']=='adjusted_zero'
    with pytest.raises(ValueError):study.summary(rows[:-1])
