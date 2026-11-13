import copy
from collections import Counter
import pytest
import hsi_v2_b_joint_weight_controls as synthetic
import hsi_v2_b_historical_weight_vectors as runner
import hsi_v2_b_historical_weight_vectors_readout as checker
import hsi_v2_b_maximum_chains_readout as literal
from v2.predictive_growth import historical_weight_vectors as study


def ck(ok,label):assert ok,label


def fixture(stop='subordinate',left=('1','','01'),right=('00','111','1'),q=0):
    def chain(rank):return '('*rank+'0'+')'*rank
    def target(blocks):return '('+blocks[0]+chain(2)+blocks[1]+f'({q})'+blocks[2]+')'
    a,b=target(left),target(right)
    ca='('+a+chain(3 if stop=='tied_maximum' else 5)+')'
    cb='(('+b+')'+chain(4 if stop=='tied_maximum' else 5)+')'
    text=ca+cb;slots=(1,len(ca)+2)
    graph=synthetic.engines.literal_graph(text);raw=graph.encode(128<<20)
    c=study.prior.prior.prior.Census();fragment,initial,_=c.parse(raw);old=c.finish(fragment,initial)
    index=study.prior.prior.Coordinates(c,fragment)
    rows=[r for r in index.walk(lambda n:n.rank==3) if r['start'] in slots]
    assert len(rows)==2
    planning=dict(representative_pools={'3':dict(donor=rows,unique=[],redundant=[])})
    return text,raw,planning,old,study.joint.measure(raw)


@pytest.mark.parametrize('stop',['subordinate','tied_maximum'])
@pytest.mark.parametrize('q',[0,1])
def test_vectors_certificate_and_exact_synthetic_exchange(tmp_path,stop,q):
    text,raw,p,c,j=fixture(stop,q=q);b=runner.Budget(tmp_path);b.save('saved_pools.json',p)
    result=runner.pilot(b,raw,p,c,j);a=checker.check(tmp_path,b,raw,ck)
    assert result['verdict']=='prepared-not-executed' and a['positive_witness_independently_certified']
    sides=a['certificate']['sides'];changes=[]
    for role,other in [('left','right'),('right','left')]:
        assert len(sides[role]['blocks'])==3
        changes.extend((v['start'],v['stop'],word) for v,word in zip(sides[role]['features']['gaps'],sides[other]['blocks']))
    treated=text
    for start,end,word in sorted(changes,reverse=True):treated=treated[:start]+word+treated[end:]
    # This splice is synthetic validation only; production has no historical splice.
    before,tree,census=literal.reconstruct(text);after,other,oc=literal.reconstruct(treated)
    assert before==after and treated!=text
    assert Counter((g['rank'],g['W'],g['Z'],g['value']) for g in tree.values())==Counter((g['rank'],g['W'],g['Z'],g['value']) for g in other.values())
    def topology(t):
        ids={k:i for i,k in enumerate(sorted(t))}
        return [(ids.get(g['parent']),[ids[k] for k in g['children']],g['rank'],g['value']) for _,g in sorted(t.items())]
    assert topology(tree)==topology(other)
    def intrinsic_sum(t,c):
        paths={p['id']:p for p in c['paths']}
        return sum(t[n['start']]['W']*n['remaining_edges'] for n in c['nodes'] if n['rank']==3 and paths[n['chain']]['termination'] in study.joint.INTERNAL)
    assert intrinsic_sum(other,oc)-intrinsic_sum(tree,census)==a['prediction']['delta_sum_WR']!=0
    assert not a['historical_swap_executed']


def test_all_empty_vector_remains_a_complete_vector(tmp_path):
    text,raw,p,c,j=fixture(left=('','',''));b=runner.Budget(tmp_path);b.save('saved_pools.json',p)
    runner.pilot(b,raw,p,c,j);a=checker.check(tmp_path,b,raw,ck)
    left=a['certificate']['sides']['left']
    assert left['blocks']==['','',''] and left['features']['direct_bits']==0


def test_equal_weight_or_child_output_mismatch_not_admitted():
    _,raw,p,c,j=fixture(left=('11','','01'),right=('00','1','1'))
    g=runner.legacy.codec.decode(raw,128<<20);result=study.search(g,p,c['T'])
    assert result['status']=='bounded-no-witness' and len(result['records'])==2
    _,raw,p,c,j=fixture();g=runner.legacy.codec.decode(raw,128<<20);pair=study.search(g,p,c['T'])['pair']
    pair['right']['features']['child_ones']+=1
    assert not study.compatible(pair['left'],pair['right'])


def test_no_zero_child_excluded_even_with_direct_zeros():
    text='(00((1))1(1)00)';tree=study.prior.local.forest(text);root=tree[0]
    row=dict(rank=root['rank'],value=root['value'],chars=len(text),bits=text.count('0')+text.count('1'),ones=text.count('1'),start=0)
    assert study.features(text,row)==dict(eligible=False,reason='no-zero-child')


@pytest.mark.parametrize('mutation',['empty-site','gap-order','gap-hash','child-sum','reach','ancestor'])
def test_vector_certificate_rejects_tampering(mutation):
    _,raw,p,c,j=fixture();g=runner.legacy.codec.decode(raw,128<<20);pair=copy.deepcopy(study.search(g,p,c['T'])['pair'])
    f=pair['left']['features']
    if mutation=='empty-site':f['gaps'][1]['start']+=1
    elif mutation=='gap-order':f['gaps'].reverse()
    elif mutation=='gap-hash':f['gaps'][0]['sha256']='0'*64
    elif mutation=='child-sum':f['child_ones']+=1
    elif mutation=='reach':pair['left']['context']['reach']+=1
    else:
        a,b,r=pair['left']['source']['ancestors'][-1];pair['left']['source']['ancestors'][-1]=(a+1,b,r)
    with pytest.raises((ValueError,AssertionError)):study.certify(g,pair,c['T'])


def test_trial_cap_and_nonbinary_gap():
    _,raw,p,c,j=fixture();g=runner.legacy.codec.decode(raw,128<<20)
    assert study.search(g,p,c['T'],trial_cap=0)['status']=='pair-trial-cap'
    with pytest.raises(ValueError):study.gap('(0)',0,3,0)
