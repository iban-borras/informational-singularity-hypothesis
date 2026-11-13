from copy import deepcopy
from fractions import Fraction as F
from itertools import product
import random
import pytest
from v2.predictive_growth import attainable_peak_range as study


def family(d,bins,masses=None,released=(0,)):
    masses=masses or [1]*len(bins);total=sum(masses);rows=[]
    for i,(pairs,mass) in enumerate(zip(bins,masses)):
        rows.append(dict(table_id=i,original_table=i==0,bins=pairs,totals=list(map(sum,pairs)),aligned_proportions=[str(F(a,a+b)) for b,a in pairs],
            physical_multiplicity=mass,physical_mass_fraction=str(F(mass,total)),equal_table_fraction=str(F(1,len(bins)))))
    return dict(status='complete-supported-family',bank='old',depth=d,inventory_ids=list(range(len(bins[0]))),removed_inventories=list(released),
        table_count=len(bins),physical_assignment_count=total,tables=rows)


def families():return {d:family(d,[[[9,1],[0,1]],[[1,9],[0,1]]],[1,3]) for d in study.DEPTHS}


def test_mean_of_ratios_and_physical_center_are_distinct():
    fs=families();r=study.build(fs);o=r['by_depth']['22']
    assert o['minimum']=='11/20' and F(o['minimum'])!=F(2,11)
    assert o['maximum']=='19/20' and o['width']=='2/5'
    assert o['physical_center']=='17/20' and o['equal_table_center']=='3/4'
    assert o['relaxed_outer_interval']=={'minimum':'1/2','maximum':'1'}
    assert study.verify(fs,r)['tables_checked']==6


def test_all_tied_endpoints_and_nonzero_original_id():
    fs={d:family(d,[[[1,1],[0,1]]]*3,[1,4,7]) for d in study.DEPTHS}
    for f in fs.values():f['tables'][0]['original_table']=False;f['tables'][2]['original_table']=True
    r=study.build(fs);study.verify(fs,r)
    for o in r['by_depth'].values():
        assert o['minimum_table_ids']==o['maximum_table_ids']==[0,1,2]
        assert o['original_score']=='3/4' and o['width']=='0'


@pytest.mark.parametrize('case',['fixed-forced','family-only','tie','overlap'])
def test_peak_boundary_and_no_joint_claim(case):
    if case=='fixed-forced':
        fs={d:family(d,[[[1,0],[0,1],[0,1]]] if d=='23' else [[[0,1],[1,0],[1,0]]]) for d in study.DEPTHS};want=(True,True)
    elif case=='family-only':
        fs={d:family(d,[[[0,1],[1,1]]] if d=='23' else [[[1,0],[1,1]]]) for d in study.DEPTHS};want=(True,False)
    elif case=='tie':
        fs={d:family(d,[[[1,0],[0,1]]] if d=='23' else [[[0,1],[1,0]]]) for d in study.DEPTHS};want=(False,False)
    else:fs=families();want=(False,False)
    r=study.build(fs);study.verify(fs,r)
    assert (r['strict_peak_forced_by_families'],r['strict_peak_forced_by_fixed_bins'])==want
    assert r['joint_feasibility_established'] is r['joint_law_computed'] is r['inferential_null'] is False


def test_random_exact_scores_match_expanded_physical_weighting():
    rng=random.Random(61104)
    for _ in range(40):
        fs={}
        for d in study.DEPTHS:
            fixed=[[rng.randrange(4),1+rng.randrange(4)] for _ in range(3)];rows=[]
            for i in range(1+rng.randrange(4)):
                rows.append([[rng.randrange(7),1+rng.randrange(7)] for _ in range(2)]+fixed)
            fs[d]=family(d,rows,[1+rng.randrange(5) for _ in rows],released=(0,1))
        r=study.build(fs);study.verify(fs,r)
        for d,f in fs.items():
            expanded=[]
            for t in f['tables']:
                q=sum((F(p[1],sum(p)) for p in t['bins']),F())/5
                expanded.extend([q]*t['physical_multiplicity'])
            assert F(r['by_depth'][d]['physical_center'])==sum(expanded,F())/len(expanded)
        scores={d:[F(t['score']) for t in r['by_depth'][d]['tables']] for d in study.DEPTHS}
        assert r['strict_peak_forced_by_families']==all(b>a and b>c for a,b,c in product(*(scores[d] for d in study.DEPTHS)))


@pytest.mark.parametrize('field',['status','bank','depth','support','releases','count','duplicate','original','zero','negative','bool','denominator','ratio','mass','mass_fraction','equal_fraction','fixed'])
def test_invalid_inputs_rejected(field):
    fs=families();f=fs['22'];t=f['tables'][0]
    if field=='status':f['status']='incomplete'
    elif field=='bank':f['bank']='new'
    elif field=='depth':f['depth']='23'
    elif field=='support':f['inventory_ids']=[1,0]
    elif field=='releases':f['removed_inventories']=[1]
    elif field=='count':f['table_count']=3
    elif field=='duplicate':f['tables'][1]['table_id']=0
    elif field=='original':t['original_table']=False
    elif field=='zero':t['bins'][0]=[0,0]
    elif field=='negative':t['bins'][0]=[-1,1]
    elif field=='bool':t['bins'][0]=[True,1]
    elif field=='denominator':t['totals'][0]+=1
    elif field=='ratio':t['aligned_proportions'][0]='0'
    elif field=='mass':t['physical_multiplicity']+=1
    elif field=='mass_fraction':t['physical_mass_fraction']='1/2'
    elif field=='equal_fraction':t['equal_table_fraction']='1'
    else:
        u=f['tables'][1];u['bins'][1]=[1,0];u['aligned_proportions'][1]='0'
    with pytest.raises(ValueError):study.build(fs)


@pytest.mark.parametrize('field',['score','fixed_contribution','variable_contribution','physical_share','minimum','maximum','width','minimum_table_ids','maximum_table_ids','original_score','physical_center','equal_table_center','outer','gap','forced','joint','missing'])
def test_result_corruptions_rejected(field):
    fs=families();r=study.build(fs);o=r['by_depth']['22']
    if field in ('score','fixed_contribution','variable_contribution','physical_share'):o['tables'][0][field]='99'
    elif field in ('minimum_table_ids','maximum_table_ids'):o[field]=[]
    elif field=='outer':o['relaxed_outer_interval']['maximum']='99'
    elif field=='gap':r['gap_bounds']['22']['family_lower']='99'
    elif field=='forced':r['strict_peak_forced_by_families']=True
    elif field=='joint':r['joint_law_computed']=True
    elif field=='missing':o['tables'].pop()
    else:o[field]='99'
    with pytest.raises(ValueError):study.verify(fs,r)


def test_checker_does_not_call_producer(monkeypatch):
    fs=families();r=study.build(fs)
    monkeypatch.setattr(study,'build',lambda *a,**k:pytest.fail('Producer called'))
    assert study.verify(fs,r)['producer_called'] is False


def test_historical_binding_and_corruptions():
    fs=families();r=study.build(fs);rows=[]
    for i in (0,1):
        rows.append(dict(inventory_id=i,totals=[fs[d]['tables'][0]['totals'][i] for d in study.DEPTHS],
            q=[dict(numerator=F(fs[d]['tables'][0]['aligned_proportions'][i]).numerator,denominator=F(fs[d]['tables'][0]['aligned_proportions'][i]).denominator) for d in study.DEPTHS]))
    h=dict(inventory_ids=[0,1],by_bank={'old':dict(rows=rows,summaries={'equal':{'steps':{k:{'net':dict(numerator=0,denominator=1)} for k in ('22-23','23-24')}}})})
    assert study.bind_history(fs,h,r)['inventory_depth_values']==6
    bad=deepcopy(h);bad['by_bank']['old']['rows'][0]['q'][0]['numerator']+=1
    with pytest.raises(ValueError):study.bind_history(fs,bad,r)
    bad=deepcopy(h);bad['by_bank']['old']['summaries']['equal']['steps']['23-24']['net']['numerator']=1
    with pytest.raises(ValueError):study.bind_history(fs,bad,r)


def test_guard_interrupts_computation():
    def stop():raise RuntimeError('budget stop')
    with pytest.raises(RuntimeError,match='budget stop'):study.build(families(),stop)
    with pytest.raises(RuntimeError,match='budget stop'):study.verify(families(),study.build(families()),stop)
