from copy import deepcopy
from fractions import Fraction
import hashlib,json
import pytest
import hsi_v2_b_matched_pair_assignments as runner
import hsi_v2_b_matched_pair_assignments_readout as checker

s=runner.study
KEYS=[(0,'copy1'),(1,'copy1'),(1,'copy2'),(2,'copy2'),(2,'outside-two-direct-copies'),(3,'outside-two-direct-copies')]


def cohorts(flips=None,zero_z=False):
    flips=flips or {d:[] for d in s.DEPTHS};out={}
    for d in s.DEPTHS:
        rows=[]
        for i,(q,region) in enumerate(KEYS):
            for j,w in enumerate((2,4)):
                reach=j^(i in flips[d]);before=('0' if zero_z else '1')*(w-2)+'0';word='('+before+'(0))'
                shape=[[2+k,3+k,1,True] for k in range(reach)]+[[2+reach,4+reach,3+reach,False]];start=100*(2*i+j)+10
                rows.append(dict(id=f'{d}-{i}-{j}',quarter=q,region=region,source=[start,start+len(word)],W=w,Z=before.count('1'),R=int(reach),
                    material=word,context=shape,blocks=[before,''],ancestry=dict(anchor_depth=int(d),target=[start,start+len(word)],parent=[start-5,start+40],route=[],unresolved_beyond_anchor=True)))
        out[d]=rows
    return out


def evidence(data):
    matched=dict(status='feasible-pair-support',informative_blocks=6,selected={},blocks=[],catalog=dict(words=[],paths=[]));certs={};paths={}
    words=sorted({r['material'] for rows in data.values() for r in rows});shapes=sorted({tuple(map(tuple,r['context'])) for rows in data.values() for r in rows})
    matched['catalog']=dict(words=words,paths=[[list(p) for p in path] for path in shapes])
    for d,rows in data.items():
        selected=[];slots=[];pcs=[]
        for r in rows:
            a,z=r['source'];before=r['blocks'][0];gaps=[dict(start=a+1,stop=a+1+len(before)),dict(start=z-1,stop=z-1)]
            f=dict(rank=2,bottom=1,children=1,child_ones=0,value=0,W=r['W'],Z=r['Z'],source_sha256=hashlib.sha256(r['material'].encode()).hexdigest().upper(),gaps=gaps)
            parent=dict(start=a-5,stop=a+40);path=[dict(child=dict(rank=t[0]),parent=dict(rank=t[1]),other_max_rank=t[2],unique=t[3]) for t in r['context']]
            selected.append(dict(id=r['id'],quarter=r['quarter'],source=dict(start=a,stop=z),word=r['material'],features=f,
                context=dict(reach=r['R'],termination='subordinate',stop_parent=parent,path=path),provenance=dict(region=r['region']),ancestry=r['ancestry']))
            slots.append(dict(id=r['id'],quarter=r['quarter'],features=f,reach=r['R'],termination='subordinate',stop_parent=parent,blocks=r['blocks']))
            pcs.append(dict(id=r['id'],path=r['context'],ancestry=r['ancestry']))
        matched['selected'][d]=selected;certs[d]=dict(status='certified-original-cohort',historical_exchange_executed=False,slots=slots);paths[d]=pcs
    for key in KEYS:
        parts={d:[r for r in rows if (r['quarter'],r['region'])==key] for d,rows in data.items()};p=parts['22']
        signature=dict(material_ids=sorted(words.index(r['material']) for r in p),context_ids=sorted(shapes.index(tuple(map(tuple,r['context']))) for r in p))
        matched['blocks'].append(dict(quarter=key[0],region=key[1],representatives={d:[r['id'] for r in rows] for d,rows in parts.items()},common_signatures=[signature]))
    return dict(matched=matched,certificates=certs,paths=paths)


def test_identical_margins_allow_opposite_original_scores():
    rows=cohorts({'22':[],'23':list(range(6)),'24':[0,1,2]});a=s.analyze(rows)
    assert [a['by_depth'][d]['metrics']['W']['position']['observed'] for d in s.DEPTHS]==[24,12,18]
    assert a['same_reference_law'] and not a['same_original_scores']['W'] and not a['same_original_orientations']
    assert checker.verify(rows,a)['physical_assignments']==192


def test_identical_assignments_are_not_forced_by_the_design():
    rows=cohorts();a=s.analyze(rows);assert a['same_original_orientations'] and a['same_original_scores']==dict(W=True,Z=True)
    assert a['by_depth']['22']['metrics']['W']['variance']['numerator']>0
    checker.verify(rows,a)


def test_equal_aggregate_can_hide_opposite_block_changes():
    rows=cohorts({'22':[0,1,2],'23':[3,4,5],'24':[0,1,2]});a=s.analyze(rows);v=a['comparisons'][0]
    assert not a['same_original_orientations'] and a['same_original_scores']['W'] and v['changed_blocks']==6
    assert v['metrics']['W']['delta_S']==0 and sorted(b['delta_S']['W'] for b in v['blocks'])==[-2,-2,-2,2,2,2]
    checker.verify(rows,a)


def test_ties_retain_full_multiplicity_and_exact_cdf():
    rows=cohorts({d:[0,1,2] for d in s.DEPTHS});a=s.analyze(rows);hist=a['orbits']['22']['histograms']['W'];m=a['by_depth']['22']['metrics']['W']
    assert [r['count'] for r in hist]==[1,6,15,20,15,6,1] and sum(r['count'] for r in hist)==64
    assert (m['position']['below'],m['position']['tied'],m['position']['above'])==(22,20,22)
    assert m['position']['inclusive_lower']==s.exact.rational(Fraction(42,64))
    assert m['residual_G']['numerator']==0


def test_zero_secondary_weight_is_undefined_not_zero():
    rows=cohorts(zero_z=True);a=s.analyze(rows);m=a['by_depth']['22']['metrics']['Z']
    assert m['total_weight']==0 and m['residual_G'] is None and m['G']['original'] is None
    assert m['position']['tied']==64 and m['variance']['numerator']==0;checker.verify(rows,a)


def test_canonical_labels_do_not_depend_on_input_order():
    rows=cohorts({'22':[1],'23':[2],'24':[5]});a=s.analyze(rows)
    for data in rows.values():data.reverse()
    assert s.analyze(rows)==a


@pytest.mark.parametrize('change',['slot_count','equal_W','equal_R','same_material','noninteger','different_margin'])
def test_bounds_and_unchanged_margins_are_enforced(change):
    rows=cohorts();r=rows['24'][0]
    if change=='slot_count':rows['24'].pop()
    elif change=='equal_W':r['W']=4
    elif change=='equal_R':r['R']=1
    elif change=='same_material':r['material']=rows['24'][1]['material']
    elif change=='noninteger':r['R']=.5
    else:r['context'][-1][1]+=1
    with pytest.raises(ValueError):s.analyze(rows)


@pytest.mark.parametrize('change',['coefficient','mean','residual','mask','block','delta','tie'])
def test_separate_verifier_rejects_modified_results(change):
    rows=cohorts({'22':[],'23':[0,1,2],'24':list(range(6))});a=s.analyze(rows)
    if change=='coefficient':a['orbits']['22']['histograms']['W'][0]['count']+=1
    elif change=='mean':a['by_depth']['22']['metrics']['W']['mean']['numerator']+=1
    elif change=='residual':a['by_depth']['22']['metrics']['W']['residual_G']['numerator']+=1
    elif change=='mask':a['orbits']['22']['original_mask']^=1
    elif change=='block':a['block_details'][0]['metrics']['22']['W']['observed']+=1
    elif change=='delta':a['comparisons'][0]['metrics']['W']['delta_S']+=1
    else:a['by_depth']['22']['metrics']['W']['position']['tied']+=1
    with pytest.raises(ValueError):checker.verify(rows,a)


def test_certificate_extraction_and_complete_synthetic_readout(tmp_path):
    data=cohorts({'22':[],'23':[1],'24':[2,3]});e=evidence(data);assert s.extract(e['matched'],e['certificates'],e['paths'])==data
    run=tmp_path/'enumerate';run.mkdir();b=runner.Budget(run);b.save('source_certificates.json',e);b.save('cohorts.json',data);b.save('analysis.json',s.analyze(data))
    b.save('manifest.json',dict(status='completed',code=runner.code(),artifacts={f.name:runner.sha(f) for f in run.iterdir()}))
    out=tmp_path/'verify';out.mkdir();assert checker.check(run,runner.Budget(out))['physical_assignments']==192
    with (run/'analysis.json').open('a') as f:f.write(' ')
    with pytest.raises(ValueError,match='Producer artifact'):checker.check(run,runner.Budget(out))


@pytest.mark.parametrize('change',['id','weight','path','word','representative'])
def test_saved_certificate_mutations_rejected(change):
    e=evidence(cohorts())
    if change=='id':e['certificates']['22']['slots'][0]['id']='new'
    elif change=='weight':e['certificates']['22']['slots'][0]['features']['W']+=1
    elif change=='path':e['paths']['22'][0]['path'][-1][1]+=1
    elif change=='word':e['matched']['selected']['22'][0]['word']+='0'
    else:e['matched']['blocks'][0]['representatives']['22'].reverse()
    with pytest.raises(ValueError):s.extract(e['matched'],e['certificates'],e['paths'])
