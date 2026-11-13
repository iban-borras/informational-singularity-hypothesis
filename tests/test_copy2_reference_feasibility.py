from copy import deepcopy
import pytest
from tests.test_assignment_control_feasibility import row,cell
from v2.predictive_growth import copy2_reference_feasibility as s


def convert(c,region='copy2',omit=()):
    rows=deepcopy(c['rows'])
    for r in rows:r['provenance']['region']=region
    ids=[dict(id=i,words=w,paths=p) for i,(w,p) in zip(c['inventory_ids'],c['signatures'])]
    certified={r['id']:deepcopy(r) for r in rows if r['id'] not in omit}
    return s.bind(rows,[rows[i]['id'] for i in c['donors']],certified,ids,c['expected'],region)


def simple():return convert(cell([row(0,3,0),row(1,3,0),row(2,5,1),row(3,5,1)]))


def check(c):
    r=s.build(c);proof=s.verify(c,r);return r,proof


def test_copy1_binding_matches_frozen_definition():
    c=cell([row(0,3,0),row(1,5,1)]);assert convert(c,'copy1')==c


def test_copy2_preserved_and_quotient_verified():
    c=simple();r,p=check(c)
    assert r['status']=='viable' and p['quotient']['polynomials_checked']==2
    assert all(row['provenance']['region']=='copy2' for row in c['rows'])
    assert r['quotient']['original_bins']==c['expected']


def test_new_fixed_participant_requires_certificate():
    base=cell([row(0,3,0),row(1,5,1),row(2,3,1),row(3,5,1)],donors=['r0','r1','r3'])
    c=convert(base,omit=['r2']);r,p=check(c)
    assert r['coverage']['missing_fixed_certificates']==['r2'] and r['quotient'] is None
    assert p['verdict']=='verified-nonviability-with-saved-certificates'
    r,p=check(convert(base));assert r['status']=='viable'


def test_missing_donor_certificate_not_silently_repaired():
    r,p=check(convert(cell([row(0,3,0),row(1,5,1)]),omit=['r0']))
    assert r['coverage']['missing_donor_certificates']==['r0'] and r['quotient'] is None


def test_global_overlap_blocks_even_when_pair_sources_exist():
    c=simple();c['rows'][1]['source']=deepcopy(c['rows'][0]['source'])
    r,p=check(c)
    assert r['coverage']['overlapping_donors']==[['r0','r1']] and r['quotient'] is None


def test_touching_targets_and_overlapping_parents_are_compatible():
    c=simple();a=c['rows'][0]['source']['stop'];length=len(c['rows'][1]['word'])
    c['rows'][1]['source']=dict(start=a,stop=a+length)
    c['rows'][0]['context']['stop_parent']=c['rows'][1]['context']['stop_parent']=dict(start=0,stop=180)
    r,p=check(c);assert r['coverage']['overlapping_donors']==[] and r['status']=='viable'


def test_fixed_constants_and_linear_terms_not_removed():
    c=convert(cell([row(0,3,0),row(1,5,0),row(2,3,1),row(3,5,1),row(4,3,2),row(5,5,3)],donors=['r0','r1','r2','r3']))
    r,p=check(c);ps=[x for pair in r['quotient']['polynomials'] for x in pair]
    assert any(x['constant'] for x in ps) and any(x['linear'] for x in ps)


def test_fixed_neighbours_can_split_same_path():
    rows=[row(0,3,0),row(1,5,0),row(2,7,1)]
    rows[2]['source']=dict(start=25,stop=25+len(rows[2]['word']));rows[2]['context']['stop_parent']=dict(start=0,stop=80)
    c=convert(cell(rows,donors=['r0','r1']));r,p=check(c)
    assert len(r['quotient']['classes'])==2 and c['paths'][c['donors'][0]]==c['paths'][c['donors'][1]]


@pytest.mark.parametrize('field',['potential_fixed_participants','missing_fixed_certificates','overlapping_donors','donor_ids','fixed_ids','viable'])
def test_coverage_corruption(field):
    c=simple();r=s.build(c)
    if field=='viable':r['coverage'][field]=False
    else:r['coverage'][field].append('corrupt')
    with pytest.raises(ValueError):s.verify(c,r)


def test_quotient_corruption():
    c=simple();r=s.build(c);r['quotient']['polynomials'][0][0]['constant']+=1
    with pytest.raises(ValueError):s.verify(c,r)


def test_verifier_does_not_call_coverage_producer(monkeypatch):
    c=simple();r=s.build(c)
    def fail(*a,**kw):raise AssertionError('Producer reused')
    monkeypatch.setattr(s,'coverage',fail);monkeypatch.setattr(s.quotient,'build',fail)
    s.verify(c,r)


@pytest.mark.parametrize('change',['provenance','literal_weight','certificate'])
def test_binding_rejects_bad_metadata(change):
    c=simple();rows=deepcopy(c['rows']);cert={r['id']:deepcopy(r) for r in rows};identities=[dict(id=i,words=w,paths=p) for i,(w,p) in zip(c['inventory_ids'],c['signatures'])]
    if change=='provenance':rows[0]['provenance']['region']='copy1'
    elif change=='literal_weight':rows[0]['features']['W']+=1;cert[rows[0]['id']]=deepcopy(rows[0])
    else:cert[rows[0]['id']]['features']['W']+=1
    with pytest.raises(ValueError):s.bind(rows,[r['id'] for r in rows],cert,identities,c['expected'])


def alignment_fixture():
    c=simple();r=s.build(c);targets=[];controls=[]
    for bank in ('old','new'):
        for d in ('22','23','24'):
            targets.append(dict(bank=bank,depth=d,result=deepcopy(r)))
            controls.append(dict(bank=bank,depth=d,**deepcopy(r['quotient'])))
    identities=[dict(id=i,words=w,paths=p) for i,(w,p) in zip(c['inventory_ids'],c['signatures'])]
    return targets,dict(cells=controls,inventories=identities)


def test_alignment_retains_copy_labels():
    t,c=alignment_fixture();a=s.alignments(t,c)
    assert a['status']=='aligned' and len(a['result']['models'])==12
    assert {m['label'].split(':')[0] for m in a['result']['models']}=={'copy1/old','copy1/new','copy2/old','copy2/new'}


def test_alignment_does_not_force_missing_or_split_paths():
    t,c=alignment_fixture();t[0]['result']['quotient']['classes'][0]['path']=[[2,9,8,False]]
    assert s.alignments(t,c)['status']=='not-alignable'


def test_alignment_skips_nonviable_cell():
    t,c=alignment_fixture();t[0]['result']['status']='blocked'
    assert s.alignments(t,c)['status']=='not-attempted-nonviable-cell'


def test_alignment_dimension_ceiling():
    t,c=alignment_fixture();classes=[dict(path=[[2,i+3,i+2,False]]) for i in range(41)]
    for item in t:item['result']['quotient']['classes']=deepcopy(classes)
    for item in c['cells']:item['classes']=deepcopy(classes)
    assert s.alignments(t,c)['status']=='not-attempted-variable-ceiling'


def test_guard_stop():
    c=simple();r=s.build(c)
    def stop():raise MemoryError('ceiling')
    with pytest.raises(MemoryError):s.build(c,stop)
    with pytest.raises(MemoryError):s.verify(c,r,stop)
