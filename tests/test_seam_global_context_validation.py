from itertools import product
import copy
import pytest
from v2.predictive_growth import compressed_chains as census
from v2.predictive_growth import seam_global_context_validation as check
from hsi_v2_b_profile_intensity import literal_graph


def compare(word,raw=None):
    c=census.Census();f,initial,_=c.parse(literal_graph(word).encode(128<<20) if raw is None else raw)
    counts=check.weighted_counts(c,f);profile=c.finish(f,initial)
    assert counts==check.literal_counts(word)
    assert check.check_profile(profile,counts)['status']=='verified'


def test_all_1365_short_fragments():
    for n in range(6):
        for chars in product('01()',repeat=n):compare(''.join(chars))


def test_nested_blocked_and_boundaries():
    for word in ['(()(0))',')((0))(1)(', '('*31+'0'+')'*31, '(0))((1)(())']:
        compare(word)


def test_physical_copies_not_unique_dag_nodes():
    word='((0)(1))';g=literal_graph(word);root=g.root
    for _ in range(20):root=g.cat(root,root)
    g.root=root;c=census.Census();f,initial,_=c.parse(g.encode(128<<20));got=check.weighted_counts(c,f)
    assert got['ranks']=={'1':2*(1<<20),'2':1<<20}
    check.check_profile(c.finish(f,initial),got)


def test_shared_unmatched_sequence_multiplicity():
    g=literal_graph('((0)');root=g.root
    for _ in range(16):root=g.cat(root,root)
    g.root=root;c=census.Census();f,initial,_=c.parse(g.encode(128<<20));got=check.weighted_counts(c,f)
    assert got['ranks']=={'1':1<<16} and got['unmatched_open']==1<<16
    check.check_profile(c.finish(f,initial),got)


def normalization_fixture():
    from v2.predictive_growth import seam_global_context as producer
    def profile(word):return census.measure(literal_graph(word).encode(128<<20))
    h=profile('()((0)(1))');p=profile('(((0)))')
    eb=dict(complete=True,ranks={'0':1,'1':1,'2':1},physical_sites=3,
            rank_pair_statuses={'0':{'re-paired-source-endpoints':1},'1':{'same-source-pair':1},'2':{'re-paired-source-endpoints':1}})
    return h,p,eb,producer.normalize(h,p,eb)


def test_normalization_all_ranks_zero_and_blocked_scope():
    h,p,eb,result=normalization_fixture();got=check.validate(h,p,eb,result)
    assert got['ranks']==4 and got['physical_seam_groups']==3 and got['finite_seam_groups']==2
    assert result['finite_fractions']['seam']==dict(numerator=2,denominator=3)
    assert result['rows'][3]['H_minus_P']==-1 and result['rows'][3]['fractions']['seam'] is None


def test_normalization_rejects_missing_rank_wrong_denominator_and_birth_claim():
    args=normalization_fixture()
    changes=[lambda r:r['rows'].pop(),lambda r:r['rows'][1]['fractions']['seam'].update(denominator=999),
             lambda r:r['rows'][0].update(kind='finite'),lambda r:r.update(birth_accounting=True),
             lambda r:r['finite_fractions']['seam'].update(numerator=3),
             lambda r:r['rows'][3].update(fractions={k:dict(numerator=0,denominator=1) for k in r['rows'][3]['fractions']})]
    for change in changes:
        bad=copy.deepcopy(args);change(bad[-1])
        with pytest.raises(ValueError):check.validate(*bad)
