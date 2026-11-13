from copy import deepcopy
from itertools import product
import random

import pytest

from v2.predictive_growth import global_h_core as core, global_h_core_oracle as replay
from v2.predictive_growth import ordered_provenance_oracle as literal
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.module_mobility_oracle import Source


def output(text, geometry):
    out, schedule = literal.hybrid(literal.source(text, 'test'), geometry, 'H')
    return ''.join(t['symbol'] for t in out), schedule


def check(text, start, actual, ideal, geometry):
    g = word(text)
    cert = core.certify(g, g.root, start, actual, ideal, geometry)
    replay.verify(Source(g.encode(16 << 20)), cert, actual, ideal, start, geometry)
    x, trace = output(text, geometry)
    y, _ = output(text[:start]+ideal+text[start+len(actual):], geometry)
    if cert['whole_output_equal']:
        assert x == y
        assert output(x, geometry)[0] == output(y, geometry)[0]
    hits = [(r[3],r[4]) for r in trace if any(r[3] <= d < r[4] for d in cert['differences'])]
    assert hits == [(r['start'],r['stop']) for r in cert['affected_chunks']]
    return cert, x == y


@pytest.mark.parametrize('geometry', [(20,10,1),(20,3,1),(4,3,2),(7,5,1),(9,6,5)])
def test_complete_small_leaf_pairs_and_contexts(geometry):
    contexts = [('', ''), ('0','1'), ('(','))'), (')0','(('), ('(01)','(10)'),
                ('000000','11111'), ('((1)','0))'), ('()','()')]
    count = 0
    for n in (2,3):
        bits = [''.join(x) for x in product('01',repeat=n) if '0' in x]
        for a,b in product(bits,repeat=2):
            if a == b:
                continue
            actual, ideal = '('+a+')', '('+b+')'
            for left,right in contexts:
                check(left+actual+right, len(left), actual, ideal, geometry)
                count += 1
    assert count == 384  # 48 distinct ordered same-AND pairs x 8 contexts.


def test_positive_sensitivity_and_erasure_controls():
    erased, equal = check('(01)',0,'(01)','(10)',(20,10,1))
    assert equal and erased['outcome'] == 'erased-certified'
    partial, equal = check('(01)',0,'(01)','(10)',(20,3,1))
    assert not equal and partial['outcome'] == 'unresolved-partial-image'


@pytest.mark.parametrize('seed', range(8))
def test_random_unbalanced_contexts_and_frame_embedding(seed):
    rng = random.Random(seed)
    for _ in range(20):
        left, right = (''.join(rng.choice('01()') for _ in range(rng.randrange(25))) for k in range(2))
        actual, ideal = '(001101)', '(101100)'
        text = left+actual+right
        geometry = (rng.randint(1,30), rng.randint(2,15), 1)
        for terminal in (None,0,1):
            g = word(text); payload = g.encode(16 << 20)
            root, shift = core.embedding(g, g.root, terminal)
            cert = core.certify(g,root,len(left)+shift,actual,ideal,geometry)
            source = replay.embed(Source(payload),terminal)
            replay.verify(source,cert,actual,ideal,len(left)+shift,geometry)
            explicit = text if terminal is None else '('+text+str(terminal)+')1'
            independent, _ = check(explicit,len(left)+shift,actual,ideal,geometry)
            assert cert == independent


@pytest.mark.parametrize('mutation', ['block','chunk','delta','claim','coverage','origin'])
def test_corrupted_certificates_rejected(mutation):
    g = word('000(01)111')
    cert = core.certify(g,g.root,3,'(01)','(10)',(20,10,1))
    bad = deepcopy(cert)
    if mutation == 'block': bad['blocks'][0]['process_stop'] -= 1
    elif mutation == 'chunk': bad['affected_chunks'][0]['start'] += 1
    elif mutation == 'delta': bad['differences'].pop()
    elif mutation == 'claim': bad['whole_output_equal'] = False
    elif mutation == 'coverage': bad['affected_chunks'] = []
    else: bad['origin'] = 3
    with pytest.raises(ValueError,match='replay differs'):
        replay.verify(Source(g.encode(16 << 20)),bad,'(01)','(10)',3,(20,10,1))


def test_wrong_binding_mask_and_and_rejected():
    g = word('(01)')
    with pytest.raises(ValueError,match='binding'):
        core.certify(g,g.root,0,'(10)','(01)',(10,5,1))
    with pytest.raises(ValueError,match='AND'):
        core.certify(g,g.root,0,'(01)','(11)',(10,5,1))
    with pytest.raises(ValueError,match='mask'):
        core.certify(g,g.root,0,'(01)','0(1)',(10,5,1))


def test_producer_guard_is_obeyed():
    g = word('(01)')
    def stop(): raise core.Limit('test stop')
    with pytest.raises(core.Limit):
        core.certify(g,g.root,0,'(01)','(10)',(10,5,1),stop)


def test_outer_ceiling_and_input_identity(tmp_path):
    from hsi_v2_b_global_h_core_certificate import Budget
    g = word('0'*1100+'(01)')
    with pytest.raises(core.Limit,match='outer-block'):
        core.certify(g,g.root,1100,'(01)','(10)',(1,5,1))
    changed = tmp_path/'changed.bin'
    changed.write_bytes(b'changed')
    with pytest.raises(ValueError,match='identity'):
        Budget().read(changed,'0'*64)
