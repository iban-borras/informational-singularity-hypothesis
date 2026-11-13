from copy import deepcopy
from itertools import product
import random
import re
import pytest

from v2.predictive_growth import matched_global_passes as study
from v2.predictive_growth import ordered_composition_oracle as oracle
from v2.predictive_growth.grammar_module_bank import word


def prune(text):
    return re.sub(r'\([01]+\)', lambda m: str(int('0' not in m[0])), text)


def engines(text):
    g = word(text)
    r = study.trace.core.Rope()
    rn = study.trace.core.graph_to_rope(g, r)
    return [(study.trace.Engine(g), g.root), (study.trace.Engine(r, True), rn)]


def pair(text, a, b):
    def item(p):
        t = text[p['start']:p['stop']]
        return dict(p, text=t, sha256=study.digest(t))
    return dict(left=item(a), right=item(b))


def test_rank_parser_against_literal_oracle_5461_words():
    for n in range(7):
        for letters in product('01()', repeat=n):
            text = ''.join(letters)
            expected = sorted((a, b, rank) for a, b, _, _, rank, _ in oracle.forest(text))
            assert [(g['start'], g['stop'], g['rank']) for g in study.groups(text)] == expected


def test_whole_group_swaps_two_engines_literal_and_first_inventory():
    rng = random.Random(61031)
    atoms = ['(0)', '(11)', '((01)0)', '(1(00))', '((1)(0)1)', '()', '0', '1', '(', ')']
    words = ['(00(0))((00)0)', '(1(0))(11)', '((0)(1))(00)']
    words += [''.join(rng.choice(atoms) for _ in range(8)) for _ in range(100)]
    checked = 0
    for text in words:
        gs = [g for g in study.groups(text) if g['rank'] in (1, 2)]
        choices = [(a, b) for i, a in enumerate(gs) for b in gs[i+1:] if a['stop'] <= b['start']][:16]
        for a, b in choices:
            swap = pair(text, a, b)
            expected = text[:a['start']]+text[b['start']:b['stop']]+text[a['stop']:b['start']]+text[a['start']:a['stop']]+text[b['stop']:]
            assert sorted(re.findall(r'\([01]+\)', text)) == sorted(re.findall(r'\([01]+\)', expected))
            assert study.counts(text) == study.counts(expected)
            assert study.counts(prune(text)) == study.counts(prune(expected))
            for e, root in engines(text):
                control = study.splice(e, root, swap)
                assert e.text(control, 10000) == expected
                for _ in range(2):
                    control = e.prune(control)
                    expected = prune(expected)
                    assert e.text(control, 10000) == expected
                # Reset the literal trajectory for the next engine.
                expected = text[:a['start']]+text[b['start']:b['stop']]+text[a['stop']:b['start']]+text[a['start']:a['stop']]+text[b['stop']:]
            checked += 1
    assert checked >= 500


def test_complete_selection_and_certificates_both_engines():
    text = '(00(0))((00)0)'*64
    previous = None
    for e, root in engines(text):
        selection = study.select(e, root, width=64)
        assert selection['status'] == 'feasible' and len(selection['pairs']) == 8
        roots, cert = study.certify(e, root, selection)
        rows = study.second(e, roots, cert)
        for row in rows:
            original = e.text(roots[row['label']][0], 10000)
            assert row['second'] == study.counts(prune(prune(original)))
        if previous is not None:
            assert previous == (selection, cert, rows)
        previous = selection, cert, rows


def test_infeasible_cohort_no_fallback():
    e, root = engines('(0)'*300)[0]
    result = study.select(e, root, width=64)
    assert result['status'] == 'infeasible'
    assert len(result['missing']) == 4
    with pytest.raises(ValueError, match='cohort'):
        study.certify(e, root, result)


@pytest.mark.parametrize('damage', ['hash', 'rank', 'interval', 'text'])
def test_group_corruption_rejected(damage):
    text = '(0)((11)0)'
    gs = study.groups(text)
    p = pair(text, gs[0], gs[1])
    if damage == 'hash': p['left']['sha256'] = 'bad'
    elif damage == 'rank': p['left']['rank'] = 2
    elif damage == 'interval': p['right']['start'] = 0
    else: p['left']['text'] = '(1)'
    e, root = engines(text)[0]
    with pytest.raises(ValueError): study.splice(e, root, p)


def test_generic_non_hsi_witness_and_zero_mass_cases():
    rows = study.generic_bank()
    assert len(rows) == 16
    for row in rows:
        assert row['delta_second']['bits'] == row['direct_bits']
        assert row['delta_second']['chars'] == row['direct_bits']+2
    assert rows[4]['original'] == '(00(0))((00)0)'
    assert rows[4]['second'] == ['00', '(000)0']


def test_certificate_and_anatomy_corruption_rejected():
    e, root = engines('(00(0))((00)0)'*64)[0]
    selection = study.select(e, root, width=64)
    roots, cert = study.certify(e, root, selection)
    corrupt = deepcopy(cert)
    corrupt['baseline']['first']['bits'] += 1
    with pytest.raises(ValueError, match='Bound first-pass'):
        study.second(e, roots, corrupt)
    with pytest.raises(ValueError):
        study.anatomy(dict(chars=2, bits=2), dict(chars=1, bits=2))
