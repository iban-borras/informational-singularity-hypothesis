from copy import deepcopy
from fractions import Fraction
from itertools import product
import hashlib
import json
import pytest

import hsi_v2_b_inherited_current_policy as experiment
from v2.predictive_growth import policy_cross as cross
from v2.predictive_growth import interiteration_lineages as core
from v2.predictive_growth.equal_pass import fraction
from v2.predictive_growth.grammar_module_bank import word
from v2.predictive_growth.historical_bridge_certificate import model_text
from tests.test_interiteration_lineages import literal_next


GEOMETRIES = {'original': (17, 7, 2), 'shifted': (17, 8, 2)}


@pytest.mark.parametrize('inherited,current', list(product(GEOMETRIES, repeat=2)))
def test_mixed_policy_reload_matches_literal_and_rope(inherited, current):
    for n in range(1, 4):
        for tokens in product('01()', repeat=n):
            for initial_state in (0, 1):
                text = ''.join(tokens)
                g = word(text); state = initial_state
                for policy in (inherited, current):
                    expected, rows, next_state = literal_next(text, state, GEOMETRIES[policy])
                    payload = g.encode(1<<20)
                    g = core.graph.decode(payload, 1<<20)
                    rope = core.Rope(); node = core.graph_to_rope(g, rope)
                    following, actual = core.next_snapshot(g, state, GEOMETRIES[policy])
                    node, replay, terminal = core.rope_next(rope, node, state, GEOMETRIES[policy])
                    assert actual == replay == rows and terminal == next_state
                    assert model_text(following, following.root) == rope.expand(node) == expected
                    g, text, state = following, expected, next_state


def test_factorial_contrasts_have_exact_nontrivial_interaction():
    d = dict(OO=Fraction(1, 10), OS=Fraction(2, 10), SO=Fraction(-1, 10), SS=Fraction(5, 10))
    r = {k:fraction(v) for k, v in cross.contrasts(d).items()}
    assert r == dict(current_O=Fraction(1, 10), current_S=Fraction(6, 10),
                     inherited_O=Fraction(-2, 10), inherited_S=Fraction(3, 10),
                     interaction=Fraction(5, 10), diagonal=Fraction(4, 10))


def test_ten_crosses_preserve_source_states_and_complete_factorial(tmp_path):
    b = experiment.Budget(tmp_path)
    cells = []; index = 0
    for subject_index, subject in enumerate(cross.SUBJECTS):
        g22 = word('((010)1)(101)0'*(4+subject_index))
        for inherited in cross.POLICIES:
            g23, r23 = core.next_snapshot(g22, subject_index % 2, GEOMETRIES[inherited])
            s23 = int(r23[-1]['output_bits'] == r23[-1]['output_ones'])
            o23 = dict(depth=23, **core.observed(core.summary(g23), r23, g22.summaries[g22.root].bits))
            g24, r24 = core.next_snapshot(g23, s23, GEOMETRIES[inherited])
            o24 = dict(depth=24, **core.observed(core.summary(g24), r24, o23['bits']))
            verified = dict(status='verified-observables', admissible=True, observations=[o23, o24])
            pending = dict(observation=o23, terminal_state=s23)
            assert cross.source_state(verified, pending) == s23
            bad = deepcopy(pending); bad['terminal_state'] = 1-s23
            with pytest.raises(ValueError, match='state mismatch'): cross.source_state(verified, bad)
            bad = deepcopy(pending); bad['observation']['bits'] += 1
            with pytest.raises(ValueError, match='receipt differs'): cross.source_state(verified, bad)
            payload = g23.encode(1<<20); digest = hashlib.sha256(payload).hexdigest().upper()
            intervals = [] if subject == 'baseline' else [dict(origin=0, chars=[0, 3])]
            current = cross.POLICIES[1-cross.POLICIES.index(inherited)]
            source = dict(subject=subject, inherited=inherited, current=current, sha256=digest,
                          observation=o23, terminal_state=s23, intervals=intervals)
            cells.append(dict(subject=subject, inherited=inherited, current=inherited, status='verified-observables',
                reused=True, source_sha256=digest, source_terminal_state=s23, source_observation=o23, observation=o24,
                terminal_state=int(o24['terminal_bits'] == o24['terminal_ones']), inherited_intervals=intervals,
                direct_lineages=cross.images(intervals, o23['chars'])))
            index += 1; name = subject+'_'+inherited+'_to_'+current
            result = experiment.evolve(b, name, payload, source, GEOMETRIES[current], index)
            cells.append(result)
            assert json.loads((tmp_path/(name+'_producer.json')).read_text()) == json.loads((tmp_path/(name+'_replay.json')).read_text())
            assert (tmp_path/(name+'_producer_passes.jsonl')).read_bytes() == (tmp_path/(name+'_replay_passes.jsonl')).read_bytes()
    result = cross.analyse(cells)
    assert result['new_cells'] == result['reused_cells'] == 10
    assert len(result['rows']) == 4*(result['common_k']+1)
    with pytest.raises(ValueError, match='twenty'): cross.analyse(cells[:-1])
    wrong = deepcopy(cells); wrong[-1]['source_sha256'] = 'different'
    with pytest.raises(ValueError, match='identical input'): cross.analyse(wrong)
    wrong = deepcopy(cells); wrong[-1]['source_terminal_state'] ^= 1
    with pytest.raises(ValueError, match='Starting state|identical input'): cross.analyse(wrong)
    file = tmp_path/'bad.bin'; file.write_bytes(b'wrong')
    with pytest.raises(ValueError, match='Input identity'): b.read(file, digest, True)
