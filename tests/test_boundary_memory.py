import itertools

import pytest

from v2.predictive_growth import boundary_memory as boundary
from v2.predictive_growth import cut_response_oracle as oracle
from v2.predictive_growth import cut_response_state as core


def test_encoder_agrees_with_original_domain():
    for length in range(5):
        for letters in itertools.product('01()', repeat=length):
            text = ''.join(letters)
            for halo in (-1, 0, 1, 2):
                assert boundary.initial_state(text, halo) == core.from_text(text, halo)


def test_extended_halo_keeps_origins_and_middle_count():
    text = '(1010100011110101)'
    state = boundary.initial_state(text, 4)
    assert core.bracket_trace(state) == [[0, '(', 0], [17, ')', 17]]
    assert ['r', 8, 3, 3] in state
    assert core.zero_bounds(state) == (7, 7)
    assert core.decode(core.encode(state)) == state


def test_endpoint_overlap_is_lossless():
    for text in ('', '()', ')(00101)', '(00101011)', '000(101)111'):
        assert boundary.initial_state(text, 128) == core.from_text(text, -1)


@pytest.mark.parametrize('halo', [-2, 129, True, 0.5, '1', None])
def test_bad_halo(halo):
    with pytest.raises(ValueError):
        boundary.initial_state('01', halo)


@pytest.mark.parametrize('text', [None, ['0'], '012', '0 1'])
def test_bad_text(text):
    with pytest.raises(ValueError):
        boundary.initial_state(text, 3)


def test_character_ceiling_is_resource_stop():
    with pytest.raises(core.ResourceLimit):
        boundary.initial_state('1' * (core.MAX_CHARS + 1), 3)


@pytest.mark.parametrize('radius,depth', [(-1, 0), (128, 0), (True, 0), (0, -1), (0, 17)])
def test_bad_collision_parameters(radius, depth):
    with pytest.raises(ValueError):
        boundary.collision_pair(radius, depth)


@pytest.mark.parametrize('radius', [0, 1, 2, 4, 16, 64])
@pytest.mark.parametrize('depth', [0, 1, 4, 8])
def test_analytical_pair_and_delayed_retained_target(radius, depth):
    pair = boundary.collision_pair(radius, depth)
    x, y = pair['x'], pair['y']
    assert core.encode(boundary.initial_state(x, radius)) == core.encode(boundary.initial_state(y, radius))
    assert core.encode(boundary.initial_state(x, radius+1)) != core.encode(boundary.initial_state(y, radius+1))
    expected = (1, 0)
    for text, value in zip((x, y), expected):
        labelled = [(symbol, index if symbol in '()' else None)
                    for index, symbol in enumerate(text)]
        reduced = boundary.initial_state(text, radius)
        refined = boundary.initial_state(text, radius+1)
        target_hits = []
        for horizon in range(1, pair['horizons']+1):
            labelled, events, _ = oracle._hybrid(labelled, pair['geometry'], None)
            reduced, predicted, _ = core.hybrid(reduced, pair['geometry'])
            refined, exact, _ = core.hybrid(refined, pair['geometry'])
            if horizon == 1:
                span = radius + depth + 3
                tail = text[pair['tail_start']:-(depth+1)]
                expected_word = '('*(depth+1) + '1'*(radius+3) + tail[span-1:] + ')'*(depth+1)
                assert ''.join(symbol for symbol, _ in labelled) == expected_word
                assert len(labelled) == pair['geometry'][1]
            for index, event in enumerate(events):
                if event['open'] == pair['target_open'] and event['close'] == pair['target_close']:
                    assert event['kept']
                    assert event['values'] == [value]
                    assert predicted[index]['values'] == [0, 1]
                    assert exact[index]['values'] == [value]
                    target_hits.append(horizon)
        assert target_hits == [depth+2]
        assert ''.join(symbol for symbol, _ in labelled) == str(value)


def test_fixed_bank_counts_schema_and_freshness():
    from collections import Counter

    bank = boundary.cases()
    assert len(bank) == 2264
    assert Counter(row['panel'] for row in bank) == dict(U=1080, U_no_cut=1080, E=48, E_no_cut=48, D=8)
    assert len({row['name'] for row in bank}) == len(bank)
    keys = {'name', 'panel', 'text', 'geometry', 'halo', 'horizons', 'family_r', 'depth', 'assignment'}
    assert all(set(row) == keys for row in bank)
    assert {row['horizons'] for row in bank if row['panel'] == 'U'} == {2, 3, 4, 6, 10, 14}
    bank[0]['geometry'][0] = -1
    bank[0]['text'] = 'changed'
    assert boundary.cases()[0]['geometry'][0] > 0
    assert boundary.cases()[0]['text'] != 'changed'


def test_complete_u_assignments_and_no_cut_pairing():
    bank = boundary.cases()
    for radius in boundary.RADII:
        for depth in boundary.DEPTHS:
            groups = {panel: [row for row in bank if row['panel'] == panel and
                              row['family_r'] == radius and row['depth'] == depth]
                      for panel in ('U', 'U_no_cut')}
            for group in groups.values():
                assert len(group) == 3*(depth+3)
                assert {row['assignment'] for row in group} == set(range(depth+3))
                assert {row['halo'] for row in group} == {-1, radius, radius+1}
            assert {(row['text'], row['halo']) for row in groups['U']} == {
                (row['text'], row['halo']) for row in groups['U_no_cut']}
            encoded = [core.encode(boundary.initial_state(row['text'], radius))
                       for row in groups['U'] if row['halo'] == radius]
            assert len(set(encoded)) == 1


def test_e_and_directed_fixtures_are_fixed():
    bank = boundary.cases()
    e = [row for row in bank if row['panel'] == 'E' and row['family_r'] == 2]
    assert len(e) == 6
    assert {row['text'] for row in e} == {'((111)110111)', '((111)111011)'}
    assert all(row['geometry'] == [14, 9, 1] and row['horizons'] == 2 for row in e)
    directed = [row for row in bank if row['panel'] == 'D']
    assert {row['text'] for row in directed} == {'(11((11))0011)', '(11((11))0101)'}
    assert {row['halo'] for row in directed} == {-1, 0, 1, 2}
    assert all(row['geometry'] == [128, 8, 5] and row['horizons'] == 3 for row in directed)
