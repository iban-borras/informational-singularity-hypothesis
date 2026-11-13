import pytest

from v2.predictive_growth.transformed_order_readout import cell_counts, word_counts, copied_overlap_components


def test_immobile_is_not_a_scientific_negative_or_evaluable_reference():
    d = dict(track=1, domain='A', view='low', status='inconclusive-immobile', observed=.25,
             limited=True, flat=True, immobile=True)
    value = dict(diagnostics=[d], paired=[dict(status='no-operational-counterpart',
        reference_and_identity_deltas=[[None, None]])], unique_maps=1, changed_boundaries=[0])
    result = cell_counts(value)
    assert result['observed'] == 1 and result['unlimited_nonflat_mobile'] == 0
    assert result['statuses'] == {'inconclusive-immobile': 1}
    assert result['max_changed_boundaries'] == 0


def test_known_transformation_old_word_and_overlapping_flags_are_separate():
    row = dict(order=2, total=7, C=2, A=5, U=0, A_has_collapse=5,
               A_has_literal=3, A_crosses_construction_frame=2, source_word_present=True)
    counts = word_counts([row])['2']
    assert counts['total'] == 7 and counts['A'] == 5
    assert counts.get('types_absent_from_B23_panel', 0) == 0
    assert counts['A_has_collapse']+counts['A_has_literal'] > counts['A']


def test_new_to_panel_word_is_not_mislabelled_as_new_physical_ancestry():
    row = dict(order=1, total=4, C=3, A=1, U=0, A_has_collapse=1,
               A_has_literal=0, A_crosses_construction_frame=0, source_word_present=False)
    c = word_counts([row])['1']
    assert c['occurrences_absent_from_B23_panel'] == 4
    assert c['A_occurrences_absent_from_B23_panel'] == 1


def test_incomplete_word_partition_stops():
    with pytest.raises(ValueError, match='partition'):
        word_counts([dict(total=5, C=1, A=2, U=0)])


def test_copied_overlap_chain_is_connected_without_any_transformed_hull():
    def piece(a, b):
        return dict(certificate=dict(physical_class='C', affine=['S', 2**34+a, 2**34+b]))
    source = dict(pieces=[piece(0, 10), piece(10, 20), piece(20, 30)])
    target = dict(pieces=[piece(5, 15), piece(15, 25),
                          dict(certificate=dict(physical_class='A', affine=None))])
    c = copied_overlap_components([source, target])
    assert c == dict(occurrences=5, components=1, component_size_histogram={'5': 1})
    assert copied_overlap_components([source])['components'] == 3
