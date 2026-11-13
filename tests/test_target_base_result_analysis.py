import pytest

from v2.predictive_growth import target_base_result_analysis as reader


def row(n, context, family='F2', p=2., star=2.1, qa=2.2, local=2.05):
    values = [2.5]*9+[star, p, qa]
    values[5], values[6] = star, local
    return dict(n=n, context_answers=context, fallback_answers=n-context,
        adequate_support=n >= 1024, model=family, qstar_known_symbols=n, qstar_known_transitions=n,
        sums=[v*n for v in values], contrasts={m: values[a]-values[b] if n else None for m, (a, b) in reader.GAINS.items()})


def test_band_and_activity_are_not_conflated_and_weights_differ():
    rows = [row(2048, 0, family='F1', star=2., local=2.), row(1024, 5, p=2.08, local=2.), row(128, 4, p=2.)]
    all_rows, adequate = reader.summarize(rows), reader.summarize(rows, True)
    assert all_rows['Estar_band'] == 2 and all_rows['zero_context_band'] == 1
    assert all_rows['active_context_band'] == 1 and adequate['active_context_band'] == 0
    assert adequate['scored_panels'] == 2 and all_rows['scored_panels'] == 3
    assert all_rows['pstar_weighted'] != all_rows['pstar_equal']
    assert adequate['context_answers'] == 5


def test_empty_not_zero_and_numerical_tolerance_is_not_new_success_rule():
    empty = reader.summarize([row(0, 0)])
    assert empty['Estar_weighted'] is None and empty['scored_panels'] == 0
    reader.near(0., 1e-15)
    reader.near(None, '')
    with pytest.raises(ValueError):
        reader.near(0., .1)
    with pytest.raises(ValueError):
        reader.near(None, 0.)
