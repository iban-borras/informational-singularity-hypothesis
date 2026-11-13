from v2.predictive_growth import scale_transport_result_analysis as analysis


def fixture(n, sums):
    result = dict(n=n, sums=sums, adequate_support=n >= 1024,
        contrasts={m: (sums[a]-sums[b])/n if n else None for m, (a, b) in analysis.GAINS.items()})
    result.update({f: 0 for f in ('context_answers', 'known_symbols', 'anchor_known_transitions',
        'reference_known_transitions', 'common_copy_matches', 'first_order_copy_matches')})
    return result


def test_weightings_counts_and_missing_support_stay_distinct():
    rows = [fixture(2, [12, 12, 8, 4, 6, 2, 2, 1, 5]),
            fixture(6, [6, 12, 6, 12, 12, 6, 6, 6, 6]), fixture(0, [0]*9)]
    group = analysis.summarize(rows)
    assert group['answer_visits'] == 8 and group['panels'] == 3 and group['scored_panels'] == 2
    assert group['transport_gain_weighted'] == .25 and group['transport_gain_equal'] == 1.5
    assert group['transport_gain_positive'] == 1 and group['E_T2_le_005'] == 0
    empty = analysis.summarize(rows, adequate_only=True)
    assert empty['answer_visits'] == 0 and empty['scored_panels'] == 0
    assert empty['transport_gain_weighted'] is None and empty['transport_gain_equal'] is None


def test_copy_books_are_not_pooled():
    row = dict(instrument='unit', horizon=16, model='F4', budget_bytes=65536, target_scale=26, q=1,
        diagnostics=dict(common_anchor_copy=[dict(region=0, category='unknown-or-mixed', n=2, sums=[4]*9)],
                         actual_first_order_copy=[dict(region=1, category='certified-unmatched', n=2, sums=[6]*9)]))
    groups = analysis.copy_groups([row])
    assert len(groups) == 2 and {g['answer_visits'] for g in groups} == {2}
    assert {g['book'] for g in groups} == {'common_anchor_copy', 'actual_first_order_copy'}
    assert {g['unchanged_sum'] for g in groups} == {4, 6}
