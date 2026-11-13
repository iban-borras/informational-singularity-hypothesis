"""B6dw independent signed-balance reconstruction from saved count tables."""

MAPS = ((1, 0, 'discovery'), (3, 1, 'discovery'), (4, 2, 'discovery'),
        (0, 5, 'prespecified'), (2, 6, 'prespecified'))
CLASSES = ('both-zero', 'one-component-zero', 'same-sign', 'opposite-sign')


def verify(counts, result):
    """No producer helpers; cancellation uses opposite-sign component minima."""
    assert set(counts) == {'22', '23', '24'}
    for depth in ('22', '23', '24'):
        table = counts[depth]['table']
        paths = counts[depth]['path_counts']
        assert len(table) == len(paths) == 7
        assert all(len(row) == 8 for row in table)
        assert all(type(v) is int and v >= 0 for row in table for v in row)
        assert all(type(v) is int and v >= 0 for v in paths)
        assert all(sum(row) <= total for row, total in zip(table, paths))
    for before, after in (('22', '23'), ('23', '24')):
        for g in range(7):
            assert counts[after]['path_counts'][g] >= 2 * counts[before]['path_counts'][g]
            for c in range(8):
                assert counts[after]['table'][g][c] >= 2 * counts[before]['table'][g][c]

    def cell(g, h, c):
        def value(depth, path):
            return (counts[depth]['path_counts'][path] if c is None
                    else counts[depth]['table'][path][c])
        a, b = value('22', g), value('23', h)
        s, t = value('23', g), value('24', h)
        old_delta = b - a
        current_delta = t - s
        copied = old_delta + old_delta
        rest = current_delta - copied
        source_rest, target_rest = s - a - a, t - b - b
        assert source_rest >= 0 and target_rest >= 0
        assert rest == target_rest - source_rest
        if copied == rest == 0:
            category = 'both-zero'
        elif copied == 0 or rest == 0:
            category = 'one-component-zero'
        elif (copied > 0) == (rest > 0):
            category = 'same-sign'
        else:
            category = 'opposite-sign'
        cancelled = min(abs(copied), abs(rest)) if category == 'opposite-sign' else 0
        assert abs(copied) + abs(rest) == abs(current_delta) + 2 * cancelled
        return dict(before_delta=old_delta, final_delta=current_delta,
                    inherited_delta=copied, source_remainder=source_rest,
                    target_remainder=target_rest, remainder_delta=rest,
                    cancellation=cancelled, classification=category)

    def summary(rows):
        # Summation done directly over independently reconstructed scalar records.
        out = dict(before_L1=sum(abs(r['before_delta']) for r in rows),
                   inherited_L1=sum(abs(r['inherited_delta']) for r in rows),
                   remainder_L1=sum(abs(r['remainder_delta']) for r in rows),
                   final_L1=sum(abs(r['final_delta']) for r in rows),
                   inherited_signed=sum(r['inherited_delta'] for r in rows),
                   remainder_signed=sum(r['remainder_delta'] for r in rows),
                   final_signed=sum(r['final_delta'] for r in rows),
                   cancellation=sum(r['cancellation'] for r in rows),
                   classification_counts={k: sum(r['classification'] == k for r in rows)
                                          for k in CLASSES})
        assert out['inherited_L1'] == 2 * out['before_L1']
        assert out['inherited_signed'] + out['remainder_signed'] == out['final_signed']
        assert out['inherited_L1'] + out['remainder_L1'] == out['final_L1'] + 2 * out['cancellation']
        return out

    expected_maps = []
    for g, h, provenance in MAPS:
        cells = [cell(g, h, c) for c in range(8)]
        expected_maps.append(dict(source_path=g, target_path=h, provenance=provenance,
                                  cells=cells, literal_summary=summary(cells),
                                  allclass=cell(g, h, None)))
    expected = dict(status='signed-balance-verified', maps=expected_maps,
                    literal_summary=summary([r for m in expected_maps for r in m['cells']]),
                    allclass_summary=summary([m['allclass'] for m in expected_maps]),
                    strata={p: dict(literal_summary=summary([r for m in expected_maps
                                                            if m['provenance'] == p for r in m['cells']]),
                                    allclass_summary=summary([m['allclass'] for m in expected_maps
                                                              if m['provenance'] == p]))
                            for p in ('discovery', 'prespecified')})
    assert result == expected, 'Independent full signed-balance reconstruction'
    return dict(status='verified', maps=5, literal_cells=40, allclass_cells=5,
                summaries=11, copy_cell_inequalities=112, copy_class_inequalities=14,
                independent_formula=True, producer_imported=False, new_payload_parses=0)
