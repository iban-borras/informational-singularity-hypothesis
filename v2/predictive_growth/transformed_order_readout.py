"""Read-only aggregation of verified B6g ledgers; no fitting or new scoring."""
from collections import Counter, defaultdict
from pathlib import Path

from .runtime import atomic, read, sha


def member(root, manifest, name):
    root = Path(root).resolve()
    path = (root/name).resolve()
    if root not in path.parents or sha(path) != manifest['artifacts'][name]:
        raise ValueError('B6g readout member differs: '+name)
    return read(path)


def cell_counts(value):
    statuses, by_domain, paired = Counter(), defaultdict(Counter), Counter()
    observed, usable, maximum = 0, 0, 0.
    for d in value['diagnostics']:
        statuses[d['status']] += 1
        by_domain[f"B{23+d['track']}/{d['domain']}/{d['view']}"][d['status']] += 1
        observed += d['observed'] is not None
        usable += not d['limited'] and not d['flat'] and not d['immobile'] and d['observed'] is not None
    for row in value['paired']:
        paired[row['status']] += 1
        for delta in row['reference_and_identity_deltas']:
            maximum = max([maximum]+[abs(x) for x in delta if x is not None])
    return dict(statuses=dict(statuses), by_domain=dict(by_domain), observed=observed,
                unlimited_nonflat_mobile=usable, paired=dict(paired), max_paired_abs_delta=maximum,
                unique_maps=value['unique_maps'], max_changed_boundaries=max(value['changed_boundaries']))


def word_counts(rows):
    result = defaultdict(Counter)
    for row in rows:
        if row['total'] != row['C']+row['A']+row['U']:
            raise ValueError('B6g word partition differs')
        c = result[row['order']]
        c['types'] += 1
        for key in ('total', 'C', 'A', 'U', 'A_has_collapse', 'A_has_literal', 'A_crosses_construction_frame'):
            c[key] += row[key]
        if row.get('source_word_present') is False:
            c['types_absent_from_B23_panel'] += 1
            c['occurrences_absent_from_B23_panel'] += row['total']
            c['A_occurrences_absent_from_B23_panel'] += row['A']
    return {str(k): dict(v) for k, v in sorted(result.items())}


def copied_overlap_components(geometries):
    """Unscored diagnosis on exact affine supports only, not widened A hulls."""
    intervals = []
    for g in geometries:
        intervals.extend(p['certificate']['affine'] for p in g['pieces']
                         if p['certificate']['physical_class'] == 'C')
    parent = list(range(len(intervals)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    events = defaultdict(list)
    for i, (origin, lo, hi) in enumerate(intervals):
        events[origin].extend(((lo, 1, i), (hi, 0, i)))
    for timeline in events.values():
        active = set()
        for _, opening, i in sorted(timeline):
            if opening:
                if active:
                    a, b = root(i), root(next(iter(active)))
                    parent[max(a, b)] = min(a, b)
                active.add(i)
            else:
                active.remove(i)
    sizes = Counter(root(i) for i in range(len(intervals)))
    return dict(occurrences=len(intervals), components=len(sizes),
                component_size_histogram={str(k): n for k, n in Counter(sizes.values()).items()})


def aggregate(run, report, expected):
    run, report = Path(run).resolve(), Path(report).resolve()
    if sha(run/'manifest.json') != expected:
        raise ValueError('B6g readout manifest differs')
    manifest, review = read(run/'manifest.json'), read(report)
    if review['status'] != 'verified' or review['manifest_sha256'] != expected:
        raise ValueError('B6g complete independent review required')
    value = member(run, manifest, 'identity.json')
    prep = Path(value['prepared_run']).resolve()
    if sha(prep/'manifest.json') != value['prepared_manifest_sha256']:
        raise ValueError('B6g prepared manifest differs')
    pm = read(prep/'manifest.json')
    repo = Path(__file__).resolve().parents[2]
    for name, h in {**review['original_execution_code'], **review['verification_code']}.items():
        if sha(repo/name) != h:
            raise ValueError('B6g identified code differs: '+name)
    statuses, by_domain, paired, maps = Counter(), defaultdict(Counter), Counter(), Counter()
    cells, score_rows, observed, usable, maximum, changed = [], 0, 0, 0, 0., 0
    component_counts = Counter()
    for index, cell in enumerate(value['cells']):
        key = f'h{cell["horizon"]}-p{cell["phase_quarters"]}-{cell["ownership"]}-f{cell["low"]}-{cell["high"]}'
        a = member(run, manifest, 'cells/'+key+'/analysis.json')
        c = cell_counts(a)
        prepared = member(prep, pm, 'cells/'+key+'/prepared.json')
        c['ancestor_components'] = len(prepared['bundle']['components'])
        c['mobile_pieces'] = prepared['bundle']['mobile_pieces']
        component_counts[c['ancestor_components']] += 1
        del prepared
        statuses.update(c['statuses'])
        for name, counts in c['by_domain'].items():
            by_domain[name].update(counts)
        paired.update(c['paired'])
        maps[c['unique_maps']] += 1
        observed += c['observed']
        usable += c['unlimited_nonflat_mobile']
        maximum, changed = max(maximum, c['max_paired_abs_delta']), max(changed, c['max_changed_boundaries'])
        score_rows += len(a['rows'])
        cells.append(dict(cell=key, **c))
        if (index+1) % 32 == 0:
            print(f'[verified cell summaries] {index+1}/{len(value["cells"])}; no new scores', flush=True)
    geometry, copied_components = [], []
    for width in value['widths']:
        at_width = []
        for view in value['views']:
            g = member(prep, pm, f'geometry/v{view}-w{width}/geometry.json')
            at_width.append(g)
            count, bits = Counter(), Counter()
            for p in g['pieces']:
                c = p['certificate']['physical_class']
                count[c] += 1
                bits[c] += p['bits']
            geometry.append(dict(width_bits=width, view=view, pieces_by_class=dict(count), bits_by_class=dict(bits)))
        copied_components.append(dict(width_bits=width, **copied_overlap_components(at_width)))
    event_classes = [Counter(), Counter()]
    panel_summaries, word_totals = [], [defaultdict(Counter), defaultdict(Counter)]
    for index, binding in enumerate(value['bindings']):
        folder = 'panels/'+binding['key']+'/'
        b, words = member(prep, pm, folder+'binding.json'), member(prep, pm, folder+'words.json')
        ws = [word_counts(rows) for rows in words]
        for track in (0, 1):
            if sum(b['counts'][track]) != b['events'][track]:
                raise ValueError('B6g event partition differs')
            event_classes[track].update(dict(zip(('C', 'A', 'U'), b['counts'][track])))
            for order, counts in ws[track].items():
                if counts['total'] != max(0, b['events'][track]-int(order)):
                    raise ValueError('B6g native word coverage differs')
                word_totals[track][order].update(counts)
        panel_summaries.append(dict(panel=binding['key'], events=b['events'], event_classes=b['counts'], words=ws))
        if (index+1) % 24 == 0:
            print(f'[verified ancestry/word summaries] {index+1}/{len(value["bindings"])}', flush=True)
    if score_rows != review['score_rows'] or sum(sum(v.values()) for v in event_classes) != review['response_rows']:
        raise ValueError('B6g complete report totals differ')
    return dict(schema='hsi-b6g-verified-readout-v1', manifest_sha256=expected,
        review_path=str(report), review_sha256=sha(report), prepared_manifest_sha256=value['prepared_manifest_sha256'],
        aggregation_code_sha256=sha(Path(__file__)), retrospective=True, descriptive_only=True,
        snapshot_payload_reads=0, cells=len(cells), score_rows=score_rows,
        map_histogram={str(k): n for k, n in maps.items()}, max_changed_boundaries=changed,
        ancestor_component_histogram={str(k): n for k, n in component_counts.items()},
        exact_copied_only_overlap_diagnostic=copied_components,
        diagnostic_statuses=dict(statuses), diagnostic_by_domain=dict(by_domain), observed_diagnostic_rows=observed,
        unlimited_nonflat_mobile_diagnostic_rows=usable, paired_statuses=dict(paired), max_paired_abs_delta=maximum,
        geometry=geometry, event_visit_classes=[dict(c) for c in event_classes],
        word_visit_totals=[{k: dict(v) for k, v in t.items()} for t in word_totals],
        panel_summaries=panel_summaries, cell_summaries=cells,
        accounting_notes=['Panel/scale/phase/ownership views overlap; sums are ledger visits, not independent material.',
                          'order k denotes a native word of k+1 symbols.',
                          'A flags overlap; do not add them as a partition.',
                          'Copied-only overlap is an unscored retrospective structural diagnosis, not a replacement reference.',
                          'Absent word means absent from the corresponding B23 panel, not global novelty.',
                          'An identity-only reference is inconclusive, not evidence of absence or full copy explanation.'])


def save_readout(run, report, expected, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    prep = Path(read(run/'identity.json')['prepared_run']).resolve()
    if output in (run, prep) or run in output.parents or prep in output.parents or output.exists():
        raise ValueError('B6g readout output must be new and outside both immutable runs')
    result = aggregate(run, report, expected)
    atomic(output, result)
    return result
