"""B6de: exact selection contrasts for every one- and two-gate removal."""
from fractions import Fraction as F
from itertools import combinations
from math import lcm
from .inventory_peak_decomposition import BANKS, DEPTHS, EDGES, require

KINDS = ('baseline', 'relaxed', 'added', 'omission', 'selection')


def build(pilots, reference, guard=lambda: None, notify=lambda a, b: None):
    ids = reference['inventory_ids']; m = len(ids)
    require(m >= 3 and len(set(ids)) == m, 'At least three distinct inventories')
    removals = [r for n in (1, 2) for r in combinations(range(m), n)]
    cells = {}; done = 0
    for bank in BANKS:
        cells[bank] = {}
        for depth in DEPTHS:
            p = pilots[bank][depth]; groups = {}
            require(p['inventory_ids'] == ids, 'Fixed inventory order')
            for j, row in enumerate(p['records']):
                guard(); require(row['index'] == j and len(row['bins']) == m, 'Ordered complete bins')
                mask = tuple(i for i, b in enumerate(row['bins']) if sum(b) == 0)
                group = groups.setdefault(mask, dict(indices=[], sums=[F() for _ in ids]))
                group['indices'].append(j)
                if len(mask) <= 2:
                    for i, (a, b) in enumerate(row['bins']):
                        if a+b: group['sums'][i] += F(b, a+b)
            joint = groups.get((), dict(indices=[], sums=[F() for _ in ids]))
            count = len(joint['indices']); total = sum(joint['sums'], F())
            mean = total / (m * count) if count else None
            require(count == reference['cells'][bank][depth]['joint_support'], 'Bound joint population')
            require([str(x/count) if count else None for x in joint['sums']] == reference['cells'][bank][depth]['joint'], 'Bound joint means')
            patterns = [dict(lost_ids=[ids[i] for i in mask], count=len(g['indices']),
                             ratio_sums=[None if i in mask else str(s) for i, s in enumerate(g['sums'])] if len(mask) <= 2 else None)
                        for mask, g in sorted(groups.items())]
            rows = []
            for removed in removals:
                guard(); kept = [i for i in range(m) if i not in removed]; k = len(kept)
                added_indices = []; added_sum = F()
                for n in range(1, len(removed)+1):
                    for mask in combinations(removed, n):
                        if mask in groups:
                            g = groups[mask]; added_indices.extend(g['indices'])
                            added_sum += sum((g['sums'][i] for i in kept), F()) / k
                added_indices.sort(); extra = len(added_indices)
                base_sum = sum((joint['sums'][i] for i in kept), F()) / k
                baseline = base_sum/count if count else None
                relaxed = (base_sum+added_sum)/(count+extra) if count+extra else None
                values = dict(baseline=baseline, relaxed=relaxed, added=added_sum/extra if extra else None,
                              omission=baseline-mean if count else None,
                              selection=relaxed-baseline if count else None)
                rows.append(dict(removed=[ids[i] for i in removed], retained=[ids[i] for i in kept],
                                 joint_count=count, relaxed_count=count+extra, added_indices=added_indices,
                                 **{key: str(v) if v is not None else None for key, v in values.items()}))
            cells[bank][depth] = dict(attempts=len(p['records']), joint_count=count,
                                     joint_mean=str(mean) if mean is not None else None,
                                     loss_patterns=patterns, removals=rows)
            done += 1; notify(done, 6)
    profiles = {}; edges = {}; changed = {}
    for bank in BANKS:
        profiles[bank] = []; edges[bank] = []; changed[bank] = []
        for j in range(len(removals)):
            rows = [cells[bank][d]['removals'][j] for d in DEPTHS]
            values = {key: [r[key] for r in rows] for key in KINDS}
            flags = {key: None if None in v else F(v[1]) > F(v[0]) and F(v[1]) > F(v[2]) for key, v in values.items()}
            profiles[bank].append(dict(removed=rows[0]['removed'], values=values, strict_b23_peak=flags))
            edges[bank].append(dict(removed=rows[0]['removed'], values={label: {
                key: str(F(values[key][DEPTHS.index(b)])-F(values[key][DEPTHS.index(a)]))
                if values[key][DEPTHS.index(a)] is not None and values[key][DEPTHS.index(b)] is not None else None
                for key in KINDS} for label, a, b in EDGES}))
            if flags['baseline'] is True and flags['relaxed'] is False: changed[bank].append(rows[0]['removed'])
    return dict(status='completed', inventory_ids=ids, cells=cells, profiles=profiles, edges=edges,
                peak_lost_after_selection=changed, max_removed=2, physical_intervention=False,
                zero_imputed=False, pooled=False, inferential=False, causal=False)


def verify(pilots, reference, result, guard=lambda: None, notify=lambda a, b: None):
    """Direct row selection and common-denominator scores; no producer aggregation."""
    require(result['status'] == reference['status'] == 'completed', 'Complete results')
    require(result['max_removed'] == 2 and all(result[k] is False for k in
            ('physical_intervention', 'zero_imputed', 'pooled', 'inferential', 'causal')), 'Descriptive scope')
    ids = reference['inventory_ids']; m = len(ids)
    require(result['inventory_ids'] == ids and m >= 3 and len(set(ids)) == m, 'Exact inventories')
    domain = [r for n in (1, 2) for r in combinations(ids, n)]
    for key in ('cells', 'profiles', 'edges', 'peak_lost_after_selection'):
        require(set(result[key]) == set(BANKS), 'Both banks')
    require(set(pilots) == set(BANKS), 'Both source banks')
    records = bins_checked = contrasts = done = 0
    for bank in BANKS:
        require(set(pilots[bank]) == set(result['cells'][bank]) == set(DEPTHS), 'Three depths')
        expected_rows = {}
        for d in DEPTHS:
            p = pilots[bank][d]; cell = result['cells'][bank][d]
            require(p['status'] == 'completed' and p['planned_attempts'] == len(p['records']) > 0 and p['inventory_ids'] == ids, 'Fixed complete lot')
            require(all(p[k] is False for k in ('directed', 'top_up', 'original_inserted')), 'Unchanged sample')
            rows = []; losses = {}; sum_pairs = {}; joint_values = []; joint_indices = []
            for j, r in enumerate(p['records']):
                guard(); bs = r['bins']; records += 1; bins_checked += 2*m
                require(r['index'] == j and len(bs) == m, 'Full ordered records')
                require(all(len(b) == 2 and all(type(x) is int and x >= 0 for x in b) for b in bs), 'Nonnegative integer counts')
                missing = tuple(i for i, (a, b) in zip(ids, bs) if a+b == 0)
                require(list(missing) == r['lost_support_inventory_ids'], 'Loss labels')
                losses[missing] = losses.get(missing, 0)+1
                den = lcm(*(a+b for a, b in bs if a+b)); nums = [b*(den//(a+b)) if a+b else 0 for a, b in bs]
                rows.append((j, frozenset(missing), den, nums))
                if len(missing) <= 2:
                    slots = sum_pairs.setdefault(missing, [[] for _ in ids])
                    for slot, (a, b) in zip(slots, bs):
                        if a+b: slot.append((b, a+b))
                if not missing:
                    value = F(sum(nums), m*den); require(r['score'] == str(value), 'Saved full score')
                    joint_values.append(value); joint_indices.append(j)
                else: require(r['score'] is None, 'Missing support has no full score')
            joint_mean = sum(joint_values, F())/len(joint_values) if joint_values else None
            require(cell['attempts'] == len(rows) and cell['joint_count'] == len(joint_values) and
                    cell['joint_mean'] == (str(joint_mean) if joint_mean is not None else None), 'Joint totals')
            require(cell['joint_count'] == reference['cells'][bank][d]['joint_support'], 'Predecessor joint support')
            mu = reference['cells'][bank][d]['joint']
            for i in range(m):
                ratios = [F(nums[i], den) for _, loss, den, nums in rows if not loss]
                require(mu[i] == (str(sum(ratios, F())/len(ratios)) if ratios else None), 'Predecessor per-inventory mean')
            expected_patterns = []
            for loss in sorted(losses, key=lambda t: tuple(ids.index(i) for i in t)):
                sums = None
                if len(loss) <= 2:
                    sums = []
                    for pairs in sum_pairs[loss]:
                        denom = lcm(*(b for _, b in pairs))
                        sums.append(str(F(sum(a*(denom//b) for a, b in pairs), denom)) if pairs else None)
                expected_patterns.append(dict(lost_ids=list(loss), count=losses[loss], ratio_sums=sums))
            require(cell['loss_patterns'] == expected_patterns, 'Every observed loss pattern and small-pattern sum')
            require(len(cell['removals']) == len(domain), 'Complete removal domain')
            expected_rows[d] = []
            for removed, actual in zip(domain, cell['removals']):
                guard(); gone = frozenset(removed); keep = [i for i in range(m) if ids[i] not in gone]
                base = []; extra = []; added_indices = []
                for j, loss, den, nums in rows:
                    if loss.issubset(gone):
                        value = F(sum(nums[i] for i in keep), len(keep)*den)
                        if loss: extra.append(value); added_indices.append(j)
                        else: base.append(value)
                a = sum(base, F())/len(base) if base else None
                b = sum(base+extra, F())/len(base+extra) if base or extra else None
                c = sum(extra, F())/len(extra) if extra else None
                values = dict(baseline=a, relaxed=b, added=c, omission=a-joint_mean if base else None,
                              selection=b-a if base else None)
                expected = dict(removed=list(removed), retained=[ids[i] for i in keep], joint_count=len(base),
                                relaxed_count=len(base+extra), added_indices=added_indices,
                                **{k: str(v) if v is not None else None for k, v in values.items()})
                require(actual == expected, 'Exact retained-score population and mixture')
                if base or extra:
                    require(len(base+extra)*b == (len(base)*a if base else 0)+(len(extra)*c if extra else 0), 'Mixture identity')
                expected_rows[d].append(expected); contrasts += 1
            done += 1; notify(done, 6)
        profiles = []; edges = []; changed = []
        for j, removed in enumerate(domain):
            values = {key: [expected_rows[d][j][key] for d in DEPTHS] for key in KINDS}
            flags = {key: None if any(v is None for v in seq) else min(F(seq[1])-F(seq[0]), F(seq[1])-F(seq[2])) > 0
                     for key, seq in values.items()}
            profiles.append(dict(removed=list(removed), values=values, strict_b23_peak=flags))
            edge_values = {}
            for label, a, b in EDGES:
                left, right = expected_rows[a][j], expected_rows[b][j]
                edge_values[label] = {k: str(F(right[k])-F(left[k])) if left[k] is not None and right[k] is not None else None for k in KINDS}
            edges.append(dict(removed=list(removed), values=edge_values))
            if flags['baseline'] is True and flags['relaxed'] is False: changed.append(list(removed))
        require(result['profiles'][bank] == profiles and result['edges'][bank] == edges, 'All exact profiles and oriented flanks')
        require(result['peak_lost_after_selection'][bank] == changed, 'Exhaustive composition-controlled peak losses')
    return dict(verdict='verified-support-gate-relaxation', records_checked=records, saved_bins_checked=bins_checked,
                contrasts_checked=contrasts, producer_reused=False, physical_recount_repeated=False)
