"""B6au exact per-rank aggregate profile from bounded global reductions."""
import time

from .first_divergence import Engine
from .historical_bridge_certificate import require
from .grammar_module_bank import word


FIELDS = ('chars', 'bits', 'ones')


def coefficients(before, after):
    require(all(type(v[k]) is int and 0 <= v['ones'] <= v['bits'] <= v['chars']
                for v in (before, after) for k in FIELDS), 'Valid integer counts')
    c, d, z = (before[k]-after[k] for k in FIELDS)
    require(c >= d >= z >= 0 and (c-d) % 2 == 0, 'Reduction loss invariants')
    l, w = (c-d)//2, (c+d)//2
    require((l > 0 and w >= l) or l == w == z == 0, 'Nonempty leaves or fixed point')
    return dict(L=l, W=w, Z=z)


def measure(e, root, max_passes=64, guard=lambda: None, notify=lambda row, cost: None):
    require(type(max_passes) is int and max_passes > 0, 'Positive pass ceiling')
    initial = e.counts(root)
    ranks, costs = [], []
    complete = False
    for rank in range(1, max_passes+1):
        guard()
        before = e.counts(root)
        nodes_before = len(e.store.nodes)
        start = time.monotonic()
        following = e.prune(root)
        elapsed = time.monotonic()-start
        after = e.counts(following)
        profile = coefficients(before, after)
        row = dict(rank=rank, before=before, after=after, **profile)
        cost = dict(rank=rank, seconds=elapsed, nodes_before=nodes_before,
                    nodes_after=len(e.store.nodes), new_nodes=len(e.store.nodes)-nodes_before)
        guard()
        notify(row, cost)
        costs.append(cost)
        root = following
        if not profile['L']:
            require(before == after, 'Fixed-point probe counts')
            complete = True
            break
        ranks.append(row)
    result = dict(status='complete' if complete else 'censored-pass-limit', initial=initial,
        ranks=ranks, terminal=e.counts(root), passes_executed=len(costs),
        last_reducing_rank=len(ranks), fixed_point_certified=complete,
        fixed_point_probe_rank=len(costs) if complete else None,
        tail='zero-certified' if complete else 'unresolved', max_passes=max_passes)
    verify(result)
    return result, costs


def verify(profile):
    """Forward arithmetic from stored rank coefficients, without engine access."""
    running = dict(profile['initial'])
    for rank, row in enumerate(profile['ranks'], 1):
        require(row['rank'] == rank and row['before'] == running, 'Contiguous rank/input binding')
        l, w, z = row['L'], row['W'], row['Z']
        require(all(type(x) is int for x in (l, w, z)) and 0 < l <= w and 0 <= z <= w-l,
                'Structural coefficient validity')
        running = dict(chars=running['chars']-w-l, bits=running['bits']-w+l, ones=running['ones']-z)
        require(row['after'] == running and 0 <= running['ones'] <= running['bits'] <= running['chars'],
                'Forward rank accounting')
    require(profile['terminal'] == running and profile['last_reducing_rank'] == len(profile['ranks']),
            'Terminal/count binding')
    complete = profile['fixed_point_certified']
    require(profile['status'] == ('complete' if complete else 'censored-pass-limit'), 'Completion status')
    require(profile['tail'] == ('zero-certified' if complete else 'unresolved'), 'Tail classification')
    require(profile['passes_executed'] == len(profile['ranks'])+int(complete), 'Probe count')
    require(profile['fixed_point_probe_rank'] == (profile['passes_executed'] if complete else None), 'Fixed-point probe')
    require(0 < profile['passes_executed'] <= profile['max_passes'] and
            (complete or profile['passes_executed'] == profile['max_passes']), 'Pass ceiling')
    return True


def compact(profile):
    return dict(initial=profile['initial'], ranks=[{k: r[k] for k in ('rank', 'L', 'W', 'Z')} for r in profile['ranks']],
                complete=profile['fixed_point_certified'], tail=profile['tail'])


def synthetic_cases():
    # Balanced repeated units cannot create a cross-copy leaf. Fringes are outside.
    return [dict(label='flat_repeat30', unit='(01)', exponent=30, fringe=False),
            dict(label='branched_repeat24', unit='((01)1)(1(0))', exponent=24, fringe=False),
            dict(label='unary32_repeat30', unit='('*32+'1'+')'*32, exponent=30, fringe=False),
            dict(label='blocked_fringe_repeat20', unit='(()0)((1))', exponent=20, fringe=True)]


def synthetic_graph(case):
    g = word(case['unit'])
    for _ in range(case['exponent']):
        g.root = g.cat(g.root, g.root)
    if case['fringe']:
        from .operation_state_graph import OPEN, CLOSE
        g.root = g.join([g.add(CLOSE), g.root, g.add(OPEN)])
    return g


def scaled_expected(case, literal_census):
    factor = 1 << case['exponent']
    counts = {name: {k: n*factor+int(case['fringe'] and k == 'chars')*2 for k, n in literal_census[name].items()}
              for name in ('initial', 'terminal')}
    return dict(**counts, ranks=[dict(rank=r['rank'], **{k: r[k]*factor for k in ('L', 'W', 'Z')})
                                  for r in literal_census['ranks']])
