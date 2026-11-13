"""B6av: same global profile, certified predecessor copies and exact accounting."""
from fractions import Fraction
import hashlib

from . import reduction_profile as profile
from . import source_provenance_verify as exact
from .interiteration_lineages_binary import binary
from .ordered_composition_source import SourceGraph
from .historical_bridge_certificate import require


def digest(raw):
    return hashlib.sha256(raw).hexdigest().upper()


def decode(raw, budget, guard=lambda: None):
    """Existing bounded reader; reconstruct original records, no compaction."""
    arena = exact.Arena(guard, limit=8000000)
    rows, validated_ids, root = binary(raw, arena, budget)
    del arena, validated_ids
    g = SourceGraph(guard)
    ids = []
    for tag, data in rows:
        if tag == 5:
            data = tuple(ids[k] for k in data)
        ids.append(g.add(tag, data))
    g.root = ids[root]
    del ids, rows
    guard()
    require(g.encode(budget) == raw, 'Canonical original graph encoding')
    return g


def equal_words(raw, previous, budget, guard):
    if raw == previous:
        return dict(method='byte-identical', split_pairs=0)
    a = exact.Arena(guard, limit=8000000)
    _, left, lr = binary(raw, a, budget)
    _, right, rr = binary(previous, a, budget)
    a.equal(left[lr], right[rr])
    return dict(method='separate-exact-word-equality', split_pairs=len(a.equal_pairs), arena_nodes=len(a.nodes))


def certify_copies(g, previous, previous_chars, budget, guard=lambda: None):
    n = previous_chars
    require(type(n) is int and n > 0 and 2*n+2 <= g.summaries[g.root].chars, 'Two disjoint predecessor intervals')
    copies = []
    for a, b in ((0, n), (n+2, 2*n+2)):
        guard()
        raw = g.encode(budget, g.sub(g.root, a, b))
        proof = equal_words(raw, previous, budget, guard)
        copies.append(dict(start=a, stop=b, slice_sha256=digest(raw), **proof))
    return dict(status='certified', predecessor_sha256=digest(previous), predecessor_chars=n,
                copies=copies, copies_count=2, scope='Exact words; protected finite groups, not every future event using copied bits')


def fraction(n, d):
    if not d:
        return None
    f = Fraction(n, d)
    return dict(numerator=str(f.numerator), denominator=str(f.denominator), decimal=float(f))


def coefficient_rows(p):
    profile.verify(p)
    require(p['fixed_point_certified'], 'Complete profile required; no zero padding of censored tail')
    return {r['rank']: {k:r[k] for k in ('L','W','Z')} for r in p['ranks']}


def subtract_copies(before, after):
    old, new = coefficient_rows(before), coefficient_rows(after)
    rows = []
    for rank in range(1, max(len(old), len(new))+1):
        a = old.get(rank, dict(L=0,W=0,Z=0)); b = new.get(rank, dict(L=0,W=0,Z=0))
        copied = {k:2*a[k] for k in a}
        rest = {k:b[k]-copied[k] for k in a}
        l, w, z = (rest[k] for k in ('L','W','Z'))
        require((l > 0 and w >= l and 0 <= z <= w-l) or l == w == z == 0,
                'Residual must count nonnegative additional finite groups')
        rows.append(dict(rank=rank, inherited=copied, total=b, remainder=rest))
    totals = {part:{k:sum(r[part][k] for r in rows) for k in ('L','W','Z')}
              for part in ('inherited','total','remainder')}
    fractions = {k:fraction(totals['inherited'][k],totals['total'][k]) for k in ('L','W','Z')}
    fractions['bit_loss'] = fraction(totals['inherited']['W']-totals['inherited']['L'],
                                    totals['total']['W']-totals['total']['L'])
    fractions['initial_bits'] = fraction(2*before['initial']['bits'], after['initial']['bits'])
    return dict(rows=rows,totals=totals,inherited_fractions=fractions,
                remainder_is_new_independent_information=False)


def tv(left, right):
    """Exact descriptive TV of group-count distributions over all finite ranks."""
    na, nb = sum(left.values()), sum(right.values())
    if not na or not nb:
        return None
    value = sum((abs(Fraction(left.get(k,0),na)-Fraction(right.get(k,0),nb))
                 for k in left.keys() | right.keys()), Fraction(0))/2
    return fraction(value.numerator,value.denominator)


def compare(profiles):
    require(22 in profiles and all(k in (22,23,24) for k in profiles), 'Fixed depths')
    cs = {d:coefficient_rows(p) for d,p in profiles.items()}
    distributions = {d:{r:v['L'] for r,v in c.items()} for d,c in cs.items()}
    pairs = []
    for a,b in ((22,23),(23,24),(22,24)):
        if a in profiles and b in profiles:
            pairs.append(dict(depths=[a,b],groups_tv=tv(distributions[a],distributions[b])))
    transitions = {f'{a}_{b}':subtract_copies(profiles[a],profiles[b]) for a,b in ((22,23),(23,24))
                   if a in profiles and b in profiles}
    residual_tv = None
    if len(transitions) == 2:
        residual_tv = tv(*[{r['rank']:r['remainder']['L'] for r in transitions[k]['rows']}
                          for k in ('22_23','23_24')])
    normalised = {str(d):[dict(rank=r, groups_per_initial_bit=fraction(v['L'],profiles[d]['initial']['bits']),
        group_share=fraction(v['L'],sum(distributions[d].values()))) for r,v in c.items()] for d,c in cs.items()}
    return dict(status='complete-comparison' if len(profiles)==3 else 'partial-depth-comparison',
        depths=sorted(profiles),distances=pairs,transitions=transitions,normalised=normalised,
        remainder_groups_tv=residual_tv,statistical_p_values=False)
