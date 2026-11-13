"""B6bl: exact L/W/Z by chain bottom, group rank, upward reach and stop."""
from collections import Counter
import time

from . import compressed_chains as forest
from .propagation_distributions import distribution, ratio

STOPS, INTERNAL = forest.STOPS, forest.INTERNAL
require, Limit = forest.require, forest.Limit


class Frontier:
    """Occurrence counts on a shared forest; the caller supplies group contexts."""
    def __init__(self, census, fragment, root_context, open_context, label):
        self.c = census; self.pending = {}; self.sequence = {}
        self.live = self.peak = self.work = self.visits = 0; self.label = label
        close, center, opens = fragment
        self.sadd(close, root_context, 1); self.add(center, root_context, 1); self.sadd(opens, open_context, 1)

    def put(self, store, node, ctx, weight):
        if not weight: return
        row = store.setdefault(node, {})
        if ctx not in row: self.live += 1
        row[ctx] = row.get(ctx, 0) + weight
        self.peak = max(self.peak, self.live)
        if self.live > self.c.context_limit: raise Limit('Joint live context ceiling')

    def add(self, node, ctx, weight): self.put(self.pending, node, ctx, weight)

    def sadd(self, node, ctx, weight):
        if node < 0: self.add(-node-1, ctx, weight)
        elif node: self.put(self.sequence, node, ctx, weight)

    def take(self, store, node):
        row = store.pop(node, {}); self.live -= len(row); self.work += len(row)
        if self.work > self.c.work_limit: raise Limit('Joint processed context ceiling')
        self.visits += 1
        if self.visits % 1024 == 0: self.c.guard()
        return row

    def groups(self):
        c = self.c
        for i in range(len(c.seq)-1, 0, -1):
            row = self.take(self.sequence, i)
            for ctx, weight in row.items():
                a, b, _ = c.seq[i]; self.sadd(a, ctx, weight); self.sadd(b, ctx, weight)
        c.notify(self.label, 0, len(c.nodes))
        for i in range(len(c.nodes)-1, -1, -1):
            if i % 4096 == 0: c.notify(self.label, len(c.nodes)-1-i, len(c.nodes))
            row = self.take(self.pending, i)
            if not row: continue
            n = c.nodes[i]
            if n.tag == 2:
                for ctx, weight in row.items(): self.add(n.a, ctx, weight); self.add(n.b, ctx, weight)
            elif n.tag == 3: yield i, n, row
        require(not self.pending and not self.sequence and self.live == 0, 'Consumed joint contexts')
        c.notify(self.label, len(c.nodes), len(c.nodes))

    def cost(self): return dict(processed_contexts=self.work, peak_live_contexts=self.peak)


def cells(counter):
    return [dict(bottom=b, rank=r, reach=m, termination=s, L=v[0], W=v[1], Z=v[2])
            for (b,r,m,s),v in sorted(counter.items())]


def add_cell(out, key, n, weight):
    row = out.setdefault(key, [0,0,0])
    row[0] += weight; row[1] += weight*n.W; row[2] += weight*n.Z


def upward(c, fragment):
    """Carry the eventual chain top/stop from parents to their unique maximum."""
    q = Frontier(c, fragment, (0,False,0,4), (0,False,0,3), 'joint upward contexts')
    out = {}
    for _, n, contexts in q.groups():
        if not n.rank:
            q.add(n.a, (0,False,0,2), sum(contexts.values())); continue
        for (parent,tied,top,stop), weight in contexts.items():
            if parent:
                require(n.rank < parent <= top, 'Finite rank below parent and chain top')
                if n.rank != parent-1 or tied:
                    top, stop = n.rank, 1 if n.rank == parent-1 else 0
            else: top = n.rank
            add_cell(out, (n.bottom,n.rank,top-n.rank,STOPS[stop]), n, weight)
            q.add(n.a, (n.rank,c.nodes[n.a].multiplicity>=2,top,stop), weight)
    return cells(out), q.cost()


def from_tops(c, fragment):
    """Independent weight assembly: detect chain tops, then follow unique children.

    Shares parser/frontier mechanics with upward(), but never carries upward
    reach contexts or calls it. Each top supplies the weights of its whole path.
    """
    q = Frontier(c, fragment, 0, 1, 'verify from chain tops')
    out = {}; unique = {}; steps = descent_work = 0

    def tick():
        nonlocal descent_work
        descent_work += 1
        if descent_work > c.work_limit: raise Limit('Weighted chain descent ceiling')
        if descent_work % 1024 == 0: c.guard()

    def child(content):
        if content in unique: return unique[content]
        i = content
        while c.nodes[i].tag == 2:
            tick()
            n = c.nodes[i]; a,b = c.nodes[n.a],c.nodes[n.b]
            require(n.multiplicity == 1, 'Unique maximum descent')
            i = n.a if a.maximum == n.maximum and a.multiplicity else n.b
        require(c.nodes[i].tag == 3 and c.nodes[i].rank, 'Finite unique child')
        unique[content] = i
        return i

    for i, n, contexts in q.groups():
        if n.rank:
            stops = Counter()
            for ctx, weight in contexts.items():
                if ctx < 3: stop = (4,3,2)[ctx]
                else:
                    parent,tied = divmod(ctx-3,2)
                    require(0 < n.rank < parent, 'Verifier parent rank')
                    if n.rank == parent-1 and not tied: continue
                    stop = 1 if n.rank == parent-1 else 0
                stops[stop] += weight
            if stops:
                j = i
                for rank in range(n.rank, n.bottom-1, -1):
                    v = c.nodes[j]; steps += 1; tick()
                    require(v.rank == rank and v.bottom == n.bottom, 'Complete descending chain ranks')
                    for stop, weight in stops.items(): add_cell(out,(n.bottom,rank,n.rank-rank,STOPS[stop]),v,weight)
                    if rank > n.bottom: j = child(v.a)
        ctx = 3+2*n.rank+int(c.nodes[n.a].multiplicity>=2) if n.rank else 2
        q.add(n.a, ctx, sum(contexts.values()))
    return cells(out), dict(**q.cost(), chain_steps=steps, descent_work=descent_work, unique_child_cache=len(unique))


def bind(rows, census, ck):
    keys = [(r['bottom'],r['rank'],r['reach'],r['termination']) for r in rows]
    ck(keys == sorted(set(keys)), 'Canonical unique joint cells')
    ranks = {}; paths = {}; reach = Counter()
    for row in rows:
        b,r,m,s = (row[k] for k in ('bottom','rank','reach','termination'))
        l,w,z = (row[k] for k in ('L','W','Z'))
        ck(all(type(x) is int for x in (b,r,m,l,w,z)) and 1<=b<=r<=r+m<=64 and m>=0 and s in STOPS
           and 0<l<=w and 0<=z<=w-l, 'Finite valid weighted cell')
        total = ranks.setdefault(r,[0,0,0])
        for i,v in enumerate((l,w,z)): total[i] += v
        paths.setdefault((b,r+m,s),{})[r] = l
        if r>=2: reach[r,m,s] += l
    ck([dict(rank=r,L=v[0],W=v[1],Z=v[2]) for r,v in sorted(ranks.items())] ==
       [{k:r[k] for k in ('rank','L','W','Z')} for r in census['ranks']], 'Every original L/W/Z marginal')
    hist = []
    for (b,t,s),counts in sorted(paths.items()):
        ck(set(counts)==set(range(b,t+1)) and len(set(counts.values()))==1, 'Each chain represented once at every rank')
        hist.append(dict(bottom=b,top=t,termination=s,chains=counts[b]))
    ck(hist==census['histogram'], 'Complete original chain histogram')
    projected = [dict(rank=r,reach=m,termination=s,groups=n) for (r,m,s),n in sorted(reach.items())]
    ck(projected==distribution(census['histogram'])['joint'], 'Every B6bk rank>=2 reach cell')


def stats(rows):
    totals = {k:sum(r[k] for r in rows) for k in ('L','W','Z')}
    return dict(**totals,mean_W=ratio(totals['W'],totals['L']),mean_Z=ratio(totals['Z'],totals['L']),
        mean_R=ratio(sum(r['reach']*r['L'] for r in rows),totals['L']),
        mean_R_W=ratio(sum(r['reach']*r['W'] for r in rows),totals['W']),
        mean_R_Z=ratio(sum(r['reach']*r['Z'] for r in rows),totals['Z']),
        mean_span=ratio(sum((r['rank']+r['reach']-r['bottom'])*r['L'] for r in rows),totals['L']),
        mean_span_W=ratio(sum((r['rank']+r['reach']-r['bottom'])*r['W'] for r in rows),totals['W']))


def analyze(rows):
    result = {}
    for name, stops in (('full',STOPS),('intrinsic',INTERNAL),('boundary',STOPS[3:])):
        domain = [r for r in rows if r['rank']>=2 and r['termination'] in stops]
        rank_rows = []
        for rank in sorted({r['rank'] for r in domain}):
            part = [r for r in domain if r['rank']==rank]
            by_reach = [dict(reach=m,**stats([r for r in part if r['reach']==m])) for m in range(max(r['reach'] for r in part)+1)]
            by_span = [dict(span=m,**stats([r for r in part if r['rank']+r['reach']-r['bottom']==m]))
                       for m in range(max(r['rank']+r['reach']-r['bottom'] for r in part)+1)]
            rank_rows.append(dict(rank=rank,**stats(part),zero=stats([r for r in part if not r['reach']]),
                positive=stats([r for r in part if r['reach']]),by_reach=by_reach,by_span=by_span))
        result[name] = dict(target_min_rank=2,**stats(domain),ranks=rank_rows)
    return dict(domains=result,all_finite=stats(rows),joint_cells=len(rows),
        conditional_weight_totals_identified=True,within_cell_weight_distribution_identified=False,
        historical_interventions=0,donor_feasibility_certified=False,interiteration_growth_measured=False,
        independent_occurrences_assumed=False,statistical_p_values=False,scaling_fit=False)


def measure(raw, guard=lambda:None, notify=lambda phase,done,total:None, verify=False, **limits):
    c = forest.Census(guard,notify=notify,**limits); started = time.monotonic()
    fragment, initial, source_nodes = c.parse(raw); parsed = time.monotonic()
    if verify: rows,cost = from_tops(c,fragment)
    else: rows,cost = upward(c,fragment)
    return dict(cells=rows,initial=initial,cost=dict(**cost,source_nodes=source_nodes,forest_nodes=len(c.nodes),
        boundary_nodes=len(c.seq),boundary_pairings=c.folds,composition_seconds=parsed-started,
        joint_seconds=time.monotonic()-parsed),method='chain-top-descent' if verify else 'upward-contexts')
