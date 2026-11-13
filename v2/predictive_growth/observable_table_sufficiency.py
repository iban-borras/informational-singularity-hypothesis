"""Sufficient finite certificate that the declared observable factors through a table."""
from collections import Counter
from itertools import combinations
from .context_prediction_preparation import require,validate


def certify(v):
    validate(v);groups=[[i for i,g in enumerate(v['site_paths']) if g==h] for h in range(len(v['paths']))]
    blocks=[]
    for inv in v['inventories']:
        g,h=inv['paths'];excluded=[]
        for i in groups[g]:
            for j in groups[h]:
                if not v['adjacency'][i][j]:excluded.append([i,j])
        blocks.append(dict(inventory=inv['id'],paths=[g,h],left_sites=len(groups[g]),right_sites=len(groups[h]),
            possible_pairs=len(groups[g])*len(groups[h]),excluded_pairs=len(excluded),first_excluded=None if not excluded else excluded[0],complete=not excluded))
    # Separate census: each unordered physical pair counted once, keyed by paths.
    pairs=Counter();missing=Counter()
    for i,j in combinations(range(len(v['site_paths'])),2):
        g,h=v['site_paths'][i],v['site_paths'][j]
        if g==h:continue
        key=tuple(sorted((g,h)));pairs[key]+=1
        if not v['adjacency'][i][j]:missing[key]+=1
    for b in blocks:
        key=tuple(sorted(b['paths']))
        require(b['possible_pairs']==pairs[key] and b['excluded_pairs']==missing[key],'Independent crosspath census')
    complete=all(b['complete'] for b in blocks)
    return dict(status='table-sufficient-certified' if complete else 'not-certified-by-complete-block-test',complete=complete,blocks=blocks,
        site_count=len(v['site_paths']),table_shape=[len(v['paths']),len(v['contents'])],
        checked_inventory_blocks=len(blocks),all_assignments_claim=complete,sensitivity_demonstrated=False)


def table_bins(v,recipe):
    validate(v);require(len(recipe)==len(v['site_paths']),'Recipe length')
    require(all(type(c) is int and 0<=c<len(v['contents']) for c in recipe),'Recipe content index')
    require([recipe.count(c) for c in range(len(v['counts']))]==v['counts'],'Exact content margins')
    table=[[0]*len(v['contents']) for _ in v['paths']]
    for g,c in zip(v['site_paths'],recipe):table[g][c]+=1
    bins=[]
    for inv in v['inventories']:
        g,h=inv['paths'];c,d=inv['contents'];pair=[0,0]
        for x,y in ((c,d),(d,c)):
            aligned=(v['weights'][x]-v['weights'][y])*(len(v['paths'][g])-len(v['paths'][h]))>0
            pair[int(aligned)]+=table[g][x]*table[h][y]
        bins.extend(pair)
    return table,bins
