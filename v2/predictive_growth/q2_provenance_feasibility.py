"""B6ch: exact inventory support across Q2 provenances, banks and depths."""
from collections import Counter,defaultdict
from itertools import product
import json
from . import common_support_bank as support

require,Limit,DEPTHS=support.require,support.Limit,support.DEPTHS
VIEWS=(('old','copy1'),('old','copy2'),('new','copy1'),('new','copy2'))


def key(m,s):
    words=tuple(sorted(m['catalog']['words'][i] for i in s['material_ids']))
    paths=tuple(sorted(tuple(map(tuple,m['catalog']['paths'][i])) for i in s['context_ids']))
    require(len(words)==len(set(words))==len(paths)==len(set(paths))==2,'Two distinct contents and paths')
    return words,paths


def block(rows,region):
    found=[b for b in rows if b['quarter']==1 and b['region']==region]
    require(len(found)==1,'Exactly one Q2 provenance block');return found[0]


def prepare(matchings,catalogs,guard=lambda:None):
    maps=[]
    for bank,region in VIEWS:
        m=matchings[bank];b=block(m['blocks'],region);table={key(m,s):i for i,s in enumerate(b['common_signatures'])}
        require(len(table)==len(b['common_signatures']),'Unique exact inventories');maps.append(table)
    union=sorted(set.union(*(set(m) for m in maps)));common=sorted(set.intersection(*(set(m) for m in maps)))
    ids={k:i for i,k in enumerate(union)};shared=[ids[k] for k in common]
    records=[];masks=Counter()
    for k in union:
        mask=sum(1<<i for i,m in enumerate(maps) if k in m);masks[mask]+=1
        records.append(dict(id=ids[k],words=list(k[0]),paths=[[list(t) for t in p] for p in k[1]],presence_mask=mask,
            original_indices=[m.get(k) for m in maps]))
    coverage=[]
    for i,(bank,region) in enumerate(VIEWS):
        j=2 if region=='copy1' else 3;retained=set(maps[j])&set(maps[j-2])
        coverage.append(dict(bank=bank,region=region,original=len(maps[i]),both_banks_same_provenance=len(retained),shared=len(common),
            lost_to_other_bank_ids=sorted(ids[k] for k in set(maps[i])-retained),
            lost_to_cross_provenance_ids=sorted(ids[k] for k in retained-set(common)),
            total_lost_ids=sorted(ids[k] for k in set(maps[i])-set(common))))
    cells=[]
    for bank,region in VIEWS:
        m=matchings[bank]
        for d in DEPTHS:
            c=catalogs[bank]['by_depth'][d];saved=block(c['blocks'],region)
            lookup={key(m,s):s for s in saved['signatures']};rows={r['id']:r for r in c['rows']};used=set();signatures=[]
            for k in common:
                pairs=lookup[k]['pairs'];require(pairs,'Every common inventory realized in every cell')
                require(len({tuple(sorted(p)) for p in pairs})==len(pairs),'Unique physical pairs')
                for pair in pairs:
                    a,z=[rows[i] for i in pair];require(a['id']!=z['id'] and support.disjoint(a,z),'Disjoint pair')
                    require(all(r['quarter']==1 and r['provenance']['region']==region for r in (a,z)),'Exact cell')
                    require(tuple(sorted((a['word'],z['word'])))==k[0] and tuple(sorted((support.path(a),support.path(z))))==k[1],'Bound separate inventories')
                    require(a['features']['W']!=z['features']['W'] and a['context']['reach']!=z['context']['reach'],'Nondegenerate W/R')
                    used.update(pair)
                signatures.append(dict(inventory_id=ids[k],pairs=pairs));guard()
            cells.append(dict(bank=bank,region=region,depth=d,signatures=signatures,group_ids=sorted(used),physical_pairs=sum(len(s['pairs']) for s in signatures)))
    return dict(status='completed',verdict='feasible-q2-cross-provenance-support' if common else 'bounded-no-q2-cross-provenance-support',
        views=[list(x) for x in VIEWS],inventories=records,shared_inventory_ids=shared,coverage=coverage,cells=cells,
        presence_histogram={str(mask):masks[mask] for mask in range(1,16)},
        assignment_scores_computed=False,new_certificates=0,new_candidates=0,global_cohort_compatibility=False,independent_samples=False)


def verify(matchings,catalogs,banks,result,guard=lambda:None,pair_limit=400000):
    """Independent membership incidence plus type joins on full saved bank rows."""
    def path(r):return [[p['child']['rank'],p['parent']['rank'],p['other_max_rank'],p['unique']] for p in r['context']['path']]
    def encoded(words,paths):return json.dumps([sorted(words),sorted(paths)],separators=(',',':'))
    tables=[];presence=defaultdict(set)
    for i,(bank,region) in enumerate(VIEWS):
        m=matchings[bank];b=next(x for x in m['blocks'] if x['quarter']==1 and x['region']==region);table={}
        for j,s in enumerate(b['common_signatures']):
            k=encoded([m['catalog']['words'][x] for x in s['material_ids']],[m['catalog']['paths'][x] for x in s['context_ids']])
            require(k not in table,'Unique checker signature');table[k]=j;presence[k].add(i)
        tables.append(table)
    ref={encoded(x['words'],x['paths']):x for x in result['inventories']}
    require(len(ref)==len(result['inventories'])==len(presence) and set(ref)==set(presence),'All inventory union identities')
    shared={k for k,v in presence.items() if len(v)==4};hist=Counter()
    for k,where in presence.items():
        row=ref[k];mask=sum(2**i for i in where);hist[str(mask)]+=1
        require(row['presence_mask']==mask and row['original_indices']==[t.get(k) for t in tables],'Exact four-way incidence')
    require(result['presence_histogram']=={str(i):hist[str(i)] for i in range(1,16)},'All presence masks including zeros')
    require(len({x['id'] for x in ref.values()})==len(ref),'Unique inventory IDs')
    require(set(result['shared_inventory_ids'])=={ref[k]['id'] for k in shared} and len(result['shared_inventory_ids'])==len(shared),'Exact twelve-cell shared support')
    require(len(result['coverage'])==4 and len(result['cells'])==12,'Complete coverage and cells')
    for i,(bank,region) in enumerate(VIEWS):
        same={k for k,v in presence.items() if (i%2 in v and i%2+2 in v)}
        allkeys=set(tables[i]);expected=dict(bank=bank,region=region,original=len(allkeys),both_banks_same_provenance=len(same),shared=len(shared),
            lost_to_other_bank_ids=sorted(ref[k]['id'] for k in allkeys-same),lost_to_cross_provenance_ids=sorted(ref[k]['id'] for k in same-shared),total_lost_ids=sorted(ref[k]['id'] for k in allkeys-shared))
        require(result['coverage'][i]==expected,'Every loss stage accounted')
    work=checked=0
    for ci,(bank,region,d) in enumerate((bank,region,d) for bank,region in VIEWS for d in DEPTHS):
        cell=result['cells'][ci];require((cell['bank'],cell['region'],cell['depth'])==(bank,region,d),'Fixed twelve-cell order')
        rows=banks[bank][d]['rows'];lookup={r['id']:r for r in rows};typed=defaultdict(list)
        for r in rows:
            if r['quarter']==1 and r['provenance']['region']==region:typed[(r['word'],json.dumps(path(r),separators=(',',':')))].append(r)
        groups=set();physical=0;byid={r['inventory_id']:r['pairs'] for r in cell['signatures']}
        require(len(byid)==len(cell['signatures']) and set(byid)==set(result['shared_inventory_ids']),'All shared signatures in every cell')
        for k in shared:
            words,paths=json.loads(k);pairs=[]
            for x,y in (paths,paths[::-1]):
                for a,z in product(typed[words[0],json.dumps(x,separators=(',',':'))],typed[words[1],json.dumps(y,separators=(',',':'))]):
                    work+=1
                    if work>pair_limit:raise Limit('Independent type-pair work ceiling')
                    p,q=a['context']['stop_parent'],z['context']['stop_parent']
                    if max(p['start'],q['start'])<min(p['stop'],q['stop']):continue
                    require(a['features']['W']!=z['features']['W'] and a['context']['reach']!=z['context']['reach'],'Informative checker pair')
                    pair=sorted((a,z),key=lambda r:(r['source']['start'],r['source']['stop'],r['id']));pairs.append([r['id'] for r in pair])
            pairs.sort(key=lambda p:tuple((lookup[i]['source']['start'],lookup[i]['source']['stop'],i) for i in p))
            require(pairs==byid[ref[k]['id']] and pairs,'Independent complete physical pairs');physical+=len(pairs)
            for pair in pairs:groups.update(pair)
            guard()
        require(sorted(groups)==cell['group_ids'] and physical==cell['physical_pairs'],'Exact implicated groups and pairs');checked+=physical
        certified={r['id']:r for r in catalogs[bank]['by_depth'][d]['rows']}
        require(all(i in certified and certified[i]==lookup[i] for i in groups),'Every involved group is the exact previously certified row')
    require(result['verdict']==('feasible-q2-cross-provenance-support' if shared else 'bounded-no-q2-cross-provenance-support'),'Honest bounded outcome')
    require(result['assignment_scores_computed'] is False and result['new_candidates']==result['new_certificates']==0,'Feasibility only')
    return dict(status='completed',verdict='verified-q2-cross-provenance-feasibility',feasible=bool(shared),shared_inventories=len(shared),
        physical_pairs_checked=checked,type_pairs_examined=work,cells_checked=12,certificate_claim='previous exact row certificates reused; no new literal replay',
        shared_helpers='fixed source metadata and input identities; signature incidence and pair enumeration separately implemented')
