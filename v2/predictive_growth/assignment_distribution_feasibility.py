"""B6ce: complete common-bank coverage and bounded certificate lots, no scores."""
from collections import Counter,defaultdict
from itertools import combinations,product
from . import common_support_bank as support

require,Limit=support.require,support.Limit
DEPTHS=support.DEPTHS


def parent_size(row):
    p=row['context']['stop_parent'];return p['stop']-p['start']


def batches(rows,group_cap=150,byte_cap=4<<20):
    require(group_cap>0 and byte_cap>0,'Positive batch limits')
    out=[];part=[];size=0
    for r in sorted(rows,key=support.site_key):
        n=parent_size(r)
        if n<=0 or n>byte_cap:raise Limit('Single parent exceeds literal batch ceiling')
        if part and (len(part)==group_cap or size+n>byte_cap):
            out.append(dict(ids=part,parent_chars=size));part=[];size=0
        part.append(r['id']);size+=n
    if part:out.append(dict(ids=part,parent_chars=size))
    require(len({i for b in out for i in b['ids']})==len(rows),'Unique batch IDs')
    return out


def certificate(row,slot,path):
    require(slot['id']==path['id']==row['id'],'Bound certificate ID')
    require(slot['features']==row['features'] and slot['quarter']==row['quarter'],'Bound literal features and quarter')
    c=row['context']
    require(slot['stop_parent']==c['stop_parent'] and slot['reach']==c['reach'] and slot['termination']==c['termination'],'Bound complete parent and reach')
    require(slot['context_chars']==parent_size(row),'Complete parent literal size')
    require(tuple(map(tuple,path['path']))==support.path(row) and path['ancestry']==row['ancestry'],'Bound full path and partial ancestry')


def prepare(banks,matched,reusable,guard=lambda:None,notify=lambda a,b:None,pair_limit=400000):
    wi={w:i for i,w in enumerate(matched['catalog']['words'])}
    pi={tuple(map(tuple,p)):i for i,p in enumerate(matched['catalog']['paths'])}
    out={};work=0;done=0
    for d in DEPTHS:
        rows=banks[d]['rows'];lookup={r['id']:r for r in rows};require(len(lookup)==len(rows),'Unique bank IDs')
        used={};blocks=[]
        for b in matched['blocks']:
            common={(tuple(s['material_ids']),tuple(s['context_ids'])):s for s in b['common_signatures']}
            found={k:[] for k in common}
            pool=sorted((r for r in rows if (r['quarter'],r['provenance']['region'])==(b['quarter'],b['region'])),key=support.site_key)
            for a,z in combinations(pool,2):
                work+=1
                if work>pair_limit:raise Limit('Saved pair search work ceiling')
                if work%256==0:guard()
                if not support.disjoint(a,z) or a['features']['W']==z['features']['W'] or a['context']['reach']==z['context']['reach']:continue
                key=tuple(sorted((wi[a['word']],wi[z['word']]))),tuple(sorted((pi[support.path(a)],pi[support.path(z)])))
                if key in found:found[key].append([a['id'],z['id']]);used.update({r['id']:r for r in (a,z)})
            signatures=[]
            for key,pairs in found.items():
                require(len(pairs)==common[key]['physical_pair_counts'][d] and pairs,'All saved common-pair multiplicities')
                signatures.append(dict(material_ids=list(key[0]),context_ids=list(key[1]),pairs=pairs))
            blocks.append(dict(quarter=b['quarter'],region=b['region'],signatures=signatures));done+=1;notify(done,36)
        known=set(used)&set(reusable[d]);missing=[r for i,r in used.items() if i not in known]
        out[d]=dict(rows=sorted(used.values(),key=support.site_key),blocks=blocks,reused_ids=sorted(known),batches=batches(missing))
    require(work==matched['examined_pairs'],'Same complete bank pair work')
    return dict(by_depth=out,examined_pairs=work,assignment_frequencies_computed=False,association_scores_computed=False)


def verify(banks,matched,catalog,reusable,guard=lambda:None):
    """Join each material/context type separately; no producer pair search."""
    words=matched['catalog']['words'];paths=[tuple(map(tuple,p)) for p in matched['catalog']['paths']]
    totals={};pairs_checked=0;allanchors=[]
    for d in DEPTHS:
        bank=banks[d]['rows'];lookup={r['id']:r for r in bank};saved=catalog['by_depth'][d];groups=defaultdict(list);used=set();reuse_count=Counter()
        for r in bank:groups[(r['quarter'],r['provenance']['region'],r['word'],support.path(r))].append(r)
        require(len(saved['blocks'])==len(matched['blocks']),'All blocks including empty ones')
        blocks=[]
        for b,out in zip(matched['blocks'],saved['blocks']):
            require((out['quarter'],out['region'])==(b['quarter'],b['region']) and len(out['signatures'])==len(b['common_signatures']),'Same block and common signature support')
            block_ids=set();pair_count=0
            for sig,s in zip(b['common_signatures'],out['signatures']):
                guard();require((s['material_ids'],s['context_ids'])==(sig['material_ids'],sig['context_ids']),'Frozen signature identity')
                a,z=[words[i] for i in sig['material_ids']];c,e=[paths[i] for i in sig['context_ids']];pairs=[]
                for x,y in ((c,e),(e,c)):
                    for left,right in product(groups[(b['quarter'],b['region'],a,x)],groups[(b['quarter'],b['region'],z,y)]):
                        u,v=left['context']['stop_parent'],right['context']['stop_parent']
                        if max(u['start'],v['start'])<min(u['stop'],v['stop']):continue
                        require(left['features']['W']!=right['features']['W'] and left['context']['reach']!=right['context']['reach'],'Nondegenerate common pair')
                        pair=sorted((left,right),key=lambda r:(r['source']['start'],r['source']['stop'],r['id']))
                        pairs.append([r['id'] for r in pair]);block_ids.update(pairs[-1]);reuse_count.update(pairs[-1])
                pairs.sort(key=lambda pair:tuple((lookup[i]['source']['start'],lookup[i]['source']['stop'],i) for i in pair))
                require(s['pairs']==pairs and len(pairs)==sig['physical_pair_counts'][d],'Independent complete type-join pairs')
                pair_count+=len(pairs)
            used.update(block_ids);pairs_checked+=pair_count
            blocks.append(dict(quarter=b['quarter']+1,region=b['region'],signatures=len(out['signatures']),physical_pairs=pair_count,groups=len(block_ids)))
        require(saved['rows']==sorted((lookup[i] for i in used),key=support.site_key),'All and only implicated rows')
        known=used&set(reusable[d]);missing=used-known
        require(saved['reused_ids']==sorted(known),'Exactly reusable directed certificates')
        flat=[i for b in saved['batches'] for i in b['ids']]
        require(len(flat)==len(set(flat)) and set(flat)==missing,'Missing groups covered once without reusing certified IDs')
        require(flat==[r['id'] for r in sorted((lookup[i] for i in missing),key=support.site_key)],'Prefix-fixed coordinate order')
        for b in saved['batches']:
            require(0<len(b['ids'])<=150 and b['parent_chars']==sum(parent_size(lookup[i]) for i in b['ids'])<=4<<20,'Explicit batch group and literal limits')
        anchors=[(lookup[i]['ancestry']['anchor_depth'],tuple(lookup[i]['ancestry']['target']),tuple(lookup[i]['ancestry']['parent'])) for i in used];allanchors.extend(anchors)
        totals[d]=dict(groups=len(used),reusable_certificates=len(known),missing_certificates=len(missing),physical_pairs=sum(b['physical_pairs'] for b in blocks),
            parent_chars=sum(parent_size(lookup[i]) for i in used),missing_parent_chars=sum(parent_size(lookup[i]) for i in missing),
            partial_ancestry_anchors=len(set(anchors)),region_group_counts=dict(Counter(lookup[i]['provenance']['region'] for i in used)),
            max_pairs_using_one_group=max(reuse_count.values(),default=0),batches=[dict(groups=len(b['ids']),parent_chars=b['parent_chars']) for b in saved['batches']],blocks=blocks)
    return dict(status='completed',verdict='verified-common-bank-certificate-plan',by_depth=totals,physical_pairs_checked=pairs_checked,
        common_signatures=sum(len(b['common_signatures']) for b in matched['blocks']),distinct_partial_ancestry_anchors=len(set(allanchors)),
        global_cohort_compatibility_checked=False,independent_samples=False,assignment_frequencies_computed=False,association_scores_computed=False)
