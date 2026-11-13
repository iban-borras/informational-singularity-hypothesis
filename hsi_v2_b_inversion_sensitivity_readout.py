"""B6cd: panel 7 directed certificates; separate pair-type and recursive census."""
from collections import Counter
from fractions import Fraction
from itertools import product
from math import prod
from v2.predictive_growth import inversion_sensitivity as study
from v2.predictive_growth.interiteration_lineages_binary import binary

require=study.require


def certify(b,raw,rows,census,lengths,depth):
    s=study.support.selection;require(0<len(rows)<=150,'All involved groups within directed certificate ceiling')
    b.begin(f'B{depth} independent exact source reader',None);arena=s.exact.Arena(b.guard);records,ids,root=binary(raw,arena,128<<20);word=ids[root];del records,ids
    b.begin(f'B{depth} compressed graph decoder',None);g=s.cohort.codec.decode(raw,128<<20,b.guard)
    b.begin(f'B{depth} complete-parent literal certificates',len(rows));cert=s.cohort.certify(g,rows,census['T'],b.guard);b.save('literal_certificates.json',cert)
    import hsi_v2_b_maximum_chains_readout as replay
    paths=[];extra_calls=0
    for i,r in enumerate(rows,1):
        b.guard();p=r['context']['stop_parent'];text=s.cohort.vectors.prior.prior.model_text(g,g.sub(g.root,p['start'],p['stop']),ceiling=65536)
        profile,tree,_=replay.reconstruct(text,guard=b.guard);extra_calls+=profile['probe'];parent_of={child:k for k,n in tree.items() for child in n['children']}
        at=r['source']['start']-p['start'];trace=[]
        while at in parent_of:
            parent=parent_of[at];rank=tree[at]['rank'];rival=max((tree[c]['rank'] for c in tree[parent]['children'] if c!=at),default=0)
            trace.append((rank,tree[parent]['rank'],rival,rank>rival));at=parent
            if rank<=rival:break
        require(tuple(trace)==study.support.path(r),'Independent complete literal path')
        require(study.support.ancestry(r,int(depth),lengths)==r['ancestry'] and s.provenance(r['source'],r['context'],lengths[depth])==r['provenance'],'Exact directed ancestry')
        literal=arena.join([arena.add(1 if c=='(' else 2) if c in '()' else arena.add(3,(1,int(c))) for c in r['word']])
        arena.equal(arena.sub(word,r['source']['start'],r['source']['stop']),literal);paths.append(dict(id=r['id'],path=[list(v) for v in trace],ancestry=r['ancestry']));b.progress(i,len(rows))
    b.save('path_certificates.json',paths);queries=cert['source_interval_queries'];b.begin(f'B{depth} independent exact context intervals',len(queries))
    for i,q in enumerate(queries,1):
        values=arena.sums[arena.sub(word,q['start'],q['stop'])];require(all(q['summary'][name]==values[k] for k,name in enumerate(s.exact.FIELDS)),'Independent context interval summary');b.guard();b.progress(i,len(queries))
    return dict(status='completed',verdict='all-involved-groups-certified',certified_ids=[r['id'] for r in rows],literal_P_calls=cert['literal_P_calls']+extra_calls,
        literal_context_bytes=cert['literal_context_bytes'],literal_replays_per_parent=2,checked_source_queries=len(queries),arena_nodes=len(arena.nodes),
        whole_copy_certificates='reused unchanged; exact current group/path/interval checks only')


def verify(banks,matched,catalog,reference,original,results,analysis,guard=lambda:None):
    total_checked=pair_count=0;active=[b for b in matched['blocks'] if b['common_signatures']]
    def shape(r):return tuple((x['child']['rank'],x['parent']['rank'],x['other_max_rank'],x['unique']) for x in r['context']['path'])
    for d in study.DEPTHS:
        used={};saved=catalog[d];pairs_by_block=[]
        for b,block in zip(active,saved['blocks']):
            signature=b['common_signatures'][0];words=[matched['catalog']['words'][i] for i in signature['material_ids']];paths=[tuple(map(tuple,matched['catalog']['paths'][i])) for i in signature['context_ids']]
            pools=[[r for r in banks[d]['rows'] if (r['quarter'],r['provenance']['region'])==(b['quarter'],b['region']) and r['word']==word and shape(r) in paths] for word in words]
            pairs=[]
            for a,z in product(*pools):
                x,y=a['context']['stop_parent'],z['context']['stop_parent']
                if shape(a)==shape(z) or max(x['start'],y['start'])<min(x['stop'],y['stop']):continue
                pair=sorted([a,z],key=lambda r:(r['source']['start'],r['source']['stop'],r['id']));pairs.append(pair)
            pairs.sort(key=lambda p:tuple((r['source']['start'],r['source']['stop'],r['id']) for r in p));ids=[[r['id'] for r in p] for p in pairs]
            require(block['pairs']==ids and len(ids)==signature['physical_pair_counts'][d] and block['key']==[b['quarter'],b['region']],'Independent every physical type pair')
            require(ids[block['original_index']]==b['representatives'][d],'Original physical pair retained');pair_count+=len(ids)
            pairs_by_block.append(pairs)
            for pair in pairs:used.update({r['id']:r for r in pair})
        require(saved['rows']==sorted(used.values(),key=lambda r:(r['source']['start'],r['source']['stop'],r['id'])) and len(pairs_by_block)==6,'All and only involved groups')
        res=results[d];record_map={tuple(x['pair_indices']):x for x in res['records']};require(len(record_map)==len(res['records'])==prod(map(len,pairs_by_block)),'Complete unique physical cohort records')
        masks=Counter();hist={k:Counter() for k in ('W','Z')};visited=invalid=repeated=baseline=0
        def walk(level,indices,rows):
            nonlocal visited,invalid,repeated,baseline
            if level<6:
                for j,pair in enumerate(pairs_by_block[level]):walk(level+1,indices+(j,),rows+pair)
                return
            visited+=1
            if visited%128==0:guard()
            record=record_map[indices];intervals=sorted((r['context']['stop_parent']['start'],r['context']['stop_parent']['stop']) for r in rows)
            compatible=all(a[1]<=z[0] for a,z in zip(intervals,intervals[1:]))
            if not compatible:
                invalid+=1;require(record['status']=='overlapping-parents','Every invalid cohort retained');i,j=record['conflict'];x,y=rows[i]['context']['stop_parent'],rows[j]['context']['stop_parent']
                require(i<j and max(x['start'],y['start'])<min(x['stop'],y['stop']),'True conflict witness');return
            require(record['status']=='compatible','Every compatible cohort retained');mask=0
            for i in range(6):
                pair=rows[2*i:2*i+2];low=min(pair,key=lambda r:r['word']);high_path=max(shape(r) for r in pair)
                mask+=int(shape(low)==high_path)*2**i
            require(record['mask']==mask,'Independent canonical orientation');masks[mask]+=1
            for k in hist:
                value=sum(r['features'][k]*r['context']['reach'] for r in rows);hist[k][value]+=1
                require(reference['orbits'][d]['assignments'][mask]['scores'][k]==value,'Fixed canonical reference scores')
            anchors=[(r['ancestry']['anchor_depth'],tuple(r['ancestry']['target']),tuple(r['ancestry']['parent'])) for r in rows];dup=len(set(anchors))!=12
            require(record['repeated_direct_anchor']==dup,'Repeated ancestry disclosure');repeated+=dup
            if indices==tuple(saved['original_indices']):baseline+=1;require(mask==reference['by_depth'][d]['original_mask'],'Same original')
        walk(0,(),[]);total_checked+=visited
        require(res['attempted']==visited and res['incompatible']==invalid and res['compatible']==sum(masks.values()) and res['original_exact_cohort_count']==baseline==1,'Complete recursive census totals')
        require(res['cohorts_with_repeated_direct_anchor']==repeated and res['mask_counts']==[dict(mask=i,count=masks[i]) for i in range(64)],'All mask and lineage multiplicities')
        for k,h in hist.items():
            require(res['histograms'][k]==[dict(score=v,count=c) for v,c in sorted(h.items())],'Every representative score coefficient')
            mu=reference['by_depth'][d]['metrics'][k]['mean'];center=Fraction(mu['numerator'],mu['denominator']);m=analysis['by_depth'][d]['metrics'][k]
            require(m['residual_sign_counts']==dict(negative=sum(c for v,c in h.items() if v<center),zero=sum(c for v,c in h.items() if v==center),positive=sum(c for v,c in h.items() if v>center)),'Fixed-reference residual signs')
        require(analysis['by_depth'][d]==study.summarize(res,reference,original[d],d),'All exact descriptive frequency summaries')
        for i,(pairs,saved_orientation) in enumerate(zip(pairs_by_block,analysis['block_orientations'][d])):
            counts=Counter(int(shape(min(p,key=lambda r:r['word']))==max(shape(r) for r in p)) for p in pairs)
            require(saved_orientation==dict(key=saved['blocks'][i]['key'],physical_pair_orientations=[counts[0],counts[1]],
                compatible_cohort_orientations=[sum(c for mask,c in masks.items() if (mask>>i&1)==bit) for bit in (0,1)]),'All block orientation multiplicities')
    require(analysis['comparisons']==study.comparisons(results,reference),'All finite Cartesian cross-depth differences')
    for k in ('W','Z'):
        den=reference['by_depth']['24']['metrics'][k]['total_weight']
        scores={d:[x['score'] for x in results[d]['histograms'][k]] for d in study.DEPTHS}
        expected=(max(scores['24'])<min(scores['22']) and max(scores['24'])<min(scores['23'])) if den else None
        require(analysis['strict_inversion'][k] is expected,'Independent universal strict inversion by score extrema')
    return dict(status='completed',verdict='verified-panel7-inversion-sensitivity',physical_pairs_checked=pair_count,cohorts_checked=total_checked,
        independent_cores='content-type joins; recursive complete cohorts; sorted-interval compatibility; direct scores and signs',
        shared_helpers='exact rational descriptive summary and cross-depth histogram assembly',historical_p_values=False)
