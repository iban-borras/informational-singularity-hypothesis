"""B6cc: independent type joins, fixed selectors, intervals and permutation checks."""
from itertools import product,combinations
import hsi_v2_b_matched_pair_assignments_readout as permutations
from v2.predictive_growth import inventory_sensitivity as study

require=study.require


def verify_selection(banks,matched,selection,guard=lambda:None):
    active=[b for b in matched['blocks'] if b['common_signatures']];require(len(selection['panels'])==8 and len(active)==6,'Eight fixed six-block panels')
    used={d:{} for d in study.DEPTHS};work=checked=0
    shape=lambda r:tuple((s['child']['rank'],s['parent']['rank'],s['other_max_rank'],s['unique']) for s in r['context']['path'])
    site=lambda r:(r['source']['start'],r['source']['stop'],r['id'])
    for j,panel in enumerate(selection['panels'],1):
        m=panel['matched'];require(panel['panel']==j and m['catalog']==matched['catalog'] and m['status']=='feasible-pair-support' and m['informative_blocks']==6,'Panel identity and catalogs')
        require(len(m['blocks'])==6,'All six selected blocks');chosen={d:[] for d in study.DEPTHS}
        for old,block in zip(active,m['blocks']):
            count=len(old['common_signatures']);ix=(j*(count-1))//8;sig=old['common_signatures'][ix]
            require(count>=9 and block['signature_index']==ix and block['signature_count']==count and block['common_signatures']==[sig] and
                (block['quarter'],block['region'])==(old['quarter'],old['region']),'Predetermined alternative inventory index')
            words=[matched['catalog']['words'][i] for i in sig['material_ids']];paths=[tuple(map(tuple,matched['catalog']['paths'][i])) for i in sig['context_ids']]
            for d in study.DEPTHS:
                pools=[[r for r in banks[d]['rows'] if (r['quarter'],r['provenance']['region'])==(old['quarter'],old['region']) and r['word']==w and shape(r) in paths] for w in words]
                valid=[]
                for a,z in product(*pools):
                    work+=1
                    if work>1000000:raise study.Limit('Independent type-join ceiling')
                    guard();x,y=a['context']['stop_parent'],z['context']['stop_parent']
                    if shape(a)==shape(z) or max(x['start'],y['start'])<min(x['stop'],y['stop']):continue
                    valid.append(sorted([a,z],key=site))
                valid.sort(key=lambda pair:tuple(site(r) for r in pair));require(len(valid)==sig['physical_pair_counts'][d] and valid,'Independent frozen multiplicity')
                require(block['representatives'][d]==[r['id'] for r in valid[0]],'First coordinate pair, no score selection')
                chosen[d].extend(valid[0]);used[d].update({r['id']:r for r in valid[0]});checked+=1
        require(m['selected']==chosen,'All selected records equal saved bank')
        any_conflict=False
        for d,rows in chosen.items():
            intervals=sorted((r['context']['stop_parent']['start'],r['context']['stop_parent']['stop']) for r in rows)
            compatible=all(a[1]<=z[0] for a,z in zip(intervals,intervals[1:]));any_conflict|=not compatible
            bad=set()
            for a,z in combinations(rows,2):
                x,y=a['context']['stop_parent'],z['context']['stop_parent']
                if max(x['start'],y['start'])<min(x['stop'],y['stop']):bad.add(tuple(sorted((a['id'],z['id']))))
            recorded=[tuple(sorted(c)) for c in panel['conflicts'][d]]
            require(len(recorded)==len(bad) and set(recorded)==bad and compatible==(not bad),'All global overlap conflicts')
        require(panel['status']==('incompatible' if any_conflict else 'compatible'),'Panel compatibility without replacement')
    require(selection['rows']=={d:sorted(v.values(),key=site) for d,v in used.items()} and selection['selection_uses_scores'] is False,'Exactly all directed IDs')
    return dict(selected_pairs_checked=checked,type_join_attempts=work)


def verify(banks,matched,selection,certs,paths,cohorts,analyses,summary,guard=lambda:None,notify=lambda a,b:None):
    result=verify_selection(banks,matched,selection,guard);assignments=bins=polynomials=0;expected_cohorts={}
    require(set(analyses)=={str(i) for i in range(1,9)},'All eight outcomes')
    for panel in selection['panels']:
        label=str(panel['panel'])
        if panel['status']=='compatible':
            expected_cohorts[label]=study.extract(panel,certs,paths);require(cohorts[label]==expected_cohorts[label],'All certified panel rows')
            v=permutations.verify(cohorts[label],analyses[label],guard);assignments+=v['physical_assignments'];bins+=v['checked_histogram_bins'];polynomials+=v['polynomial_products']
        else:require(analyses[label]==dict(status='incompatible',conflicts=panel['conflicts']),'Unresolved panel not scored')
        notify(panel['panel'],8)
    require(cohorts==expected_cohorts and summary==study.summarize(selection,analyses),'All coverage, signs, ordering and dependencies')
    return dict(status='completed',verdict='verified-eight-inventory-panels',**result,physical_assignments=assignments,canonical_assignments_checked=assignments,
        checked_histogram_bins=bins,polynomial_products=polynomials,independent_cores='type joins; fixed indices; coordinate first pair; sorted interval compatibility; physical permutations and analytic moments',
        shared_helpers='certified extraction; rational rendering; panel and difference summary assembly',historical_p_values=False)
