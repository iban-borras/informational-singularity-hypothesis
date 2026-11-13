"""B6dg: donor-donor observable on unchanged saved assignments."""
from fractions import Fraction as F
from math import lcm
from .inventory_peak_decomposition import BANKS,DEPTHS,EDGES,require

KINDS=('full','full_on_core','core','score_change','selection_change','total_change','original_core','original_excess')


def score(bins):
    return sum((F(b,a+b) for a,b in bins),F())/len(bins) if all(a+b for a,b in bins) else None


def build(saved,alignment,pilots,guard=lambda:None,notify=lambda a,b:None):
    ids=alignment['inventory_ids'];models=alignment['models'];core=[[p['quadratic'] for p in pair] for pair in models[0]['polynomials']]
    require(alignment['alignable'] and all([[p['quadratic'] for p in pair] for pair in c['polynomials']]==core and all(p['constant']==0 for pair in c['polynomials'] for p in pair) for c in models),'Shared quadratic map and zero constants')
    cells={};done=0
    for model,meta in zip(models,alignment['metadata']):
        label=model['label'];bank,depth=label.split(':B');source=pilots[bank][depth];n=len(model['contents']);m=len(ids)
        rowmap=[model['paths'].index(p) for p in meta['paths']];colmap=[model['contents'].index(w) for w in meta['contents']]
        def core_bins(raw):
            flat=[0]*(len(rowmap)*n)
            for i,row in enumerate(raw):
                for j,x in enumerate(row):flat[rowmap[i]*n+colmap[j]]=x
            return [[sum(k*flat[a]*flat[b] for a,b,k in terms) for terms in pair] for pair in core]
        records=[];full=[];selected=[];values=[];newly_lost=[];losses=[0]*m
        for j,row in enumerate(source['records']):
            guard();bins=core_bins(row['table']);lost=[i for i,p in zip(ids,bins) if not sum(p)];value=score(bins)
            original=F(row['score']) if row['score'] is not None else None
            if original is not None:full.append(original)
            if value is not None:
                require(original is not None,'Core support contained in full support');selected.append(original);values.append(value)
            elif original is not None:newly_lost.append(j)
            for i,p in enumerate(bins):losses[i]+=sum(p)==0
            records.append(dict(index=j,bins=bins,lost_support_inventory_ids=lost,score=str(value) if value is not None else None))
        cert=next(c for c in saved['cells'] if (c['bank'],c['depth'])==(bank,depth));original_bins=core_bins(cert['original_table']);original=score(original_bins)
        means=[sum(v,F())/len(v) if v else None for v in (full,selected,values)];a,b,c=means
        totals=dict(full=a,full_on_core=b,core=c,score_change=c-b if b is not None else None,selection_change=b-a if b is not None else None,total_change=c-a if c is not None else None,original_core=original,original_excess=original-c if original is not None and c is not None else None)
        comparison=None
        if original is not None and values:
            below=sum(x<original for x in values);equal=sum(x==original for x in values)
            comparison=dict(below=below,equal=equal,above=len(values)-below-equal,percentile_interval=[str(F(below,len(values))),str(F(below+equal,len(values)))])
        cells[label]=dict(attempts=len(records),full_support=len(full),core_support=len(values),newly_lost_indices=newly_lost,loss_by_inventory=losses,
                          original_bins=original_bins,original_lost_support=[i for i,p in zip(ids,original_bins) if not sum(p)],original_comparison=comparison,
                          means={k:str(v) if v is not None else None for k,v in totals.items()},no_linear_control=all(not p['linear'] for pair in model['polynomials'] for p in pair),records=records)
        done+=1;notify(done,6)
    profiles={};peaks={};edges={}
    for bank in BANKS:
        profiles[bank]={k:[cells[f'{bank}:B{d}']['means'][k] for d in DEPTHS] for k in KINDS}
        peaks[bank]={k:None if None in values else F(values[1])>F(values[0]) and F(values[1])>F(values[2]) for k,values in profiles[bank].items()}
        edges[bank]={label:{k:str(F(cells[f'{bank}:B{b}']['means'][k])-F(cells[f'{bank}:B{a}']['means'][k])) if cells[f'{bank}:B{a}']['means'][k] is not None and cells[f'{bank}:B{b}']['means'][k] is not None else None for k in KINDS} for label,a,b in EDGES}
    return dict(status='completed',inventory_ids=ids,cells=cells,profiles=profiles,strict_b23_peak=peaks,edges=edges,changed_observable=True,new_assignments=False,physical_intervention=False,zero_imputed=False,inferential=False)


def verify(saved,alignment,pilots,result,guard=lambda:None,notify=lambda a,b:None):
    """Raw-coordinate formulas and common-denominator arithmetic; never build/score."""
    ids=[x['id'] for x in saved['inventories']];m=len(ids);require(result['inventory_ids']==alignment['inventory_ids']==ids and len(set(ids))==m>0,'Same inventories')
    require(result['status']=='completed' and result['changed_observable'] is True and all(result[k] is False for k in ('new_assignments','physical_intervention','zero_imputed','inferential')),'Declared observable change')
    expected_labels={f'{b}:B{d}' for b in BANKS for d in DEPTHS};require(set(result['cells'])==expected_labels and set(pilots)==set(BANKS),'Complete six cells')
    require(alignment['status']=='completed' and alignment['alignable'],'Certified alignment')
    shared=[p['quadratic'] for pair in alignment['models'][0]['polynomials'] for p in pair]
    require(all([p['quadratic'] for pair in c['polynomials'] for p in pair]==shared and all(p['constant']==0 for pair in c['polynomials'] for p in pair) for c in alignment['models']),'Shared donor core')
    def rational(bs):
        if any(a+b==0 for a,b in bs):return None
        denom=m*lcm(*(a+b for a,b in bs));return F(sum(b*(denom//m//(a+b)) for a,b in bs),denom)
    def mean(values):
        if not values:return None
        den=lcm(*(x.denominator for x in values));return F(sum(x.numerator*(den//x.denominator) for x in values),den*len(values))
    def evaluate(cert,table):
        raw_core=[];raw_full=[]
        for pair in cert['polynomials']:
            q=[];p=[]
            for poly in pair:
                require(poly['constant']==0 and all(type(k) is int and k>=0 for *_,k in poly['linear']+poly['quadratic']),'Nonnegative certified terms')
                value=0
                for g,c,h,d,k in poly['quadratic']:value+=table[g][c]*table[h][d]*k
                q.append(value);p.append(value+sum(table[g][c]*k for g,c,k in poly['linear']))
            raw_core.append(q);raw_full.append(p)
        return raw_core,raw_full
    all_means={};records_checked=0;zero_controls=[];done=0
    for cert in saved['cells']:
        bank,depth=cert['bank'],cert['depth'];label=f'{bank}:B{depth}';source=pilots[bank][depth];cell=result['cells'][label]
        require(source['status']=='completed' and source['inventory_ids']==ids and len(source['records'])==source['planned_attempts']>0,'Fixed ordered sample')
        require(all(source[k] is False for k in ('directed','top_up','original_inserted')),'Unmodified sample policy')
        require(len(cell['records'])==len(source['records']),'Every attempt retained')
        raw_rows=[len(g['members']) for g in cert['classes']];raw_columns=[sum(row[c] for row in cert['original_table']) for c in range(len(cert['contents']))]
        full=[];selected=[];values=[];new_lost=[];losses=[0]*m;no_linear=all(not p['linear'] for pair in cert['polynomials'] for p in pair)
        for j,(r,actual) in enumerate(zip(source['records'],cell['records'])):
            guard();table=r['table'];require(r['index']==j and len(table)==len(raw_rows) and all(len(row)==len(raw_columns) for row in table),'Source order and table shape')
            require(all(type(x) is int and x>=0 for row in table for x in row),'Integer table')
            require(list(map(sum,table))==raw_rows and [sum(row[c] for row in table) for c in range(len(raw_columns))]==raw_columns,'Own margins preserved')
            q,p=evaluate(cert,table);require(p==r['bins'],'Full bin identity P=Q_DD+L')
            lostp=[i for i,pair in zip(ids,p) if not sum(pair)];lostq=[i for i,pair in zip(ids,q) if not sum(pair)]
            require(lostp==r['lost_support_inventory_ids'] and set(lostp).issubset(lostq),'Support nesting per attempt')
            qp,pp=rational(q),rational(p);require(r['score']==(str(pp) if pp is not None else None),'Exact saved full score')
            expected=dict(index=j,bins=q,lost_support_inventory_ids=lostq,score=str(qp) if qp is not None else None);require(actual==expected,'All core bins and rational score')
            if pp is not None:full.append(pp)
            if qp is not None:selected.append(pp);values.append(qp)
            elif pp is not None:new_lost.append(j)
            for i,pair in enumerate(q):losses[i]+=not sum(pair)
            if no_linear:require(q==p and qp==pp,'Zero-linear hard control for every bin/attempt')
            records_checked+=1
        oq,op=evaluate(cert,cert['original_table']);require(op==cert['original_bins'],'Bound original bins');original=rational(oq)
        a,b,c=map(mean,(full,selected,values));totals=dict(full=a,full_on_core=b,core=c,score_change=c-b if b is not None else None,selection_change=b-a if b is not None else None,total_change=c-a if c is not None else None,original_core=original,original_excess=original-c if original is not None and c is not None else None)
        comparison=None
        if original is not None and values:
            lo=sum(x-original<0 for x in values);hi=sum(x-original>0 for x in values);eq=len(values)-lo-hi
            comparison=dict(below=lo,equal=eq,above=hi,percentile_interval=[str(F(lo,len(values))),str(F(lo+eq,len(values)))])
        expected=dict(attempts=len(source['records']),full_support=len(full),core_support=len(values),newly_lost_indices=new_lost,loss_by_inventory=losses,original_bins=oq,original_lost_support=[i for i,pair in zip(ids,oq) if not sum(pair)],original_comparison=comparison,means={k:str(v) if v is not None else None for k,v in totals.items()},no_linear_control=no_linear)
        require({k:v for k,v in cell.items() if k!='records'}==expected,'Every support, original rank and exact centre')
        if c is not None:require(totals['total_change']==totals['score_change']+totals['selection_change'],'Score/selection identity')
        if no_linear:
            require(oq==op and len(full)==len(values) and a==b==c,'Exact zero-linear source control')
            zero_controls.append(label)
        all_means[label]=expected['means'];done+=1;notify(done,6)
    profiles={};peaks={};edges={}
    for bank in BANKS:
        profiles[bank]={key:[all_means[f'{bank}:B{d}'][key] for d in DEPTHS] for key in KINDS}
        peaks[bank]={key:None if any(v is None for v in values) else min(F(values[1])-F(values[0]),F(values[1])-F(values[2]))>0 for key,values in profiles[bank].items()}
        edges[bank]={}
        for name,a,b in EDGES:
            x,y=all_means[f'{bank}:B{a}'],all_means[f'{bank}:B{b}'];edges[bank][name]={key:str(F(y[key])-F(x[key])) if x[key] is not None and y[key] is not None else None for key in KINDS}
    require(result['profiles']==profiles and result['strict_b23_peak']==peaks and result['edges']==edges,'All profiles and oriented edges')
    return dict(verdict='verified-donor-pair-core',records_checked=records_checked,saved_bins_checked=records_checked*m*2,core_bins_checked=records_checked*m*2,original_bins_checked=len(saved['cells'])*m*2,zero_linear_controls=zero_controls,producer_reused=False,physical_recount_repeated=False)
