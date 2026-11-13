"""B6db: exact differences and sign agreement between saved marginal banks."""
from fractions import Fraction as F
from .undirected_depth_comparison import DEPTHS,require


def compare(old,new):
    for p in (old,new):
        require(p['status']=='completed' and p['depth_order']==list(DEPTHS),'Complete ordered bank')
        require(p['pooled'] is False and p['inferential'] is False and p['joint_peak_probability'] is None,'Marginal banks only')
    sign=lambda v:None if v is None else (F(v)>0)-(F(v)<0)
    signs={bank:{key:[sign(p['original_minus_center'][d][key]) for d in DEPTHS] for key in ('mean','median')} for bank,p in (('old',old),('new',new))}
    def same(a,b):return None if a is None or b is None else a==b
    peaks={key:same(old['b23_strict_peak'][key],new['b23_strict_peak'][key]) for key in ('original','mean','median')}
    sign_agreement={key:None if any(v is None for v in signs['old'][key]+signs['new'][key]) else signs['old'][key]==signs['new'][key] for key in ('mean','median')}
    changes={}
    for d in DEPTHS:
        values=[]
        for p in (old,new):
            row=p['rows'][d];interval=row['original_comparison']['empirical_percentile_interval']
            values.append({**{k:row[k] for k in ('original','mean','median','support_fraction')},**{'original_minus_'+k:p['original_minus_center'][d][k] for k in ('mean','median')},'percentile_lower':interval[0] if interval else None,'percentile_upper':interval[1] if interval else None})
        changes[d]={k:str(F(values[1][k])-F(v)) if v is not None and values[1][k] is not None else None for k,v in values[0].items()}
    return dict(status='completed',banks={'old':old,'new':new},new_minus_old=changes,deviation_signs=signs,peak_agreement=peaks,sign_pattern_agreement=sign_agreement,pooled=False,inferential=False,joint_peak_probability=None)


def verify(old,new,result):
    """Independent row arithmetic; does not call compare or its helpers."""
    require(result['status']=='completed' and result['pooled'] is False and result['inferential'] is False and result['joint_peak_probability'] is None,'No inferential or joint-bank claim')
    require(result['banks']=={'old':old,'new':new},'Bound complete bank payloads')
    rows={};signs={};flags={}
    for name,p in (('old',old),('new',new)):
        require(p['status']=='completed' and p['depth_order']==list(DEPTHS) and p['pooled'] is False and p['inferential'] is False and p['joint_peak_probability'] is None,'Complete descriptive bank')
        rows[name]={};signs[name]={'mean':[],'median':[]};flags[name]={}
        for d in DEPTHS:
            row=p['rows'][d];o=F(row['original']);vals={k:row[k] for k in ('original','mean','median','support_fraction')}
            interval=row['original_comparison']['empirical_percentile_interval']
            vals['percentile_lower']=interval[0] if interval else None;vals['percentile_upper']=interval[1] if interval else None
            for key in ('mean','median'):
                offset=o-F(row[key]) if row[key] is not None else None
                require(p['original_minus_center'][d][key]==(str(offset) if offset is not None else None),'Offset bound to own center')
                vals['original_minus_'+key]=str(offset) if offset is not None else None
                signs[name][key].append(None if offset is None else 1 if offset>0 else -1 if offset<0 else 0)
            rows[name][d]=vals
        for key in ('original','mean','median'):
            profile=[p['rows'][d][key] for d in DEPTHS]
            peak=None if any(v is None for v in profile) else F(profile[1])>F(profile[0]) and F(profile[1])>F(profile[2])
            require(p['b23_strict_peak'][key] is peak,'Peak bound to marginal rows');flags[name][key]=peak
    changes={d:{k:str(F(rows['new'][d][k])-F(v)) if v is not None and rows['new'][d][k] is not None else None for k,v in rows['old'][d].items()} for d in DEPTHS}
    require(result['new_minus_old']==changes and result['deviation_signs']==signs,'Exact direction and zero-aware signs')
    expected_peaks={k:None if flags['old'][k] is None or flags['new'][k] is None else flags['old'][k]==flags['new'][k] for k in ('original','mean','median')}
    expected_signs={k:None if any(v is None for v in signs['old'][k]+signs['new'][k]) else signs['old'][k]==signs['new'][k] for k in ('mean','median')}
    require(result['peak_agreement']==expected_peaks and result['sign_pattern_agreement']==expected_signs,'Agreements require fully defined outcomes')
    return dict(verdict='verified-bank-sensitivity-comparison',depths_checked=3,banks_checked=2,producer_reused=False)
