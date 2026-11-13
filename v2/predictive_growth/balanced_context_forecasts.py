"""B6dp: column-scaled SIS proposal, exactly unchanged fixed-margin model law."""
from collections import Counter
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
import hashlib
from . import context_prediction_preparation as original
from .context_prediction_preparation import mask, validate, fit, count_join, count_pairs, compile_pairs, score, sample, select, require


def seed(bank,region,depth,batch):
    return int.from_bytes(hashlib.sha256(f'B6dp-v1:{bank}:{region}:{depth}:{batch}'.encode('ascii')).digest(),'big')


def balance(v,a):
    validate(v);m=v['counts'];r=Counter(v['site_paths']);active=[c for c,n in enumerate(m) if n]
    require(len(a)==len(v['paths']) and all(len(row)==len(m) and all(type(x) is int and 1<=x<=257 for x in row) for row in a),'Bounded original affinities')
    with localcontext() as ctx:
        ctx.prec=50;ctx.rounding=ROUND_HALF_EVEN;b=[Decimal(1) for _ in m]
        def expected(factors):
            out=[Decimal(0) for _ in m]
            for g in sorted(r):
                z=sum(Decimal(a[g][c])*m[c]*factors[c] for c in active)
                for c in active:out[c]+=Decimal(r[g])*a[g][c]*m[c]*factors[c]/z
            return out
        for _ in range(128):
            if not active:break
            e=expected(b)
            for c in active:b[c]*=Decimal(m[c])/e[c]
            scale=max(b[c] for c in active)
            for c in active:b[c]/=scale
        factors=[max(1,min(1000000,int((b[c]*1000000).to_integral_value(rounding=ROUND_HALF_EVEN)))) if c in active else 1 for c in range(len(m))]
        require(all(1<=x<=1000000 for x in factors),'Bounded positive column factors')
        e=expected([Decimal(x) for x in factors]) if active else [Decimal(0)]*len(m)
        residual=max((abs(e[c]/m[c]-1) for c in active),default=Decimal(0))
        diagnostic=dict(iterations=128,decimal_precision=50,rounding='ROUND_HALF_EVEN',quantization_max=1000000,
                        column_factors=factors,expected_column_counts=[str(x) for x in e],max_relative_margin_residual=str(residual),
                        inactive_columns=[c for c in range(len(m)) if c not in active],tolerance_used_for_stopping=None)
    scaled=[[x*factors[c] for c,x in enumerate(row)] for row in a]
    require(original.constant_law(v,a)==original.constant_law(v,scaled),'Rank1 property preserved')
    return scaled,diagnostic


def predict(v,a,seed_value,attempts,guard=lambda:None,phase=lambda name:None,notify=lambda i,n:None):
    guard();scaled,diagnostic=balance(v,a)
    result=original.predict(v,scaled,seed_value,attempts,guard,phase,notify)
    result['scaling']=diagnostic
    return result
