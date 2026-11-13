"""B6dw: exact signed count balance; no new model or source queries."""
from .historical_bridge_certificate import require

MAPS=((1,0,'discovery'),(3,1,'discovery'),(4,2,'discovery'),(0,5,'prespecified'),(2,6,'prespecified'))
CLASSES=('both-zero','one-component-zero','same-sign','opposite-sign')


def scalar(n22g,n23g,n23h,n24h):
    require(all(type(v) is int and v>=0 for v in (n22g,n23g,n23h,n24h)),'Nonnegative integer counts')
    before=n23h-n22g;final=n24h-n23g;inherited=2*before
    source=n23g-2*n22g;target=n24h-2*n23h
    require(source>=0 and target>=0,'Protected intrinsic copy remainders')
    extra=target-source;require(final==inherited+extra,'Exact signed balance')
    loss=abs(inherited)+abs(extra)-abs(final)
    require(loss>=0 and loss%2==0,'Paired integer cancellation')
    kind=CLASSES[0] if inherited==extra==0 else CLASSES[1] if not inherited or not extra else CLASSES[2] if inherited*extra>0 else CLASSES[3]
    return dict(before_delta=before,final_delta=final,inherited_delta=inherited,source_remainder=source,target_remainder=target,remainder_delta=extra,cancellation=loss//2,classification=kind)


def summary(rows):
    out={label:sum(abs(r[key]) for r in rows) for label,key in (('before_L1','before_delta'),('inherited_L1','inherited_delta'),('remainder_L1','remainder_delta'),('final_L1','final_delta'))}
    out.update({label:sum(r[key] for r in rows) for label,key in (('inherited_signed','inherited_delta'),('remainder_signed','remainder_delta'),('final_signed','final_delta'),('cancellation','cancellation'))})
    out['classification_counts']={kind:sum(r['classification']==kind for r in rows) for kind in CLASSES}
    require(out['inherited_L1']+out['remainder_L1']==out['final_L1']+2*out['cancellation'],'L1 accounting with cancellation')
    return out


def analyse(counts):
    require(set(counts)=={'22','23','24'},'Complete three-source domain')
    for row in counts.values():
        require(len(row['table'])==len(row['path_counts'])==7 and all(len(r)==8 for r in row['table']),'Fixed seven by eight domain')
    maps=[]
    for g,h,provenance in MAPS:
        cells=[scalar(counts['22']['table'][g][c],counts['23']['table'][g][c],counts['23']['table'][h][c],counts['24']['table'][h][c]) for c in range(8)]
        allclass=scalar(counts['22']['path_counts'][g],counts['23']['path_counts'][g],counts['23']['path_counts'][h],counts['24']['path_counts'][h])
        maps.append(dict(source_path=g,target_path=h,provenance=provenance,cells=cells,literal_summary=summary(cells),allclass=allclass))
    strata={name:dict(literal_summary=summary([c for m in maps if m['provenance']==name for c in m['cells']]),allclass_summary=summary([m['allclass'] for m in maps if m['provenance']==name])) for name in ('discovery','prespecified')}
    return dict(status='signed-balance-verified',maps=maps,literal_summary=summary([c for m in maps for c in m['cells']]),allclass_summary=summary([m['allclass'] for m in maps]),strata=strata)
