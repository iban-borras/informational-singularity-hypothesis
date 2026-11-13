"""B6dn: complete scientific identity for directed certificate reuse."""
from copy import deepcopy
import hashlib
from . import assignment_distribution_feasibility as legacy
from . import second_assignment_bank as bank

require=legacy.require
FIELDS=('source','word','features','context','provenance','ancestry','quarter')


def verify_source_bindings(hashes,bindings):
    for depth,digest in hashes.items():
        require(digest.upper()==bindings[depth]['bindings'][depth]['sha256'].upper(),'Census/copy binding equals compressed source hash')


def physical(row,depth):return (str(depth),*bank.physical_key(row))


def same_science(a,b):
    for field in FIELDS: require(a[field]==b[field],'Conflicting physical certificate field: '+field)


def bind_row(row,slot,trace,depth,lengths):
    legacy.certificate(row,slot,trace)
    require(hashlib.sha256(row['word'].encode('ascii')).hexdigest()==row['features']['source_sha256'].lower(),'Exact literal hash')
    require(bank.ancestry(row,int(depth),lengths)==row['ancestry'],'Physical source interval and ancestry')
    require(bank.selection.provenance(row['source'],row['context'],lengths[str(depth)])==row['provenance'],'Physical provenance')


def add(index,row,depth,evidence):
    evidence=dict(evidence)
    for field in ('source_sha256','context_sha256'):
        digest=evidence[field]
        require(isinstance(digest,str) and len(digest)==64 and all(c in '0123456789abcdefABCDEF' for c in digest),'Certificate evidence SHA256')
        evidence[field]=digest.upper()
    key=physical(row,depth)
    if key in index:
        same_science(row,index[key]['row'])
        for field in ('source_sha256','context_sha256'):
            require(evidence[field]==index[key]['evidence'][0][field],'Conflicting physical certificate evidence: '+field)
        index[key]['evidence'].append(evidence)
    else:index[key]=dict(row=row,evidence=[evidence])


def cover(index,row,depth):
    entry=index.get(physical(row,depth))
    if entry is None:return None
    same_science(row,entry['row'])
    return dict(target_id=row['id'],certificate_id=entry['row']['id'],depth=str(depth),physical=list(physical(row,depth)),evidence=entry['evidence'])


def lots(missing):
    require(len(missing)<=48,'At most48 prefix-fixed missing sites')
    out={}
    for depth in ('22','23','24'):
        rows=sorted((r for d,r in missing if str(d)==depth),key=bank.support.site_key)
        require(len({r['id'] for r in rows})==len(rows),'Unique directed IDs')
        require(len(rows)<=150 and all(0<legacy.parent_size(r)<=65536 for r in rows) and sum(map(legacy.parent_size,rows))<=4<<20,'Single bounded lot per depth')
        if rows:out[depth]=rows
    return out


def cohort_catalogs(cells,index):
    catalogs={b:dict(by_depth={d:dict(rows=[]) for d in ('22','23','24')}) for b in ('old','new')}; coverage={}
    for key,c in cells.items():
        covered=[]
        for row in c['rows']:
            proof=cover(index,row,c['depth']);require(proof is not None,'Every fixed cohort site certified')
            covered.append(proof);catalogs[c['bank']]['by_depth'][str(c['depth'])]['rows'].append(deepcopy(row))
        coverage[key]=covered
    for catalog in catalogs.values():
        for entry in catalog['by_depth'].values():
            entry['rows'].sort(key=bank.support.site_key)
            require(len({r['id'] for r in entry['rows']})==len(entry['rows']),'Cohort catalog unique IDs')
    return catalogs,coverage
