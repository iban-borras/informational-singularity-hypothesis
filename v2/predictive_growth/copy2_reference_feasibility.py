"""B6dj: saved-pool feasibility, with no provenance relabeling or new draws."""
from itertools import combinations
import re
from . import assignment_control_feasibility as legacy
from . import structural_equivalence as quotient
from . import coefficient_alignment as alignment

require,support=legacy.require,legacy.support


def bind(rows,donor_ids,certified,identities,expected,region='copy2'):
    rows=sorted(rows,key=support.site_key);lookup={r['id']:i for i,r in enumerate(rows)}
    require(region in ('copy1','copy2') and len(rows)==len(lookup)<=256,'Unique bounded physical pool')
    require(len(donor_ids)==len(set(donor_ids)) and all(i in lookup for i in donor_ids),'Fixed donor identities')
    donors=sorted(lookup[i] for i in donor_ids);words=[r['word'] for r in rows];paths=[support.path(r) for r in rows];reach=[r['context']['reach'] for r in rows];weights={}
    for r,w,p,R in zip(rows,words,paths,reach):
        f=r['features'];a,z=r['source']['start'],r['source']['stop'];u,v=r['context']['stop_parent']['start'],r['context']['stop_parent']['stop']
        require(r['quarter']==1 and r['provenance']['region']==region and u<=a<z<=v and z-a==len(w),'Fixed provenance and containing parent')
        parsed=re.fullmatch(r'\(([01]*)\(([01]+)\)([01]*)\)',w);require(parsed is not None and '0' in parsed[2],'Common literal tree with zero child')
        require(tuple(f[k] for k in ('rank','bottom','children','child_ones','value'))==(2,1,1,0,0),'Fixed structural class')
        require(f['W']==len(parsed[1])+len(parsed[3])+1 and f['Z']==parsed[1].count('1')+parsed[3].count('1'),'Literal weight and ones')
        require(R==len(p)-1 and all(t[3] for t in p[:-1]) and not p[-1][3],'Complete fixed path')
        require(w not in weights or weights[w]==f['W'],'Content determines weight');weights[w]=f['W']
        if r['id'] in certified:require(r==certified[r['id']],'Exact certified row')
    signatures=[(tuple(i['words']),tuple(tuple(map(tuple,p)) for p in i['paths'])) for i in identities]
    require(len(set(signatures))==len(signatures)==len(expected)>0 and all(len(b)==2 and sum(b)>0 for b in expected),'Fixed nonempty inventories')
    require(all(len(w)==2 and w[0]!=w[1] and len(p)==2 and p[0]!=p[1] and all(x in weights for x in w) for w,p in signatures),'Distinct available words and paths')
    return dict(rows=rows,words=words,paths=paths,reach=reach,weights=weights,donors=donors,certified=set(certified),signatures=signatures,inventory_ids=[i['id'] for i in identities],expected=expected)


def coverage(cell,guard=lambda:None):
    rows=cell['rows'];D=set(cell['donors']);contents={cell['words'][i] for i in D};available=[contents if i in D else {w} for i,w in enumerate(cell['words'])]
    overlaps=[[rows[u]['id'],rows[v]['id']] for u,v in combinations(cell['donors'],2) if max(rows[u]['source']['start'],rows[v]['source']['start'])<min(rows[u]['source']['stop'],rows[v]['source']['stop'])]
    participants=set();by_path={}
    for words,paths in cell['signatures']:by_path.setdefault(paths,[]).append(words)
    for u,v in combinations(range(len(rows)),2):
        if cell['reach'][u]==cell['reach'][v] or not support.disjoint(rows[u],rows[v]):continue
        for a,b in by_path.get(tuple(sorted((cell['paths'][u],cell['paths'][v]))),[]):
            if (a in available[u] and b in available[v]) or (b in available[u] and a in available[v]):participants.update((u,v))
        guard()
    donor_ids={rows[i]['id'] for i in D};fixed_ids={rows[i]['id'] for i in participants-D};missing_d=sorted(donor_ids-cell['certified']);missing_f=sorted(fixed_ids-cell['certified'])
    return dict(pool_ids=[r['id'] for r in rows],donor_ids=[rows[i]['id'] for i in cell['donors']],fixed_ids=[r['id'] for i,r in enumerate(rows) if i not in D],potential_fixed_participants=sorted(fixed_ids),missing_donor_certificates=missing_d,missing_fixed_certificates=missing_f,overlapping_donors=overlaps,viable=not overlaps and not missing_d and not missing_f)


def build(cell,guard=lambda:None):
    gate=coverage(cell,guard)
    return dict(status='viable' if gate['viable'] else 'not-viable-with-saved-certificates',coverage=gate,quotient=quotient.build(cell,guard) if gate['viable'] else None,new_group_certificates=0,new_assignments=0)


def verify(cell,result,guard=lambda:None):
    rows=cell['rows'];D=cell['donors'];available=set(cell['words'][i] for i in D);known=cell['certified'];participants=set();overlaps=[]
    for u,v in combinations(D,2):
        x,y=rows[u]['source'],rows[v]['source']
        if not (x['stop']<=y['start'] or y['stop']<=x['start']):overlaps.append([rows[u]['id'],rows[v]['id']])
    for words,paths in cell['signatures']:
        for w0,w1 in (words,words[::-1]):
            left=[i for i,r in enumerate(rows) if cell['paths'][i]==paths[0] and (w0 in available if i in D else r['word']==w0)]
            right=[j for j,r in enumerate(rows) if cell['paths'][j]==paths[1] and (w1 in available if j in D else r['word']==w1)]
            for i in left:
                x=rows[i]['context']['stop_parent']
                for j in right:
                    y=rows[j]['context']['stop_parent']
                    if cell['reach'][i]!=cell['reach'][j] and (x['stop']<=y['start'] or y['stop']<=x['start']):participants.update((i,j))
            guard()
    dids=[rows[i]['id'] for i in D];fixed=[r['id'] for i,r in enumerate(rows) if i not in D];potential=sorted(rows[i]['id'] for i in participants if i not in D)
    md=sorted(set(dids)-known);mf=sorted(set(potential)-known);viable=not overlaps and not md and not mf
    gate=dict(pool_ids=[r['id'] for r in rows],donor_ids=dids,fixed_ids=fixed,potential_fixed_participants=potential,missing_donor_certificates=md,missing_fixed_certificates=mf,overlapping_donors=overlaps,viable=viable)
    require(result['coverage']==gate and result['status']==('viable' if viable else 'not-viable-with-saved-certificates') and result['new_group_certificates']==result['new_assignments']==0,'Complete independent coverage gate')
    if not viable:
        require(result['quotient'] is None,'No uncertified quotient promoted')
        return dict(verdict='verified-nonviability-with-saved-certificates',coverage=gate,quotient=None)
    proof=quotient.verify(cell,result['quotient'],guard)
    return dict(verdict='verified-copy2-reference-feasibility',coverage=gate,quotient=proof)


def alignments(targets,controls,guard=lambda:None):
    if any(t['result']['status']!='viable' for t in targets):return dict(status='not-attempted-nonviable-cell',result=None,verification=None)
    cells=[dict(bank=f"copy2/{t['bank']}",depth=t['depth'],**t['result']['quotient']) for t in targets]
    cells.extend(dict(c,bank=f"copy1/{c['bank']}") for c in controls['cells'])
    saved=dict(cells=cells,inventories=controls['inventories'])
    meta=alignment.metadata(cells);paths=sorted(meta[0]['paths']);contents=sorted(meta[0]['contents'])
    possible=all(len(set(c['paths']))==len(paths) and sorted(c['paths'])==paths and len(set(c['contents']))==len(contents) and sorted(c['contents'])==contents for c in meta)
    if possible and len(paths)*len(contents)>80:return dict(status='not-attempted-variable-ceiling',variables=len(paths)*len(contents),result=None,verification=None)
    result=alignment.build(saved,guard);proof=alignment.verify(saved,result,guard)
    return dict(status='aligned' if result['alignable'] else 'not-alignable',result=result,verification=proof)
