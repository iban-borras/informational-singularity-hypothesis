"""B6be: complete unique-maximum path partition and unexecuted matched control."""
from collections import Counter,defaultdict
import hashlib

from . import profile_intensity as prior

require=prior.require
STOPS=('subordinate','tied_maximum','blocked_parent','unmatched_open_boundary','top_level_boundary')


def census(groups,anchors=(),guard=lambda:None):
    finite={k:g for k,g in groups.items() if g['rank'] is not None};critical={}
    for k,g in finite.items():
        maxima=[c for c in g['children'] if groups[c]['rank']==g['rank']-1]
        critical[k]=maxima[0] if len(maxima)==1 else None
    roles={}
    for k,g in finite.items():
        p=g['parent']
        if p is None:role='top_level_boundary'
        elif groups[p]['stop'] is None:role='unmatched_open_boundary'
        elif groups[p]['rank'] is None:role='blocked_parent'
        elif critical[p]==k:role='unique_maximum'
        elif g['rank']==groups[p]['rank']-1:role='tied_maximum'
        else:role='subordinate'
        roles[k]=role
    paths=[];covered={}
    for bottom in sorted(k for k in finite if critical[k] is None):
        nodes=[];k=bottom
        while True:
            require(k not in covered and len(nodes)<=len(finite),'Acyclic disjoint chain traversal')
            covered[k]=(bottom,len(nodes));nodes.append(k)
            if roles[k]!='unique_maximum':break
            p=finite[k]['parent'];require(finite[p]['rank']==finite[k]['rank']+1,'Consecutive path ranks');k=p
        paths.append(dict(id=bottom,nodes=nodes,bottom_rank=finite[bottom]['rank'],top_rank=finite[k]['rank'],
            edges=len(nodes)-1,groups=len(nodes),termination=roles[k],stop_parent=finite[k]['parent'],
            bottom_kind='leaf' if finite[bottom]['rank']==1 else 'tied_children'))
        guard()
    require(set(covered)==set(finite),'All finite identities exactly once')
    by_path={p['id']:p for p in paths};rows=[]
    for k,g in finite.items():
        chain,index=covered[k];p=by_path[chain]
        rows.append(dict(start=k,stop=g['stop'],parent=g['parent'],rank=g['rank'],W=g['W'],Z=g['Z'],value=g['value'],
            role=roles[k],critical_child=critical[k],chain=chain,index=index,remaining_edges=p['edges']-index))
    ranks=Counter(g['rank'] for g in finite.values());edges=Counter(g['rank'] for k,g in finite.items() if roles[k]=='unique_maximum')
    births=Counter(p['bottom_rank'] for p in paths);tops=Counter(p['top_rank'] for p in paths)
    reconstructed=Counter(r for p in paths for r in range(p['bottom_rank'],p['top_rank']+1))
    require(reconstructed==ranks and len(finite)==len(paths)+sum(edges.values()),'Partition and full profile reconstruction')
    rank_rows=[]
    for r in range(1,max(ranks,default=0)+1):
        require(ranks[r]==edges[r]+tops[r] and ranks[r+1]==edges[r]+births[r+1],'Rank flow identities')
        rank_rows.append(dict(rank=r,L=ranks[r],continuing_edges=edges[r],births=births[r],tops=tops[r]))
    counts=Counter(p['edges'] for p in paths)
    summary=dict(T=len(finite),E=sum(edges.values()),C=len(paths),max_rank=max(ranks,default=0),
        max_edges=max(counts,default=0),lengths=[dict(edges=e,paths=counts[e],groups=counts[e]*(e+1)) for e in sorted(counts)],
        terminations=[dict(kind=s,paths=sum(p['termination']==s for p in paths),
            groups=sum(p['groups'] for p in paths if p['termination']==s)) for s in STOPS],
        node_roles=dict(sorted(Counter(roles.values()).items())),ranks=rank_rows)
    require(len(set(anchors))==len(anchors) and set(anchors)<=set(finite),'Distinct certified finite anchors')
    suffixes=[]
    for k in sorted(anchors):
        chain,index=covered[k];p=by_path[chain]
        suffixes.append(dict(anchor=k,chain=chain,nodes=p['nodes'][index:],remaining_edges=p['edges']-index,termination=p['termination']))
    return dict(summary=summary,nodes=rows,paths=paths,anchor_suffixes=suffixes,anchor_suffixes_are_independent=False)


def ordered(keys,role,rank):
    return sorted(keys,key=lambda k:(hashlib.sha256(f'B6be-v1:{role}:{rank}:{k}'.encode('ascii')).digest(),k))


def prepare(text,groups,c,guard=lambda:None,cap=250000):
    nodes={r['start']:r for r in c['nodes']};paths={p['id']:p for p in c['paths']};cache={};selected=None;strata=[]
    def anc(k):
        if k not in cache:cache[k]=set(prior.ancestors(groups,[k]))
        return cache[k]
    def descriptor(k):
        g=groups[k];n=nodes[k]
        return dict(start=k,stop=g['stop'],rank=g['rank'],parent=g['parent'],value=g['value'],chars=g['stop']-k,
            sha256=prior.digest(text[k:g['stop']]),chain=n['chain'],remaining_edges=n['remaining_edges'],
            termination=paths[n['chain']]['termination'])
    for rank in (2,3,4,5):
        targets=ordered([k for k,n in nodes.items() if n['rank']==rank and n['role']=='unique_maximum' and groups[k]['stop']-k<=8192
            and paths[n['chain']]['termination'] in ('subordinate','tied_maximum')],'target',rank)
        donors=ordered([k for k,n in nodes.items() if n['rank']==rank-1 and groups[k]['stop']-k<=8192],'donor',rank)
        stats=dict(rank=rank,targets=len(targets),donors=len(donors),remaining_lengths=dict(sorted(Counter(nodes[k]['remaining_edges'] for k in targets).items())),
            target_pairs_examined=0,identical_different_length_pairs=0,donor_triples_examined=0,neutral_outside_donors=0,status='no-match')
        # JSON roundtrip keeps histogram keys stable in every artifact/checker.
        stats['remaining_lengths']={str(k):v for k,v in stats['remaining_lengths'].items()}
        if selected:stats['status']='not-searched-after-witness';strata.append(stats);continue
        capped=False
        for i,a in enumerate(targets):
            for b in targets[i+1:]:
                if stats['target_pairs_examined']>=cap:capped=True;break
                stats['target_pairs_examined']+=1
                if stats['target_pairs_examined']%1024==0:guard()
                if nodes[a]['remaining_edges']==nodes[b]['remaining_edges'] or text[a:groups[a]['stop']]!=text[b:groups[b]['stop']]:continue
                stats['identical_different_length_pairs']+=1
                short,long=sorted((a,b),key=lambda k:nodes[k]['remaining_edges'])
                parents=[groups[groups[k]['parent']] for k in (short,long)]
                for d in donors:
                    if groups[d]['value']!=groups[a]['value']:continue
                    if stats['donor_triples_examined']>=cap:capped=True;break
                    stats['donor_triples_examined']+=1
                    if stats['donor_triples_examined']%1024==0:guard()
                    if any(max(d,p['start'])<min(groups[d]['stop'],p['stop']) for p in parents):continue
                    dp=groups[d]['parent']
                    if dp is not None and groups[dp]['rank'] is not None and groups[dp]['rank']<rank+1:continue
                    stats['neutral_outside_donors']+=1
                    sa,la=anc(short)|anc(d),anc(long)|anc(d)
                    if len(sa)!=len(la):continue
                    predictions={}
                    for role,k,affected in (('short',short,sa),('long',long,la)):
                        n=nodes[k];changed=paths[n['chain']]['nodes'][n['index']+1:];delta=defaultdict(lambda:dict(L=0,W=0,Z=0))
                        for j in changed:
                            g=groups[j]
                            for r,sign in ((g['rank'],-1),(g['rank']-1,1)):
                                delta[r]['L']+=sign;delta[r]['W']+=sign*g['W'];delta[r]['Z']+=sign*g['Z']
                        rows=[dict(rank=r,**delta[r]) for r in range(1,c['summary']['max_rank']+1)]
                        require(len(changed)==n['remaining_edges'] and set(changed)<=affected and sum(abs(r['L']) for r in rows)==2,
                                'Unexecuted control telescoping certificate')
                        predictions[role]=dict(changed_source_ids=changed,M=len(changed),D=2,TV=prior.rational(1,c['summary']['T']),
                            per_rank_delta=rows,ancestors=sorted(affected))
                    selected=dict(rank=rank,short=descriptor(short),long=descriptor(long),donor=descriptor(d),
                        A=len(sa),T=c['summary']['T'],moved_chars=groups[short]['stop']-short+groups[d]['stop']-d,
                        donor_parent_rank=groups[dp]['rank'] if dp is not None else None,donor_ancestors=sorted(anc(d)),
                        predictions=predictions,matching='identical target bytes; common same-value neutral donor; equal parent rank and A',
                        historical_intervention_executed=False)
                    break
                if selected or capped:break
            if selected or capped:break
        if selected:stats['status']='prepared'
        elif capped:stats['status']='search-censored'
        elif len(targets)<2:stats['status']='too-few-internal-targets'
        elif not stats['identical_different_length_pairs']:stats['status']='no-identical-different-length-targets'
        strata.append(stats);guard()
    return dict(status='prepared-not-executed' if selected else 'censored-search' if any(s['status']=='search-censored' for s in strata) else 'no-match',
        source_sha256=prior.digest(text),strata=strata,control=selected,cap_per_stratum=cap,
        uses_observed_structure_for_design=True,historical_interventions=0)


def fixture():
    target='((0)1)';parent='('+target+'1)'
    unary=lambda rank:'('*rank+'0'+')'*rank
    short='(('+parent+unary(4)+'))'
    long='(('+parent+')'+unary(5)+')'
    return short+long+'(0)'
