"""B6be separate literal-source reconstruction, top-down paths and preparation check."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import time

import hsi_v2_b_rank_redundancy_readout as source
import hsi_v2_b_reduction_profile as infra

ROOT,REPO=infra.ROOT,infra.REPO
BASE=REPO/'results/hsi_v2/maximum_chains'
read,sha,frac=source.read,source.sha,source.frac
STOPS=('subordinate','tied_maximum','blocked_parent','unmatched_open_boundary','top_level_boundary')


def reconstruct(text,anchors=(),guard=lambda:None):
    profile,tree=source.source_tree(text,guard);finite={k:g for k,g in tree.items() if g['rank'] is not None}
    roles={};up={};down={}
    for k,g in finite.items():
        p=g['parent']
        if p is None:role='top_level_boundary'
        elif tree[p]['stop'] is None:role='unmatched_open_boundary'
        elif tree[p]['rank'] is None:role='blocked_parent'
        else:
            rival=max((tree[c]['rank'] for c in tree[p]['children'] if c!=k),default=0)
            role='unique_maximum' if g['rank']>rival else 'tied_maximum' if g['rank']==rival else 'subordinate'
        roles[k]=role
        if role=='unique_maximum':
            assert p not in down and finite[p]['rank']==g['rank']+1
            up[k]=p;down[p]=k
    paths=[];membership={}
    for top in sorted(set(finite)-set(up)):
        reverse=[];k=top
        while True:
            assert k not in reverse and len(reverse)<=len(finite)
            reverse.append(k)
            if k not in down:break
            k=down[k]
        nodes=reverse[::-1];bottom=nodes[0]
        for i,k in enumerate(nodes):assert k not in membership;membership[k]=(bottom,i)
        paths.append(dict(id=bottom,nodes=nodes,bottom_rank=finite[bottom]['rank'],top_rank=finite[top]['rank'],
            edges=len(nodes)-1,groups=len(nodes),termination=roles[top],stop_parent=finite[top]['parent'],
            bottom_kind='leaf' if finite[bottom]['rank']==1 else 'tied_children'))
        guard()
    assert set(membership)==set(finite);paths.sort(key=lambda p:p['id']);by_id={p['id']:p for p in paths}
    rows=[]
    for k,g in finite.items():
        chain,i=membership[k]
        rows.append(dict(start=k,stop=g['stop'],parent=g['parent'],rank=g['rank'],W=g['W'],Z=g['Z'],value=g['value'],
            role=roles[k],critical_child=down.get(k),chain=chain,index=i,remaining_edges=by_id[chain]['edges']-i))
    rank_counts=Counter(g['rank'] for g in finite.values());lengths=Counter(p['edges'] for p in paths)
    assert sum(lengths.values())==len(paths) and sum((n+1)*q for n,q in lengths.items())==len(finite)
    assert Counter(r for p in paths for r in range(p['bottom_rank'],p['top_rank']+1))==rank_counts
    rank_rows=[]
    for r in range(1,max(rank_counts,default=0)+1):
        edges=sum(finite[k]['rank']==r for k in up);births=sum(p['bottom_rank']==r for p in paths);tops=sum(p['top_rank']==r for p in paths)
        assert rank_counts[r]==edges+tops and rank_counts[r+1]==edges+sum(p['bottom_rank']==r+1 for p in paths)
        rank_rows.append(dict(rank=r,L=rank_counts[r],continuing_edges=edges,births=births,tops=tops))
    summary=dict(T=len(finite),E=len(up),C=len(paths),max_rank=max(rank_counts,default=0),max_edges=max(lengths,default=0),
        lengths=[dict(edges=n,paths=lengths[n],groups=(n+1)*lengths[n]) for n in sorted(lengths)],
        terminations=[dict(kind=s,paths=sum(p['termination']==s for p in paths),groups=sum(p['groups'] for p in paths if p['termination']==s)) for s in STOPS],
        node_roles=dict(sorted(Counter(roles.values()).items())),ranks=rank_rows)
    assert len(anchors)==len(set(anchors)) and set(anchors)<=set(finite)
    suffixes=[]
    for k in sorted(anchors):
        chain,i=membership[k];p=by_id[chain]
        suffixes.append(dict(anchor=k,chain=chain,nodes=p['nodes'][i:],remaining_edges=p['edges']-i,termination=p['termination']))
    return profile,tree,dict(summary=summary,nodes=rows,paths=paths,anchor_suffixes=suffixes,anchor_suffixes_are_independent=False)


def control_expected(text,tree,c,guard=lambda:None,cap=250000):
    rows={r['start']:r for r in c['nodes']};paths={p['id']:p for p in c['paths']};chosen=None;strata=[]
    def ordered(keys,kind,rank):
        return sorted(keys,key=lambda k:(hashlib.sha256(f'B6be-v1:{kind}:{rank}:{k}'.encode('ascii')).digest(),k))
    cache={}
    def ancestors(k):
        if k not in cache:
            result=set();p=tree[k]['parent']
            while p is not None:
                if tree[p]['rank'] is not None:result.add(p)
                p=tree[p]['parent']
            cache[k]=result
        return cache[k]
    def describe(k):
        g=tree[k];n=rows[k]
        return dict(start=k,stop=g['stop'],rank=g['rank'],parent=g['parent'],value=g['value'],chars=g['stop']-k,
            sha256=source.literal.digest(text[k:g['stop']]),chain=n['chain'],remaining_edges=n['remaining_edges'],termination=paths[n['chain']]['termination'])
    for rank in (2,3,4,5):
        targets=ordered([k for k,n in rows.items() if n['rank']==rank and n['role']=='unique_maximum' and tree[k]['stop']-k<=8192 and
            paths[n['chain']]['termination'] in ('subordinate','tied_maximum')],'target',rank)
        donors=ordered([k for k,n in rows.items() if n['rank']==rank-1 and tree[k]['stop']-k<=8192],'donor',rank)
        lengths=Counter(rows[k]['remaining_edges'] for k in targets)
        stats=dict(rank=rank,targets=len(targets),donors=len(donors),remaining_lengths={str(k):lengths[k] for k in sorted(lengths)},
            target_pairs_examined=0,identical_different_length_pairs=0,donor_triples_examined=0,neutral_outside_donors=0,status='no-match')
        if chosen:stats['status']='not-searched-after-witness';strata.append(stats);continue
        stopped=False
        for i in range(len(targets)):
            for j in range(i+1,len(targets)):
                if stats['target_pairs_examined']==cap:stopped=True;break
                stats['target_pairs_examined']+=1
                if stats['target_pairs_examined']%1024==0:guard()
                a,b=targets[i],targets[j]
                if rows[a]['remaining_edges']==rows[b]['remaining_edges'] or text[a:tree[a]['stop']]!=text[b:tree[b]['stop']]:continue
                stats['identical_different_length_pairs']+=1
                short,long=(a,b) if rows[a]['remaining_edges']<rows[b]['remaining_edges'] else (b,a)
                for d in donors:
                    if tree[d]['value']!=tree[a]['value']:continue
                    if stats['donor_triples_examined']==cap:stopped=True;break
                    stats['donor_triples_examined']+=1
                    if stats['donor_triples_examined']%1024==0:guard()
                    if any(not(tree[d]['stop']<=tree[tree[k]['parent']]['start'] or d>=tree[tree[k]['parent']]['stop']) for k in (a,b)):continue
                    parent=tree[d]['parent']
                    if parent is not None and tree[parent]['rank'] is not None and tree[parent]['rank']<=rank:continue
                    stats['neutral_outside_donors']+=1;aa=ancestors(short)|ancestors(d);bb=ancestors(long)|ancestors(d)
                    if len(aa)!=len(bb):continue
                    predictions={}
                    for role,k,affected in (('short',short,aa),('long',long,bb)):
                        n=rows[k];changed=paths[n['chain']]['nodes'][n['index']+1:];delta=[]
                        for r in range(1,c['summary']['max_rank']+1):
                            down=[x for x in changed if tree[x]['rank']==r+1];up=[x for x in changed if tree[x]['rank']==r]
                            delta.append(dict(rank=r,L=len(down)-len(up),W=sum(tree[x]['W'] for x in down)-sum(tree[x]['W'] for x in up),
                                              Z=sum(tree[x]['Z'] for x in down)-sum(tree[x]['Z'] for x in up)))
                        assert len(changed)==n['remaining_edges'] and set(changed)<=affected and sum(abs(r['L']) for r in delta)==2
                        predictions[role]=dict(changed_source_ids=changed,M=len(changed),D=2,TV=frac(1,c['summary']['T']),per_rank_delta=delta,ancestors=sorted(affected))
                    chosen=dict(rank=rank,short=describe(short),long=describe(long),donor=describe(d),A=len(aa),T=c['summary']['T'],
                        moved_chars=tree[short]['stop']-short+tree[d]['stop']-d,donor_parent_rank=tree[parent]['rank'] if parent is not None else None,
                        donor_ancestors=sorted(ancestors(d)),predictions=predictions,
                        matching='identical target bytes; common same-value neutral donor; equal parent rank and A',historical_intervention_executed=False)
                    break
                if chosen or stopped:break
            if chosen or stopped:break
        if chosen:stats['status']='prepared'
        elif stopped:stats['status']='search-censored'
        elif len(targets)<2:stats['status']='too-few-internal-targets'
        elif stats['identical_different_length_pairs']==0:stats['status']='no-identical-different-length-targets'
        strata.append(stats);guard()
    return dict(status='prepared-not-executed' if chosen else 'censored-search' if any(s['status']=='search-censored' for s in strata) else 'no-match',
        source_sha256=source.literal.digest(text),strata=strata,control=chosen,cap_per_stratum=cap,
        uses_observed_structure_for_design=True,historical_interventions=0)


def check_run(run,anchors,ck,guard=lambda:None):
    text=(run/'reference.txt').read_text(encoding='ascii');p,tree,c=reconstruct(text,anchors,guard)
    ck(read(run/'census.json')==c,'Every independent source identity, top-down path, stop, rank flow and anchor suffix')
    plan=control_expected(text,tree,c,guard)
    ck(read(run/'control_preparation.json')==plan,'Full independent matching search and all unexecuted predictions')
    ck(c['summary']['T']==c['summary']['C']+c['summary']['E'] and
       [(r['rank'],r['L']) for r in c['summary']['ranks']]==[(r['rank'],r['L']) for r in p['ranks']],'Literal full profile and path accounting')
    if plan['control']:
        w=plan['control'];ck(w['short']['remaining_edges']<w['long']['remaining_edges'] and
            w['predictions']['short']['TV']==w['predictions']['long']['TV'] and not w['historical_intervention_executed'],
            'Different predicted reach with identical global TV; not observed treatment')
    return dict(summary=c['summary'],anchor_suffixes=len(anchors),source_profile=source.literal.summary(p),control_preparation=plan)


def main():
    run=BASE/'fixed_crop_20261101';out=BASE/'readout_20261101';out.mkdir(exist_ok=False);b=infra.Budget(out);status='stopped-invalid';checks=0
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6be saved checker | literal source P + top-down maximal paths + unexecuted control\n900s | 4GiB | 128MiB | one worker',flush=True)
    try:
        b.event('Frozen code and input integrity',0);m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status']=='completed','Completed census')
        for name,h in m['code'].items():ck(sha(ROOT/name)==h,'Code '+name)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for name,v in m['inputs'].items():ck(Path(name).stat().st_size==v['bytes'] and sha(Path(name))==v['sha256'],'Input '+name)
        ck(sha(run/'reference.txt')=='26E05AE460E69135306BF84C34C66CE596454F4EA8104C1452190D64C9C6DAF5','Fixed historical crop')
        coverage=read(REPO/'results/hsi_v2/rank_redundancy/readout_20261101/coverage/coverage.json')
        anchors=[k for r in coverage['rows'] for k in r['parent_positions']];ck(len(anchors)==993,'All certified anchors')
        b.event('Independent source reduction, top-down partition and preparation',0);a=check_run(run,anchors,ck,b.guard)
        cs=a['summary'];ck((s['finite_groups'],s['paths'],s['edges'],s['max_edges'],s['anchor_suffixes'])==
            (cs['T'],cs['C'],cs['E'],cs['max_edges'],993),'Summary cardinalities')
        ck(s['boundary_paths']==sum(r['paths'] for r in cs['terminations'] if r['kind'].endswith('boundary')) and
           s['control_status']==a['control_preparation']['status'] and s['historical_interventions']==s['new_H_calls']==0,'Boundary and preparation status')
        ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and s['workers']==1 and
            sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Producer ceilings')
        b.save('analysis.json',dict(status='completed',**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified',checks=checks,independent_literal_ranks=True,independent_top_down_paths=True,
            independent_control_preparation=True,historical_interventions=0,external_review=False));status='completed'
        print(f'Verified {checks} checks,{cs["T"]} finite identities,{cs["C"]} paths.\nSTOP: no control execution.',flush=True)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:
        b.save('manifest.json',dict(schema='b6be-independent-readout-v1',status=status,checker_sha256=sha(Path(__file__)),
            run_manifest_sha256=sha(run/'manifest.json'),artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':main()
