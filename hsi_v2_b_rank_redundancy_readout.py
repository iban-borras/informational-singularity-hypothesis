"""B6bd independent literal census, deterministic eligibility and saved contrasts."""
from bisect import bisect_right
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import time

import hsi_v2_b_profile_intensity_readout as literal
import hsi_v2_b_reduction_profile as infra

ROOT,REPO=infra.ROOT,infra.REPO
BASE=REPO/'results/hsi_v2/rank_redundancy'
read,sha,frac=literal.read,literal.sha,literal.frac


def source_tree(text,guard=lambda:None):
    p,events=literal.literal(text,guard);tree={};stack=[]
    for pos,char in enumerate(text):
        if char=='(':
            tree[pos]=dict(start=pos,stop=None,parent=stack[-1] if stack else None,children=[],
                           rank=None,W=None,Z=None,value=None);stack.append(pos)
        elif char==')' and stack:
            key=stack.pop();tree[key]['stop']=pos+1
            if stack:tree[stack[-1]]['children'].append(key)
            if key in events:tree[key].update(events[key])
    return p,tree


def independently_select(text,tree,guard=lambda:None,cap=250000):
    catalogue={};pairs=[];strata=[];ancestor_cache={}
    def anc(k):
        if k not in ancestor_cache:
            a=[];p=tree[k]['parent']
            while p is not None:
                if tree[p]['rank'] is not None:a.append(p)
                p=tree[p]['parent']
            ancestor_cache[k]=set(a)
        return ancestor_cache[k]
    for rank in (2,3,4,5):
        roles={k:[] for k in ('unique','redundant','donor')}
        for start,g in tree.items():
            if g['rank'] is None or g['stop']-start>8192:continue
            parent=g['parent'];ties=None
            if g['rank']==rank-1:role='donor'
            elif g['rank']==rank and parent is not None and tree[parent]['rank']==rank+1:
                ties=len([c for c in tree[parent]['children'] if tree[c]['rank']==rank]);role='unique' if ties==1 else 'redundant'
            else:continue
            roles[role].append(dict(start=start,stop=g['stop'],parent=parent,rank=g['rank'],value=g['value'],
                chars=g['stop']-start,sha256=literal.digest(text[start:g['stop']]),parent_maximal_children=ties))
        for role in roles:
            roles[role].sort(key=lambda r:(hashlib.sha256(f'B6bd-v1:{role}:{rank}:{r["start"]}'.encode('ascii')).digest(),r['start']))
        catalogue[str(rank)]=roles
        stats=dict(rank=rank,counts={k:len(v) for k,v in roles.items()},identical_pairs_seen=0,
                   triples_examined=0,donor_outside_parents=0,equal_A=0,status='no-match')
        found=None;capped=False
        for u in roles['unique']:
            for r in roles['redundant']:
                if u['sha256']!=r['sha256'] or text[u['start']:u['stop']]!=text[r['start']:r['stop']]:continue
                stats['identical_pairs_seen']+=1
                for d in roles['donor']:
                    if d['value']!=u['value']:continue
                    if stats['triples_examined']==cap:capped=True;break
                    stats['triples_examined']+=1
                    if stats['triples_examined']%1024==0:guard()
                    parents=[tree[u['parent']],tree[r['parent']]]
                    if any(max(d['start'],p['start'])<min(d['stop'],p['stop']) for p in parents):continue
                    stats['donor_outside_parents']+=1
                    au,ar=anc(u['start'])|anc(d['start']),anc(r['start'])|anc(d['start'])
                    if len(au)!=len(ar):continue
                    stats['equal_A']+=1
                    found=dict(rank=rank,unique=u,redundant=r,donor=d,A=len(au),moved_chars=u['chars']+d['chars'],
                        ancestors_unique=sorted(au),ancestors_redundant=sorted(ar),target_ancestors_unique=sorted(anc(u['start'])),
                        target_ancestors_redundant=sorted(anc(r['start'])),donor_ancestors=sorted(anc(d['start'])))
                    break
                if found or capped:break
            if found or capped:break
        if found:stats['status']='admitted';pairs.append(found)
        elif capped:stats['status']='search-censored'
        elif not roles['unique']:stats['status']='no-unique'
        elif not roles['redundant']:stats['status']='no-redundant'
        elif not roles['donor']:stats['status']='no-donor'
        elif stats['identical_pairs_seen']==0:stats['status']='no-identical-target'
        strata.append(stats);guard()
    return dict(source_sha256=literal.digest(text),catalogue=catalogue,strata=strata,pairs=pairs,
                trial_cap_per_rank=cap,selection_uses_treated_outcomes=False)


def contrast(a,b):
    sa,sb=literal.summary(a),literal.summary(b);aa={r['rank']:r for r in a['ranks']};bb={r['rank']:r for r in b['ranks']}
    zero=dict(L=0,W=0,Z=0);rows=[dict(rank=k,**{v:aa.get(k,zero)[v]-bb.get(k,zero)[v] for v in ('L','W','Z')})
        for k in range(1,max(a['maximum'],b['maximum'])+1)]
    # Every compared word is an admitted permutation of exactly the same finite inventory.
    assert sa['totals']['L']==sb['totals']['L']
    return dict(convention='left-minus-right',per_rank=rows,
        initial_delta={k:a['initial'][k]-b['initial'][k] for k in a['initial']},
        terminal_delta={k:a['terminal'][k]-b['terminal'][k] for k in a['initial']},
        total_delta={k:sa['totals'][k]-sb['totals'][k] for k in sa['totals']},max_rank_delta=a['maximum']-b['maximum'],
        same_group_count_profile=all(r['L']==0 for r in rows),same_LWZ_profile=all(r[k]==0 for r in rows for k in ('L','W','Z')),
        first_changed_L_rank=next((r['rank'] for r in rows if r['L']),None),normalized_L_TV=frac(sum(abs(r['L']) for r in rows),2*sa['totals']['L']))


def transport(text,word,tree,after,segments,affected,ck):
    size=len(text);cursor=0;chunks=[]
    for a,z,u,v in segments:
        ck(u==cursor and v-u==z-a and 0<=a<z<=size,'Output segments');cursor=v;chunks.append(text[a:z])
    ck(cursor==size and ''.join(chunks)==word,'Full word splice equality')
    ordered=sorted(segments);cursor=0
    for a,z,u,v in ordered:ck(a==cursor,'Source partition');cursor=z
    ck(cursor==size,'Source coverage');starts=[x[0] for x in ordered]
    def move(pos):
        a,z,u,v=ordered[bisect_right(starts,pos)-1];return u+pos-a
    rows=[];protected=hashlib.sha256();changed=0;before_L=Counter();after_L=Counter();matched=0
    for k,g in tree.items():
        if g['stop'] is None:continue
        matched+=1;n=move(k);other=after[n]
        ck(other['stop']==move(g['stop']-1)+1 and (g['rank'] is None)==(other['rank'] is None),'Pair and finite status')
        if g['rank'] is None:continue
        values=[g[v] for v in ('rank','W','Z','value')];values2=[other[v] for v in ('rank','W','Z','value')]
        before_L[g['rank']]+=1;after_L[other['rank']]+=1
        ck(values[1:]==values2[1:],'Individual W/Z/value preserved')
        if k in affected:
            rows.append(dict(source=[k,g['stop']],output=[n,other['stop']],before=values,after=values2));changed+=int(values[0]!=values2[0])
        else:
            ck(values==values2,'Protected rank');protected.update(json.dumps([k,n,values],separators=(',',':')).encode('ascii'))
    t=sum(before_L.values());a=len(affected);d=sum(abs(before_L[k]-after_L[k]) for k in before_L.keys()|after_L.keys())
    ck(matched==sum(g['stop'] is not None for g in after.values()) and t==sum(g['rank'] is not None for g in after.values()) and
       len(rows)==a and d<=2*changed<=2*a<=2*t,'Bijection and bound')
    return dict(T=t,A=a,M=changed,D=d,TV=frac(d,2*t),ancestor_bound=frac(a,t),response=frac(d,2*a),
        changed_fraction=frac(changed,a),retained_change=frac(d,2*changed),protected_sha256=protected.hexdigest().upper(),affected=rows)


def check_run(run,ck,guard=lambda:None):
    text=(run/'reference.txt').read_text(encoding='ascii');original,tree=source_tree(text,guard)
    planning=read(run/'planning.json');expected=independently_select(text,tree,guard)
    ck(planning==expected,'Full independent catalogue and fixed selector, including exclusions')
    if not planning['pairs']:
        status='censored-selection' if any(s['status']=='search-censored' for s in planning['strata']) else 'infeasible'
        ck(read(run/'feasibility.json')==dict(status=status,admitted_pairs=0,strata=planning['strata'],
            response='unmeasured: no admitted comparable pair',replacement_or_relaxation=False),'No-match outcome is not response zero')
        ck(not list(run.glob('*_profile.json')) and not (run/'comparison.json').exists(),'No invented intervention outcomes')
        return dict(status=status,source_profile=literal.summary(original),strata=planning['strata'],pairs={})
    result=read(run/'comparison.json');admission=read(run/'admission.json');profiles={};certificates={};observed={}
    cases=[('reference',None,None)]+[(f'r{p["rank"]}_{role}',p,role) for p in planning['pairs'] for role in ('unique','redundant')]
    for label,pair,role in cases:
        guard();word=(run/(label+'.txt')).read_text(encoding='ascii');p,after=source_tree(word,guard)
        profiles[label]=p;g=read(run/(label+'_Graph_profile.json'));r=read(run/(label+'_Rope_profile.json'))
        ck(g==r and g['fixed_point_certified'] and g['status']=='complete' and g['tail']=='zero-certified' and
            g['ranks']==p['ranks'] and g['initial']==p['initial'] and g['terminal']==p['terminal'] and
            g['last_reducing_rank']==p['maximum'] and g['passes_executed']==g['fixed_point_probe_rank']==p['probe'],'Literal and both complete profiles '+label)
        ck(admission['word_sha256'][label]==literal.digest(word) and
            Counter(m[0] for m in literal.LEAF.finditer(word))==Counter(m[0] for m in literal.LEAF.finditer(text)) and
            p['initial']==original['initial'] and p['ranks'][0]['after']==original['ranks'][0]['after'],'Admission '+label)
        allpasses=p['ranks']+[dict(rank=p['probe'],L=0,W=0,Z=0,before=p['terminal'],after=p['terminal'])]
        for engine in ('Graph','Rope'):
            rows=[json.loads(x) for x in (run/(label+'_'+engine+'_passes.jsonl')).read_text().splitlines()]
            ck([x['profile'] for x in rows]==allpasses,'All saved passes '+label+' '+engine)
        raw=[json.loads(x) for x in (run/(label+'_Graph_raw_passes.jsonl')).read_text().splitlines()]
        receipts=[json.loads(x) for x in (run/(label+'_Graph_collections.jsonl')).read_text().splitlines()]
        ck([x['profile'] for x in raw]==allpasses and len(receipts)==p['maximum'] and
            all(x['full_summary_preserved'] and x['nodes_before']-x['nodes_after']==x['nodes_removed'] for x in receipts),'Raw and collected '+label)
        if pair is None:ck(result['reference']==literal.summary(p),'Reference summary');continue
        a,b=pair[role]['start'],pair['donor']['start'];swaps=sorted([[a,b],[b,a]]);segments=[];cursor=output=0
        for dst,src in swaps:
            for left,right in ((cursor,dst),(src,tree[src]['stop'])):
                if right>left:segments.append([left,right,output,output+right-left]);output+=right-left
            cursor=tree[dst]['stop']
        if cursor<len(text):segments.append([cursor,len(text),output,len(text)])
        ck(segments==read(run/(label+'_segments.json')),'Planned swap segments '+label)
        cert=transport(text,word,tree,after,segments,set(pair['ancestors_'+role]),ck);certificates[label]=cert
        ck(cert==read(run/(label+'_certificate.json')) and cert['A']==pair['A'],'Full certificate '+label)
        pred=read(run/(label+'_prediction.json'))
        ck(pred['ranks']==[{k:r[k] for k in ('rank','L','W','Z')} for r in p['ranks']] and
           pred['affected_ranks']==[[r['source'][0],r['after'][0]] for r in cert['affected']],'Predictions independently measured '+label)
        observed[label]={r['source'][0]:r['after'][0] for r in cert['affected']}
        ck(observed[label][pair[role]['parent']]==pair['rank']+int(role=='redundant'),'Known immediate-parent consequence '+label)
        arm=dict(summary=literal.summary(p),contrast=contrast(p,original),**{k:v for k,v in cert.items() if k!='affected'},moved_chars=pair['moved_chars'])
        ck(result['arms'][label]==arm,'All arm arithmetic '+label)
    outcomes={}
    for pair in planning['pairs']:
        key=f'r{pair["rank"]}';u,r=key+'_unique',key+'_redundant';a,b=observed[u],observed[r]
        chain=[];pos=pair['unique']['parent']
        while pos is not None:
            if tree[pos]['rank'] is not None:chain.append(pos)
            pos=tree[pos]['parent']
        differences=[]
        for pos in set(a)|set(b):
            x,y=a.get(pos,tree[pos]['rank']),b.get(pos,tree[pos]['rank'])
            if x==y:continue
            ck(pos in chain and x==y-1,'Paired change belongs to unique path')
            differences.append(dict(source=pos,unique_rank=x,redundant_rank=y,steps_above_parent=chain.index(pos),shared_with_donor=pos in pair['donor_ancestors']))
        differences.sort(key=lambda r:r['steps_above_parent']);n=len(differences)
        ck([d['source'] for d in differences]==chain[:n] and n>=1,'Contiguous path, at least immediate parent')
        arm_counts={}
        for role,label in (('unique',u),('redundant',r)):
            c=certificates[label];changed={x['source'][0] for x in c['affected'] if x['before'][0]!=x['after'][0]}
            target=set(pair['target_ancestors_'+role]);donor=set(pair['donor_ancestors'])
            arm_counts[role]=dict(target_only=len(changed & (target-donor)),donor_only=len(changed & (donor-target)),shared=len(changed&target&donor),total=len(changed))
        p=dict(paired_changed=n,beyond_immediate_parent=n-1,maximum_steps=n-1,chain=chain,
            first_unchanged=chain[n] if n<len(chain) else None,differences=differences,arm_changed=arm_counts)
        ck(result['pairs'][key]==dict(propagation=p,contrast=contrast(profiles[u],profiles[r])),'Full paired propagation and arithmetic '+key)
        outcomes[key]=p
    return dict(status='completed',source_profile=literal.summary(original),strata=planning['strata'],pairs=outcomes)


def main():
    run=BASE/'matched_maxima_20261101';out=BASE/'readout_20261101';out.mkdir(exist_ok=False)
    b=infra.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1
        if checks%2048==0:b.guard()
    print('B6bd saved checker | literal P, full role census, eligibility and transport\n900s | 4GiB | 128MiB | one worker | no new source/H',flush=True)
    try:
        b.event('Frozen input integrity',0);m=read(run/'manifest.json');s=read(run/'summary.json')
        ck(m['status']==s['status'] and s['status'] in ('completed','infeasible','censored-selection'),'Explicit producer outcome')
        for name,h in m['code'].items():ck(sha(ROOT/name)==h,'Code '+name)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for name,v in m['inputs'].items():ck(Path(name).stat().st_size==v['bytes'] and sha(Path(name))==v['sha256'],'Input '+name)
        ck(sha(run/'reference.txt')=='26E05AE460E69135306BF84C34C66CE596454F4EA8104C1452190D64C9C6DAF5','Exact saved historical crop')
        b.event('Independent source-role census and all admitted arms',0);analysis=check_run(run,ck,b.guard)
        ck(analysis['status']==s['status'] and s['admitted_pairs']==len(analysis['pairs']),'Verified outcome cardinality')
        ck(s['engine_cases']==(2+4*s['admitted_pairs'] if s['admitted_pairs'] else 0) and
            s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and s['workers']==1 and
            sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Producer bounds and cases')
        if s['admitted_pairs']:
            ck(s['beyond_parent']=={k:v['beyond_immediate_parent'] for k,v in analysis['pairs'].items()},'Primary readout')
            costs=read(run/'measurements.json');ck(len(costs)==s['engine_cases'] and all(
                c.get('largest_arena_nodes',c['final_arena_nodes'])<=8000000 and c['sampled_case_peak_rss_bytes']<=4<<30 for c in costs),'Engine bounds')
        b.guard();b.save('analysis.json',dict(**analysis,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified',checks=checks,independent_literal_P=True,independent_selection=True,external_review=False))
        status='completed';print(f'Verified {checks} checks; scientific outcome: {analysis["status"]}.\nSTOP: no follow-up.',flush=True)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:
        b.save('manifest.json',dict(schema='b6bd-independent-readout-v1',status=status,checker_sha256=sha(Path(__file__)),
            run_manifest_sha256=sha(run/'manifest.json'),artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':main()
