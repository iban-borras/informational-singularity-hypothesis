"""B6bc separate literal replay and interval-transport checker; no producer parser."""
from array import array
from bisect import bisect_right
from collections import Counter
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import random
import re
import time

import hsi_v2_b_reduction_profile as infra
from v2.predictive_growth.matched_global_passes import groups as pairs

ROOT,REPO=infra.ROOT,infra.REPO
BASE=REPO/'results/hsi_v2/profile_intensity'
LEAF=re.compile(r'\([01]+\)')


def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest().upper()
def read(f):return json.loads(f.read_text(encoding='utf-8'))
def digest(text):return hashlib.sha256(text.encode('ascii')).hexdigest().upper()
def frac(n,d):
    if not d:return None
    q=Fraction(n,d);return dict(numerator=q.numerator,denominator=q.denominator)
def counts(text):return dict(chars=len(text),bits=text.count('0')+text.count('1'),ones=text.count('1'))


def summary(p):
    totals={k:sum(r[k] for r in p['ranks']) for k in ('L','W','Z')}
    return dict(initial=p['initial'],terminal=p['terminal'],totals=totals,max_rank=p['maximum'],fixed_point_probe=p['probe'],
        groups_at_rank32_or_above=sum(r['L'] for r in p['ranks'] if r['rank']>=32),
        high_ranks=[{k:r[k] for k in ('rank','L','W','Z')} for r in p['ranks'] if r['rank']>=28],
        groups_per_initial_bit=frac(totals['L'],p['initial']['bits']),
        residual_fractions={k:frac(p['terminal'][k],p['initial'][k]) for k in p['initial']})


def literal(text,guard=lambda:None):
    if len(text)>1<<20 or set(text)-set('01()'):raise ValueError('Bounded literal replay')
    initial=counts(text);positions=array('I',range(len(text)));ranks=[];events={}
    for rank in range(1,65):
        guard();before=counts(text);chunks=[];ids=array('I');cursor=0;l=w=z=0
        for m in LEAF.finditer(text):
            a,b=m.span();value=int('0' not in m[0]);width=b-a-2;erased=m[0].count('1')-value
            events[positions[a]]=dict(stop=positions[b-1]+1,rank=rank,W=width,Z=erased,value=value)
            chunks.extend((text[cursor:a],str(value)));ids.extend(positions[cursor:a]);ids.append(positions[a])
            cursor=b;l+=1;w+=width;z+=erased
        if not l:
            return dict(initial=initial,ranks=ranks,terminal=before,maximum=len(ranks),probe=rank),events
        chunks.append(text[cursor:]);ids.extend(positions[cursor:]);text=''.join(chunks);positions=ids
        ranks.append(dict(rank=rank,L=l,W=w,Z=z,before=before,after=counts(text)))
    raise ValueError('Literal replay unresolved at 64 calls')


def check_run(run,ck,guard=lambda:None):
    text=(run/'reference.txt').read_text(encoding='ascii');size=len(text)
    plan=read(run/'planning.json');admission=read(run/'admission.json');comparison=read(run/'comparison.json')
    ck(plan['source_sha256']==digest(text) and plan['treated_profiles_queried'] is False,'Planning source and phase')
    original,old_events=literal(text,guard);matched=pairs(text);by_start={g['start']:g for g in matched}
    original_summary=summary(original);ck(comparison['reference']==original_summary,'Reference summary')
    candidates={1:[],2:[]};cursor=0;parents={};stack=[]
    for g in matched:
        while stack and stack[-1]['stop']<=g['start']:stack.pop()
        parents[g['start']]=stack[-1]['start'] if stack else None;stack.append(g)
        if g['start']>=cursor and g['rank'] in candidates and g['stop']-g['start']<=512:
            candidates[g['rank']].append(g['start']);cursor=g['stop']
    for rank in candidates:
        candidates[rank].sort(key=lambda key:(hashlib.sha256(f'B6bc-v1:{rank}:{key}'.encode('ascii')).digest(),key))
    ck(plan['candidate_counts']=={str(k):len(v) for k,v in candidates.items()},'Candidate pool reconstructed')
    units=list(zip(candidates[1],candidates[2]));selected=[];mass=0;used=0
    for c in plan['cohorts']:
        q=c['nominal']
        while mass*q['denominator']<size*q['numerator']:
            selected.extend(units[used]);mass+=sum(by_start[k]['stop']-k for k in units[used]);used+=1
        affected=set()
        for k in selected:
            parent=parents[k]
            while parent is not None:
                if parent in old_events:affected.add(parent)
                parent=parents[parent]
        ck(c['selected']==sorted(selected) and c['moved_chars']==mass and c['moved_fraction']==frac(mass,size) and
           c['ancestors']==sorted(affected),'Nested cohort and finite ancestors '+str(c['id']))
    assignments={}
    for seed in (611080,611081,611082):
        cycle=list(plan['cohorts'][-1]['selected']);random.Random(seed).shuffle(cycle)
        for c in plan['cohorts']:
            selected=set(c['selected']);part=[k for k in cycle if k in selected]
            assignments[(c['id'],seed)]=sorted([list(x) for x in zip(part,part[1:]+part[:1])])
    ck(len(plan['cases'])==9 and {(c['cohort'],c['seed']) for c in plan['cases']}==set(assignments),'All fixed controls')
    labels=['reference']+[c['label'] for c in plan['cases']];profiles={};outcomes={}
    leaf_inventory=Counter(m[0] for m in LEAF.finditer(text));word_hashes={}
    base_p1=original['ranks'][0]['after'] if original['ranks'] else original['initial']
    inventory_hash=hashlib.sha256(json.dumps(sorted(leaf_inventory.items()),separators=(',',':')).encode('ascii')).hexdigest().upper()
    for index,label in enumerate(labels):
        guard();word=(run/(label+'.txt')).read_text(encoding='ascii');word_hashes[label]=digest(word)
        p,events=(original,old_events) if index==0 else literal(word,guard)
        g=read(run/(label+'_Graph_profile.json'));r=read(run/(label+'_Rope_profile.json'));profiles[label]=g
        ck(g==r and g['fixed_point_certified'] and g['status']=='complete' and g['tail']=='zero-certified' and
           g['ranks']==p['ranks'] and g['initial']==p['initial'] and g['terminal']==p['terminal'] and
           g['last_reducing_rank']==p['maximum'] and g['fixed_point_probe_rank']==p['probe']==g['passes_executed'],
           'Every literal/Graph/Rope rank and fixed point '+label)
        expected=dict(initial=original['initial'],P1=base_p1,leaf_inventory_sha256=inventory_hash,leaves=sum(leaf_inventory.values()))
        ck(Counter(m[0] for m in LEAF.finditer(word))==leaf_inventory and p['initial']==original['initial'] and
           (p['ranks'][0]['after'] if p['ranks'] else p['initial'])==base_p1 and
           admission['words'][label]==expected,'Exact leaf inventory and P1 admission '+label)
        expected_passes=p['ranks']+[dict(rank=p['probe'],before=p['terminal'],after=p['terminal'],L=0,W=0,Z=0)]
        for engine in ('Graph','Rope'):
            lines=[json.loads(x) for x in (run/(label+'_'+engine+'_passes.jsonl')).read_text().splitlines()]
            ck([x['profile'] for x in lines]==expected_passes,'Pass records '+label+' '+engine)
        raw=[json.loads(x) for x in (run/(label+'_Graph_raw_passes.jsonl')).read_text().splitlines()]
        receipts=[json.loads(x) for x in (run/(label+'_Graph_collections.jsonl')).read_text().splitlines()]
        ck([x['profile'] for x in raw]==expected_passes and len(receipts)==p['maximum'] and
           all(x['full_summary_preserved'] and x['nodes_before']-x['nodes_after']==x['nodes_removed'] for x in receipts),
           'Raw passes and exact collection '+label)
        if index==0:continue
        case=plan['cases'][index-1];c=plan['cohorts'][case['cohort']]
        ck(case['assignments']==assignments[(case['cohort'],case['seed'])],'Fixed cyclic permutation '+label)
        segments=read(run/(label+'_segments.json'));cursor=0;chunks=[]
        expected_segments=[];source_cursor=out_cursor=0
        for a,b in case['assignments']:
            for left,right in ((source_cursor,a),(b,by_start[b]['stop'])):
                if right>left:expected_segments.append([left,right,out_cursor,out_cursor+right-left]);out_cursor+=right-left
            source_cursor=by_start[a]['stop']
        if source_cursor<size:expected_segments.append([source_cursor,size,out_cursor,size])
        ck(segments==expected_segments,'Exact planned splice segments '+label)
        for a,z,u,v in segments:
            ck(u==cursor and v-u==z-a,'Output segment length '+label);chunks.append(text[a:z]);cursor=v
        ck(''.join(chunks)==word and cursor==size,'Full literal permutation equality '+label)
        ordered=sorted(segments);cursor=0
        for a,z,u,v in ordered:
            ck(a==cursor and 0<=a<z<=size,'Source partition '+label);cursor=z
        ck(cursor==size,'Complete source coverage '+label);starts=[s[0] for s in ordered]
        def move(pos):
            a,z,u,v=ordered[bisect_right(starts,pos)-1];return u+pos-a
        transported=pairs(word);target={g['start']:g for g in transported};affected=set(c['ancestors'])
        protected=hashlib.sha256();rows=[];changed=0
        for old in matched:
            key=old['start'];new=move(key);other=target[new]
            if other['stop']!=move(old['stop']-1)+1 or (old['rank'] is None)!=(other['rank'] is None):raise AssertionError('Pair transport')
            if key not in old_events:continue
            values=[old_events[key][k] for k in ('rank','W','Z','value')]
            values2=[events[new][k] for k in ('rank','W','Z','value')]
            if key in affected:
                rows.append(dict(source=[key,old['stop']],output=[new,other['stop']],before=values,after=values2))
                changed+=int(values[0]!=values2[0])
            else:
                if values!=values2:raise AssertionError('Protected inventory')
                protected.update(json.dumps([key,new,values],separators=(',',':')).encode('ascii'))
        a,t,m=len(affected),len(old_events),changed
        lc=Counter(v['rank'] for v in old_events.values());rc=Counter(v['rank'] for v in events.values())
        d=sum(abs(lc[k]-rc[k]) for k in lc.keys()|rc.keys())
        cert=dict(T=t,A=a,M=m,D=d,TV=frac(d,2*t),ancestor_bound=frac(a,t),response=frac(d,2*a),
                  changed_fraction=frac(m,a),retained_change=frac(d,2*m),
                  protected_sha256=protected.hexdigest().upper(),affected=rows)
        ck(len(target)==len(matched) and len(events)==t and d<=2*m<=2*a<=2*t,'Bijection and theorem bound '+label)
        ck(cert==read(run/(label+'_certificate.json')),'Independent literal identity certificate '+label)
        saved=comparison['controls'][label]
        ck(all(saved[k]==v for k,v in cert.items() if k!='affected'),'Saved factorization '+label)
        left={r['rank']:r for r in p['ranks']};right={r['rank']:r for r in original['ranks']};zero=dict(L=0,W=0,Z=0)
        differences=[dict(rank=k,**{v:left.get(k,zero)[v]-right.get(k,zero)[v] for v in ('L','W','Z')})
                     for k in range(1,max(len(left),len(right))+1)]
        current_summary=summary(p)
        delta=dict(convention='left-minus-right',per_rank=differences,
            initial_delta={k:p['initial'][k]-original['initial'][k] for k in p['initial']},
            terminal_delta={k:p['terminal'][k]-original['terminal'][k] for k in p['initial']},
            total_delta={k:current_summary['totals'][k]-original_summary['totals'][k] for k in ('L','W','Z')},
            max_rank_delta=p['maximum']-original['maximum'],same_group_count_profile=all(r['L']==0 for r in differences),
            same_LWZ_profile=all(r[k]==0 for r in differences for k in ('L','W','Z')),
            first_changed_L_rank=next((r['rank'] for r in differences if r['L']),None),normalized_L_TV=frac(d,2*t))
        ck(saved['contrast']==delta and saved['summary']==current_summary,'Full-domain arithmetic and own denominators '+label)
        ck(saved['alias_reference']==(word==text) and saved['moved_chars']==c['moved_chars'],'Aliases and moved mass '+label)
        outcomes[label]=dict(T=t,A=a,M=m,D=d,TV=frac(d,2*t),bound=frac(a,t),response=frac(d,2*a),
                            maximum=p['maximum'],moved_chars=c['moved_chars'])
    ck(admission['word_sha256']==word_hashes and admission['status']=='admitted','All admitted word identities')
    for label,saved in comparison['controls'].items():
        ck(saved['identical_word_labels']==[k for k,v in word_hashes.items() if v==word_hashes[label]],'All aliases '+label)
    return outcomes


def main():
    run=BASE/'central_1MiB_20261101';out=BASE/'readout_20261101';out.mkdir(exist_ok=False)
    b=infra.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1
        if checks%1024==0:b.guard()
    print('B6bc saved checker | literal P and endpoint transport | 10 words | no historical decode/H\n900s | 4GiB | 128MiB | one worker',flush=True)
    try:
        b.event('Input and frozen code integrity',0);m=read(run/'manifest.json');s=read(run/'summary.json')
        ck(m['status']==s['status']=='completed','Completed producer')
        for name,h in m['code'].items():ck(sha(ROOT/name)==h,'Code '+name)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for name,v in m['inputs'].items():ck(Path(name).stat().st_size==v['bytes'] and sha(Path(name))==v['sha256'],'Input '+name)
        b.event('Literal P and interval certificates / 10 words',0)
        outcomes=check_run(run,ck,b.guard)
        source=read(run/'source_window.json')
        ck(source['start']==10625844489 and source['stop']==10626893065 and source['source_chars']==21252737555 and
           source['graph_rope_literal_equal'] and source['window_sha256']==sha(run/'reference.txt'),'Fixed source binding')
        ck(s['engine_cases']==20 and s['words']==10 and s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and
           sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Producer resource ceilings')
        costs=read(run/'measurements.json');ck(len(costs)==20,'All case costs')
        ck(all(c.get('largest_arena_nodes',c['final_arena_nodes'])<=8000000 and c['sampled_case_peak_rss_bytes']<=4<<30 for c in costs),'Per case ceilings')
        b.guard();b.save('analysis.json',dict(status='completed',outcomes=outcomes,producer=s,
            readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-literal-and-transport',checks=checks,external_review=False,
            independent_literal_P=True,independent_matching=True));status='completed'
        print(f'Verified {checks} checks. Readout: {out}\nSTOP: no next study.',flush=True)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:
        b.save('manifest.json',dict(schema='b6bc-saved-readout-v1',status=status,checker_sha256=sha(Path(__file__)),
            run_manifest_sha256=sha(run/'manifest.json'),artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
