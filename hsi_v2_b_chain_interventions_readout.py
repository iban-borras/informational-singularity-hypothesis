"""B6bf independent literal P, frozen-slot replay and every transported identity."""
from bisect import bisect_right
from collections import Counter
import hashlib,json
from pathlib import Path
import time

import hsi_v2_b_maximum_chains_readout as paths
import hsi_v2_b_rank_redundancy_readout as source
import hsi_v2_b_reduction_profile as infra

ROOT,REPO=infra.ROOT,infra.REPO
BASE=REPO/'results/hsi_v2/chain_interventions'
read,sha=source.read,source.sha


def binding(text,prepared,ck,guard):
    original,tree,c=paths.reconstruct(text,guard=guard);pair=prepared['control'];nodes={n['start']:n for n in c['nodes']};chains={p['id']:p for p in c['paths']}
    ck(prepared['source_sha256']==source.literal.digest(text) and prepared['status']=='prepared-not-executed' and
        not pair['historical_intervention_executed'] and pair['T']==c['summary']['T'],'Frozen source and finite count')
    def ancestors(k):
        result=[];parent=tree[k]['parent']
        while parent is not None:
            if tree[parent]['rank'] is not None:result.append(parent)
            parent=tree[parent]['parent']
        return set(result)
    for role in ('short','long','donor'):
        d=pair[role];g=tree[d['start']];n=nodes[d['start']]
        ck(d==dict(start=g['start'],stop=g['stop'],rank=g['rank'],parent=g['parent'],value=g['value'],chars=g['stop']-g['start'],
            sha256=source.literal.digest(text[g['start']:g['stop']]),chain=n['chain'],remaining_edges=n['remaining_edges'],termination=chains[n['chain']]['termination']),
            'Independent frozen descriptor '+role)
    a,b,d=(pair[k]['start'] for k in ('short','long','donor'));rank=pair['rank'];dp=tree[d]['parent']
    ck(rank>=2 and tree[a]['rank']==tree[b]['rank']==rank and tree[d]['rank']==rank-1 and
        text[a:tree[a]['stop']]==text[b:tree[b]['stop']] and tree[a]['value']==tree[d]['value'] and
        0<pair['short']['remaining_edges']<pair['long']['remaining_edges'],'Fixed identical targets and rank difference')
    ck(dp is None or tree[dp]['rank'] is None or tree[dp]['rank']>rank,'Neutral donor promotion')
    ck(pair['donor_ancestors']==sorted(ancestors(d)) and pair['donor_parent_rank']==(tree[dp]['rank'] if dp is not None else None),'Donor ancestry')
    ck(pair['moved_chars']==tree[a]['stop']-a+tree[d]['stop']-d,'Fixed moved characters')
    for role in ('short','long'):
        k=pair[role]['start'];n=nodes[k];p=tree[tree[k]['parent']];pred=pair['predictions'][role]
        ck(n['role']=='unique_maximum' and p['rank']==rank+1 and chains[n['chain']]['termination'] in ('subordinate','tied_maximum') and
            (tree[d]['stop']<=p['start'] or d>=p['stop']),'Target path and donor exclusion '+role)
        ck(pred['ancestors']==sorted(ancestors(k)|ancestors(d)) and len(pred['ancestors'])==pair['A'] and
            pred['changed_source_ids']==chains[n['chain']]['nodes'][n['index']+1:],'Exact frozen ancestors and path '+role)
    return original,tree,pair


def check_profile(run,label,p,ck):
    g,r=(read(run/(label+'_'+e+'_profile.json')) for e in ('Graph','Rope'))
    ck(g==r and g['fixed_point_certified'] and g['status']=='complete' and g['tail']=='zero-certified' and
        g['ranks']==p['ranks'] and g['initial']==p['initial'] and g['terminal']==p['terminal'] and
        g['last_reducing_rank']==p['maximum'] and g['passes_executed']==g['fixed_point_probe_rank']==p['probe'],
        'Literal and both complete profiles '+label)
    passes=p['ranks']+[dict(rank=p['probe'],L=0,W=0,Z=0,before=p['terminal'],after=p['terminal'])]
    for engine in ('Graph','Rope'):
        lines=[json.loads(s) for s in (run/(label+'_'+engine+'_passes.jsonl')).read_text().splitlines()]
        ck([r['profile'] for r in lines]==passes,'Every pass '+label+' '+engine)
    raw=[json.loads(s) for s in (run/(label+'_Graph_raw_passes.jsonl')).read_text().splitlines()]
    receipts=[json.loads(s) for s in (run/(label+'_Graph_collections.jsonl')).read_text().splitlines()]
    ck([r['profile'] for r in raw]==passes and len(receipts)==p['maximum'] and all(
        r['full_summary_preserved'] and r['nodes_before']-r['nodes_after']==r['nodes_removed'] for r in receipts),'Raw/collected '+label)
    ck(read(run/(label+'_agreement.json'))==dict(status='verified',Graph_Rope_equal=True),'Agreement '+label)


def check_run(run,ck,guard=lambda:None):
    text=(run/'reference.txt').read_text(encoding='ascii');prepared=read(run/'prepared.json');original,tree,pair=binding(text,prepared,ck,guard)
    saved=read(run/'comparison.json');admission=read(run/'admission.json');profiles={};arms={};hashes={}
    inventory=Counter(m[0] for m in source.literal.LEAF.finditer(text))
    expected_admission=dict(initial=original['initial'],P1=original['ranks'][0]['after'],leaves=sum(inventory.values()),
        leaf_inventory_sha256=hashlib.sha256(json.dumps(sorted(inventory.items()),separators=(',',':')).encode('ascii')).hexdigest().upper())
    for label in ('reference','short','long'):
        guard();word=(run/(label+'.txt')).read_text(encoding='ascii');p,after=(original,tree) if label=='reference' else source.source_tree(word,guard)
        hashes[label]=source.literal.digest(word);profiles[label]=p;check_profile(run,label,p,ck)
        ck(admission['words'][label]==expected_admission and p['initial']==original['initial'] and
            p['ranks'][0]['after']==original['ranks'][0]['after'] and Counter(m[0] for m in source.literal.LEAF.finditer(word))==inventory,'Exact admission '+label)
        if label=='reference':continue
        a,d=pair[label]['start'],pair['donor']['start'];segments=[];cursor=out=0
        for dst,src in sorted([[a,d],[d,a]]):
            for left,right in ((cursor,dst),(src,tree[src]['stop'])):
                if right>left:segments.append([left,right,out,out+right-left]);out+=right-left
            cursor=tree[dst]['stop']
        if cursor<len(text):segments.append([cursor,len(text),out,len(text)])
        ck(segments==read(run/(label+'_segments.json')),'Frozen independent splice '+label)
        pred=pair['predictions'][label];cert=source.transport(text,word,tree,after,segments,set(pred['ancestors']),ck)
        ck(cert==read(run/(label+'_certificate.json')) and cert['A']==pair['A'],'Every measured identity '+label)
        ordered=sorted(segments);starts=[x[0] for x in ordered]
        def move(k):
            a,z,u,v=ordered[bisect_right(starts,k)-1];return u+k-a
        delta=source.contrast(p,original);changed=[r for r in cert['affected'] if r['before'][0]!=r['after'][0]]
        ids=[r['source'][0] for r in changed];stop=tree[pred['changed_source_ids'][-1]]['parent'];before,new=tree[stop],after[move(stop)]
        barrier=dict(source=[stop,before['stop']],output=[move(stop),new['stop']],before_rank=before['rank'],after_rank=new['rank'])
        parent=tree[pair[label]['start']]['parent']
        while parent is not None:
            if tree[parent]['rank'] is None or tree[parent]['rank']==after[move(parent)]['rank']:break
            parent=tree[parent]['parent']
        flags=dict(ids=ids==sorted(pred['changed_source_ids']),one_step=all(r['before'][0]-r['after'][0]==1 for r in changed),
            M=cert['M']==pred['M'],D=cert['D']==pred['D'],TV=cert['TV']==pred['TV'],all_weighted_deltas=delta['per_rank']==pred['per_rank_delta'],
            barrier=before['rank']==new['rank'] and parent==stop,individual_WZ_value=all(r['before'][1:]==r['after'][1:] for r in cert['affected']))
        arms[label]=dict(summary=source.literal.summary(p),changed_source_ids=ids,
            rank_steps=[[r['source'][0],r['before'][0],r['after'][0]] for r in changed],first_unchanged_ancestor=parent,
            barrier=barrier,prediction_checks=flags,verdict='prediction-matched' if all(flags.values()) else 'prediction-refuted',
            **{k:v for k,v in cert.items() if k!='affected'},contrast=delta)
        ck(cert['TV']==delta['normalized_L_TV'],'Literal distance and identity distance '+label)
    verdict='prediction-matched' if all(r['verdict']=='prediction-matched' for r in arms.values()) else 'prediction-refuted'
    expected=dict(verdict=verdict,reference=source.literal.summary(original),arms=arms,paired_long_minus_short=source.contrast(profiles['long'],profiles['short']))
    ck(saved==expected,'All measured arithmetic, predictions and barriers')
    ck(admission['status']=='admitted' and admission['word_sha256']==hashes and len(set(hashes.values()))==3 and
        admission['prepared_before_profiles'] and admission['each_arm_starts_from_reference'],'Three admitted independent arms')
    return expected


def main():
    run=BASE/'frozen_pair_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=infra.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1
        if checks%2048==0:b.guard()
    print('B6bf independent saved checker | 3 literal profiles and all transported groups\n900s | 4GiB | 128MiB | one worker',flush=True)
    try:
        b.event('Frozen code, input and output integrity',0);m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status']=='completed','Completed run')
        for name,h in m['code'].items():ck(sha(ROOT/name)==h,'Code '+name)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for name,v in m['inputs'].items():ck(Path(name).stat().st_size==v['bytes'] and sha(Path(name))==v['sha256'],'Input '+name)
        ck(sha(run/'reference.txt')=='26E05AE460E69135306BF84C34C66CE596454F4EA8104C1452190D64C9C6DAF5' and
            sha(run/'prepared.json')=='60A4FC691BC7ACE0D39143BFE482213094C2513A9CC91EB23783A0A7877DE7A3','Original frozen source and predictions')
        b.event('Literal P, complete pair transport and outcomes / three words',0);a=check_run(run,ck,b.guard)
        ck(s['verdict']==a['verdict'] and s['observed_M']=={k:v['M'] for k,v in a['arms'].items()} and
            s['observed_TV']=={k:v['TV'] for k,v in a['arms'].items()},'Producer result')
        ck((s['words'],s['engine_cases'],s['historical_interventions'],s['new_H_calls'],s['workers'])==(3,6,2,0,1) and
            s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Producer bounds')
        costs=read(run/'measurements.json');ck(len(costs)==6 and all(c.get('largest_arena_nodes',c['final_arena_nodes'])<=8000000 and
            c['sampled_case_peak_rss_bytes']<=4<<30 and len(c['per_pass'])<=64 for c in costs),'All six engine ceilings')
        b.guard();b.save('analysis.json',dict(status='completed',**a,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified',checks=checks,independent_literal_P=True,independent_slot_binding=True,
            independent_transport=True,external_review=False));status='completed'
        print(f'Verified {checks} checks: {a["verdict"]}.\nSTOP: no next experiment.',flush=True)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:
        b.save('manifest.json',dict(schema='b6bf-independent-readout-v1',status=status,checker_sha256=sha(Path(__file__)),
            run_manifest_sha256=sha(run/'manifest.json'),artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':main()
