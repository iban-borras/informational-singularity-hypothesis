"""B6ay A: one selected rank-32 group across F2 -> F3 -> F4, bounded interval certificates."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_rank_provenance as prior
from v2.predictive_growth import rank_group_lineage as study

ROOT,REPO=prior.ROOT,prior.REPO
BASE=REPO/'results/hsi_v2/rank_group_lineage'
PACKAGE=prior.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA='F1840C7536F3CCBECA04DC1CD104BC73D0F4E94BC3A61D8033E6ACEEA038AC14'
TARGET=BASE/'preparation_20261101/target.json'
TARGET_SHA='C1822FBBC5F90615106025534AA9487F0BD8B73BC345C79EAEA585350DBF2EF0'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ay_Rank_Group_Lineage_v0.1.md'
AUTH=ROOT/'msgs/20261101T1244_iban_to-ariadna_b6ay-interval-survival-a.md'
VALIDATION=BASE/'validation_20261101.json'
GEOMETRY=(30000000000,500000000,10000)
LIMITS=dict(prior.LIMITS,H_transitions=2,outer_blocks_per_pass=128,chunks_per_pass=4096,
            additional_global_P_calls=64,endpoint_pairs=4,certificate_rows=250000)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_rank_group_lineage.py',*prior.CODE]))
sha,require=prior.sha,prior.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(prior.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>LIMITS['seconds'] or rss>LIMITS['rss_bytes']:
            raise prior.prior.Limit('B6ay total time/RSS ceiling; certificate incomplete')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def exact_word(b,g,source_root,rope,computed_root):
    """Full word equality in the existing separate source oracle; never counts alone."""
    other=prior.prior.trace.core.rope_to_graph(rope,computed_root,b.guard)
    raw=other.encode(LIMITS['payload_bytes']);del other
    expected=g.encode(LIMITS['payload_bytes'],source_root)
    proof=prior.scales.equal_words(raw,expected,LIMITS['payload_bytes'],b.guard)
    return dict(**proof,computed_payload_bytes=len(raw),reference_payload_bytes=len(expected),
                computed_sha256=prior.scales.digest(raw),reference_sha256=prior.scales.digest(expected))


def group_identity(rope,root,frame,span,known,b,remaining):
    result=study.matched(rope,root,*span)
    if not result['matched']:return result
    absolute=[frame['start']+x for x in span]
    prior_match=[r for r in known if [r['original_start'],r['original_stop']]==absolute]
    if prior_match:
        require(len(prior_match)==1,'Unique saved occurrence')
        result.update(rank=prior_match[0]['rank'],rank_evidence='B6ax exact original interval',
                      saved_occurrence_id=prior_match[0]['id'])
    else:
        require(remaining[0]>0,'Additional global P call ceiling')
        node=rope.sub(root,*span);engine=prior.prior.study.Engine(rope,True)
        profile,costs=prior.prior.study.measure(engine,node,remaining[0],b.guard)
        remaining[0]-=len(costs)
        require(profile['fixed_point_certified'],'Additional global P call ceiling; candidate unresolved')
        result.update(rank=profile['last_reducing_rank'] if profile['terminal']['chars']==1 else None,
                      rank_evidence='bounded global P of matched candidate',profile=profile)
    return result


def graph_pair_check(g,frame,pair):
    if pair['matched']:
        return prior.study.graph_boundary_check(g,frame['start']+pair['start'],frame['start']+pair['stop'])
    if pair.get('reason'):return dict(matched=False,reason=pair['reason'])
    node=g.sub(g.root,frame['start']+pair['start']+1,frame['start']+pair['stop']-1)
    middle=g.summaries[node]
    require(middle.delta==pair['interior_delta'] and middle.low==pair['interior_low'],'Graph unmatched interior agrees')
    return dict(matched=False,interior_delta=middle.delta,interior_low=middle.low)


def investigate(b,g,frames,target,known,geometry=GEOMETRY):
    rope=prior.prior.trace.core.Rope(max_nodes=LIMITS['nodes_per_store'],max_seconds=LIMITS['seconds'],rss_limit=LIMITS['rss_bytes'])
    native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard
    b.event('Import B24 exact structure into Rope / 1 source',0)
    whole=prior.prior.trace.core.graph_to_rope(g,rope)
    saved_roots={f['historical_H_power']:g.sub(g.root,f['start'],f['stop']) for f in frames}
    fs={f['historical_H_power']:f for f in frames}
    r2=rope.sub(whole,fs[2]['start'],fs[2]['stop'])
    reports={};roots={2:r2};word_proofs={}
    for before,after in ((2,3),(3,4)):
        phase=f'Historical F{before} -> F{after}: cut plan and fragments'
        b.event(phase,0)
        schedule=study.cuts.schedule(g,saved_roots[before],geometry,b.guard)
        def notify(n,total):b.event(f'F{before} -> F{after} / {total} fragments',n)
        roots[after],reports[before]=study.hybrid(rope,roots[before],geometry,schedule,guard,notify)
        b.save(f'F{before}_F{after}_H.json',reports[before])
        b.event(f'Exact complete-word binding F{after} / 1 word',0)
        word_proofs[after]=exact_word(b,g,saved_roots[after],rope,roots[after])
        b.save(f'F{after}_word_binding.json',word_proofs[after]);gc.collect()
    a,c=target
    require(study.matched(rope,roots[3],a,c)['matched'],'Selected F3 group survives exact historical replay')
    b.event('One group: backward support and forward survival',0)
    back=study.backward(rope,roots[2],reports[2],a,c)
    forward=study.forward(rope,roots[3],reports[3],a,c)
    require(len(back)+len(forward)<=LIMITS['certificate_rows'],'Certificate row ceiling')
    back_ends=[study.inverse_endpoint(rope,roots[2],reports[2],pos,symbol) for pos,symbol in ((a,'('),(c-1,')'))]
    forward_ends=[study.forward_endpoint(rope,roots[3],reports[3],pos,symbol) for pos,symbol in ((a,'('),(c-1,')'))]
    remaining=[LIMITS['additional_global_P_calls']]
    ancestor=group_identity(rope,roots[2],fs[2],[back_ends[0]['source'],back_ends[1]['source']+1],known,b,remaining)
    ancestor['graph_check']=graph_pair_check(g,fs[2],ancestor)
    candidates=[]
    for left in forward_ends[0]:
        for right in forward_ends[1]:
            if left['status']!='copied-retained' or right['status']!='copied-retained':continue
            candidate=group_identity(rope,roots[4],fs[4],[left['output'],right['output']+1],known,b,remaining)
            candidate.update(open_chunk=left['chunk'],close_chunk=right['chunk'])
            candidate['graph_check']=graph_pair_check(g,fs[4],candidate)
            candidates.append(candidate)
    require(len(candidates)<=LIMITS['endpoint_pairs'],'Bounded endpoint pairs')
    surviving=study.survival(rope,roots[3],a,c,forward)
    origins=study.merge([row['source'] for row in back])
    totals={k:sum(row['local_support'][k] for row in back) for k in ('L','W','Z','copied_input_chars','collapsed_input_chars')}
    result=dict(target_F3=[a,c],target_counts=study.counts(rope,roots[3],a,c),backward=back,
        backward_endpoints=back_ends,ancestor_pair=ancestor,backward_origin_union=origins,
        backward_input_occurrence_chars=sum(r['local_support']['input_counts']['chars'] for r in back),
        backward_unique_input_chars=sum(y-x for x,y in origins),backward_totals=totals,
        forward=forward,forward_endpoints=forward_ends,descendant_pairs=candidates,survival=surviving,
        word_bindings=word_proofs,additional_global_P_calls=LIMITS['additional_global_P_calls']-remaining[0],
        graph_nodes=len(g.nodes),rope_nodes=len(rope.nodes),external_review=False)
    b.save('certificate.json',result);guard()
    return result


def run(b):
    b.event('Prior delivery integrity / 837 files',0)
    package=b.read(PACKAGE,PACKAGE_SHA);ids={r['path']:r for r in package['entries']}
    require(len(ids)==837,'Prior package cardinality')
    for i,row in enumerate(ids.values(),1):
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'Prior artifact '+row['path'])
        b.done=i;b.guard()
    def saved(path,binary=False):return b.read(path,ids[path.relative_to(ROOT).as_posix()]['sha256'],binary)
    target=b.read(TARGET,TARGET_SHA)
    old=prior.BASE/'B24_stage_locations_20261101'
    raw_rows=(old/'occurrences.jsonl').read_bytes()
    require(prior.scales.digest(raw_rows)==ids[(old/'occurrences.jsonl').relative_to(ROOT).as_posix()]['sha256'],'Selected occurrence records')
    known=[json.loads(x) for x in raw_rows.splitlines()]
    match=next(r for r in known if r['id']=='r32_01')
    require([match['original_start'],match['original_stop']]==target['original_B24_interval'] and match['rank']==32,'Unchanged selected target')
    m=b.read(prior.SOURCE/'manifest.json',prior.prior.SOURCE_SHA)
    require(m['status']=='completed','Certified historical source')
    b.event('Decode certified B24 / 1 payload',0)
    payload=b.read(prior.SOURCE/'baseline_B24.bin',m['artifacts']['baseline_B24.bin'],True)
    g=prior.scales.decode(payload,LIMITS['payload_bytes'],b.guard);del payload
    result=investigate(b,g,target['frames'],target['F3_local_interval'],known)
    return dict(status='completed',target='r32_01',H_transitions=2,
        exact_complete_words_bound=[3,4],backward_rows=len(result['backward']),forward_rows=len(result['forward']),
        ancestor_pair=result['ancestor_pair'],descendant_pairs=result['descendant_pairs'],
        survival=result['survival'],backward_totals=result['backward_totals'],
        additional_global_P_calls=result['additional_global_P_calls'],
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,external_review=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True);parser.add_argument('--plan-sha256',required=True)
    parser.add_argument('--validation-sha256',required=True);parser.add_argument('--execute',action='store_true',required=True)
    a=parser.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Contract and validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and
        v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen code')
    for path,h in v['evidence'].items():require(sha(ROOT/path)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6ay A | one group, F2 -> F3 -> F4 | one worker\nOutput: {folder}\n'
          '900 seconds | 4 GiB sampled RSS | 8M nodes/store | 128 MiB output.\n'
          'Two historical H transitions; no new B iteration. No resume or automatic retry.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(prior.prior.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase,certificate='incomplete'))
        print(f'{status}: {error}\nSTOP: inspect error.json; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='b6ay-interval-group-lineage-v1',status=status,
            created_utc=datetime.now(timezone.utc).isoformat(),python=sys.version,command=sys.argv,
            code=code(),inputs=b.inputs,limits=LIMITS,geometry=GEOMETRY,
            artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'completed | one bounded group certificate | {folder / "manifest.json"}\nSTOP: scientific readout; no subsequent experiment.',flush=True)


if __name__=='__main__':main()
