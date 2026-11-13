"""B6az A: one joint intervention on three certified trims; fixed F2 and cuts."""
import argparse
from datetime import datetime,timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_rank_group_lineage as prior
import hsi_v2_b_reduction_profile as profile_runner
from v2.predictive_growth import rank_trim_counterfactual as study
from v2.predictive_growth import reduction_profile_scales as scales

ROOT,REPO=prior.ROOT,prior.REPO
BASE=REPO/'results/hsi_v2/rank_trim_counterfactual'
PACKAGE=prior.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA='E7D9AC654A8A88E0B6230DB5A9E70634FF16790F77841415D8896939CE2E75EF'
OLD=prior.BASE/'F2_F3_F4_one_group_20261101'
TARGETS=BASE/'preparation_20261101/targets.json'
TARGETS_SHA='EB1AA2F2D4A6CF92A3385C86E5D85C61C685DEC1DAD3625E4C29F9DCEC537EF4'
PLAN=ROOT/'docs/prereg/HSI_v2_B6az_Three_Trim_Counterfactual_v0.1.md'
AUTH=ROOT/'msgs/20261101T1318_iban_to-ariadna_b6az-joint-trims-a.md'
VALIDATION=BASE/'validation_20261101.json'
LIMITS=dict(profile_runner.LIMITS,factual_H_replays=1,counterfactual_assemblies=1,
            selected_trims=3,additional_global_P_calls=64,outer_blocks=128,chunks=4096)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_rank_trim_counterfactual.py',*prior.CODE]))
sha,require=prior.sha,prior.require


def code():return {f.relative_to(ROOT).as_posix():sha(f) for f in CODE}


class Budget(prior.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>LIMITS['seconds'] or rss>LIMITS['rss_bytes']:
            raise profile_runner.Limit('B6az total time/RSS ceiling; contrast incomplete')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def encode(b,rope,root):
    graph=profile_runner.trace.core.rope_to_graph(rope,root,b.guard)
    raw=graph.encode(LIMITS['payload_bytes']);del graph
    return raw


def pair_report(rope,root,span):
    return study.lineage.matched(rope,root,*span)|dict(interval_summary=study.summary(rope,rope.sub(root,*span)))


def execute_case(b,g,source_graph,reference_graph,source_start,targets,saved_report,
                 selected=(63,64,65),expected_gaps=None):
    rope=profile_runner.trace.core.Rope(max_nodes=LIMITS['nodes_per_store'],max_seconds=LIMITS['seconds'],rss_limit=LIMITS['rss_bytes'])
    native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard
    b.event('Import exact historical F2 source / 1 frame',0)
    # Import only the selected frame; preserve the full original Graph for checks.
    old_root=g.root;g.root=source_graph
    try:source=profile_runner.trace.core.graph_to_rope(g,rope)
    finally:g.root=old_root
    geometry=saved_report['schedule']['geometry']
    schedule=study.lineage.cuts.schedule(g,source_graph,geometry,b.guard)
    b.event(f'Factual F2 -> F3 / {len(schedule["inner"])} fixed fragments',0)
    factual,report=study.lineage.hybrid(rope,source,geometry,schedule,guard,
        lambda n,total:b.event(f'Factual F2 -> F3 / {total} fixed fragments',n))
    require(report==saved_report,'Entire frozen factual H report')
    b.save('factual_H.json',report)
    b.event('Exact complete factual F3 word binding',0)
    binding=prior.exact_word(b,g,reference_graph,rope,factual)
    b.save('factual_word_binding.json',binding)
    b.save('factual_F3.bin',encode(b,rope,factual))
    ends,span=study.endpoint_pair(rope,source,report,targets['source_endpoints'])
    require(span==targets['target_factual_F3'],'Fixed endpoint ancestry and factual location')
    factual_pair=pair_report(rope,factual,span)
    require(factual_pair['matched'],'Factual selected group')
    b.event('Certify all selected duplicate images / 3 trims',0)
    admitted=study.admission(rope,source,report,selected,guard)
    # Separate representation verifies the structural seam tests and restored balances.
    graph_engine=study.Engine(g)
    for row in admitted['rows']:
        index=row['chunk'];a,z=report['chunks'][index]['input'];u,p=report['chunks'][index-1]['input']
        require(study.certified_trim.seam(graph_engine,source_graph,u,a,p)==row['left_seam'] and
                study.certified_trim.seam(graph_engine,source_graph,a,p,z)==row['right_seam'],'Graph/Rope factorization summaries')
        row['graph_seams_agree']=True
        if row['eligible']:
            start,stop=row['restored_source'];node=g.sub(source_graph,start,stop);s=g.summaries[node]
            require(all(getattr(s,k)==v for k,v in row['restored_source_summary'].items()),'Graph restored support summary')
            row['graph_restored_summary_agrees']=True
            if expected_gaps is not None:require([start,stop]==expected_gaps[index],'Restored source is the exact B6ay gap')
    b.save('admission.json',admitted)
    if admitted['status']!='eligible':
        return dict(status='stopped-ineligible',reason='Cannot certify all three trims without mixed or unretained support',
                    failed_trims=[dict(chunk=r['chunk'],reasons=r['failure_reasons']) for r in admitted['rows'] if not r['eligible']],
                    counterfactual_produced=False,factual_pair=factual_pair)
    require(all(span[0]<r['insertion_at_factual_output']<span[1] for r in admitted['rows']),'All insertions strictly inside fixed endpoint pair')
    prediction=dict(scope='retrospective conditional expectation, not unseen validation',
        expected_interior_delta=targets['source_endpoint_hull_delta'],expected_matched=False,
        derived_inserted_delta=sum(r['inserted_summary']['delta'] for r in admitted['rows']),
        candidate_endpoints=[study.shifted(span[0],admitted),study.shifted(span[1]-1,admitted)+1])
    # This record precedes construction/inspection of the counterfactual word.
    b.save('conditional_expectation.json',prediction)
    b.event('Joint three-trim counterfactual assembly / 1 word',0)
    changed,changed_report,accounting=study.assemble(rope,source,report,admitted,guard)
    new_ends,new_span=study.endpoint_pair(rope,source,changed_report,targets['source_endpoints'])
    require(new_span==prediction['candidate_endpoints'],'Tracked endpoint shifts agree with insertions')
    changed_pair=pair_report(rope,changed,new_span)
    # The balance prediction is an outcome to report, not an admission filter.
    prediction_agrees=changed_pair['interior_delta']==prediction['expected_interior_delta'] and changed_pair['matched']==prediction['expected_matched']
    original_gap_nodes=[g.sub(source_graph,*r['restored_source']) for r in admitted['rows']]
    require(sum(g.summaries[n].delta for n in original_gap_nodes)==prediction['derived_inserted_delta'],'Source/output inserted balance')
    calls=0;candidate_profile=None
    if changed_pair['matched']:
        node=rope.sub(changed,*new_span);engine=study.Engine(rope,True)
        candidate_profile,cost=study.lineage.profile.measure(engine,node,LIMITS['additional_global_P_calls'],guard)
        calls=len(cost);require(candidate_profile['fixed_point_certified'],'Bounded matched candidate rank unresolved')
        changed_pair['rank']=candidate_profile['last_reducing_rank'] if candidate_profile['terminal']['chars']==1 else None
    else:changed_pair['rank']=None
    factual_pair['rank']=targets['factual_group_rank']
    b.save('counterfactual_H.json',changed_report)
    b.save('counterfactual_F3.bin',encode(b,rope,changed))
    result=dict(status='completed',counterfactual_produced=True,source_start_in_B24=source_start,
        selected_trims=list(selected),factual_endpoint_images=ends,counterfactual_endpoint_images=new_ends,
        factual_pair=factual_pair,counterfactual_pair=changed_pair,accounting=accounting,
        conditional_expectation_agrees=prediction_agrees,candidate_profile=candidate_profile,
        additional_global_P_calls=calls,graph_nodes=len(g.nodes),rope_nodes=len(rope.nodes),
        same_input_and_cut_plan=True,all_other_trims_unchanged=True,
        individual_trim_effects_measured=False,subsequent_evolution=False,external_review=False)
    b.save('contrast.json',result);guard()
    return result


def run(b):
    b.event('Prior delivery integrity / 867 files',0)
    package=b.read(PACKAGE,PACKAGE_SHA);ids={r['path']:r for r in package['entries']}
    require(len(ids)==867,'Prior package cardinality')
    for i,row in enumerate(ids.values(),1):
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'Prior artifact '+row['path'])
        b.done=i;b.guard()
    def saved(f):return b.read(f,ids[f.relative_to(ROOT).as_posix()]['sha256'])
    targets=b.read(TARGETS,TARGETS_SHA);old=saved(OLD/'F2_F3_H.json')
    source_meta=saved(prior.TARGET);frames={r['historical_H_power']:r for r in source_meta['frames']}
    require([r['chunk'] for r in targets['selected_trims']]==[63,64,65],'Only three selected trims')
    m=b.read(profile_runner.SOURCE/'manifest.json',profile_runner.SOURCE_SHA)
    require(m['status']=='completed','Certified historical source run')
    b.event('Decode certified B24 / 1 payload',0)
    raw=b.read(profile_runner.SOURCE/'baseline_B24.bin',m['artifacts']['baseline_B24.bin'],True)
    g=scales.decode(raw,LIMITS['payload_bytes'],b.guard);del raw
    source=g.sub(g.root,frames[2]['start'],frames[2]['stop'])
    reference=g.sub(g.root,frames[3]['start'],frames[3]['stop'])
    result=execute_case(b,g,source,reference,frames[2]['start'],targets,old,
        expected_gaps={r['chunk']:r['previously_certified_gap'] for r in targets['selected_trims']})
    result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True)
    parser.add_argument('--execute',action='store_true',required=True);args=parser.parse_args();folder=args.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Contract and validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and
        v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6az A | same F2, same cuts, only trims 63/64/65 jointly\nOutput: {folder}\n'
          '900 seconds | 4 GiB sampled RSS | 8M nodes/store | 128 MiB output | one worker.\n'
          'No resume/retry. Ineligible duplicate support stops the whole joint intervention.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(profile_runner.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase,contrast='incomplete'))
        print(f'{status}: {error}\nSTOP: inspect error.json; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='b6az-joint-three-trim-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            python=sys.version,command=sys.argv,code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: readout; no subsequent evolution.',flush=True)


if __name__=='__main__':main()
