"""B6ba A: two explicit policies at a single mixed AND, fixed F2 and cuts."""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_rank_trim_counterfactual as prior
from v2.predictive_growth import rank_mixed_trim as study

ROOT,REPO=prior.ROOT,prior.REPO
BASE=REPO/'results/hsi_v2/rank_mixed_trim'
PACKAGE=prior.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA='D879735CBA8C96C2D9D25B99818715BC0335712C0CB41C7A61E591B0C17F93AD'
PLAN=ROOT/'docs/prereg/HSI_v2_B6ba_Mixed_Trim_Pair_v0.1.md'
AUTH=ROOT/'msgs/20261101T1728_iban_to-ariadna_b6ba-mixed-bit-both-a.md'
VALIDATION=BASE/'validation_20261101.json'
LIMITS=dict(prior.LIMITS,counterfactual_assemblies=2)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'tests/test_rank_mixed_trim.py',
                        REPO/'hsi_v2_b_rank_mixed_trim_readout.py',*prior.CODE]))
sha,require=prior.sha,prior.require


def code():return {f.relative_to(ROOT).as_posix():sha(f) for f in CODE}


class Budget(prior.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss)
        if time.monotonic()-self.start>LIMITS['seconds'] or rss>LIMITS['rss_bytes']:
            raise prior.profile_runner.Limit('B6ba time/RSS ceiling; contrast incomplete')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def execute_case(b,g,source_graph,reference_graph,targets,saved_report,selected=(63,64,65),
                 expected_admission=None,expected_mixed=None):
    rope=prior.profile_runner.trace.core.Rope(max_nodes=LIMITS['nodes_per_store'],
        max_seconds=LIMITS['seconds'],rss_limit=LIMITS['rss_bytes'])
    native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard
    b.event('Import exact F2 source / 1 frame',0)
    old_root=g.root;g.root=source_graph
    try:source=prior.profile_runner.trace.core.graph_to_rope(g,rope)
    finally:g.root=old_root
    geometry=saved_report['schedule']['geometry']
    schedule=study.lineage.cuts.schedule(g,source_graph,geometry,b.guard)
    b.event(f'Factual F2 -> F3 / {len(schedule["inner"])} fixed fragments',0)
    factual,report=study.lineage.hybrid(rope,source,geometry,schedule,guard,
        lambda n,total:b.event(f'Factual F2 -> F3 / {total} fixed fragments',n))
    require(report==saved_report,'Entire frozen factual H report')
    b.save('factual_H.json',report)
    b.event('Complete historical factual F3 word equality',0)
    b.save('factual_word_binding.json',prior.prior.exact_word(b,g,reference_graph,rope,factual))
    b.save('factual_F3.bin',prior.encode(b,rope,factual))
    ends,span=study.strict.endpoint_pair(rope,source,report,targets['source_endpoints'])
    require(span==targets['target_factual_F3'],'Same original parentheses and factual interval')
    factual_pair=prior.pair_report(rope,factual,span)
    factual_pair['rank']=targets['factual_group_rank']
    require(factual_pair['matched'],'Factual target remains matched')
    b.event('Certify pure and mixed support / 3 selected trims',0)
    admitted=study.strict.admission(rope,source,report,selected,guard)
    if expected_admission is not None:
        stripped=dict(expected_admission,rows=[{k:v for k,v in r.items() if not k.startswith('graph_')}
                                               for r in expected_admission['rows']])
        require(admitted==stripped,'Reproduce complete B6az admission record')
    mixed,policies=study.policies(rope,source,report,admitted,selected[-1],guard)
    for row in admitted['rows']:
        i=row['chunk'];a,z=report['chunks'][i]['input'];u,p=report['chunks'][i-1]['input']
        engine=study.strict.Engine(g)
        require(study.strict.certified_trim.seam(engine,source_graph,u,a,p)==row['left_seam'] and
                study.strict.certified_trim.seam(engine,source_graph,a,p,z)==row['right_seam'],
                'Graph/Rope seam agreement')
    for row in [dict(restored_source=mixed['source_leaf'],restored_source_summary=mixed['leaf_summary']),
                *[r for rows in policies.values() for r in rows]]:
        summary=g.summaries[g.sub(source_graph,*row['restored_source'])]
        require(all(getattr(summary,k)==v for k,v in row['restored_source_summary'].items()),
                'Original Graph restoration/support summary')
    if expected_mixed is not None:
        require(mixed['source_leaf']==expected_mixed['source_leaf'] and
                mixed['mixed_output_index']==expected_mixed['mixed_output_index_in_untrimmed_chunk'],
                'Previously deduced mixed support and output location')
        require([[r['new_drop'] for r in policies[name]] for name in ('keep_mixed','remove_mixed')]
                ==[[4420,4372,4522],[4420,4372,4523]],'Frozen policy lengths')
        gaps={r['chunk']:r['previously_certified_gap'] for r in targets['selected_trims']}
        for rows in policies.values():
            require(all(r['restored_source']==gaps[r['chunk']] for r in rows[:-1]),'Same two certified gaps')
            require(rows[-1]['restored_source'][1]==gaps[selected[-1]][1],'Third restoration ends at same historical gap end')
    for rows in policies.values():
        require(all(span[0]<r['insertion_at_factual_output']<span[1] for r in rows),'All three insertions interior')
    b.save('admission.json',admitted);b.save('mixed_certificate.json',mixed);b.save('insertions.json',policies)
    prediction=dict(scope='retrospective conditional expectation, not unseen validation',
        expected_interior_delta=targets['expected_interior_delta'],expected_matched=False,
        expected_same_matching=True,derived_inserted_deltas={name:sum(r['inserted_summary']['delta'] for r in rows)
                                                            for name,rows in policies.items()})
    b.save('conditional_expectation.json',prediction)
    outcomes={};calls=0
    for name,rows in policies.items():
        b.event('Assemble '+name+' / 1 full compressed word',0)
        adjusted,modified,accounting=study.assemble(rope,source,report,rows,guard)
        images,newspan=study.strict.endpoint_pair(rope,source,modified,targets['source_endpoints'])
        require(newspan==[study.strict.shifted(span[0],dict(rows=rows)),study.strict.shifted(span[1]-1,dict(rows=rows))+1],
                'Original endpoint shifts match insertions')
        pair=prior.pair_report(rope,adjusted,newspan);profile=None
        if pair['matched']:
            require(calls<LIMITS['additional_global_P_calls'],'Additional global P call ceiling')
            profile,costs=study.lineage.profile.measure(study.strict.Engine(rope,True),rope.sub(adjusted,*newspan),
                LIMITS['additional_global_P_calls']-calls,guard)
            calls+=len(costs);require(profile['fixed_point_certified'],'Matched candidate rank unresolved within ceiling')
            pair['rank']=profile['last_reducing_rank'] if profile['terminal']['chars']==1 else None
        else:pair['rank']=None
        b.save(name+'_F3.bin',prior.encode(b,rope,adjusted));b.save(name+'_H.json',modified)
        outcomes[name]=dict(pair=pair,endpoint_images=images,accounting=accounting,profile=profile,
            conditional_expectation_agrees=pair['interior_delta']==prediction['expected_interior_delta'] and not pair['matched'])
    result=dict(status='completed',factual_pair=factual_pair,factual_endpoint_images=ends,policies=outcomes,
        additional_global_P_calls=calls,graph_nodes=len(g.nodes),rope_nodes=len(rope.nodes),
        same_input_and_cut_plan=True,only_selected_trims_changed=True,individual_effects_measured=False,
        subsequent_evolution=False,external_review=False)
    b.save('contrast.json',result);guard();return result


def run(b):
    b.event('Prior delivery integrity / 895 files',0)
    package=b.read(PACKAGE,PACKAGE_SHA);ids={r['path']:r for r in package['entries']}
    require(len(ids)==895,'Prior delivery cardinality')
    for i,row in enumerate(ids.values(),1):
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'Prior artifact '+row['path'])
        b.done=i;b.guard()
    def saved(f):return b.read(f,ids[f.relative_to(ROOT).as_posix()]['sha256'])
    targets=saved(prior.TARGETS);targets['expected_interior_delta']=4
    old=saved(prior.OLD/'F2_F3_H.json')
    admission=saved(prior.BASE/'F2_three_trims_joint_20261101/admission.json')
    mixed=saved(prior.BASE/'readout_20261101/mixed_boundary_deduction.json')
    frames={r['historical_H_power']:r for r in saved(prior.prior.TARGET)['frames']}
    m=b.read(prior.profile_runner.SOURCE/'manifest.json',prior.profile_runner.SOURCE_SHA)
    require(m['status']=='completed','Certified historical source')
    b.event('Decode certified B24 / 1 payload',0)
    raw=b.read(prior.profile_runner.SOURCE/'baseline_B24.bin',m['artifacts']['baseline_B24.bin'],True)
    g=prior.scales.decode(raw,LIMITS['payload_bytes'],b.guard);del raw
    source=g.sub(g.root,frames[2]['start'],frames[2]['stop']);reference=g.sub(g.root,frames[3]['start'],frames[3]['stop'])
    result=execute_case(b,g,source,reference,targets,old,expected_admission=admission,expected_mixed=mixed)
    result.update(elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--plan-sha256',required=True);parser.add_argument('--validation-sha256',required=True)
    parser.add_argument('--execute',action='store_true',required=True);args=parser.parse_args();folder=args.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==args.plan_sha256.upper() and sha(VALIDATION)==args.validation_sha256.upper(),'Contract/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and
        v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen code and authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6ba A | same F2/cuts | keep/remove one mixed bit | 2 joint policies\nOutput: {folder}\n'
          '900 seconds | 4 GiB sampled RSS | 8M nodes/store | 128 MiB output | one worker.\n'
          'No resume/retry; stop on integrity, correctness or resource failure.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(prior.profile_runner.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase,contrast='incomplete'))
        print(f'{status}: {error}\nSTOP: inspect error.json; no automatic retry.',flush=True);raise
    finally:
        b.save('manifest.json',dict(schema='b6ba-mixed-trim-pair-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            python=sys.version,command=sys.argv,code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'{status} | manifest: {folder / "manifest.json"}\nSTOP: saved-word verification and readout; no later evolution.',flush=True)


if __name__=='__main__':main()
