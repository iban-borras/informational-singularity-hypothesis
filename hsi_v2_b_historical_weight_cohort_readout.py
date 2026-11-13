"""B6bs separate exact full-word/control certificates and complete saved tables."""
import gc,json,time
from pathlib import Path
from fractions import Fraction
import hsi_v2_b_historical_weight_cohort as runner

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
study,sha=runner.study,runner.sha
read=lambda p:json.loads(p.read_text(encoding='utf-8'))


def check(run,b,ck):
    s=read(run/'summary.json')
    if s['status']!='completed':
        ck(s['verdict']=='unresolved' and (run/'error.json').exists(),'Partial evidence unresolved');return dict(verdict='unresolved')
    sel=read(run/'selection.json');pool=read(run/'saved_pools.json');c=read(run/'reference_census.json');old=read(run/'reference_joint.json')
    candidates=[r for r in study.vectors.pool(pool) if r['rank']==2]
    ck(sel['candidates']==candidates and len(sel['records'])==len(candidates)==sel['coverage']['processed'],'Complete fixed rank2 inventory coverage')
    for i,r in enumerate(sel['records']):ck(r['candidate_index']==i and r['source']==candidates[i],'Recorded candidate identity')
    ck(sel['directed_queries']<=250000 and sel['literal_search_bytes']<=64<<20,'Selection resource ceilings')
    if sel['status']!='ready':
        ck(s['historical_interventions']==0 and s['verdict']==sel['status'],'No treatment after failed admission')
        return dict(verdict=s['verdict'],coverage=sel['coverage'],full_selector_independently_recomputed=False,historical_interventions=0)
    cohort=sel['cohort'];size=c['initial']['chars'];ck(len(cohort)==16,'Exactly sixteen fixed targets')
    ck(all(sum(r['quarter']==q for r in cohort)==4 for q in range(4)),'Four targets per quarter')
    for i,r in enumerate(cohort):
        ck(r['id']==f's{i:02d}' and r['quarter']==min(3,4*r['source']['start']//size),'Source identity and actual spatial quarter')
        ck(r['source']==candidates[r['candidate_index']] and r['context']['stop_parent']['stop']-r['context']['stop_parent']['start']<=65536,'Saved target and parent ceiling')
    ck(len({(r['context']['stop_parent']['start'],r['context']['stop_parent']['stop']) for r in cohort})==16,'Distinct physical stopping parents')
    ck(all(x['source']['stop']<=y['source']['start'] for x,y in zip(cohort,cohort[1:])),'Disjoint original cohort')
    plans=study.assignments(cohort);pred=study.predictions(cohort,plans)
    ck(plans==read(run/'assignments.json') and pred==read(run/'predictions.json'),'All fixed plans and predictions')
    raw=(run/'reference.bin').read_bytes();g=study.codec.decode(raw,128<<20,b.guard)
    original=study.certify(g,cohort,c['T'],b.guard);ck(original==read(run/'reference_certificate.json'),'All original independent literal/context certificates')
    del g;gc.collect();profiles={};joints={};outcomes={};proofs={};calls=original['literal_P_calls'];admission=read(run/'admission.json')
    for label in ('reference',*study.LABELS):
        b.event(label+' / exact whole word, literal cohort and saved complete tables',0)
        ck(sha(run/(label+'.bin'))==admission['word_sha256'][label],'Fixed output identity '+label)
        observed=cohort
        if label!='reference':
            word=(run/(label+'.bin')).read_bytes();layout=read(run/(label+'_layout.json'))
            proofs[label]=study.independent(raw,word,cohort,plans[label],layout,b.guard)
            g=study.codec.decode(word,128<<20,b.guard);observed=study.relocate(g,cohort,layout,c['T'],b.guard)
            ck(observed==read(run/(label+'_cohort.json')),'Measured transported cohort '+label)
            cert=study.certify(g,observed,c['T'],b.guard,True);calls+=cert['literal_P_calls']
            ck(cert==read(run/(label+'_certificate.json')),'Every independent literal cohort feature '+label)
            ck(all(cert['slots'][i]['blocks']==original['slots'][source]['blocks'] for i,source in enumerate(plans[label])),'Exact incoming gap vectors '+label)
            del g;gc.collect()
        gp=read(run/(label+'_Graph_profile.json'));rp=read(run/(label+'_Rope_profile.json'))
        study.prior.whole.profiles.profile.verify(gp);study.prior.whole.profiles.profile.verify(rp)
        ck(gp==rp and gp['fixed_point_certified'] and sum(r['L'] for r in gp['ranks'])==c['T'],'Complete dual profiles/all finite groups '+label)
        up=read(run/(label+'_joint_upward.json'));down=read(run/(label+'_joint_tops.json'))
        ck(up['initial']==down['initial']==gp['initial'] and up['cells']==down['cells'],'Full joint assemblies '+label)
        margins={}
        for row in up['cells']:
            v=margins.setdefault(row['rank'],[0,0,0])
            for i,k in enumerate(('L','W','Z')):v[i]+=row[k]
        ck([dict(rank=k,L=v[0],W=v[1],Z=v[2]) for k,v in sorted(margins.items())]==[{k:r[k] for k in ('rank','L','W','Z')} for r in gp['ranks']],'All measured joint/profile marginals '+label)
        if label=='reference':
            ck(gp==read(run/'reference_profile.json') and up['cells']==old['cells'],'Frozen full reference regression');study.joint.bind(up['cells'],c,ck)
        profiles[label]=gp;joints[label]=up['cells']
        if label!='reference':
            result=study.outcome(cohort,observed,plans[label],joints['reference'],up['cells'],pred['controls'][label],profiles['reference'],gp)
            ck(result==read(run/(label+'_outcome.json')),'Every full measured outcome '+label);outcomes[label]=result
    comparison=read(run/'comparison.json');verdict='prediction-matched' if all(v['verdict']=='prediction-matched' for v in outcomes.values()) else 'prediction-refuted'
    ck(comparison==dict(verdict=verdict,reference=pred['reference'],controls=outcomes,all_labels=list(study.LABELS)) and s['verdict']==verdict,'All controls retained and verdict bound')
    ck(s['historical_interventions']==5 and s['words']==6 and s['engine_cases']==s['joint_cases']==12 and s['new_H_calls']==0,'Exact execution scope')
    # Separate rearrangement bound from the original scalar W/R arrays, no plan reuse.
    weights=sorted(r['features']['W'] for r in cohort);reaches=sorted(r['context']['reach'] for r in cohort)
    low=sum(w*r for w,r in zip(reversed(weights),reaches));high=sum(w*r for w,r in zip(weights,reaches));baseline=pred['reference']['sum_WR']
    ck(low==outcomes['minimum']['cohort_after']['sum_WR'] and high==outcomes['maximum']['cohort_after']['sum_WR'] and low<=baseline<=high and low<high,'Exact conditional rearrangement bounds')
    position=Fraction(baseline-low,high-low)
    signatures={label:tuple(tuple(original['slots'][source]['blocks']) for source in p) for label,p in {'reference':list(range(16)),**plans}.items()}
    alias_groups=[]
    for label,signature in signatures.items():
        if not any(label in group for group in alias_groups):alias_groups.append([name for name,value in signatures.items() if value==signature])
    return dict(verdict=verdict,comparison=comparison,independent_words=proofs,literal_P_calls=calls,coverage=sel['coverage'],
        conditional_extrema=dict(minimum_sum_WR=low,maximum_sum_WR=high,reference_sum_WR=baseline,
            relative_position=study.joint.ratio(position.numerator,position.denominator),is_percentile=False),
        duplicate_contexts=dict(unique_target_words=original['unique_target_words'],unique_parent_words=original['unique_parent_words'],independent_lineages_certified=False),
        exact_word_alias_groups=alias_groups,full_selector_independently_recomputed=False,historical_interventions=5,checker_reruns_global_P=False,checker_reruns_joint_census=False)


def main():
    run=BASE/'B22_fixed_cohort_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bs checker | exact complete permutations / literal cohorts / saved full profiles and cells\n900s / 4GiB / 8M nodes / 128MiB / one worker; no further global P/H or selection.',flush=True)
    try:
        m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status'],'Manifest outcome')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,v in m['inputs'].items():ck(Path(path).stat().st_size==v['bytes'] and sha(Path(path))==v['sha256'],'Input '+path)
        if s['status']=='completed':
            ck(read(run/'saved_pools.json')==read(runner.POOL),'Unchanged saved source pools')
            for name in ('reference_profile.json','reference_joint.json','reference_census.json','source_binding.json'):ck(read(run/name)==read(runner.OLD_RUN/name),'Frozen reference '+name)
            ck((run/'reference.bin').read_bytes()==runner.SOURCE.read_bytes() and sha(runner.SOURCE)==runner.SOURCE_SHA,'Original source byte identity')
            ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30,'Producer ceilings')
        result=check(run,b,ck);ck(sum(f.stat().st_size for f in run.iterdir() if f.is_file())<=128<<20,'Output ceiling')
        b.save('analysis.json',dict(**result,producer=s,readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
        b.save('verification.json',dict(status='verified-fixed-cohort-controls' if result.get('historical_interventions') else 'verified-bounded-cohort-selection',checks=checks,external_review=False,
            checker_reruns_global_P=False,checker_reruns_joint_census=False,full_selector_independently_recomputed=False));status='completed'
        print(f'Verified {checks} checks; {result["verdict"]}. STOP.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bs-readout-v1',status=status,checker_sha256=sha(Path(__file__)),run_manifest_sha256=sha(run/'manifest.json'),artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
