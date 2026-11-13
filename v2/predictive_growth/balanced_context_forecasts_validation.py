"""Limited B6dp saved-record replay; no producer sampling or target truth reads."""
from collections import Counter
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
from fractions import Fraction as Q
from pathlib import Path
import hashlib
import json
import random
import sys
import time


def verify():
    sys.set_int_max_str_digits(20000)
    started=time.perf_counter();root=Path(__file__).resolve().parents[3]
    base=root/'hsi_agents_project/results/hsi_v2/balanced_context_forecasts'
    folder=base/'B22_train_B23_B24_balanced_two1024_20261106'
    previous=root/'hsi_agents_project/results/hsi_v2/certified_context_forecasts/B22_train_B23_B24_two512_20261106'
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest().upper()
    read=lambda name:json.loads((folder/name).read_text())
    manifest=read('manifest.json');f=read('forecasts.json');co=read('cohorts.json')
    approved=json.loads((base/'validation_20261106.json').read_text())
    assert manifest['status']=='completed' and manifest['failure'] is None and manifest['code']==approved['code']
    for path,digest in manifest['code'].items():assert sha(root/path)==digest
    for entries,relative in ((manifest['inputs'],root),(manifest['artifacts'],folder)):
        for name,e in entries.items():
            path=relative/name;assert path.stat().st_size==e['bytes'] and sha(path)==e['sha256']
    assert {p.name for p in folder.iterdir()}==set(manifest['artifacts'])|{'manifest.json'}
    for name in ('cohorts.json','dependency_graph.json','inventories.json'):
        assert (folder/name).read_bytes()==(previous/name).read_bytes()
    previous_summary=json.loads((previous/'forecasts.json').read_text())
    attempts=0;bins_checked=0;scalings=0;model_law_recipes=0;details=[]
    for key,cell in f['cells'].items():
        bank,region,depth=key.split(':');stem=key.replace(':','_')
        v=read(stem+'_view.json');g=v['site_paths'];n=len(g)
        assert n==len(co[key]['retained_ids'])==cell['sites']<=104
        assert (folder/(stem+'_view.json')).read_bytes()==(previous/(stem+'_view.json')).read_bytes()
        assert set(v)=={'schema','contents','paths','weights','inventories','site_paths','counts','adjacency'}
        affinities=read(f'{bank}_{region}_22_affinities.json')
        assert affinities==json.loads((previous/f'{bank}_{region}_22_affinities.json').read_text())
        if depth!='22':
            counts=v['counts'];active=[c for c,x in enumerate(counts) if x];rows=Counter(g)
            with localcontext() as context:
                context.prec=50;context.rounding=ROUND_HALF_EVEN
                factors_decimal=[Decimal(1)]*len(counts)
                def expected(factors):
                    columns=[Decimal(0)]*len(counts)
                    for path in sorted(rows):
                        denominator=sum(Decimal(affinities[path][c])*counts[c]*factors[c] for c in active)
                        for c in active:columns[c]+=Decimal(rows[path])*affinities[path][c]*counts[c]*factors[c]/denominator
                    return columns
                for iteration in range(128):
                    expectation=expected(factors_decimal)
                    for c in active:factors_decimal[c]*=Decimal(counts[c])/expectation[c]
                    largest=max(factors_decimal[c] for c in active)
                    for c in active:factors_decimal[c]/=largest
                factors=[max(1,min(1000000,int((factors_decimal[c]*1000000).to_integral_value(rounding=ROUND_HALF_EVEN)))) if c in active else 1 for c in range(len(counts))]
                expectation=expected([Decimal(x) for x in factors])
                residual=max(abs(expectation[c]/counts[c]-1) for c in active)
                diagnostic=dict(iterations=128,decimal_precision=50,rounding='ROUND_HALF_EVEN',quantization_max=1000000,
                    column_factors=factors,expected_column_counts=[str(x) for x in expectation],max_relative_margin_residual=str(residual),
                    inactive_columns=[c for c in range(len(counts)) if c not in active],tolerance_used_for_stopping=None)
            scaled=[[x*factors[c] for c,x in enumerate(row)] for row in affinities]
            constant=1
            for factor,multiplicity in zip(factors,counts):constant*=factor**multiplicity
        for batch in range(2):
            if depth!='22':
                assert read(f'{stem}_batch{batch}_scaling.json')==diagnostic;scalings+=1
            for law in (['null'] if depth=='22' else ['null','model']):
                data=read(f'{stem}_batch{batch}_{law}.json');records=data['records'];assert len(records)==1024
                a=scaled if law=='model' else [[1]*len(v['contents']) for _ in v['paths']]
                seed=int.from_bytes(hashlib.sha256(f'B6dp-v1:{bank}:{region}:{depth}:{batch}'.encode()).digest(),'big')
                rng=random.Random(seed);hist=Counter();ties=Counter();loss=Counter();patterns=Counter();recipes=set();accepted_weights=[]
                for index,record in enumerate(records):
                    assert record['index']==index and len(record['recipe'])==n
                    remaining=v['counts'][:];weight=1;groups={};original_product=1;scaled_product=1
                    for i,(path,content) in enumerate(zip(g,record['recipe'])):
                        masses=[remaining[c]*a[path][c] for c in range(len(remaining))]
                        z=sum(masses);ticket=rng.randrange(z);chosen=0
                        while ticket>=masses[chosen]:ticket-=masses[chosen];chosen+=1
                        assert content==chosen and remaining[content]>0
                        remaining[content]-=1;weight*=z;groups.setdefault((path,content),[]).append(i)
                        if law=='model':original_product*=affinities[path][content];scaled_product*=a[path][content]
                    assert not any(remaining) and int(record['weight'])==weight
                    if law=='model':assert scaled_product==constant*original_product;model_law_recipes+=1
                    values=[]
                    for inv in v['inventories']:
                        path0,path1=inv['paths'];word0,word1=inv['contents'];pair=[0,0]
                        for c,d in ((word0,word1),(word1,word0)):
                            direction=(v['weights'][c]-v['weights'][d])*(len(v['paths'][path0])-len(v['paths'][path1]))
                            pair[int(direction>0)]+=sum(v['adjacency'][i][k] for i in groups.get((path0,c),[]) for k in groups.get((path1,d),[]))
                        values.extend(pair)
                    assert values==record['bins']
                    lost=[inv['id'] for i,inv in enumerate(v['inventories']) if not sum(values[2*i:2*i+2])]
                    score=None if lost else sum((Q(values[i+1],values[i]+values[i+1]) for i in range(0,len(values),2)),Q())/len(v['inventories'])
                    assert record['lost']==lost and record['score']==(None if score is None else str(score))
                    loss.update(lost);patterns[','.join(map(str,lost))]+=1;recipes.add(tuple(record['recipe']))
                    if score is not None:
                        w=weight if law=='model' else 1;hist[score]+=w;ties[score]+=1;accepted_weights.append(w)
                total=sum(accepted_weights);ess=Q(total*total,sum(w*w for w in accepted_weights)) if total else Q()
                maximum=Q(max(accepted_weights),total) if total else None
                mean=sum((score*w for score,w in hist.items()),Q())/total if total else None;quantiles=[]
                if total:
                    for quantile in (Q(1,4),Q(1,2),Q(3,4)):
                        cumulative=0
                        for score,w in sorted(hist.items()):
                            cumulative+=w
                            if cumulative>=quantile*total:quantiles.append(str(score));break
                summary=dict(attempts=1024,full_support=len(accepted_weights),distinct_recipes=len(recipes),
                    loss_by_inventory={str(x['id']):loss[x['id']] for x in v['inventories']},loss_patterns=dict(sorted(patterns.items())),
                    mean=None if mean is None else str(mean),quartiles=quantiles,
                    histogram=[dict(score=str(score),mass=str(w),ties=ties[score]) for score,w in sorted(hist.items())],
                    ess=str(ess),max_normalized_weight=None if maximum is None else str(maximum),
                    quality=len(accepted_weights)>=32 and (law=='null' or (ess>=32 and maximum<=Q(1,10))))
                assert data['summary']==summary and cell['batches'][batch][law]==summary
                assert data['verification']==dict(recipes=1024,weights=1024,bins=40960,discrepancies=0)
                attempts+=1024;bins_checked+=40960
            b=cell['batches'][batch]
            if depth=='22':
                assert cell['original']==previous_summary['cells'][key]['original'] and cell['original_bins']==previous_summary['cells'][key]['original_bins']
                assert b['quality']==(cell['original'] is not None and b['null']['quality'])
                assert b['constant']==str(Q(cell['original'])-Q(b['null']['mean']))
            else:
                dev=f['cells'][cell['development']]['batches'][batch]
                assert b['prediction']==str(Q(b['model']['mean'])-Q(b['null']['mean']))
                assert b['development_constant']==dev['constant'] and not b['rank1']
                assert b['quality']==(b['null']['quality'] and b['model']['quality'] and dev['quality'] and cell['coverage']['seen_path_sites']>0 and cell['coverage']['seen_content_sites']>0)
                details.append(dict(cell=key,batch=batch,null_support=b['null']['full_support'],model_support=b['model']['full_support'],
                    ess=float(Q(b['model']['ess'])),maximum=float(Q(b['model']['max_normalized_weight'])),qualified=b['quality']))
        qualified=all(b['quality'] for b in cell['batches'])
        assert cell['status']==(('qualified-development' if qualified else 'development-insufficient') if depth=='22' else ('qualified-forecast' if qualified else 'forecast-insufficient'))
        if depth!='22':
            assert not cell['target_original_computed'] and 'original' not in cell and 'original_bins' not in cell
            assert cell==read('partial_'+stem+'.json')
        print('Verified saved records:',key,flush=True)
    assert attempts==40960==f['attempts'] and bins_checked==1638400 and scalings==16 and model_law_recipes==16384
    assert f['status']=='preparation-insufficient' and f['target_original_scores_computed']==0
    report=dict(status='reconstructed',manifest_sha256=sha(folder/'manifest.json'),verifier_sha256=sha(Path(__file__)),
        artifact_files=len(manifest['artifacts']),code_identities=len(manifest['code']),bound_inputs=len(manifest['inputs']),
        cohort_entries=sum(len(c['retained_ids']) for c in co.values()),attempts=attempts,bins_checked=bins_checked,
        scaling_diagnostics=scalings,exact_model_law_recipe_checks=model_law_recipes,details=details,
        development_qualified=sum(c['status']=='qualified-development' for c in f['cells'].values()),
        target_qualified=sum(c['status']=='qualified-forecast' for c in f['cells'].values()),
        target_insufficient=sum(c['status']=='forecast-insufficient' for c in f['cells'].values()),
        target_original_scores=0,new_source_payload_reads=0,new_draws=0,measured_validation_seconds=time.perf_counter()-started)
    destination=base/'result_reconstruction_20261106.json'
    with destination.open('x') as stream:json.dump(report,stream,indent=2);stream.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k!='details'},indent=2))


if __name__=='__main__':verify()
