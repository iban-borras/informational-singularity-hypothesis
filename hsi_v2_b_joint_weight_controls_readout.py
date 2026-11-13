"""B6bo: literal reduction replay plus compressed chain-top verification of every word."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import hashlib,json,time

import hsi_v2_b_joint_weight_controls as runner
import hsi_v2_b_maximum_chains_readout as literal

ROOT,REPO,BASE=runner.ROOT,runner.REPO,runner.BASE
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
sha=runner.sha


def verify_family(data,b,ck):
    spec=data['spec'];cases=data['cases'];baseline_profile=None;signs=Counter();p_calls=0
    expected=list(permutations(spec['lengths']))
    ck(len(cases)==len(expected)==120 and len({c['word'] for c in cases})==120,'Complete distinct assignment enumeration')
    for i,(case,assignment) in enumerate(zip(cases,expected)):
        text=case['word'];ck(case['index']==i and case['assignment']==list(assignment),'Fixed assignment order')
        ck(len(text)<=4096 and set(text)<=set('01()') and hashlib.sha256(text.encode('ascii')).hexdigest().upper()==case['source_sha256'],'Bounded source identity')
        profile,tree,c=literal.reconstruct(text,guard=b.guard);p_calls+=profile['probe']
        if baseline_profile is None:baseline_profile=profile
        ck(profile==baseline_profile,'Every complete literal P count profile identical')
        nodes={n['start']:n for n in c['nodes']};paths={p['id']:p for p in c['paths']}
        slots=[s['start'] for s in case['slots']];ck(len(slots)==len(set(slots))==5,'Five distinct slots')
        for k,(start,n,cert) in enumerate(zip(slots,assignment,case['slots'])):
            g=tree[start];node=nodes[start];path=paths[node['chain']]
            children=[tree[z] for z in g['children']];cursor=start+1;direct=[]
            for child in children:direct.append(text[cursor:child['start']]);cursor=child['stop']
            direct.append(text[cursor:g['stop']-1])
            ck(''.join(direct)=='1'*n and len(children)==1 and children[0]['value']==0,'Direct bit block and neutral child')
            ck(cert==dict(start=start,stop=g['stop'],rank=g['rank'],reach=node['remaining_edges'],W=g['W'],Z=g['Z'],value=g['value'],termination=path['termination']) and
               (g['rank'],node['remaining_edges'],path['bottom_rank'],path['termination'],g['W'],g['Z'],g['value'])==(spec['rank'],k,1,spec['stop'],n+1,n,0),'Every literal slot prediction')
        sig=runner.study.signature(text,tree,c,slots)
        ck(sig==data['admission'] and runner.study.digest(sig)==case['admission_sha256'],'Literal fixed tree, all weight inventories and identity ranks')
        counts={}
        for path in c['paths']:
            for start in path['nodes']:
                g=tree[start];key=path['bottom_rank'],g['rank'],path['top_rank']-g['rank'],path['termination']
                row=counts.setdefault(key,[0,0,0])
                for j,v in enumerate((1,g['W'],g['Z'])):row[j]+=v
        rows=runner.study.joint.cells(counts)
        raw=runner.engines.literal_graph(text,b.guard).encode(128<<20)
        second=runner.study.joint.measure(raw,b.guard,verify=True)
        ck(rows==second['cells']==case['cells'],'Every cell: literal P events / chain tops / producer')
        ck(second['initial']==profile['initial'],'Original counts via both representations')
        ck(runner.study.describe(rows)==case['descriptive'],'All domains and ranks reproduced')
        target=next(r for r in case['descriptive']['domains']['intrinsic']['ranks'] if r['rank']==spec['rank'])
        # Direct slot algebra, separately from producer expected_gap().
        size=10 if spec['stop']=='tied_maximum' else 5
        from fractions import Fraction
        expected_gap=Fraction(sum(k*(1+n) for k,n in enumerate(assignment))+(10 if size==10 else 0),size+sum(assignment))-2
        value=runner.study.gap(target)
        ck(value==expected_gap and target['L']==size and target['W']==size+sum(assignment) and target['mean_R']['decimal']==2,'Exact synthetic association formula')
        signs[(value>0)-(value<0)]+=1;b.done=i+1;b.guard()
    summary=runner.study.summarize(cases,spec['rank']);ck(summary==data['summary'],'Complete saved envelopes, ranks and sign counts')
    ck(summary['target']['signs']==dict(negative=signs[-1],zero=signs[0],positive=signs[1]),'Independently tallied target signs')
    return dict(label=spec['label'],rank=spec['rank'],stop=spec['stop'],**summary,literal_profile=baseline_profile,literal_P_calls=p_calls)


def main():
    run=BASE/'fixed_tree_20261102';out=BASE/'readout_20261102';out.mkdir(exist_ok=False);b=runner.Budget(out);checks=0;status='stopped-invalid'
    def ck(ok,label):
        nonlocal checks
        if not ok:raise AssertionError(label)
        checks+=1;b.guard()
    print('B6bo verifier | all 1800 words | independent literal P replay and chain-top assembly\n900s / 4GiB / 128MiB / one worker; synthetic words only.',flush=True)
    try:
        m=read(run/'manifest.json');s=read(run/'summary.json');ck(m['status']==s['status']=='completed','Complete producer')
        for path,h in m['code'].items():ck(sha(ROOT/path)==h,'Code '+path)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'Artifact '+name)
        for path,v in m['inputs'].items():ck(Path(path).stat().st_size==v['bytes'] and sha(Path(path))==v['sha256'],'Input '+path)
        specs=read(run/'plan.json');ck(specs==runner.study.plan(),'Frozen complete family grid');families=[]
        for i,spec in enumerate(specs,1):
            b.event(f'Verify family {i}/15 {spec["label"]} / 120 words',0)
            data=read(run/(spec['label']+'.json'));ck(data['spec']==spec,'Bound family parameters')
            families.append(verify_family(data,b,ck))
        saved=read(run/'comparison.json')
        ck(saved['families']==[{k:v for k,v in f.items() if k not in ('literal_profile','literal_P_calls')} for f in families],'All producer summary families')
        ck(s['families']==15 and s['synthetic_words']==1800 and s['historical_payloads_decoded']==s['historical_interventions']==s['new_H_calls']==0,'Bounded synthetic scope')
        ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and sum(p.stat().st_size for p in run.iterdir() if p.is_file())<=128<<20,'Producer ceilings')
        b.save('analysis.json',dict(families=families,producer=s,exact_enumeration=True,historical_distribution_matched=False,p_value=False,
            literal_P_calls=sum(f['literal_P_calls'] for f in families),readout_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
            shared_compressed_parser=True,independent_literal_replay=True))
        b.save('verification.json',dict(status='verified-all-synthetic-words',checks=checks,external_review=False));status='completed'
        print(f'Verified {checks} checks; literal profiles, all weighted cells and exact envelopes agree. STOP.',flush=True)
    except Exception as error:b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:b.save('manifest.json',dict(schema='b6bo-readout-v1',status=status,run_manifest_sha256=sha(run/'manifest.json'),checker_sha256=sha(Path(__file__)),
        artifacts={p.name:sha(p) for p in out.iterdir() if p.is_file()}))


if __name__=='__main__':main()
