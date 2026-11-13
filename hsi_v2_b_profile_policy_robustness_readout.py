"""B6bb independent saved arithmetic; no comparison implementation or P execution."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import hsi_v2_b_reduction_profile as infra

ROOT,REPO=infra.ROOT,infra.REPO
BASE=REPO/'results/hsi_v2/profile_policy_robustness'
FIELDS=('chars','bits','ones');COEFFICIENTS=('L','W','Z')


def read(f):return json.loads(f.read_text(encoding='utf-8'))
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest().upper()
def frac(a,b):
    if b==0:return None
    q=Fraction(a,b);return dict(numerator=q.numerator,denominator=q.denominator)


def verify_arithmetic(profiles,comparison,ck):
    ck(set(profiles)==set(comparison['summaries'])=={'factual','keep_mixed','remove_mixed'},'Complete source domain')
    reconstructed={}
    for name,p in profiles.items():
        ck(p['status']=='complete' and p['fixed_point_certified'] and p['tail']=='zero-certified','Complete tail '+name)
        counts=dict(p['initial']);totals=dict(L=0,W=0,Z=0);rank_rows={}
        for rank,r in enumerate(p['ranks'],1):
            l,w,z=r['L'],r['W'],r['Z']
            ck(r['rank']==rank and r['before']==counts and all(type(v) is int for v in (l,w,z)) and
               0<l<=w and 0<=z<=w-l,'Rank and coefficient validity '+name+' '+str(rank))
            counts=dict(chars=counts['chars']-w-l,bits=counts['bits']-w+l,ones=counts['ones']-z)
            ck(r['after']==counts and 0<=counts['ones']<=counts['bits']<=counts['chars'],'Forward count accounting '+name+' '+str(rank))
            for k in totals:totals[k]+=r[k]
            rank_rows[rank]=r
        maximum=len(rank_rows);s=comparison['summaries'][name]
        ck(p['terminal']==counts and p['last_reducing_rank']==maximum and
           p['passes_executed']==p['fixed_point_probe_rank']==maximum+1<=p['max_passes'],'Final probe binding '+name)
        expected=dict(initial=p['initial'],terminal=counts,totals=totals,max_rank=maximum,fixed_point_probe=maximum+1,
            groups_at_rank32_or_above=sum(r['L'] for rank,r in rank_rows.items() if rank>=32),
            high_ranks=[{k:r[k] for k in ('rank',*COEFFICIENTS)} for rank,r in rank_rows.items() if rank>=28],
            groups_per_initial_bit=frac(totals['L'],p['initial']['bits']),
            residual_fractions={k:frac(counts[k],p['initial'][k]) for k in FIELDS})
        ck(s==expected,'Complete summary with own denominators '+name)
        reconstructed[name]=(rank_rows,expected)
    expected_keys={left+'_minus_'+right for left,right in (('keep_mixed','factual'),('remove_mixed','factual'),('keep_mixed','remove_mixed'))}
    ck(set(comparison['contrasts'])==expected_keys,'All three fixed contrasts')
    for left,right in (('keep_mixed','factual'),('remove_mixed','factual'),('keep_mixed','remove_mixed')):
        key=left+'_minus_'+right;d=comparison['contrasts'][key]
        ar,a=reconstructed[left];br,b=reconstructed[right];zero=dict(L=0,W=0,Z=0)
        ranks=list(range(1,max(len(ar),len(br))+1))
        differences=[dict(rank=i,**{k:ar.get(i,zero)[k]-br.get(i,zero)[k] for k in COEFFICIENTS}) for i in ranks]
        distance=None
        if a['totals']['L'] and b['totals']['L']:
            q=sum((abs(Fraction(ar.get(i,zero)['L'],a['totals']['L'])-
                       Fraction(br.get(i,zero)['L'],b['totals']['L'])) for i in ranks),Fraction())/2
            distance=frac(q.numerator,q.denominator)
        expected=dict(convention='left-minus-right',per_rank=differences,
            initial_delta={k:a['initial'][k]-b['initial'][k] for k in FIELDS},
            terminal_delta={k:a['terminal'][k]-b['terminal'][k] for k in FIELDS},
            total_delta={k:a['totals'][k]-b['totals'][k] for k in COEFFICIENTS},
            max_rank_delta=a['max_rank']-b['max_rank'],same_group_count_profile=all(r['L']==0 for r in differences),
            same_LWZ_profile=all(r[k]==0 for r in differences for k in COEFFICIENTS),
            first_changed_L_rank=next((r['rank'] for r in differences if r['L']),None),normalized_L_TV=distance)
        ck(d==expected,'Independent full-domain signed contrast '+key)
    ck(comparison['complete'] and comparison['all_treated_rank32_or_above_absent']==
       all(reconstructed[n][1]['groups_at_rank32_or_above']==0 for n in ('keep_mixed','remove_mixed')),'High-rank conclusion')


def main():
    run=BASE/'F3_three_profiles_20261101';out=BASE/'readout_20261101'
    out.mkdir(exist_ok=False);b=infra.Budget(out);checks=[];status='stopped-invalid'
    def ck(ok,label):
        if not ok:raise AssertionError(label)
        checks.append(label);b.guard()
    print('B6bb saved arithmetic | all ranks, 3 words, 2 engines | no P/H or payload decode\n'
          '900s | 4GiB | 128MiB output | one worker | no resume/retry.',flush=True)
    try:
        m,s=read(run/'manifest.json'),read(run/'summary.json');comparison=read(run/'comparison.json')
        ck(m['status']==s['status']=='completed','Completed producer')
        for name,h in m['code'].items():ck(sha(ROOT/name)==h,'frozen code '+name)
        for name,h in m['artifacts'].items():ck(sha(run/name)==h,'artifact '+name)
        for name,v in m['inputs'].items():
            f=Path(name);ck(f.stat().st_size==v['bytes'] and sha(f)==v['sha256'],'input '+name)
        package=REPO/'results/hsi_v2/rank_mixed_trim/readout_20261101/package_index.json'
        for r in read(package)['entries']:
            f=ROOT/r['path'];ck(f.stat().st_size==r['bytes'] and sha(f)==r['sha256'],'prior '+r['path'])
        validation=read(BASE/'validation_20261101.json');suites=list(ET.parse(BASE/'tests_final_20261101.xml').getroot())
        ck(sum(int(x.get('tests',0)) for x in suites)==validation['tests'] and
           all(int(x.get(k,0))==0 for x in suites for k in ('errors','failures','skipped')),'Final tests passed')
        prep=read(BASE/'preparation_20261101/preparation.json');profiles={}
        for case in prep['cases']:
            name=case['label'];g=read(run/(name+'_Graph_profile.json'));r=read(run/(name+'_Rope_profile.json'))
            ck(g==r and g['initial']==case['initial'],'Complete Graph/Rope equality and source binding '+name);profiles[name]=g
            for engine in ('Graph','Rope'):
                lines=[json.loads(line) for line in (run/(name+'_'+engine+'_passes.jsonl')).read_text().splitlines()]
                expected=[*g['ranks'],dict(rank=g['fixed_point_probe_rank'],before=g['terminal'],after=g['terminal'],L=0,W=0,Z=0)]
                ck([x['profile'] for x in lines]==expected,'Saved engine pass and probe records '+name+' '+engine)
                if engine=='Graph':
                    raw=[json.loads(line) for line in (run/(name+'_Graph_raw_passes.jsonl')).read_text().splitlines()]
                    receipts=[json.loads(line) for line in (run/(name+'_Graph_collections.jsonl')).read_text().splitlines()]
                    ck([x['profile'] for x in raw]==expected,'Raw Graph before collection '+name)
                    ck(len(receipts)==g['last_reducing_rank'],'One collection per active pass '+name)
                    for i,receipt in enumerate(receipts,1):
                        ck(receipt['rank']==i and receipt['full_summary_preserved'] and
                           receipt['nodes_before']-receipt['nodes_after']==receipt['nodes_removed'] and
                           receipt['nodes_before']==raw[i-1]['nodes_after_prune'] and
                           lines[i-1]['cost']['collection']=={k:v for k,v in receipt.items() if k!='rank'},'Collection receipt '+name+' '+str(i))
            ck(read(run/(name+'_agreement.json'))['full_profile_equal'],'Agreement record '+name)
        verify_arithmetic(profiles,comparison,ck)
        factual=profiles['factual']
        ck({str(r['rank']):r['L'] for r in factual['ranks'] if r['rank']>=28}==prep['factual_expected_high_rank_counts'] and
           factual['last_reducing_rank']==32,'Independent saved factual tail regression')
        costs=read(run/'measurements.json');ck(len(costs)==6,'Six measured engine cases')
        for row in costs:
            largest=row.get('largest_arena_nodes',row['final_arena_nodes'])
            ck(largest<=8000000 and row['sampled_case_peak_rss_bytes']<=4<<30,'Case node/RSS ceilings '+row['label']+' '+row['engine'])
        ck(s['elapsed_seconds']<=900 and s['sampled_peak_rss_bytes']<=4<<30 and s['workers']==1 and
           s['engine_cases']==6 and s['new_H_calls']==0,'Total producer ceilings and scope')
        ck(s['maximum_ranks']=={n:p['last_reducing_rank'] for n,p in profiles.items()} and
           s['all_treated_rank32_or_above_absent']==comparison['all_treated_rank32_or_above_absent'],'Summary conclusion')
        output_bytes=sum(f.stat().st_size for f in run.iterdir() if f.is_file());ck(output_bytes<=128<<20,'Producer output ceiling')
        b.save('analysis.json',dict(status='completed',comparison=comparison,summary=s,producer_output_bytes=output_bytes,
            readout_seconds=time.monotonic()-b.start,readout_peak_rss_bytes=b.peak,external_review=False))
        b.save('verification.json',dict(status='verified-saved-arithmetic',checks=len(checks),labels=checks,external_review=False))
        status='completed'
        print(f'Verified {len(checks)} checks; maxima {s["maximum_ranks"]}.\nReadout: {out}\nSTOP: no next study.',flush=True)
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error)));raise
    finally:
        b.save('manifest.json',dict(schema='b6bb-saved-readout-v1',status=status,checker_sha256=sha(Path(__file__)),
            run_manifest_sha256=sha(run/'manifest.json'),artifacts={f.name:sha(f) for f in out.iterdir() if f.is_file()}))


if __name__=='__main__':main()
