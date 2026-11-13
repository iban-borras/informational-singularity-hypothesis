"""B6bg A: one bounded B22/B23/B24 compressed structural census attempt."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import gc,json
from pathlib import Path
import sys,time

import hsi_v2_b_chain_interventions as previous
import hsi_v2_b_reduction_profile as infra
from v2.predictive_growth import compressed_chains as study

ROOT,REPO=previous.ROOT,previous.REPO
BASE=REPO/'results/hsi_v2/compressed_chains'
PACKAGE=previous.BASE/'readout_20261102/package_index.json'
PACKAGE_SHA='7E4097EA4D35F217ACE07060C1ECD059F19A0B51F5C94BB7395D9C3CD6133FAD'
SOURCE=infra.SOURCE
PROFILES={22:infra.BASE/'B22_global_cost_20261101/B22_Graph_profile.json',
    23:REPO/'results/hsi_v2/reduction_profile_scales/B23_B24_inherited_20261101/B23_Graph_profile.json',
    24:REPO/'results/hsi_v2/reduction_profile_compact/B24_exact_collection_20261101/B24_Graph_profile.json'}
COPIES={23:PROFILES[23].parent/'B23_copy_certificate.json',24:PROFILES[24].parent/'B24_copy_certificate.json'}
LOCAL_CENSUS=previous.previous.BASE/'fixed_crop_20261101/census.json'
PLAN=ROOT/'docs/prereg/HSI_v2_B6bg_Compressed_Chains_v0.1.md'
AUTH=ROOT/'msgs/20261102T0916_iban_to-ariadna_b6bg-compressed-summaries-a.md'
VALIDATION=BASE/'validation_20261102.json'
LIMITS=dict(seconds=900,rss_bytes=4<<30,payload_bytes=128<<20,output_bytes=128<<20,nodes_per_store=8000000,
    boundary_work=8000000,live_contexts=8000000,rank_ceiling=64,workers=1,new_H_calls=0,new_P_calls=0)
CODE=list(dict.fromkeys([Path(__file__),Path(study.__file__),REPO/'hsi_v2_b_compressed_chains_readout.py',
    REPO/'tests/test_compressed_chains.py',*previous.CODE]))
sha,require=previous.sha,previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(previous.Budget):
    def guard(self):
        rss=self.process.memory_info().rss;self.peak=max(self.peak,rss);self.case_peak=max(getattr(self,'case_peak',0),rss)
        if time.monotonic()-self.start>900 or rss>4<<30:raise study.Limit('B6bg total time/RSS ceiling; later depths unresolved')
        if time.monotonic()-self.last>15:self.event(self.phase,self.done,True)


def profile_binding(c,p):
    require(p['status']=='complete' and p['fixed_point_certified'] and p['tail']=='zero-certified','Complete historical profile')
    require(c['initial']==p['initial'] and c['terminal']==p['terminal'] and c['max_rank']==p['last_reducing_rank'] and
        [{k:r[k] for k in ('rank','L','W','Z')} for r in c['ranks']]==[{k:r[k] for k in ('rank','L','W','Z')} for r in p['ranks']],
        'Every historical L/W/Z rank and endpoint count')


def cell(b,label,raw):
    gc.collect();b.case_peak=0;b.guard();started=time.monotonic()
    def notify(phase,done,total):
        name=f'{label}: {phase} / {total} records'
        if b.phase!=name or done==total:b.event(name,done)
        else:b.done=done
    c=study.measure(raw,b.guard,notify=notify)
    c['cost'].update(elapsed_seconds=time.monotonic()-started,sampled_case_peak_rss_bytes=b.case_peak,payload_bytes=len(raw))
    b.save(label+'_census.json',c);b.guard()
    print(f'{label}: {c["T"]} finite groups / {c["C"]} chains; {c["cost"]["forest_nodes"]} forest nodes; '
          f'{c["cost"]["boundary_nodes"]} boundary nodes; {c["cost"]["elapsed_seconds"]:.3f}s',flush=True)
    return c


def run(b,verified):
    b.event('Prior immutable package / 1289 entries',0);package=b.read(PACKAGE,PACKAGE_SHA);require(len(package['entries'])==1289,'Prior package cardinality')
    ids={r['path']:r['sha256'] for r in package['entries']}
    for i,row in enumerate(package['entries'],1):
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'],'Prior '+row['path']);b.done=i;b.guard()
    def indexed(f,binary=False):return b.read(f,ids[f.relative_to(ROOT).as_posix()],binary)
    m=indexed(SOURCE/'manifest.json');final=indexed(SOURCE/'baseline_result.json');initial=indexed(SOURCE/'baseline_initial.json')
    require(m['status']=='completed' and final['status']=='verified-observables','Final historical source binding')
    profiles={};bindings={};copies={};observations={r['depth']:r for r in final['observations']}
    for d,p in PROFILES.items():
        profiles[str(d)]=indexed(p);other=indexed(p.with_name(p.name.replace('Graph','Rope')))
        require(profiles[str(d)]==other,'Prior Graph/Rope profile '+str(d))
        f=SOURCE/f'baseline_B{d}.bin';h=ids[f.relative_to(ROOT).as_posix()];require(m['artifacts'][f.name]==h,'Source manifest identity')
        summary=initial['initial_summary'] if d==22 else {k:observations[d][k] for k in ('chars','bits','ones','delta','low')}
        if d!=22:
            pending=indexed(SOURCE/f'baseline_B{d}_pending.json');binding=indexed(SOURCE/f'baseline_B{d}_binding.json')
            require(pending['observation']==observations[d] and binding in final['verification'],'Pending tied to final history')
        bindings[str(d)]=dict(path=f.relative_to(ROOT).as_posix(),sha256=h,bytes=f.stat().st_size,summary=summary)
    for d,f in COPIES.items():
        c=indexed(f);n=bindings[str(d-1)]['summary']['chars']
        require(c['status']=='certified' and c['copies_count']==2 and c['source_sha256']==bindings[str(d)]['sha256'] and
            c['predecessor_sha256']==bindings[str(d-1)]['sha256'] and c['predecessor_chars']==n and
            [(r['start'],r['stop']) for r in c['copies']]==[(0,n),(n+2,2*n+2)] and
            all(r['method']=='byte-identical' and r['slice_sha256']==c['predecessor_sha256'] for r in c['copies']),
            'Previously certified exact two-copy intervals')
        copies[str(d)]=c
    b.save('reference_profiles.json',profiles);b.save('source_bindings.json',bindings);b.save('copy_bindings.json',copies)
    b.event('Fixed exposed1MiB literal-census regression',0);text=indexed(previous.SOURCE,True).decode('ascii');local=indexed(LOCAL_CENSUS)
    g=previous.engines.literal_graph(text,b.guard);raw=g.encode(128<<20);del g;gc.collect();c=cell(b,'local_regression',raw)
    hist=Counter((r['bottom_rank'],r['top_rank'],r['termination']) for r in local['paths'])
    require(c['histogram']==[dict(bottom=a,top=z,termination=s,chains=w) for (a,z,s),w in sorted(hist.items())] and
        (c['T'],c['E'],c['C'])==(local['summary']['T'],local['summary']['E'],local['summary']['C']),'Complete frozen local chain distribution')
    b.save('local_agreement.json',dict(status='verified',literal_census_sha256=sha(LOCAL_CENSUS),histogram_equal=True))
    del text,raw,local,c;gc.collect()
    transitions={}
    for d in (22,23,24):
        b.event(f'B{d} read certified compressed source / {bindings[str(d)]["bytes"]} bytes',0)
        raw=indexed(ROOT/bindings[str(d)]['path'],True);c=cell(b,f'B{d}',raw);del raw
        profile_binding(c,profiles[str(d)]);s=bindings[str(d)]['summary']
        require(c['initial']=={k:s[k] for k in ('chars','bits','ones')} and (c['source_delta'],c['source_low'])==(s['delta'],s['low']),'Complete historical summary')
        if d>22:
            transitions[f'{d-1}_{d}']=study.subtract_copies(verified[d-1],c);b.save(f'copies_{d-1}_{d}.json',transitions[f'{d-1}_{d}'])
        verified[d]=c;b.save(f'completed_B{d}.json',dict(status='verified-profile-and-census-identities',depth=d,census_sha256=sha(b.folder/f'B{d}_census.json'),
            source_sha256=bindings[str(d)]['sha256'],historical_new_chain_histogram_independently_recomputed=False))
        gc.collect();b.guard()
    b.save('copy_comparison.json',transitions)
    return dict(status='completed',verified_depths=sorted(verified),new_P_calls=0,new_H_calls=0,workers=1,
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,external_review=False,
        global_histograms_from_one_new_algorithm=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--execute',action='store_true',required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True);a=p.parse_args();folder=a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Frozen plan/validation')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated code/authority')
    for name,h in v['evidence'].items():require(sha(ROOT/name)==h,'Validation evidence')
    folder.mkdir(parents=True);b=Budget(folder);verified={};status='stopped-invalid';failure=None
    print(f'B6bg A | local regression then B22,B23,B24 | structural summaries and shared open frontiers\nOutput: {folder}\n'
          '900s TOTAL | 4GiB sampled RSS | 8M nodes/store and boundary work | 128MiB payload/output | one worker\n'
          'No P/H, expansion, resume or retry. Completed depths persist; later depths unresolved after a stop.\n'
          'ETA unavailable: boundary folds and parent contexts depend on source structure.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(bytes=f.stat().st_size,sha256=sha(f))
        result=run(b,verified);require(v['code']==code(),'Frozen code unchanged');status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(study.Limit,MemoryError)) or any(k in str(error).lower() for k in ('ceiling','budget')) else 'stopped-invalid'
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase);b.save('error.json',failure)
        b.save('summary.json',dict(status=status,verified_depths=sorted(verified),unresolved_depths=[d for d in (22,23,24) if d not in verified],
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1,new_P_calls=0,new_H_calls=0,failure=failure))
    finally:
        b.save('manifest.json',dict(schema='b6bg-compressed-chains-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
            code=code(),inputs=b.inputs,limits=LIMITS,artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status}: verified depths {sorted(verified)}. '+(str(failure) if failure else '')+f'\nManifest: {folder / "manifest.json"}\nSTOP: saved readout only; no automatic retry.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
