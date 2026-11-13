"""B6dz: fixed B22 F0 cohort, complete and partial transport under historical H."""
import argparse
import datetime
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil
from v2.predictive_growth import joint_cohort as study
from v2.predictive_growth import historical_joint_witness as prior
from v2.predictive_growth import reduction_profile_scales as scales
from v2.predictive_growth import interiteration_lineages as evolution
from v2.predictive_growth import inventory_cut_context as cuts
from v2.predictive_growth import rank_group_lineage as lineage
from v2.predictive_growth.compressed_chains import Census
from v2.predictive_growth.historical_bridge_certificate import require, model_text, Limit

ROOT = Path(__file__).resolve().parents[1]
BYTE_CAP = 128 << 20


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


class Budget:
    def __init__(self, folder, prior_charge):
        self.folder=folder;self.prior=prior_charge;self.start=time.monotonic()
        self.process=psutil.Process();self.peak=0;self.last=0;self.phase='prepare';self.events=[]
        self.checkpoint=datetime.datetime.fromisoformat('2026-11-06T17:08:00+01:00')

    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if self.prior+time.monotonic()-self.start>750 or self.peak>4<<30:
            raise Limit('900s total with150s reserved for result review/closure, or4GiB ceiling')
        if datetime.datetime.now().astimezone()>=self.checkpoint:raise Limit('Human checkpoint reached')
        if time.monotonic()-self.last>15:self.event(self.phase,'working; ETA unavailable: compressed-operation costs vary')

    def event(self,phase,message):
        self.phase=phase;self.last=time.monotonic();elapsed=self.last-self.start
        self.events.append(dict(phase=phase,message=message,elapsed_seconds=elapsed))
        print(f'[{phase}] {message} | {elapsed:.1f}s | RAM {self.process.memory_info().rss/2**20:.1f}MiB | workers1',flush=True)

    def save(self,name,value):
        raw=(json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
        size=sum(p.stat().st_size for p in self.folder.parent.rglob('*') if p.is_file())
        require(size+len(raw)<127<<20,'Whole-stage128MiB output cap with1MiB documentation/code reserve')
        with (self.folder/name).open('xb') as f:f.write(raw)


def execute(b,config):
    vocabulary=json.loads((ROOT/config['vocabulary']).read_text(encoding='utf-8'))
    history=next(r for r in json.loads((ROOT/config['history']).read_text(encoding='utf-8')) if r['depth']==22)
    source=vocabulary['source_bindings']['bindings']['22']
    old_manifest=json.loads((ROOT/config['source_manifest']).read_text(encoding='utf-8'))
    binding=json.loads((ROOT/config['source_binding']).read_text(encoding='utf-8'))
    require(old_manifest['status']=='completed' and binding['history_matches'],'Retained source certification')
    for name,path in [('B22_binding.json',config['source_binding']),('baseline_B22.bin',source['path'])]:
        identity=old_manifest['artifacts'][name]
        if isinstance(identity,dict):identity=identity['sha256']
        require(sha(ROOT/path)==identity,'Original manifest binds '+name)
    require(sha(ROOT/source['path'])==source['sha256']==config['source_sha256'],'Source identity chain')
    base=history['passes'][0]['input_chars']-3
    require(base+sum(r['input_chars'] for r in history['passes'])==history['structural'],'Append-before-prune partition')
    n0,n1=history['passes'][0]['input_chars'],history['passes'][1]['input_chars']
    require(n1==history['passes'][0]['output_chars'],'Consecutive saved pass lengths')
    frames=dict(base=[0,base],F0=[base,base+n0],F1=[base+n0,base+n0+n1])
    b.save('stage_partition.json',dict(frames=frames,source=source,scope=binding['scope']))
    b.event('source','Decode frozen retained B22; output records exposed, selection uses F0 only')
    raw=(ROOT/source['path']).read_bytes();require(len(raw)==source['bytes'],'Payload size')
    g=scales.decode(raw,BYTE_CAP,b.guard);del raw
    require(evolution.summary(g)==source['summary']==binding['summary'],'Source summary')
    full_root=g.root;input_root=g.sub(full_root,*frames['F0'])
    schedule=cuts.schedule(g,input_root,prior.GEOMETRY,b.guard)
    previous=json.loads((ROOT/config['prior_H']).read_text(encoding='utf-8'))
    require([[r['input'][0],r['input'][1]] for r in previous['chunks']]==[r[:2] for r in schedule['inner']],
            'Same actual input chunks as B6dy')
    b.save('input_schedule.json',schedule)
    b.event('select','64 fixed spatial selectors and every distinct interior cut; empty slots retained')
    selected=study.cohort(g.encode(BYTE_CAP,input_root),vocabulary,schedule,b.guard)
    b.save('cohort.json',selected)
    predictions={}
    for site in selected['sites']:
        b.guard();s=site['selection']
        if s['within_cap']:
            a,z=s['stop_group']['start'],s['stop_group']['stop']
            word=model_text(g,g.sub(input_root,a,z),ceiling=study.CAP)
            predictions[site['key']]=prior.local_prediction(word,s,vocabulary)
    b.save('predictions_before_F1.json',predictions)
    b.event('replay',f"All source predictions saved; {len(selected['sites'])} unique sites. One historical H pass")
    rope=evolution.Rope(max_nodes=8_000_000,max_seconds=900,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;g.root=input_root;r0=evolution.graph_to_rope(g,rope);g.root=full_root
    r1,report=lineage.hybrid(rope,r0,prior.GEOMETRY,schedule,guard,
        lambda done,total:b.event('replay',f'{done}/{total} historical fragments'))
    b.save('historical_H.json',report)
    blocks=[]
    for a,end,stop,last in schedule['outer']:
        chunks=[r for r in report['chunks'] if a<=r['input'][0]<stop]
        blocks.append(dict(input_start=a,read_stop=end,process_stop=stop,regex_chunks=len(chunks),
                           output_chars=sum(r['output'][1]-r['output'][0] for r in chunks)))
    require(blocks==history['passes'][0]['blocks'],'Historical block dispatch and lengths')
    for field,key in [('chars','output_chars'),('bits','output_bits'),('ones','output_ones')]:
        require(report['output_counts'][field]==history['passes'][0][key],'Historical output '+field)
    output_root=g.sub(full_root,*frames['F1']);other=evolution.rope_to_graph(rope,r1,b.guard)
    computed,saved=other.encode(BYTE_CAP),g.encode(BYTE_CAP,output_root)
    proof=scales.equal_words(computed,saved,BYTE_CAP,b.guard)
    proof.update(computed_sha256=scales.digest(computed),saved_sha256=scales.digest(saved),saved_interval=frames['F1'],
                 source_sha256=source['sha256'],history_blocks_match=True)
    b.save('F1_word_binding.json',proof);del other,computed;gc.collect()
    c=Census(guard=b.guard);fragment,initial,records=c.parse(saved)
    out_index=study.Index(c,fragment,b.guard);del saved
    results={}
    for i,site in enumerate(selected['sites']):
        b.guard();key=site['key']
        results[key]=study.investigate(site,predictions.get(key),vocabulary,g,output_root,out_index,rope,r0,r1,report,b.guard)
        b.save(f'certificate_{i:03d}.json',results[key])
        if (i+1)%8==0 or i+1==len(selected['sites']):
            b.event('certificate',f"{i+1}/{len(selected['sites'])} source sites; all endpoint images and actual contexts")
    b.save('certificates.json',results)
    aggregation=study.aggregate(selected,predictions,results);b.save('aggregation.json',aggregation)
    from v2.predictive_growth import joint_cohort_validation as checker
    b.event('verify','Separate literal, path, support and cohort-denominator checker')
    verified=checker.validate(selected,predictions,results,vocabulary,report,guard=b.guard)
    require(verified['summary']==aggregation,'Independent aggregate and all denominators')
    b.save('verification.json',verified)
    return dict(status='completed',source_scope=binding['scope'],full_H_passes=1,whole_saved_output_bound=True,
                selectors=len(selected['selectors']),unique_sites=len(selected['sites']),unresolved_sites=aggregation['all']['unresolved'],
                no_fallback=True,independent_replicates=False,population_frequency_estimate=False,
                prior_B6dv_verdict='does-not-pass-prespecified-criterion')


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();config=json.loads(args.validation.read_text(encoding='utf-8'))
    require(config['status']=='approved','Frozen audit gate')
    for item in config['inputs']:require(sha(ROOT/item['path'])==item['sha256'],'Frozen identity '+item['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,config['charged_prior_seconds']);status='stopped-invalid'
    print(f'B6dz | fixed B22 F0->F1 cohort | {args.output}\n900s/4GiB/128MiB; no resume. On interruption retain files; no replacement selectors.',flush=True)
    try:
        result=execute(b,config);status=result['status'];b.save('summary.json',result)
        b.event('completed','Complete fixed cohort; next: bounded result/readout validation')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid'
        b.save('error.json',dict(status=status,type=type(exc).__name__,message=str(exc),phase=b.phase))
        print(f'[error] {exc}; inspect error.json; no automatic fallback.',flush=True);raise
    finally:
        b.save('events.json',b.events)
        b.save('manifest.json',dict(schema='hsi-joint-cohort-v1',status=status,created_at=datetime.datetime.now().astimezone().isoformat(),
             python=sys.version,invocation=[sys.executable,'-X','utf8','-B',*sys.argv],inputs=config['inputs'],
             validation_sha256=sha(args.validation),geometry=prior.GEOMETRY,
             artifacts={f.name:dict(sha256=sha(f),bytes=f.stat().st_size) for f in args.output.iterdir() if f.is_file()},
             elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,
             rss_peak_bytes=b.peak,workers=1,limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=BYTE_CAP),new_iterations=0))


if __name__=='__main__':main()
