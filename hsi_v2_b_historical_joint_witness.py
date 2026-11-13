"""B6dy: one fixed B22 F0->F1 occurrence, exact whole-pass and local certificates."""
import argparse
import datetime
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil
from v2.predictive_growth import historical_joint_witness as study
from v2.predictive_growth import historical_joint_witness_validation as checker
from v2.predictive_growth import reduction_profile_scales as scales
from v2.predictive_growth import interiteration_lineages as evolution
from v2.predictive_growth import inventory_cut_context as cuts
from v2.predictive_growth import rank_group_lineage as lineage
from v2.predictive_growth.historical_bridge_certificate import require, model_text, Limit

ROOT = Path(__file__).resolve().parents[1]
BYTE_CAP = 128 << 20


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


class Budget:
    def __init__(self, folder, prior):
        self.folder = folder; self.prior = prior; self.start = time.monotonic()
        self.process = psutil.Process(); self.peak = 0; self.last = 0; self.phase = 'prepare'
        self.events = []; self.checkpoint = datetime.datetime.fromisoformat('2026-11-06T16:38:00+01:00')

    def guard(self):
        self.peak = max(self.peak,self.process.memory_info().rss)
        if self.prior+time.monotonic()-self.start > 750 or self.peak > 4<<30:
            raise Limit('900s total with150s reserved for review/closure, or4GiB ceiling')
        if datetime.datetime.now().astimezone() >= self.checkpoint:
            raise Limit('Human checkpoint reached')
        if time.monotonic()-self.last > 15:
            self.event(self.phase, 'working; ETA unavailable: compressed-operation costs vary')

    def event(self, phase, message):
        self.phase = phase; self.last = time.monotonic()
        self.events.append(dict(phase=phase, message=message, elapsed_seconds=self.last-self.start))
        print(f'[{phase}] {message} | {self.last-self.start:.1f}s | RAM {self.process.memory_info().rss/2**20:.1f}MiB | workers1', flush=True)

    def save(self, name, value):
        raw = (json.dumps(value,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
        size = sum(p.stat().st_size for p in self.folder.parent.rglob('*') if p.is_file())
        require(size+len(raw) < (127<<20), 'Whole-stage128MiB output cap with1MiB reserve')
        with (self.folder/name).open('xb') as f:
            f.write(raw)


def execute(b, config):
    vocabulary = json.loads((ROOT/config['vocabulary']).read_text(encoding='utf-8'))
    history = next(r for r in json.loads((ROOT/config['history']).read_text(encoding='utf-8')) if r['depth']==22)
    source = vocabulary['source_bindings']['bindings']['22']
    old_manifest = json.loads((ROOT/config['source_manifest']).read_text(encoding='utf-8'))
    binding = json.loads((ROOT/config['source_binding']).read_text(encoding='utf-8'))
    require(old_manifest['status']=='completed' and binding['history_matches'], 'Retained source certification')
    binding_sha = old_manifest['artifacts']['B22_binding.json']
    if isinstance(binding_sha,dict):
        binding_sha = binding_sha['sha256']
    require(sha(ROOT/config['source_binding'])==binding_sha, 'Original manifest binds retained-source certificate')
    old_sha = old_manifest['artifacts']['baseline_B22.bin']
    if isinstance(old_sha,dict):
        old_sha = old_sha['sha256']
    require(old_sha == source['sha256'] == config['source_sha256'], 'Source identity chain')
    base = history['passes'][0]['input_chars']-3
    require(base+sum(r['input_chars'] for r in history['passes'])==history['structural'], 'Append-before-prune partition')
    n0, n1 = history['passes'][0]['input_chars'], history['passes'][1]['input_chars']
    require(n1==history['passes'][0]['output_chars'], 'Consecutive saved pass lengths')
    frames = dict(base=[0,base], F0=[base,base+n0], F1=[base+n0,base+n0+n1])
    b.save('stage_partition.json',dict(frames=frames,source=source,scope=binding['scope']))
    b.event('source', 'Decode one frozen B22 retained construction; selection uses only F0')
    path = ROOT/source['path']; raw = path.read_bytes()
    require(len(raw)==source['bytes'] and scales.digest(raw)==source['sha256'], 'Payload identity before decode')
    g = scales.decode(raw,BYTE_CAP,b.guard); del raw
    require(evolution.summary(g)==source['summary']==binding['summary'], 'Source summary binding')
    full_root = g.root; input_root = g.sub(full_root,*frames['F0'])
    b.event('select', 'First c0,h5 complete occurrence; no fallback or output-dependent ranking')
    selection = study.select(g.encode(BYTE_CAP,input_root),vocabulary,b.guard)
    if selection['status']=='selected':
        selection['F0_inside_base_copy'] = 1 <= selection['stop_group']['start'] < selection['stop_group']['stop'] <= 1+base
    b.save('selection.json',selection)
    if selection['status']!='selected' or not selection['within_cap']:
        return dict(status='inconclusive',reason=selection.get('reason','selected-context-over-cap'))
    s,t = selection['stop_group']['start'],selection['stop_group']['stop']
    text = model_text(g,g.sub(input_root,s,t),ceiling=study.CONTEXT_CAP)
    prediction = study.local_prediction(text,selection,vocabulary)
    b.save('local_prediction_before_F1.json',prediction)
    b.event('replay', 'One historical H pass; full Graph/Rope cut agreement and saved-word binding')
    graph_schedule = cuts.schedule(g,input_root,study.GEOMETRY,b.guard)
    rope = evolution.Rope(max_nodes=8_000_000,max_seconds=900,rss_limit=4<<30)
    native = rope.guard
    def guard():
        b.guard(); native()
    rope.guard = guard
    g.root = input_root
    r0 = evolution.graph_to_rope(g,rope)
    g.root = full_root
    r1, report = lineage.hybrid(rope,r0,study.GEOMETRY,graph_schedule,guard,
        lambda done,total:b.event('replay',f'{done}/{total} historical fragments'))
    b.save('historical_H.json',report)
    blocks = []
    for a,end,stop,last in graph_schedule['outer']:
        chunks = [row for row in report['chunks'] if a <= row['input'][0] < stop]
        blocks.append(dict(input_start=a,read_stop=end,process_stop=stop,
                           regex_chunks=len(chunks),output_chars=sum(row['output'][1]-row['output'][0] for row in chunks)))
    require(blocks==history['passes'][0]['blocks'], 'Historical block lengths and dispatch')
    for field,key in [('chars','output_chars'),('bits','output_bits'),('ones','output_ones')]:
        require(report['output_counts'][field]==history['passes'][0][key], 'Historical output totals '+field)
    output_root = g.sub(full_root,*frames['F1'])
    other = evolution.rope_to_graph(rope,r1,b.guard)
    computed, saved = other.encode(BYTE_CAP),g.encode(BYTE_CAP,output_root)
    proof = scales.equal_words(computed,saved,BYTE_CAP,b.guard)
    proof.update(computed_sha256=scales.digest(computed),saved_sha256=scales.digest(saved),
                 saved_interval=frames['F1'],source_sha256=source['sha256'],history_blocks_match=True)
    b.save('F1_word_binding.json',proof)
    del other,computed,saved; gc.collect()
    b.event('certificate', 'Complete selected context, flanks and six surviving endpoints')
    result = study.certify(g,output_root,rope,r0,report,selection,prediction,vocabulary,b.guard)
    b.save('certificate.json',result)
    verified = checker.validate(vocabulary,selection,prediction,report,result)
    b.save('verification.json',verified)
    return dict(status=result['status'],reason=result.get('reason'),source_scope=binding['scope'],
                fixed_occurrences=1,full_H_passes=1,whole_saved_output_bound=True,
                no_fallback=True,prior_B6dv_verdict='does-not-pass-prespecified-criterion')


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();config=json.loads(args.validation.read_text(encoding='utf-8'))
    require(config['status']=='approved','Frozen audit gate')
    for item in config['inputs']:
        require(sha(ROOT/item['path'])==item['sha256'],'Frozen identity '+item['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,config['charged_prior_seconds']);status='stopped-invalid'
    print(f'B6dy | B22 F0->F1 | one selected occurrence | output {args.output}\n900s/4GiB/128MiB; no resume. On interruption retain files and review; do not select another candidate.',flush=True)
    try:
        result=execute(b,config);status=result['status'];b.save('summary.json',result)
        b.event('completed',status+'; next: bounded result/readout validation; no further historical query')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid'
        b.save('error.json',dict(status=status,type=type(exc).__name__,message=str(exc),phase=b.phase))
        print(f'[error] {exc}; certificate incomplete, inspect error.json; no automatic fallback.',flush=True)
        raise
    finally:
        b.save('events.json',b.events)
        b.save('manifest.json',dict(schema='hsi-historical-joint-witness-v1',status=status,
             created_at=datetime.datetime.now().astimezone().isoformat(),python=sys.version,
             invocation=[sys.executable,'-X','utf8','-B',*sys.argv],inputs=config['inputs'],
             validation_sha256=sha(args.validation),geometry=study.GEOMETRY,
             artifacts={f.name:dict(sha256=sha(f),bytes=f.stat().st_size) for f in args.output.iterdir() if f.is_file()},
             elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,
             cumulative_seconds=b.prior+time.monotonic()-b.start,rss_peak_bytes=b.peak,workers=1,
             limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=BYTE_CAP),new_iterations=0))


if __name__=='__main__':
    main()
