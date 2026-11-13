"""B6ea source-derived seam certificates, compared afterwards with exposed F1."""
import argparse,datetime,hashlib,json,sys,time
from pathlib import Path
import psutil
from v2.predictive_growth import seam_repair as study, seam_repair_validation as checker
from v2.predictive_growth import reduction_profile_scales as scales, interiteration_lineages as evolution
from v2.predictive_growth import rank_group_lineage as lineage
from v2.predictive_growth.historical_bridge_certificate import require,model_text,Limit
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()


class Budget:
    def __init__(self,folder,config):
        self.folder=folder;self.start=time.monotonic();self.prior=config['charged_prior_seconds'];self.peak=0
        self.checkpoint=datetime.datetime.fromisoformat(config['checkpoint']);self.process=psutil.Process();self.events=[];self.last=0
    def guard(self):
        self.peak=max(self.peak,self.process.memory_info().rss)
        if self.prior+time.monotonic()-self.start>750 or self.peak>4<<30:raise Limit('900s incl150s closure or4GiB ceiling')
        if datetime.datetime.now(datetime.timezone.utc)>=self.checkpoint:raise Limit('Human checkpoint')
        if time.monotonic()-self.last>15:self.log('working','ETA unavailable: compressed operation costs vary')
    def log(self,phase,message):
        self.last=time.monotonic();self.events.append(dict(phase=phase,message=message,elapsed_seconds=self.last-self.start))
        print(f'[{phase}] {message} | {self.last-self.start:.1f}s | RAM {self.process.memory_info().rss/2**20:.1f}MiB | workers1',flush=True)
    def save(self,name,value):
        raw=(json.dumps(value,indent=2,ensure_ascii=False)+'\n').encode()
        require(sum(p.stat().st_size for p in self.folder.parent.rglob('*') if p.is_file())+len(raw)<127<<20,'128MiB whole package incl1MiB reserve')
        with (self.folder/name).open('xb') as f:f.write(raw)


def execute(b,cfg):
    old=ROOT/cfg['prior_run'];load=lambda name:json.loads((old/name).read_text(encoding='utf-8'))
    partition=load('stage_partition.json');cohort=load('cohort.json');report=load('historical_H.json')
    source=partition['source'];raw=(ROOT/source['path']).read_bytes()
    require(sha(ROOT/source['path'])==source['sha256'],'Source binding')
    g=scales.decode(raw,128<<20,b.guard);full=g.root;f0=g.sub(full,*partition['frames']['F0'])
    g.root=f0;rope=evolution.Rope(max_nodes=8000000,max_seconds=900,rss_limit=4<<30);native=rope.guard
    def guard():b.guard();native()
    rope.guard=guard;r0=evolution.graph_to_rope(g,rope);g.root=full;predictions=[]
    for key,chunk_id in study.CASES:
        b.log('derive',f'{len(predictions)+1}/2 fixed joins; source-side prune/drop and first return')
        selection=next(s['selection'] for s in cohort['sites'] if s['key']==key)
        rows=report['chunks'][chunk_id:chunk_id+2];retained=[]
        for row in rows:
            node=rope.sub(r0,*row['input']);pruned,_=rope.prune(node)
            require(lineage.counts(rope,node)==row['input_counts'] and lineage.counts(rope,pruned)==row['pruned_counts'],'Reconstructed historical counts')
            kept=rope.sub(pruned,row['drop'],rope.nodes[pruned].chars)
            require(lineage.counts(rope,kept)==row['retained_counts'],'Historical trim binding');retained.append(kept)
        opening=next(x for x in lineage.forward_endpoint(rope,r0,report,selection['stop_group']['start'],'(') if x['chunk']==chunk_id and x['status']=='copied-retained')
        parent=next(x for x in lineage.forward_endpoint(rope,r0,report,selection['parent']['start'],'(') if x['chunk']==chunk_id and x['status']=='copied-retained')
        start=opening['output'];offset=start-rows[0]['output'][0];left=rope.nodes[retained[0]].chars-offset
        if left>=study.CAP:
            pred=dict(key=key,status='unresolved',reason='seam-outside-cap');predictions.append(pred);b.save(f'prediction_{chunk_id}.json',pred);continue
        right=min(study.CAP-left,rope.nodes[retained[1]].chars)
        prefix=rope.expand(rope.sub(retained[0],offset,rope.nodes[retained[0]].chars),limit=study.CAP)
        suffix=rope.expand(rope.sub(retained[1],0,right),limit=study.CAP);queried=prefix+suffix
        result=study.scan(queried,left,parent['output']-start,b.guard)
        pred=dict(key=key,status=result['status'],chunk_ids=[chunk_id,chunk_id+1],output_start=start,
                  source_opening=opening,source_parent=parent,seam_output=rows[0]['output'][1],
                  queried_left_chars=len(prefix),queried_right_chars=len(suffix),queried_prefix=queried,cap=study.CAP,result=result,
                  source_side_check=checker.validate(result,queried))
        if result['status']=='derived':
            pred['new_close_origin']=lineage.inverse_endpoint(rope,r0,report,start+result['close'],')')
            pred['rival_origins']=[[dict(w,open_origin=lineage.inverse_endpoint(rope,r0,report,start+w['start'],'('),
                close_origin=lineage.inverse_endpoint(rope,r0,report,start+w['stop']-1,')'),
                support=lineage.backward(rope,r0,report,start+w['start'],start+w['stop'])) for w in level] for level in result['max_rival_witnesses']]
        predictions.append(pred);b.save(f'prediction_{chunk_id}.json',pred)
    b.save('predictions_before_F1.json',predictions)
    b.log('compare','Both source results saved; compare with exposed saved F1')
    f1=g.sub(full,*partition['frames']['F1']);comparisons=[]
    for pred in predictions:
        b.guard()
        if pred['status']!='derived':comparisons.append(dict(key=pred['key'],status='unresolved'));continue
        result=pred['result'];start=pred['output_start'];word=model_text(g,g.sub(f1,start,start+result['chars']),ceiling=study.CAP)
        require(word==result['word'],'Source-derived word equals saved F1')
        comparisons.append(dict(key=pred['key'],status='verified',saved_F1_span=[start,start+len(word)],word_sha256=hashlib.sha256(word.encode()).hexdigest().upper()))
    b.save('comparisons.json',comparisons)
    return dict(status='completed',cases=2,derived=sum(p['status']=='derived' for p in predictions),
                unresolved=sum(p['status']!='derived' for p in predictions),exposed_retrospective=True,
                new_H_full_passes=0,source_chunks_reconstructed=4,compressed_decoder_independent=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    cfg=json.loads(args.validation.read_text(encoding='utf-8'));require(cfg['status']=='approved','Audit gate')
    for row in cfg['inputs']:require(sha(ROOT/row['path'])==row['sha256'],'Frozen '+row['path'])
    args.output.mkdir(parents=True,exist_ok=False);b=Budget(args.output,cfg);status='stopped-invalid'
    print('B6ea |2 fixed joins |900s/4GiB/128MiB | no resume/fallback; partial files retained',flush=True)
    try:
        result=execute(b,cfg);status=result['status'];b.save('summary.json',result);b.log('completed','Source certificates saved; result/readout review next')
    except Exception as exc:
        status='stopped-resource' if isinstance(exc,(Limit,MemoryError)) else 'stopped-invalid';b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            inputs=cfg['inputs'],validation_sha256=sha(args.validation),invocation=[sys.executable,*sys.argv],
            elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,cumulative_seconds=b.prior+time.monotonic()-b.start,
            rss_peak_bytes=b.peak,workers=1,limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),
            artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in args.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
