"""B6ev complete support capacity, with saved historical bindings only."""
import argparse,datetime,json,sys,time
from pathlib import Path
from hsi_v2_b_seam_repair import Budget,ROOT,sha
from v2.predictive_growth import and_capacity_certificate as study
from v2.predictive_growth.historical_bridge_certificate import require


def execute(b,cfg):
    load=lambda p:json.loads((ROOT/p).read_text(encoding='utf8'))
    for source in cfg['sources']:
        folder=Path(source['run']);manifest=load(folder/'manifest.json');package=load(source['package']);ix={e['path']:e for e in package['entries']}
        require(manifest['status']=='completed','Prior completed')
        for name in ['manifest.json',*source['files']]:
            path=(folder/name).as_posix();require(sha(ROOT/path)==ix[path]['sha256'],'Prior package file')
            if name!='manifest.json':require(sha(ROOT/path)==manifest['artifacts'][name]['sha256'],'Prior manifest file')
        receipt=source['receipt'];require(sha(ROOT/receipt)==ix[receipt]['sha256'],'Prior receipt identity')
        rec=load(receipt);require(rec['status']=='passed' and rec['run_manifest_sha256']==sha(ROOT/folder/'manifest.json'),'Prior checker binding')
    a,z,s=[Path(v['run']) for v in cfg['sources']]
    b.log('certify','Full partial-leaf span and complete saved donor screen; ETA below one minute')
    result=study.certify(load(a/'case02.json'),load(a/'schedule.json'),load(a/'frame_binding.json'),load(z/'prefix_certificate.json'),load(z/'response.json'),load(s/'support.json'),b.guard)
    b.save('certificate.json',result)
    return dict(status='completed',required_distinct_bits=result['capacity']['required_distinct_bits'],fixed_weight_min_zeros=result['capacity']['min_required_zeros'],
        compatible_saved_records=result['donor_screen']['compatible_physical_records'],distinct_saved_texts=result['donor_screen']['distinct_texts'],
        saved_max_ones=result['donor_screen']['max_full_ones'],saved_min_prefix_zeros=result['donor_screen']['min_required_prefix_zeros'],
        saved_target_activation=result['donor_screen']['target_activation'],target_AND_only=True,whole_H2_equality_claim=False,new_source_reads=0,new_H_passes=0)


def main():
    p=argparse.ArgumentParser();p.add_argument('--validation',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    cfg=json.loads(a.validation.read_text());require(cfg['status']=='approved','Audit gate')
    for e in cfg['inputs']:
        require(Path(e['path']).suffix.lower()!='.bin','No payload input')
        require(sha(ROOT/e['path'])==e['sha256'] and (ROOT/e['path']).stat().st_size==e['bytes'],'Frozen '+e['path'])
    a.output.mkdir(parents=True,exist_ok=False);b=Budget(a.output,cfg);native=b.guard
    def guard():
        require(datetime.datetime.now(datetime.timezone.utc)<datetime.datetime.fromisoformat(cfg['main_cutoff']),'Stage main cutoff')
        native()
    b.guard=guard;status='stopped-invalid'
    print('B6ev | one fixed AND support | all169 saved donor records |900s/4GiB/128MiB whole-stage |1 worker | no resume/retry; partial files preserved',flush=True)
    try:
        b.guard();result=execute(b,cfg);b.save('summary.json',result);status='completed';b.log('completed',f'Capacity certificate saved in {a.output}; separate checker next')
    except Exception as exc:
        b.save('error.json',dict(status=status,error=str(exc)));raise
    finally:
        b.save('events.json',b.events);b.save('manifest.json',dict(status=status,inputs=cfg['inputs'],validation_sha256=sha(a.validation),invocation=[sys.executable,*sys.argv],elapsed_seconds=time.monotonic()-b.start,charged_prior_seconds=b.prior,rss_peak_bytes=b.peak,workers=1,stage_start=cfg['stage_start'],checkpoint=cfg['checkpoint'],limits=dict(seconds=900,rss_bytes=4<<30,output_bytes=128<<20),artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in a.output.iterdir() if p.is_file()}))


if __name__=='__main__':main()
