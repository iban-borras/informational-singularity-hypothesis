"""B6aw: exact Graph collection, saved B23 regression, then B24 Graph/Rope."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_reduction_profile_scales as previous
from v2.predictive_growth import reduction_profile_compact as study

prior = previous.prior
ROOT, REPO = previous.ROOT, previous.REPO
BASE = REPO/'results/hsi_v2/reduction_profile_compact'
OLD = previous.BASE/'B23_B24_inherited_20261101'
PACKAGE = previous.BASE/'readout_20261101/package_index.json'
PACKAGE_SHA = 'B7F8F0AEF60C2D8C48E2A75E9911B53D15EF20D9DDEF4914385356DEB085E396'
PLAN = ROOT/'docs/prereg/HSI_v2_B6aw_Reduction_Profile_Compact_v0.1.md'
AUTH = ROOT/'msgs/20261101T1020_iban_to-ariadna_b6aw-exact-collection-go.md'
VALIDATION = BASE/'validation_20261101.json'
LIMITS = dict(prior.LIMITS, historical_sources=2)
CODE = list(dict.fromkeys([Path(__file__), Path(study.__file__), REPO/'tests/test_reduction_profile_compact.py', *previous.CODE]))
sha, require = previous.sha, previous.require


def code():return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


def cell(b, label, make_graph, expected, first_row=None):
    gc.collect(); b.case_peak = 0; b.guard()
    start = time.monotonic(); b.event(label+' Graph import', 0)
    g = make_graph(); imported = len(g.nodes)
    def raw_notify(record):
        if first_row is not None and record['profile']['rank'] == 1:
            require(record['profile'] == first_row, 'Previously saved B24 first rank matches before collection')
        b.save(label+'_Graph_raw_passes.jsonl', record, append=True)
    def receipt(record):
        b.save(label+'_Graph_collections.jsonl', record, append=True)
    e = study.CompactEngine(g, b.guard, raw_notify, receipt)
    root = g.root; del g
    require(e.counts(root) == expected['initial'], 'Initial source counts')
    imported_seconds = time.monotonic()-start
    phase = label+' Graph global ranks + exact collection (max 64 calls)'
    b.event(phase, 0)
    def notify(row, cost):
        cost['net_nodes_change'] = cost.pop('new_nodes')
        cost.update(e.last)
        cost.update(rss_bytes=b.process.memory_info().rss, sampled_case_peak_rss_bytes=b.case_peak)
        b.save(label+'_Graph_passes.jsonl', dict(profile=row, cost=cost), append=True)
        if row['rank'] == 1 or row['rank'] % 8 == 0 or row['L'] == 0 or time.monotonic()-b.last > 15:
            b.event(phase, row['rank'])
    p, costs = prior.study.measure(e, root, LIMITS['max_passes'], b.guard, notify)
    if 'ranks' in expected:
        require(p == expected, 'Exact saved complete-profile regression')
    b.save(label+'_Graph_profile.json', p); b.save(label+'_Graph_compact.json', prior.study.compact(p))
    cost = dict(label=label, engine='Graph-collected', import_seconds=imported_seconds,
        elapsed_seconds=time.monotonic()-start, pass_and_collection_seconds=sum(c['seconds'] for c in costs),
        raw_prune_seconds=sum(c['raw_prune_seconds'] for c in costs),
        collection_seconds=sum(c['collection']['seconds'] for c in costs if c['collection']),
        imported_nodes=imported, final_arena_nodes=len(e.store.nodes),
        allocated_nodes=sum(c['allocated_nodes'] for c in costs),
        largest_arena_nodes=max([imported]+[c['nodes_before']+c['allocated_nodes'] for c in costs]),
        sampled_case_peak_rss_bytes=b.case_peak,
        compact_profile_bytes=(b.folder/(label+'_Graph_compact.json')).stat().st_size, per_pass=costs)
    b.save(label+'_Graph_cost.json', cost)
    del e; gc.collect()
    return p, cost


def run(b, verified):
    package = b.read(PACKAGE, PACKAGE_SHA)
    ids = {e['path']:e['sha256'] for e in package['entries']}
    for row in package['entries']:
        f=ROOT/row['path'];require(f.stat().st_size==row['bytes'] and sha(f)==row['sha256'], 'Prior package '+row['path']);b.guard()
    def indexed(f):return b.read(f, ids[f.relative_to(ROOT).as_posix()])
    for d, folder in ((22,prior.BASE/'B22_global_cost_20261101'),(23,OLD)):
        p=indexed(folder/f'B{d}_Graph_profile.json');q=indexed(folder/f'B{d}_Rope_profile.json')
        require(p==q and p['fixed_point_certified'], 'Complete saved reference');prior.study.verify(p);verified[d]=p
    m=b.read(previous.SOURCE/'manifest.json',prior.SOURCE_SHA)
    require(m['status']=='completed', 'Historical manifest status')
    def source(name,binary=False):return b.read(previous.SOURCE/name,m['artifacts'][name],binary)
    final=source('baseline_result.json');require(final['status']=='verified-observables','Final historical validation')
    observations={x['depth']:x for x in final['observations']}
    raw23=source('baseline_B23.bin',True)
    def load(raw,depth):
        g=previous.study.decode(raw,LIMITS['payload_bytes'],b.guard)
        require(all(getattr(g.summaries[g.root],k)==observations[depth][k] for k in ('chars','bits','ones','delta','low')), 'Full source summary')
        return g
    for depth in (23,24):
        require(source(f'baseline_B{depth}_pending.json')['observation']==observations[depth] and
            source(f'baseline_B{depth}_binding.json') in final['verification'], 'Pending-to-final binding')
    _, regression=cell(b,'B23_regression',lambda:load(raw23,23),verified[23])
    b.save('B23_regression_verified.json',dict(status='verified',all_ranks_equal=True,reference_sha256=sha(OLD/'B23_Graph_profile.json')))
    raw24=source('baseline_B24.bin',True)
    first=[json.loads(line) for line in (OLD/'B24_Graph_passes.jsonl').read_text().splitlines()][0]['profile']
    indexed(OLD/'B24_copy_certificate.json')
    # This log is also frozen in the package; bind it as an explicit input.
    log=OLD/'B24_Graph_passes.jsonl';b.read(log,ids[log.relative_to(ROOT).as_posix()],True)
    def make24():
        g=load(raw24,24)
        cert=previous.study.certify_copies(g,raw23,verified[23]['initial']['chars'],LIMITS['payload_bytes'],b.guard)
        b.save('B24_copy_certificate.json',dict(depth=24,source_sha256=previous.study.digest(raw24),**cert))
        return g
    expected=dict(initial={k:observations[24][k] for k in prior.study.FIELDS})
    graph,gcost=cell(b,'B24',make24,expected,first)
    require(graph['fixed_point_certified'],'B24 Graph tail unresolved at pass limit')
    rope,rcost=prior.cell(b,'B24','Rope',lambda:load(raw24,24),expected)
    require(rope['fixed_point_certified'] and graph==rope,'Complete B24 Graph/Rope agreement')
    verified[24]=graph
    comparison=previous.study.compare(verified)
    b.save('comparison.json',comparison);b.save('measurements.json',[regression,gcost,rcost])
    b.save('verification.json',dict(status='verified',B23_complete_regression=True,B24_first_rank_prior_binding=True,
        B24_all_Graph_Rope_observables_equal=True,exact_collection='reachable-DAG-isomorphism-with-empty-sentinel',external_review=False))
    # Same plotting function and scale comparison; title remains the B6av comparison family.
    previous.figure(b.folder,verified,comparison);b.guard()
    return dict(status='completed',verified_depths=sorted(verified),rank_counts={str(d):p['last_reducing_rank'] for d,p in verified.items()},
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,workers=1)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true',required=True);a=p.parse_args()
    folder=a.run_dir.resolve();require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded output')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Plan/validation identity')
    v=json.loads(VALIDATION.read_text());require(v['status']=='passed' and v['code']==code() and
        v['plan_sha256']==sha(PLAN) and v['authority_sha256']==sha(AUTH),'Validated frozen code')
    for f,h in v['evidence'].items():require(sha(ROOT/f)==h,'Validation evidence')
    folder.mkdir(parents=True);b=prior.Budget(folder);verified={};failure=None;status='stopped-invalid'
    print(f'B6aw | exact collection | B23 saved-profile regression then B24 Graph/Rope\nOutput: {folder}\n'
        'Limits unchanged: 900 seconds TOTAL, 4 GiB RSS, 8M nodes/store, 64 calls/case, 128 MiB payload/output, 1 worker.\n'
        'Raw ranks and collection certificates persist; interrupted tails unresolved. No automatic retry/resume.\n'
        'ETA unavailable: compressed pass and collection costs vary.',flush=True)
    try:
        for f in (PLAN,AUTH,VALIDATION):b.inputs[str(f)]=dict(sha256=sha(f),bytes=f.stat().st_size)
        result=run(b,verified);require(code()==v['code'],'Code unchanged during execution')
        status=result['status'];b.save('summary.json',result)
    except Exception as error:
        failure=dict(error=type(error).__name__,reason=str(error),phase=b.phase,tail='unresolved')
        resource=isinstance(error,(prior.Limit,MemoryError)) or any(x in str(error).lower() for x in ('ceiling','budget','pass limit'))
        status='stopped-resource' if resource else 'stopped-invalid'
        b.save('error.json',failure);b.save('summary.json',dict(status=status,verified_depths=sorted(verified),failure=failure,
            elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak))
    finally:
        b.save('manifest.json',dict(schema='b6aw-exact-collection-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={f.name:sha(f) for f in folder.iterdir() if f.is_file()}))
    print(f'{status} | verified depths: {sorted(verified)}'+(f' | {failure["reason"]}' if failure else '')+
        f'\nManifest: {folder / "manifest.json"}\nSTOP: readout only; no retry or next experiment.',flush=True)
    if failure:sys.exit(1)


if __name__=='__main__':main()
