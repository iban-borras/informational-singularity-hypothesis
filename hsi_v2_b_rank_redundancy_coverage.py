"""Posthoc coverage certificate from frozen catalogues and the prior full profile; no P/source read."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import time

import psutil

REPO=Path(__file__).resolve().parent;ROOT=REPO.parent
BASE=REPO/'results/hsi_v2/rank_redundancy'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest().upper()


def main():
    start=time.monotonic();run=BASE/'matched_maxima_20261101';out=BASE/'readout_20261101/coverage'
    out.mkdir(exist_ok=False)
    package=REPO/'results/hsi_v2/profile_intensity/readout_20261101/package_index.json'
    assert sha(package)=='90F870FED7B90240C87DC966D0498C835809BC8EEBC700EE8BFA6DA97A9E01E0'
    ids={r['path']:r for r in read(package)['entries']}
    old=REPO/'results/hsi_v2/profile_intensity/central_1MiB_20261101/reference_Graph_profile.json'
    assert sha(old)==ids[old.relative_to(ROOT).as_posix()]['sha256']
    m=read(run/'manifest.json');planning=run/'planning.json';assert sha(planning)==m['artifacts']['planning.json']
    checked=BASE/'readout_20261101';cm=read(checked/'manifest.json')
    assert cm['status']=='completed' and cm['run_manifest_sha256']==sha(run/'manifest.json')
    for name in ('analysis.json','verification.json'):assert sha(checked/name)==cm['artifacts'][name]
    a=read(checked/'analysis.json');v=read(checked/'verification.json');p=read(planning);profile=read(old)
    assert a['status']=='infeasible' and v['status']=='verified' and v['independent_selection']
    assert p['source_sha256']=='26E05AE460E69135306BF84C34C66CE596454F4EA8104C1452190D64C9C6DAF5'
    assert profile['initial']==a['source_profile']['initial'] and profile['terminal']==a['source_profile']['terminal']
    counts={r['rank']:r['L'] for r in profile['ranks']};rows=[]
    for rank in (2,3,4,5):
        c=p['catalogue'][str(rank)];parents=sorted({r['parent'] for r in c['unique']})
        assert len(parents)==len(c['unique'])==counts[rank+1] and len(c['redundant'])==0
        assert all(r['parent_maximal_children']==1 and r['rank']==rank for r in c['unique'])
        rows.append(dict(target_rank=rank,parent_rank=rank+1,total_parents=counts[rank+1],
            distinct_unique_parents=len(parents),redundant_eligible=0,parent_positions=parents,
            maximum_target_chars=max(r['chars'] for r in c['unique']),size_ceiling=8192,complete_parent_coverage=True))
    inputs=[package,old,planning,run/'manifest.json',checked/'analysis.json',checked/'verification.json',checked/'manifest.json']
    result=dict(status='verified-complete-parent-coverage',posthoc=True,source_scope='same 1 MiB crop; parent ranks3..6 only',
        source_sha256=p['source_sha256'],rows=rows,total_parents=sum(r['total_parents'] for r in rows),
        conclusion='Every finite parent at ranks3..6 has exactly one maximal child; size cutoff cannot explain missing redundant parents in these strata.',
        historical_interventions=0,other_ranks_or_sources_unmeasured=True,external_review=False,
        elapsed_seconds=time.monotonic()-start,sampled_rss_bytes=psutil.Process().memory_info().rss)
    (out/'coverage.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    manifest=dict(schema='b6bd-posthoc-coverage-v1',status='completed',created_utc=datetime.now(timezone.utc).isoformat(),
        code_sha256=sha(Path(__file__)),inputs={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        artifacts={'coverage.json':sha(out/'coverage.json')})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(f'Complete coverage: {result["total_parents"]} parents at ranks3..6. No new source parsing or intervention.\n{out / "coverage.json"}')


if __name__=='__main__':main()
