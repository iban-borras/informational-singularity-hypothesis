"""B6ax A: all 37 B24 high-rank occurrences, original coordinates and stage joins."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_reduction_profile as prior
from v2.predictive_growth import rank_provenance as study
from v2.predictive_growth import reduction_profile_scales as scales

ROOT, REPO = prior.ROOT, prior.REPO
BASE = REPO/'results/hsi_v2/rank_provenance'
SOURCE = prior.SOURCE
PACKAGE = REPO/'results/hsi_v2/reduction_profile_compact/readout_20261101/package_index.json'
PACKAGE_SHA = '6073076E69AD2EADBDD8D47EB2E349EA1553BF609F234DB29217255169BC349B'
OLD = REPO/'results/hsi_v2/reduction_profile_compact/B24_exact_collection_20261101'
PREPARATION = ROOT/'docs/HSI_v2_B6ax_New_Rank_Provenance_Preparation_20261101.md'
PARTITION = BASE/'preparation_20261101/stage_partition.json'
PARTITION_SHA = '3E89D88EF1E91CAEA190A2374C3104EA2948240C27E14AA94BD0223A3A792FCE'
PLAN = ROOT/'docs/prereg/HSI_v2_B6ax_New_Rank_Provenance_v0.1.md'
AUTH = ROOT/'msgs/20261101T1206_iban_to-ariadna_b6ax-stage-location-a.md'
VALIDATION = BASE/'validation_20261101.json'
LIMITS = dict(prior.LIMITS)
CODE = list(dict.fromkeys([Path(__file__),Path(study.__file__),Path(scales.__file__),
    REPO/'tests/test_rank_provenance.py',*prior.CODE]))
sha, require = prior.sha, prior.require


def code():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in CODE}


class Budget(prior.Budget):
    def guard(self):
        rss = self.process.memory_info().rss
        self.peak = max(self.peak,rss)
        if time.monotonic()-self.start > LIMITS['seconds'] or rss > LIMITS['rss_bytes']:
            raise prior.Limit('B6ax total time/RSS ceiling; certificate incomplete')
        if time.monotonic()-self.last > 15:
            self.event(self.phase,self.done,True)


class RetainedEngine(prior.study.Engine):
    def __init__(self, rope, root):
        super().__init__(rope,True)
        self.roots = [root]

    def prune(self, root):
        require(root == self.roots[-1], 'Consecutive retained roots')
        following = super().prune(root)
        self.roots.append(following)
        return following


def certify(b, g, expected, stages, target_ranks):
    started = time.monotonic()
    rope = prior.trace.core.Rope(max_nodes=LIMITS['nodes_per_store'],
        max_seconds=LIMITS['seconds'],rss_limit=LIMITS['rss_bytes'])
    native_guard = rope.guard
    def guard():
        b.guard(); native_guard()
    rope.guard = guard
    b.event('Import exact source into Rope / 1 source',0)
    root = prior.trace.core.graph_to_rope(g,rope)
    original = g.summaries[g.root]
    require(all(getattr(rope.nodes[root],k) == getattr(original,k)
                for k in ('chars','bits','ones','delta','low','high','head','head_ones','first','tail','tail_ones','last')),
            'Full Graph/Rope source summary')
    import_seconds = time.monotonic()-started
    e = RetainedEngine(rope,root)
    phase = 'Global P profile / at most 64 passes'
    b.event(phase,0)
    def notify(row,cost):
        b.done = row['rank']
        b.save('passes.jsonl',dict(profile=row,cost=cost),append=True)
        if row['rank'] == 1 or row['rank'] % 8 == 0 or row['L'] == 0:
            b.event(phase,row['rank'])
    profile,costs = prior.study.measure(e,root,LIMITS['max_passes'],guard,notify)
    require(profile == expected and profile['fixed_point_certified'], 'Entire frozen profile and fixed point')
    require(stages[-1]['stop'] == original.chars, 'Partition/source full coverage')
    b.save('profile.json',profile)
    rows = []
    for rank in target_ranks:
        expected_row = profile['ranks'][rank-1]
        phase = f'Rank {rank}: original coordinates / {expected_row["L"]} groups'
        b.event(phase,0)
        leaves = study.leaves(rope,e.roots[rank-1],expected_row['L'],guard)
        require(all(sum(v[k] for v in leaves) == expected_row[k] for k in ('W','Z')), 'Full target W/Z inventory')
        for i,leaf in enumerate(leaves,1):
            guard()
            row = study.locate(rope,e.roots,rank,leaf,guard)
            row['id'] = f'r{rank:02d}_{i:02d}'
            a,c = row['original_start'],row['original_stop']
            row['graph_boundary_check'] = study.graph_boundary_check(g,a,c)
            row['attribution'] = study.classify(a,c,stages)
            rows.append(row)
            b.save('occurrences.jsonl',row,append=True)
            b.done = i
        b.event(phase,len(leaves))
    forest = study.inclusion(rows)
    b.save('inclusion.json',forest)
    b.save('stage_partition.json',stages)
    b.save('cost.json',dict(import_seconds=import_seconds,global_P_seconds=sum(c['seconds'] for c in costs),
        graph_nodes=len(g.nodes),rope_nodes=len(rope.nodes),retained_roots=len(e.roots),
        elapsed_seconds=time.monotonic()-started))
    guard()
    return dict(occurrences=len(rows),by_rank=dict(Counter(r['rank'] for r in rows)),
        by_kind=dict(Counter(r['attribution']['kind'] for r in rows)),
        within_stage_counts=dict(Counter(r['attribution']['intersections'][0]['stage'] for r in rows
                                        if r['attribution']['kind']=='within-stage')),
        distinct_original_intervals=len({(r['original_start'],r['original_stop']) for r in rows}),
        top_level_selected_intervals=sum(v['parent'] is None for v in forest),
        profile_equal=True,original_Graph_boundaries_verified=True,
        independent_full_positional_engine=False,stage_words_replayed=False,
        H_passes_executed=0,global_P_calls=profile['passes_executed'])


def run(b):
    b.event('Prior delivery integrity / 804 files',0)
    package = b.read(PACKAGE,PACKAGE_SHA)
    require(len(package['entries']) == 804, 'Prior delivery cardinality')
    ids = {}
    for i,row in enumerate(package['entries'],1):
        path = ROOT/row['path']
        require(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], 'Prior artifact '+row['path'])
        ids[row['path']] = row['sha256']; b.done = i; b.guard()
    b.event(b.phase,804)
    def saved(path):
        return b.read(path,ids[path.relative_to(ROOT).as_posix()])
    expected = saved(OLD/'B24_Graph_profile.json')
    require(expected == saved(OLD/'B24_Rope_profile.json'), 'Previously verified Graph/Rope profiles')
    partition = b.read(PARTITION,PARTITION_SHA)
    m = b.read(SOURCE/'manifest.json',prior.SOURCE_SHA)
    require(m['status']=='completed','Historical source run complete')
    final = b.read(SOURCE/'baseline_result.json',m['artifacts']['baseline_result.json'])
    require(final['status']=='verified-observables' and
            sha(SOURCE/'baseline_result.json')==partition['final_receipt_sha256'], 'Historical final recipe receipt')
    require(m['artifacts']['baseline_B24.bin']==partition['source_payload_sha256'], 'Partition/payload identity')
    b.event('Decode certified B24 / 1 payload',0)
    raw = b.read(SOURCE/'baseline_B24.bin',partition['source_payload_sha256'],True)
    g = scales.decode(raw,LIMITS['payload_bytes'],b.guard)
    del raw
    result = certify(b,g,expected,partition['rows'],range(28,33))
    require(result['by_rank']=={28:15,29:11,30:7,31:3,32:1} and result['occurrences']==37,
            'Fixed complete tail certificate')
    b.guard()
    result.update(status='completed',elapsed_seconds=time.monotonic()-b.start,
                  sampled_peak_rss_bytes=b.peak,workers=1,external_review=False)
    b.save('verification.json',result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--plan-sha256',required=True);p.add_argument('--validation-sha256',required=True)
    p.add_argument('--execute',action='store_true',required=True)
    a = p.parse_args();folder = a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(),'New bounded run folder')
    require(sha(PLAN)==a.plan_sha256.upper() and sha(VALIDATION)==a.validation_sha256.upper(),'Contract/validation identities')
    v = json.loads(VALIDATION.read_text())
    require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN)
            and v['authority_sha256']==sha(AUTH),'Frozen validated code and authority')
    for path,identity in v['evidence'].items():
        require(sha(ROOT/path)==identity,'Validation evidence identity')
    folder.mkdir(parents=True);b=Budget(folder);status='stopped-invalid'
    print(f'B6ax A | all 37 B24 high-rank occurrences | one worker\nOutput: {folder}\n'
          '900 seconds total | 4 GiB sampled RSS | 8M nodes/store | 128 MiB output\n'
          'No resume or automatic retry. P-only coordinate certificate; no historical H replay.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION,PREPARATION):
            b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=run(b);status=result['status'];b.save('summary.json',result)
    except Exception as error:
        status='stopped-resource' if isinstance(error,(prior.Limit,MemoryError)) or any(
            k in str(error).lower() for k in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase,certificate='incomplete'))
        print(f'{status}: {error}\nSTOP: inspect error.json; partial output is not a complete certificate.',flush=True)
        raise
    finally:
        b.save('manifest.json',dict(schema='b6ax-rank-provenance-v1',status=status,
            created_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,python=sys.version,
            code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'completed | {result["occurrences"]}/37 located | {result["by_kind"]}\n'
          f'Manifest: {folder / "manifest.json"}\nSTOP: readout; no further experiment started.',flush=True)


if __name__ == '__main__':
    main()
