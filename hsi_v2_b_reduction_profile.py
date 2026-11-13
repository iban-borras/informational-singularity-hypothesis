"""B6au A: bounded compressed global-reduction profile and B22 cost pilot."""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time

import hsi_v2_b_matched_global_passes as prior
from v2.predictive_growth import reduction_profile as study
from v2.predictive_growth import reduction_profile_oracle as oracle
from v2.predictive_growth.historical_bridge_certificate import Limit

ROOT, REPO = prior.ROOT, prior.REPO
BASE = REPO/'results/hsi_v2/reduction_profile'
SOURCE = REPO/'results/hsi_v2/interiteration_lineages/B22_B24_128MiB_20261028'
SOURCE_SHA = '9CB5501670D312ACCD6BB2B6914832B19EFC2FD796BF56BD5F346B92510A64DE'
PACKAGE = prior.BASE/'readout_final_20261031/package_index.json'
PACKAGE_SHA = '1A5D55E7F6281583ACDC2A642D2BA81AA7D46E020138E1B5BD1174A1A77A65E8'
PLAN = ROOT/'docs/prereg/HSI_v2_B6au_Reduction_Profile_v0.1.md'
AUTH = ROOT/'msgs/20261101T0934_iban_to-ariadna_b6au-profile-engine-a.md'
PREPARATION = ROOT/'docs/HSI_v2_B6au_Reduction_Profile_Preparation_20261101.md'
VALIDATION = BASE/'validation_20261101.json'
LIMITS = dict(seconds=900, rss_bytes=4<<30, nodes_per_store=8000000, max_passes=64,
              payload_bytes=128<<20, output_bytes=128<<20, workers=1, historical_sources=1)
CODE = list(dict.fromkeys([Path(__file__), Path(study.__file__), Path(oracle.__file__),
                           REPO/'tests/test_reduction_profile.py', *prior.CODE]))
sha, require, trace = prior.sha, prior.require, prior.trace


def code():
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in CODE}


class Budget(prior.prior.Budget):
    def guard(self):
        rss = self.process.memory_info().rss
        self.peak = max(self.peak, rss)
        self.case_peak = max(getattr(self, 'case_peak', 0), rss)
        if time.monotonic()-self.start > LIMITS['seconds'] or rss > LIMITS['rss_bytes']:
            raise Limit('B6au total time/RSS ceiling; partial tail remains unresolved')
        if time.monotonic()-self.last > 15:
            self.event(self.phase, self.done, True)


def engine(g, name, b):
    for tag, data in g.nodes:
        require(tag in (0,1,2,3,5) and (tag != 3 or data[1] in (0, data[0])), 'Lossless graph required')
    if name == 'Graph':
        store = trace.SourceGraph(b.guard)
        store.nodes, store.summaries = list(g.nodes), list(g.summaries)
        store.cats = {d:i for i,(tag,d) in enumerate(store.nodes) if tag == 5}
        return trace.Engine(store), g.root
    rope = trace.core.Rope(max_nodes=LIMITS['nodes_per_store'], max_seconds=LIMITS['seconds'], rss_limit=LIMITS['rss_bytes'])
    native_guard = rope.guard
    def guard():
        b.guard(); native_guard()
    rope.guard = guard
    return trace.Engine(rope, True), trace.core.graph_to_rope(g, rope)


def cell(b, label, name, make_graph, expected, expected_summary=None):
    gc.collect()
    b.case_peak = 0
    b.guard()
    start = time.monotonic()
    b.event(label+' '+name+' import', 0)
    g = make_graph()
    encoded_arena_nodes = len(g.nodes)
    e, root = engine(g, name, b)
    del g
    b.guard()
    require(e.counts(root) == expected['initial'], 'Initial source counts')
    if expected_summary:
        require(all(getattr(e.summary(root), k) == v for k, v in expected_summary.items()), 'Complete B22 summary')
    imported_nodes = len(e.store.nodes)
    import_seconds = time.monotonic()-start
    phase = label+' '+name+' global ranks (max 64 calls)'
    b.event(phase, 0)
    def notify(row, cost):
        cost.update(rss_bytes=b.process.memory_info().rss, sampled_case_peak_rss_bytes=b.case_peak)
        b.save(f'{label}_{name}_passes.jsonl', dict(profile=row, cost=cost), append=True)
        if row['rank'] == 1 or row['rank'] % 8 == 0 or row['L'] == 0 or time.monotonic()-b.last > 15:
            b.event(phase, row['rank'])
    profile, costs = study.measure(e, root, LIMITS['max_passes'], b.guard, notify)
    if 'ranks' in expected:
        require(profile['fixed_point_certified'] and study.compact(profile)['ranks'] == expected['ranks']
                and profile['terminal'] == expected['terminal'], 'Scaled structural oracle')
    descriptor = study.compact(profile)
    b.save(f'{label}_{name}_profile.json', profile)
    b.save(f'{label}_{name}_compact.json', descriptor)
    measurement = dict(label=label, engine=name, import_seconds=import_seconds,
        elapsed_seconds=time.monotonic()-start, reduction_seconds=sum(c['seconds'] for c in costs),
        encoded_arena_nodes=encoded_arena_nodes, imported_nodes=imported_nodes,
        final_arena_nodes=len(e.store.nodes), sampled_case_peak_rss_bytes=b.case_peak,
        compact_profile_bytes=(b.folder/f'{label}_{name}_compact.json').stat().st_size,
        per_pass=costs)
    b.save(f'{label}_{name}_cost.json', measurement)
    del e
    gc.collect()
    return profile, measurement


def figure(b, profile, costs):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(2,2, figsize=(11,8))
    rows = profile['ranks']; ranks = [r['rank'] for r in rows]
    axes[0,0].plot(ranks, [r['L'] for r in rows], 'o-', label='Grups L', markersize=3)
    axes[0,0].plot(ranks, [r['W'] for r in rows], '.-', label='Operands W')
    if rows: axes[0,0].set_yscale('log')
    axes[0,0].set_title('Inventari per rang'); axes[0,0].set_ylabel('Nombre d’ocurrències (log)'); axes[0,0].legend()
    for key, label in (('bits','Bits'),('chars','Caràcters')):
        axes[1,0].plot([0]+ranks, [1]+[r['after'][key]/profile['initial'][key] for r in rows], '.-', label=label)
    axes[1,0].set_title('Fracció de massa que roman'); axes[1,0].set_ylabel('Fracció del recompte inicial'); axes[1,0].legend()
    for cost in costs:
        x = [c['rank'] for c in cost['per_pass']]
        axes[0,1].plot(x, [c['seconds'] for c in cost['per_pass']], '.-', label=cost['engine'])
        axes[1,1].plot(x, [c['nodes_after']/1000 for c in cost['per_pass']], '.-', label=cost['engine'])
    axes[0,1].set_title('Cost de cada passada'); axes[0,1].set_ylabel('Segons'); axes[0,1].legend()
    axes[1,1].set_title('Arena acumulada del motor'); axes[1,1].set_ylabel('Milers de nodes assignats'); axes[1,1].legend()
    for ax in axes.flat:
        ax.set_xlabel('Rang / passada global P'); ax.xaxis.set_major_locator(MaxNLocator(integer=True)); ax.grid(alpha=.2)
    fig.suptitle('B6au · B22: perfil de reducció global i cost observat', fontsize=14)
    fig.text(.5,.018,'Perfil descriptiu d’un estat B22. Rang de P ≠ iteració B. No és una predicció independent ni una comparació entre escales.',
             ha='center',fontsize=9)
    fig.tight_layout(rect=(0,.045,1,.95))
    for ext in ('png','svg'): fig.savefig(b.folder/('B22_reduction_profile.'+ext),dpi=160)
    plt.close(fig)


def run(b):
    package = b.read(PACKAGE, PACKAGE_SHA)
    for row in package['entries']:
        path = ROOT/row['path']
        require(path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], 'Prior package '+row['path'])
        b.guard()
    m = b.read(SOURCE/'manifest.json', SOURCE_SHA)
    require(m['status'] == 'completed', 'Completed historical source run')
    def read(name, binary=False): return b.read(SOURCE/name, m['artifacts'][name], binary)
    initial = read('baseline_initial.json')
    inventory = []
    for depth in (22,23,24):
        name = f'baseline_B{depth}.bin'
        summary = initial['initial_summary'] if depth == 22 else read(f'baseline_B{depth}_pending.json')['observation']
        inventory.append(dict(depth=depth,path=str(SOURCE/name),bytes=(SOURCE/name).stat().st_size,
            historical_sha256=m['artifacts'][name], counts={k:summary[k] for k in study.FIELDS},
            profile_measured_in_this_run=depth == 22))
    b.save('source_inventory.json', inventory)
    expected = {c['label']: study.scaled_expected(c, oracle.census(c['unit'])) for c in study.synthetic_cases()}
    b.save('synthetic_expectations.json', expected)
    measurements = []
    for case in study.synthetic_cases():
        first = None
        for name in ('Graph','Rope'):
            result, cost = cell(b,case['label'],name,lambda:study.synthetic_graph(case),expected[case['label']])
            measurements.append(cost)
            if first is None: first = result
            else: require(result == first, 'Synthetic engine replay')
    b.event('B22 source identity and decoding', 0)
    payload = read('baseline_B22.bin', True)
    expected22 = dict(initial={k:initial['initial_summary'][k] for k in study.FIELDS})
    profiles = {}
    for name in ('Graph','Rope'):
        profiles[name], cost = cell(b,'B22',name,lambda:trace.core.graph.decode(payload,LIMITS['payload_bytes']),
                                   expected22,initial['initial_summary'])
        measurements.append(cost)
    require(profiles['Graph'] == profiles['Rope'], 'All historical rank observables replay')
    result = profiles['Graph']; historical_costs = measurements[-2:]
    b.save('measurements.json', measurements)
    verification = dict(status='verified', synthetic_cases=4, structural_oracle_matches=8,
        historical_profiles_compared=2, all_rank_observables_equal=True,
        forward_accounting_passed=all(study.verify(v) for v in profiles.values()),
        historical_structural_census_executed=False, external_review=False)
    b.save('verification.json', verification)
    figure(b,result,historical_costs)
    b.guard()
    return dict(status='completed', viability='complete-within-budget' if result['fixed_point_certified'] else 'censored-pass-limit',
        complete=result['fixed_point_certified'], historical_depth=22, max_passes=64,
        last_reducing_rank=result['last_reducing_rank'], fixed_point_probe_rank=result['fixed_point_probe_rank'],
        initial=result['initial'], terminal=result['terminal'],
        totals={k:sum(r[k] for r in result['ranks']) for k in ('L','W','Z')},
        measured_sources=[22], future_sources_inventory_only=[23,24],
        elapsed_seconds=time.monotonic()-b.start,sampled_peak_rss_bytes=b.peak,
        historical_costs=[{k:v for k,v in c.items() if k!='per_pass'} for c in historical_costs], workers=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--plan-sha256', required=True); p.add_argument('--validation-sha256', required=True)
    p.add_argument('--execute', action='store_true', required=True)
    a = p.parse_args(); folder = a.run_dir.resolve()
    require(folder.is_relative_to(BASE.resolve()) and not folder.exists(), 'New bounded run folder')
    require(sha(PLAN) == a.plan_sha256.upper() and sha(VALIDATION) == a.validation_sha256.upper(), 'Plan/validation identity')
    v = json.loads(VALIDATION.read_text())
    require(v['status']=='passed' and v['code']==code() and v['plan_sha256']==sha(PLAN)
            and v['authority_sha256']==sha(AUTH), 'Validated frozen code')
    for path, identity in v['evidence'].items(): require(sha(ROOT/path)==identity,'Validation evidence')
    folder.mkdir(parents=True); b=Budget(folder); status='stopped-invalid'
    print(f'B6au A | 4 fixed synthetic cases + complete B22 | Graph/Rope | <=64 global calls/case\nOutput: {folder}\n'
          'One worker | 900 seconds total | 4 GiB RAM | 8M nodes/store | 128 MiB outputs.\n'
          'No full source expansion. B23/B24 metadata only. No resume/automatic retry.\n'
          'Each completed rank is saved; an interrupted tail remains unresolved. ETA unavailable: compressed costs vary.',flush=True)
    try:
        for path in (PLAN,AUTH,VALIDATION,PREPARATION): b.inputs[str(path)]=dict(sha256=sha(path),bytes=path.stat().st_size)
        result=run(b);status=result['status'];b.save('summary.json',result)
    except (Limit, RuntimeError, MemoryError) as error:
        status='stopped-resource' if isinstance(error,(Limit,MemoryError)) or any(k in str(error).lower() for k in ('ceiling','budget')) else 'stopped-invalid'
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase,tail='unresolved'))
        print(f'{status}: {error}\nPartial ranks are saved, not a complete result. Inspect error.json; no retry automatic.',flush=True)
        raise
    except Exception as error:
        b.save('error.json',dict(error=type(error).__name__,reason=str(error),phase=b.phase,tail='unresolved'));raise
    finally:
        b.save('manifest.json',dict(schema='b6au-reduction-profile-v1',status=status,created_utc=datetime.now(timezone.utc).isoformat(),
            command=sys.argv,python=sys.version,code=code(),inputs=b.inputs,limits=LIMITS,
            artifacts={p.name:sha(p) for p in folder.iterdir() if p.is_file()}))
    print(f'{status} | {result["viability"]} | manifest: {folder / "manifest.json"}\nSTOP: readout; B23/B24 profiles not started.',flush=True)


if __name__ == '__main__': main()
