"""B6el independent source reader and Hamming-count verification."""
import argparse
from collections import Counter
import datetime
from fractions import Fraction
import gc
import hashlib
import json
from pathlib import Path
import time

import psutil

from .reduction_profile_scales import decode
from .historical_bridge_certificate import model_text

ROOT = Path(__file__).resolve().parents[3]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest().upper()


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def independent_score(words, assignment, neighborhoods):
    rows = []
    for origin, value in enumerate(assignment):
        bits = words[value][1:-1]
        text = neighborhoods[origin]
        for side, offset in [('left', 0), ('right', 172)]:
            selected = [j for j in range(85) if text[offset+j] in ('0', '1')]
            errors = sum(int(bits[j]) ^ int(text[offset+j]) for j in selected)
            rows.append(dict(origin=origin, side=side, positions=selected,
                             matches=len(selected)-errors, edges=len(selected)))
    edges = sum(row['edges'] for row in rows)
    need(edges > 0, 'Nonempty fixed denominator')
    matches = sum(row['matches'] for row in rows)
    ratio = Fraction(matches, edges)
    return dict(assignment=assignment, rows=rows, matches=matches, edges=edges,
                fraction=[ratio.numerator, ratio.denominator],
                physical_matches=matches*2, physical_edges=edges*2)


def verify(config, run):
    started = time.monotonic()
    cfg, manifest = read(config), read(run/'manifest.json')
    process = psutil.Process()
    peak = 0
    deadline = datetime.datetime.fromisoformat(cfg['stage_start']) + datetime.timedelta(seconds=900)

    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        need(peak < 4 << 30, 'Checker 4GiB ceiling')
        need(datetime.datetime.now(datetime.timezone.utc) < deadline, 'Whole-stage deadline')

    need(cfg['status'] == 'approved' and manifest['status'] == 'completed', 'Approved completed run')
    need(manifest['validation_sha256'] == sha(config), 'Frozen configuration')
    need(manifest['inputs'] == cfg['inputs'], 'Manifest input list')
    for identity in cfg['inputs']:
        p = ROOT/identity['path']
        need(p.stat().st_size == identity['bytes'] and sha(p) == identity['sha256'], 'Frozen input '+identity['path'])
    for name, identity in manifest['artifacts'].items():
        p = run/name
        need(p.stat().st_size == identity['bytes'] and sha(p) == identity['sha256'], 'Artifact '+name)
    data = lambda key: read(ROOT/cfg[key])
    package = {row['path']: row['sha256'] for row in data('parent_package')['entries']}
    for key in ('family', 'projection', 'bindings'):
        need(sha(ROOT/cfg[key]) == package[cfg[key]], 'Parent-bound '+key)
    family, projection, bindings = (data(key) for key in ('family', 'projection', 'bindings'))
    words, origins = family['words'], family['closed_origins']
    n = bindings['22']['summary']['chars']
    need(n == 90362617148 == projection['chars'], 'Fixed frontier size')
    need(projection['projection'] == [[0, n], [n+2, 2*n+2]], 'Full direct-copy domain')
    need(projection['baseline_source_sha256'] == bindings['23']['sha256'], 'B23 binding')
    need(family['assignments'] == [[0, 1], [1, 0]] and family['observed'] == [1, 0], 'Exact complete family')
    need(family['source_inventory'] == {'0': 1, '1': 1} and family['physical_inventory'] == {'0': 2, '1': 2}, 'Family inventories')
    need(len(words) == 2 and words[0] != words[1], 'Distinct contents')
    need(all(w.startswith('(') and w.endswith(')') and len(w) == 87 and set(w[1:-1]) <= {'0', '1'} and w.count('1') == 35 for w in words), 'Compatible complete leaves')
    need([row['origin'] for row in origins] == [[84248256771,84248256858], [87862440255,87862440342]], 'Frozen coordinates')
    plans = []
    for i, row in enumerate(origins):
        a, z = row['origin']
        need(85 <= a and z+85 <= n and z-a == 87, 'Interior complete neighborhood')
        need(row['observed'] == family['observed'][i], 'Observed origin binding')
        need([(s['copy'], s['start'], s['stop']) for s in row['sites']] == [(1, a, z), (2, a+n+2, z+n+2)], 'Mandatory joint image coordinates')
        plans.append(dict(origin=i, start=a-85, stop=z+85, leaf_start=a, leaf_stop=z))
    need(plans[0]['stop'] <= plans[1]['start'], 'Intervention disjointness')
    selection = read(run/'selection_before_payload.json')
    need(selection == dict(width=85, plan=plans, conditioning='all external flank symbols fixed', primary='pooled character-aligned bit equality', copy_edges='deduplicated to frontier origin/side/j'), 'Complete fixed selection')
    windows = []
    for depth in (22, 23):
        guard()
        source = bindings[str(depth)]
        path = ROOT/source['path']
        need(path.stat().st_size == source['bytes'] and sha(path) == source['sha256'], 'Source identity')
        graph = decode(path.read_bytes(), 128 << 20, guard)
        summary = graph.summaries[graph.root]
        need(all(getattr(summary, k) == source['summary'][k] for k in ('chars', 'bits', 'ones')), 'Independent source counts')
        for copy in ([0] if depth == 22 else [1, 2]):
            offset = n+2 if copy == 2 else 0
            for i, (a, z) in enumerate(row['origin'] for row in origins):
                left, right = a-85+offset, z+85+offset
                need(offset <= left < right <= offset+n, 'Mapped neighborhood containment')
                text = model_text(graph, graph.sub(graph.root, left, right), ceiling=257)
                need(len(text) == 257 and text[85:172] == words[family['observed'][i]], 'Observed content in source')
                windows.append(dict(depth=depth, copy=copy, origin=i, start=left, stop=right, text=text))
        del graph
        gc.collect()
        guard()
        print(f'[B6el independent check] B{depth} | {len(windows)}/6 neighborhoods | RAM peak {peak/2**20:.1f}MiB', flush=True)
    need(windows == read(run/'windows.json'), 'All independently reconstructed literal windows')
    base = [row['text'] for row in windows[:2]]
    need(all(row['text'] == base[row['origin']] for row in windows), 'Copy transport of core and flanks')
    scores = [independent_score(words, a, base) for a in [[0, 1], [1, 0]]]
    need(scores == read(run/'scores.json'), 'Independent XOR/Hamming score reconstruction')
    for assignment in family['assignments']:
        need(Counter(assignment) == Counter({0:1, 1:1}), 'Exact frontier/copy inventory under each assignment')
    summary = dict(status='completed', assignments=2, origins=2, source_neighborhoods=6, queried_characters=1542,
                   observed=[1, 0], primary_sensitive=scores[0]['fraction'] != scores[1]['fraction'],
                   fractions=[s['fraction'] for s in scores], new_H_P_passes=0, projection_only=True,
                   fixed_external_flanks=True, statistical_inference=False)
    need(summary == read(run/'summary.json'), 'Full summary reconstruction')
    guard()
    return dict(status='verified', checker_sha256=sha(Path(__file__)), run_manifest_sha256=sha(run/'manifest.json'),
                exact_scores=scores, source_neighborhoods_rechecked=6, queried_characters=1542,
                source_reader='reduction_profile_scales.decode + historical_bridge_certificate.model_text',
                scoring='binary XOR mismatch count subtracted from eligible positions',
                elapsed_seconds=time.monotonic()-started, rss_peak_bytes=peak,
                scope='Internal separate implementation; no external validation or unseen-data claim')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--validation', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.validation, args.run)
    with args.output.open('x', encoding='utf8') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print('B6el separate reconstruction verified', flush=True)
