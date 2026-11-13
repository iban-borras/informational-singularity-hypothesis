"""Forensic scalar comparison, not a repaired production block reference."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess


def sha(raw):
    return hashlib.sha256(raw).hexdigest().upper()


def scalar_rows(threshold=None):
    # (observable length, ones, parenthesis pairs) after each pruning depth.
    previous = [(0, 0, 0)]
    rows = []
    for n in range(24):
        frame_chars = previous[0][0]+2*previous[0][2]+4
        extra = int(threshold is not None and frame_chars <= threshold)
        current = []
        for j in range(n+2):
            length, ones, pairs = previous[min(j, n)]
            length += 1+2*(j+1)+extra
            ones += j+1
            for q in range(j, n+1):
                lq, oq, pq = previous[q]
                length += lq+2
                ones += oq+1
                pairs += pq+1
            current.append((length, ones, pairs))
        previous = current
        length, ones, pairs = current[0]
        rows.append(dict(depth=n+1, observable=length, ones=ones,
                         structural=length+2*pairs, decay_frame_chars=frame_chars,
                         fallback_zero=extra))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metadata-report', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output directory')
    repo = Path(__file__).resolve().parent
    revision = subprocess.check_output(['git', 'rev-parse', 'cc8f4dc'], cwd=repo).decode().strip()
    raw = subprocess.check_output(['git', 'show', revision+':level0/generator.py'], cwd=repo)
    tree = ast.parse(raw.decode('utf-8'))
    function = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == 'simulate_phi')
    loop = next(x for x in function.body if isinstance(x, ast.For)
                and isinstance(x.target, ast.Name) and x.target.id == 'iteration')
    index = next(i for i, x in enumerate(loop.body) if isinstance(x, ast.If)
                 and ast.unparse(x.test) == "variant == 'B'")
    following = loop.body[index+1]
    if not isinstance(following, ast.If) or ast.unparse(following.test) != 'state_len > 100000000':
        raise ValueError('Historical control-flow witness no longer matches the declared case')
    if not following.orelse or ast.unparse(following.orelse[0].test) != "variant == 'G'":
        raise ValueError('Expected incorrectly attached variant chain not found')
    threshold = following.test.comparators[0].value
    models = {'current_semantic_reference': scalar_rows(),
              'historical_fallback_candidate': scalar_rows(threshold)}
    # Derive both complete scalar trajectories before reading historical values.
    if args.metadata_report.suffix != '.json' or args.metadata_report.stat().st_size > 8*1024**2:
        raise ValueError('Only a small JSON metadata report is allowed')
    metadata_raw = args.metadata_report.read_bytes()
    metadata = json.loads(metadata_raw)
    observed = {r['iteration']: r['phi_length'] for r in metadata['per_iteration']}
    if metadata['variant'] != 'B' or set(observed) != set(range(1, 25)):
        raise ValueError('Expected B1..24 historical metadata')
    for name, rows in models.items():
        for row in rows:
            row['declared_observable'] = observed[row['depth']]
            row['length_match'] = row['observable'] == observed[row['depth']]
        print(name, sum(r['length_match'] for r in rows), '/24 length matches')
    args.output.mkdir(parents=True)
    (args.output/'historical_generator.py.txt').write_bytes(raw)
    report = dict(scope='historical-code-derived length diagnostic; no profile or byte identity claim',
                  historical_revision=revision, historical_generator_sha256=sha(raw),
                  threshold_from_ast=threshold, telemetry_if_lineno=following.lineno,
                  metadata_path=str(args.metadata_report.resolve()), metadata_sha256=sha(metadata_raw),
                  historical_executable_identity_established=False,
                  snapshot_payload_reads=0, production_reference_changed=False, models=models)
    payload = (json.dumps(report, indent=2, sort_keys=True)+'\n').encode()
    (args.output/'report.json').write_bytes(payload)
    artifacts = {p.name: sha(p.read_bytes()) for p in args.output.iterdir() if p.is_file()}
    (args.output/'manifest.json').write_text(json.dumps(dict(artifacts=artifacts,
        code_sha256=sha(Path(__file__).read_bytes())), indent=2, sort_keys=True)+'\n', encoding='utf-8')
    print('Output:', args.output.resolve())
    print('Manifest SHA-256:', sha((args.output/'manifest.json').read_bytes()))


if __name__ == '__main__':
    main()
