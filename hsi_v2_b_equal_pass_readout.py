"""B6ai: compare every common pass prefix of the saved B6ah trajectories."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from v2.predictive_growth.equal_pass import CASES, analyse, require


ROOT = Path(__file__).resolve().parent.parent
PRIOR = ROOT / 'hsi_agents_project/results/hsi_v2/cohort_cut_contrast'
RUN = PRIOR / 'B22_B24_two_cohorts_M512_20261028'
INPUTS = {
    RUN / 'manifest.json': '046A21F62D8186D9D0F905A979658FCABA3B4E39A12D28B699411FC95EF79B34',
    PRIOR / 'readout_20261028/numeric_reconciliation.json': 'BCA45B33B171F3B56E638AEE95E28DF8EFC2AF6D3443F44119B5657430838008',
    PRIOR / 'readout_20261028/package_index.json': '23AD319028D1E8273D257354C2DE03F58A3AE906EAC32224095CA4859AE7BAC2',
}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest().upper()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write('\n')


def load_sources(check=lambda: None):
    for path, digest in INPUTS.items():
        require(sha(path) == digest, 'Input identity: ' + str(path))
        check()
    package = read(PRIOR / 'readout_20261028/package_index.json')
    for entry in package['entries']:
        path = (ROOT / entry['path']).resolve()
        require(path.is_relative_to(ROOT), 'Package path confinement')
        require(path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256'], 'Package artifact: ' + str(path))
        check()
    manifest = read(RUN / 'manifest.json')
    require(manifest['status'] == 'completed', 'Incomplete source run')
    cases = {}
    for name in CASES:
        filename = 'baseline_original_reused.json' if name == 'baseline_original' else name + '_result.json'
        require(sha(RUN / filename) == manifest['artifacts'][filename], 'Case identity: ' + name)
        case = read(RUN / filename)
        if name == 'baseline_original':
            require([r['depth'] for r in case['verification']] == [23, 24], 'Original baseline verification')
        else:
            for kind in ('producer', 'replay'):
                path = RUN / f'{name}_{kind}.jsonl'
                require([json.loads(s) for s in path.read_text().splitlines()] == case['observations'], 'Observable replay')
                path = RUN / f'{name}_{kind}_passes.jsonl'
                require([json.loads(s) for s in path.read_text().splitlines()] ==
                        [dict(depth=o['depth'], **r) for o in case['observations'] for r in o['pass_curve']], 'Pass replay')
        cases[name] = case
    numeric = read(PRIOR / 'readout_20261028/numeric_reconciliation.json')
    require(numeric['scientific_status'] == 'completed-descriptive' and
            numeric['run_manifest_sha256'] == INPUTS[RUN / 'manifest.json'], 'Reconciliation identity')
    return cases, numeric['effects'], len(package['entries'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--plan-sha256', required=True)
    args = parser.parse_args()
    started = time.monotonic()

    def check():
        require(time.monotonic() - started <= 120, '120-second analysis limit')

    output = args.output_dir.resolve()
    require(not output.exists(), 'Preserve existing analysis')
    plan = ROOT / 'docs/prereg/HSI_v2_B6ai_Equal_Pass_Readout_v0.1.md'
    require(sha(plan) == args.plan_sha256.upper(), 'Plan identity')
    print('B6ai | 1/2 source integrity and saved replay | 10 trajectories | 1 worker', flush=True)
    cases, declared, count = load_sources(check)
    print(f'B6ai | 2/2 exact prefix arithmetic | {count} prior package entries intact', flush=True)
    result = analyse(cases, declared)
    check()
    result.update(created_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started,
                  checked_prior_entries=count, worker_count=1,
                  input_identities={str(p.relative_to(ROOT)): h for p, h in INPUTS.items()})
    require(len(json.dumps(result).encode('utf-8')) < 16*1024*1024, '16 MiB output limit')
    output.mkdir(parents=True)
    save(output / 'equal_pass.json', result)
    code = [Path(__file__).resolve(), ROOT / 'hsi_agents_project/v2/predictive_growth/equal_pass.py',
            ROOT / 'hsi_agents_project/tests/test_equal_pass.py']
    save(output / 'manifest.json', dict(schema='b6ai-run-v1', status='completed',
        created_utc=result['created_utc'], plan=dict(path=str(plan.relative_to(ROOT)), sha256=sha(plan)),
        inputs=result['input_identities'], code={str(p.relative_to(ROOT)): sha(p) for p in code},
        artifacts={'equal_pass.json': sha(output / 'equal_pass.json')},
        output_bytes=(output / 'equal_pass.json').stat().st_size, new_H_trajectories=0))
    print(f'Completed | k=1..{result["common_k"]} | {len(result["rows"])} paired-policy rows | '
          f'{result["elapsed_seconds"]:.3f}s | no H executions | {output}', flush=True)


if __name__ == '__main__':
    main()
