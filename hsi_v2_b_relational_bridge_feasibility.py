"""Reproduce the bounded B6w domain check and receive three existing certificates."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil

from v2.predictive_growth.relational_bridge_feasibility import GEOMETRY, diagnose, require

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
OUTPUTS = ROOT/'results/hsi_v2/relational_bridge_feasibility'
PLAN = 'docs/prereg/HSI_v2_B6w_Historical_Relational_Feasibility_v0.1.md'
AUTH = 'msgs/20261027T1727_iban_to-ariadna_b6w-historical-feasibility-go.md'
PACKAGE = 'hsi_agents_project/results/hsi_v2/relational_state/readout_20261027/package_index.json'
PINNED = {
    PACKAGE: 'B6C455329F1BAC62CB9184543D97678B47CEB5D73F10D6E33AD11B46421E844C',
    'docs/HSI_v2_B6v_Review_Closure_20261027.md': 'F09023612B779DFC58F030755940A32CEDD6965B7055076E3A00AAEAD2CC9D27',
    'docs/HSI_v2_Review_B6v_Relational_State.md': '736D89997B9F6E17713B5CA6D9FD9C2023104086E00FD66D331C7C9AE512CF9B',
    'hsi_agents_project/results/hsi_v2/historical_bridge/global_h_20261026/direct.json':
        'FF5D29BD96FE59B183F8EB161452E7BB21EAA9715ADD901A122008E967848BC4',
    'hsi_agents_project/results/hsi_v2/historical_bridge/copy_reactivation_20261026/direct.json':
        'B8EF348854284344A8A64C4240E4505E1D3C12C66234D561C9E29786A35AE3F0',
    'hsi_agents_project/results/hsi_v2/historical_bridge/historical_completion_20261027/direct.json':
        '7D0BF892DD216353C46EA02F67AE369A4086AE33ED84508CA118DDFA1378A217',
}
CODE = ('hsi_v2_b_relational_bridge_feasibility.py',
        'v2/predictive_growth/relational_bridge_feasibility.py')


def sha(data):
    return hashlib.sha256(data).hexdigest().upper()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--validation-sha256', required=True)
    parser.add_argument('--execute', action='store_true', required=True)
    args = parser.parse_args()
    folder = args.run_dir.resolve()
    require(folder.is_relative_to(OUTPUTS.resolve()) and folder != OUTPUTS.resolve(), 'output location')
    require(not folder.exists(), 'output already exists; choose a new run directory')
    start, read_bytes, peak_rss = time.monotonic(), 0, 0
    process = psutil.Process()
    inputs = {}

    def guard():
        nonlocal peak_rss
        peak_rss = max(peak_rss, process.memory_info().rss)
        require(time.monotonic()-start <= 60, '60-second limit')
        require(peak_rss <= 256 << 20, '256-MiB RSS limit')

    def read(path, expected=None):
        nonlocal read_bytes
        guard()
        p = (WORKSPACE/path).resolve()
        require(p.is_relative_to(WORKSPACE.resolve()), 'input outside workspace')
        require(p.stat().st_size <= 16 << 20, 'input byte limit')
        data = p.read_bytes()
        read_bytes += len(data)
        require(read_bytes <= 128 << 20, 'cumulative read limit')
        digest = sha(data)
        require(expected is None or digest == expected, 'identity mismatch: '+path)
        inputs[path] = dict(sha256=digest, bytes=len(data))
        return data

    print('[1/3] Binding unchanged B6v and existing certificates; one process', flush=True)
    read(PLAN, args.plan_sha256)
    validation_path = (OUTPUTS/'b6w_validation_20261027.json').relative_to(WORKSPACE).as_posix()
    validation = json.loads(read(validation_path, args.validation_sha256))
    require(validation['status'] == 'passed', 'internal validation missing')
    read(AUTH, validation['authorization_sha256'])
    for path in CODE:
        read('hsi_agents_project/'+path, validation['code'][path])
    read('hsi_agents_project/'+validation['junit'], validation['junit_sha256'])
    saved = {path: read(path, digest) for path, digest in PINNED.items()}
    package = json.loads(saved[PACKAGE])
    require(len(package['artifacts']) == 40, 'B6v package count')
    for path, identity in package['artifacts'].items():
        data = read(path, identity['sha256'])
        require(len(data) == identity['bytes'], 'package size: '+path)
    folder.mkdir(parents=True, exist_ok=False)

    def write(name, value):
        data = (json.dumps(value, indent=2, ensure_ascii=False)+'\n').encode('utf-8')
        require(len(data) <= 4 << 20, 'output byte limit')
        with (folder/name).open('xb') as stream:
            stream.write(data)
        return dict(sha256=sha(data), bytes=len(data))

    try:
        print('[2/3] Fixed domain controls: 7 literal words, 1 four-member class, 3 passes', flush=True)
        result = diagnose(guard)
        receipts = []
        for path, data in saved.items():
            if not path.endswith('/direct.json'):
                continue
            certificate = json.loads(data)
            c = certificate.get('coverage', certificate)
            require(c['geometry'] == list(GEOMETRY), 'historical geometry')
            require(c['whole_output_equal'] and c['leaf_and'] == 0, 'reused erasure result')
            a, b = c['core_chars']
            chunks = c['affected_chunks']
            require(len(chunks) == 1, 'one affected chunk in reused controls')
            require(all(t['start'] <= a < b <= t['stop'] and
                        t['stop']-t['start'] == GEOMETRY[1] for t in chunks), 'complete-leaf receipt')
            receipts.append(dict(path=path, evidence='reused-certificate-not-source-reverification',
                                 input_chars=c['input_chars'], core_chars=[a, b],
                                 affected_chunks=chunks, leaf_and=0,
                                 full_read_blocks=sum(t['full_read'] for t in c['blocks'])))
        result['reused_direct_certificates'] = receipts
        print('[3/3] Rechecking input identities and writing diagnostic/manifest', flush=True)
        for path, identity in list(inputs.items()):
            read(path, identity['sha256'])
        guard()
        artifacts = {'diagnostic.json': write('diagnostic.json', result)}
        manifest = dict(schema='b6w-feasibility-manifest-v1', status='completed-domain-gate',
                        gate=result['gate'], historical_utility='not-evaluated',
                        created_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                        python=sys.version, psutil_version=psutil.__version__, inputs=inputs,
                        artifacts=artifacts, elapsed_seconds=time.monotonic()-start,
                        sampled_peak_rss_bytes=peak_rss, cumulative_read_bytes=read_bytes,
                        workers=1, new_historical_targets=0, B23_payload_reads=0, sqlite_reads=0)
        write('manifest.json', manifest)
        print(f"[completed] 21 literal horizons + 3 class horizons; 3 reused certificates; "
              f"{manifest['elapsed_seconds']:.3f} s; sampled peak {peak_rss/(1<<20):.1f} MiB; workers 1\n"
              'STOP: unchanged B6v cannot exercise historical cuts. Historical utility NOT evaluated.\n'
              f'Report: {folder / "diagnostic.json"}', flush=True)
    except Exception as exc:
        write('failure.json', dict(status='failed', error=repr(exc), elapsed_seconds=time.monotonic()-start))
        raise


if __name__ == '__main__':
    main()
