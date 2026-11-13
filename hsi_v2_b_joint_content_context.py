"""Run the bounded synthetic B6dx verification after the recorded design audit."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time

import psutil

from v2.predictive_growth import joint_content_context as study
from v2.predictive_growth import joint_content_context_validation as check

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--validation', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    started = time.perf_counter(); process = psutil.Process(); peak = 0
    receipt = json.loads(args.validation.read_text(encoding='utf-8'))
    study.require(receipt['status'] == 'approved-for-synthetic-only', 'Audit gate')
    prior = receipt['charged_prior_seconds']
    def guard():
        nonlocal peak
        peak = max(peak, process.memory_info().rss)
        study.require(prior + time.perf_counter()-started < 900, '900s cumulative ceiling')
        study.require(peak <= 4*1024**3, '4GiB ceiling')
    for item in receipt['inputs']:
        study.require(sha(ROOT/item['path']) == item['sha256'], 'Frozen input: '+item['path'])
    args.output.mkdir(parents=True, exist_ok=False)
    events = []
    def event(phase, message):
        events.append(dict(phase=phase, elapsed_seconds=time.perf_counter()-started, message=message))
        print(f'[{phase}] {message}', flush=True)
    def save(name, data):
        encoded = (json.dumps(data, ensure_ascii=False, indent=2)+'\n').encode('utf-8')
        used = sum(p.stat().st_size for p in args.output.iterdir() if p.is_file())
        study.require(used+len(encoded) < 128*1024**2, '128MiB output ceiling')
        (args.output/name).write_bytes(encoded)
    event('prepare', f'B6dx | one saved vocabulary, zero historical queries | 35 contexts | workers1 | RAM cap4GiB | output {args.output} | restart in a new output directory if interrupted')
    vocabulary = json.loads((ROOT/receipt['vocabulary_path']).read_text(encoding='utf-8'))
    guard()
    result = study.build(vocabulary, guard)
    save('fixtures.json', result)
    event('verify', '35/35 contexts, 70 positive images, 70 negative controls; independent tree oracle')
    verdict = check.validate(vocabulary, result)
    guard(); save('verification.json', verdict)
    event('completed', f'Checks passed | {time.perf_counter()-started:.3f}s | RAM {peak/1024**2:.1f}MiB | workers1 | next: readout validation, no historical count')
    save('events.json', events)
    save('manifest.json', dict(schema='hsi-joint-content-context-run-v1', status='completed',
         completed_at=datetime.datetime.now().astimezone().isoformat(),
         invocation=[sys.executable, '-X', 'utf8', '-B', *sys.argv],
         python_version=sys.version, parameters=vars(args) | {'validation': str(args.validation), 'output': str(args.output)},
         validation_sha256=sha(args.validation), inputs=receipt['inputs'],
         outputs=[dict(path=p.name, sha256=sha(p), bytes=p.stat().st_size)
                  for p in sorted(args.output.iterdir()) if p.is_file()],
         scientific_seconds=time.perf_counter()-started, charged_prior_seconds=prior,
         cumulative_seconds=prior+time.perf_counter()-started, rss_peak_bytes=peak,
         workers=1, historical_queries=0, historical_sources_parsed=0,
         limits=dict(seconds=900, rss_bytes=4*1024**3, output_bytes=128*1024**2),
         resume='not needed; finite deterministic synthetic bank'))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'[error] {type(exc).__name__}: {exc}. Partial files are not a completed result; resolve the error and use a new output directory.', file=sys.stderr)
        raise
