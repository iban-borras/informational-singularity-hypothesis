"""B6fm bounded retrospective constraint ablation; compute and document clocks separate."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import psutil

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


class Budget:
    def __init__(self, base, phase, checkpoint, validation_hash):
        self.base = base; self.phase = phase; self.start = time.monotonic()
        expected = {'fixtures': [], 'produce': ['fixtures'], 'check': ['fixtures', 'produce']}[phase]
        receipts = []
        for previous in expected:
            receipt = json.loads((base/previous/'receipt.json').read_text())
            assert receipt['validation_sha256'] == validation_hash and receipt['status'] == 'completed'
            assert receipt['phase'] == previous and 0 <= receipt['elapsed_seconds'] < 900
            assert sha(base/previous/'manifest.json') == receipt['manifest_sha256']
            manifest = json.loads((base/previous/'manifest.json').read_text())
            assert manifest['validation_sha256'] == validation_hash and manifest['status'] == 'completed'
            for name, entry in manifest['artifacts'].items():
                assert sha(base/previous/name) == entry['sha256']
            receipts.append(receipt)
        self.folder = base / phase
        self.folder.mkdir(parents=True, exist_ok=False)
        self.prior = sum(r['elapsed_seconds'] for r in receipts)
        self.checkpoint = datetime.datetime.fromisoformat(checkpoint)
        self.process = psutil.Process(); self.peak = 0; self.last = 0; self.events = []

    def guard(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        if self.prior + time.monotonic()-self.start >= 900:
            raise RuntimeError('Computation cap reached; partial results retained, consult Iban')
        if self.peak > 4 << 30:
            raise RuntimeError('Memory cap reached')
        if datetime.datetime.now().astimezone() >= self.checkpoint:
            raise RuntimeError('Two-hour human checkpoint reached')
        if time.monotonic()-self.last > 15:
            self.log('working; ETA unavailable: constraint enumeration costs vary')

    def log(self, message):
        self.last = time.monotonic()
        e = dict(message=message, elapsed_seconds=self.last-self.start)
        self.events.append(e)
        print(f"[{self.phase}] {message} | {e['elapsed_seconds']:.2f}s | RAM {self.process.memory_info().rss/2**20:.1f}MiB | workers1", flush=True)

    def save(self, name, value, closure=False):
        raw = (json.dumps(value, indent=2, ensure_ascii=False)+'\n').encode()
        cap = (128 if closure else 127) << 20
        if sum(p.stat().st_size for p in self.base.rglob('*') if p.is_file())+len(raw) > cap:
            raise RuntimeError('Output cap reached; 1MiB retained for closure')
        with (self.folder/name).open('xb') as f:
            f.write(raw)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--validation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--phase', choices=['fixtures', 'produce', 'check'], required=True)
    a = p.parse_args(); cfg = json.loads(a.validation.read_text(encoding='utf-8'))
    assert cfg['status'] == 'approved'
    b = Budget(a.output, a.phase, cfg['checkpoint'], sha(a.validation)); status = 'stopped-invalid'
    print('B6fm | six saved geometry cases |900s cumulative computation/4GiB/128MiB | no resume or automatic retry', flush=True)
    try:
        b.guard()
        for e in cfg['inputs']:
            assert sha(ROOT/e['path']) == e['sha256'], 'Frozen input mismatch: '+e['path']
        from v2.predictive_growth import constraint_sufficiency as study
        from v2.predictive_growth import constraint_sufficiency_check as checker
        from v2.predictive_growth.post_h_ladder_check import verify_propagation
        if a.phase == 'fixtures':
            b.log('synthetic soundness and rejection tests')
            b.save('fixtures.json', checker.fixture_checks(study, b.guard))
        else:
            fixture = json.loads((a.output/'fixtures/receipt.json').read_text())
            assert fixture['status'] == 'completed'
            bank = ROOT/cfg['bank']; manifest = json.loads((bank/'manifest.json').read_text())
            assert manifest['status'] == 'completed'
            for name, e in manifest['artifacts'].items():
                assert sha(bank/name) == e['sha256']
            if a.phase == 'check':
                production = json.loads((a.output/'produce/receipt.json').read_text())
                assert production['status'] == 'completed'
                pm = json.loads((a.output/'produce/manifest.json').read_text())
                for name, e in pm['artifacts'].items():
                    assert sha(a.output/'produce'/name) == e['sha256']
            summary = []
            for index, name in enumerate(cfg['cases']):
                b.guard(); b.log(f'{index+1}/6 {name}; vocabulary / copies / total ones / full inventory')
                cert = json.loads((bank/(name+'_prepared.json')).read_text())['certificate']
                old = json.loads((bank/(name+'_proof.json')).read_text())['proof']
                assert old['status'] == 'singleton'
                verify_propagation(cert, old, b.guard)
                if a.phase == 'produce':
                    result = study.analyse(cert, b.guard)
                    b.save(name+'.json', result)
                else:
                    result = json.loads((a.output/'produce'/(name+'.json')).read_text())
                    b.save(name+'_check.json', checker.verify(cert, result, b.guard))
                summary.append(dict(case=name, chars=len(cert['source']), V_words=result['V_words'],
                                    VM_words=result['VM_words'], VKM_words=1,
                                    tiers=[dict(model=m['proof']['model'], **m['outcome'],
                                                actions=len(m['proof']['actions'])) for m in result['models']]))
            if a.phase == 'check':
                assert summary == json.loads((a.output/'produce/summary.json').read_text())
            b.save('summary.json', summary)
        b.guard(); status = 'completed'; b.log('completed; artifacts saved')
    except Exception as exc:
        b.save('error.json', dict(error=str(exc)[:2000], type=type(exc).__name__), closure=True)
        raise
    finally:
        b.save('events.json', b.events, closure=True)
        b.save('manifest.json', dict(status=status, validation_sha256=sha(a.validation), inputs=cfg['inputs'],
                                    invocation=[sys.executable, *sys.argv],
                                    artifacts={q.name:dict(bytes=q.stat().st_size, sha256=sha(q))
                                               for q in b.folder.iterdir() if q.is_file()}), closure=True)
        b.save('receipt.json', dict(status=status, phase=a.phase, elapsed_seconds=time.monotonic()-b.start,
                                   prior_computation_seconds=b.prior, peak_RSS_bytes=b.peak,
                                   validation_sha256=sha(a.validation), manifest_sha256=sha(b.folder/'manifest.json'),
                                   created_at=datetime.datetime.now().astimezone().isoformat(),
                                   documentation_time_charged=False), closure=True)


if __name__ == '__main__':
    main()
