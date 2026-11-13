"""Small shared I/O and resource supervision; no scientific calculations."""
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import psutil


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest().upper()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest().upper()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name+'.'+uuid.uuid4().hex+'.partial')
    with temp.open('xb') as out:
        out.write(value if isinstance(value, bytes) else canonical(value))
        out.flush()
        os.fsync(out.fileno())
    replace(temp, path)


def replace(source, target):
    for attempt in range(8):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.01*2**attempt)


@contextmanager
def lock(run):
    path = Path(run).with_name(Path(run).name+'.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as f:
        if f.tell() == 0:
            f.write(b'0')
            f.flush()
        f.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            f.seek(0)
            if os.name == 'nt':
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)


class Budget:
    def __init__(self, run, previous=0, seconds=600, rss_limit=512*2**20):
        self.run, self.previous = Path(run), previous
        self.started, self.last = time.monotonic(), 0
        self.seconds, self.rss_limit, self.peak = seconds, rss_limit, 0

    @property
    def elapsed(self):
        return self.previous+time.monotonic()-self.started

    def sample(self):
        parent = psutil.Process()
        rss = parent.memory_info().rss
        for child in parent.children(recursive=True):
            try:
                rss += child.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        self.peak = max(self.peak, rss)
        if rss > self.rss_limit or self.elapsed > self.seconds:
            raise RuntimeError('Resource ceiling reached; keep checkpoints; do not expand the budget silently')
        return rss

    def show(self, phase, done, total, active, phase_start, force=False):
        rss = self.sample()
        now = time.monotonic()
        if not force and now-self.last < 10:
            return
        self.last = now
        seconds = now-phase_start
        eta = 0 if done == total else seconds*(total-done)/done if done else None
        eta_text = f'{eta:.1f}s' if eta is not None else 'unavailable: first completed job pending'
        event = dict(phase=phase, completed=done, total=total, workers=active,
                     phase_seconds=seconds, elapsed_seconds=self.elapsed, eta_seconds=eta,
                     rss_bytes=rss, peak_rss_bytes=self.peak)
        print(f'[{phase}] {done}/{total} jobs | {self.elapsed:.1f}s total | '
              f'ETA {eta_text} | RAM {rss/2**20:.0f} MiB (peak {self.peak/2**20:.0f}) | workers {active}', flush=True)
        with (self.run/'events.jsonl').open('ab') as f:
            f.write(canonical(event))
        atomic(self.run/'progress.json', event)


def schedule(function, tasks, workers, budget, phase):
    start, done = time.monotonic(), 0
    results, iterator = [], iter(tasks)
    budget.show(phase, 0, len(tasks), 0, start, True)
    pool = ProcessPoolExecutor(max_workers=workers)
    pending = {}

    def submit():
        task = next(iterator, None)
        if task is not None:
            pending[pool.submit(function, task)] = task

    try:
        for _ in range(workers):
            submit()
        while pending:
            ready, _ = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
            budget.sample()
            for future in ready:
                pending.pop(future)
                results.append(future.result())
                done += 1
                submit()
            budget.show(phase, done, len(tasks), len(pending), start, not pending)
    except BaseException:
        for future in pending:
            future.cancel()
        # Only this runner's worker processes are owned here, never other runs.
        for child in psutil.Process().children(recursive=True):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
        pool.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)
    return results


def check_manifest(run):
    run = Path(run).resolve()
    data = read(run/'manifest.json')
    actual = {p.relative_to(run).as_posix() for p in run.rglob('*') if p.is_file() and p != run/'manifest.json'}
    if actual != set(data['artifacts']):
        raise ValueError('Run inventory changed')
    for name, expected in data['artifacts'].items():
        path = (run/name).resolve()
        if run not in path.parents or sha(path) != expected:
            raise ValueError(f'Artifact integrity mismatch: {name}')
    return data
