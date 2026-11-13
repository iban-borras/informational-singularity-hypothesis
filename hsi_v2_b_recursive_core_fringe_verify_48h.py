"""Authorized 48-hour continuation of unchanged B6m Patch 1 proofs."""
from collections import Counter
from pathlib import Path
import sys
import time

import hsi_v2_b_recursive_core_fringe_verify_patch1 as verifier
from v2.predictive_growth.runtime import atomic, sha


AUTH = Path(__file__).resolve().parents[1]/'msgs/20261025T0936_iban_to-ariadna_b6m-48h-go.md'
BaseProgress = verifier.Progress


class Progress(BaseProgress):
    def __init__(self, folder):
        super().__init__(folder)
        # Keep previous active time and all original memory/disk guards.
        self.clock.seconds = 48*3600
        self.samples, self.next_sample = Counter(), 0.
        self.last_sample = None
        record = dict(schema='b6m-operational-budget-extension-v1',
            authorization_sha256=sha(AUTH), launcher_sha256=sha(Path(__file__)),
            verifier_code=verifier.code(), cumulative_active_seconds=48*3600,
            previous_active_seconds=self.clock.previous,
            scientific_proof_rules_changed=False)
        atomic(folder/'runtime/extension_48h.json', record)

    def guard(self):
        super().guard()
        now = time.monotonic()
        if now < self.next_sample:
            return
        self.next_sample = now+1
        frame, stack = sys._getframe(1), []
        while frame:
            stack.append(f'{Path(frame.f_code.co_filename).name}:{frame.f_code.co_name}:{frame.f_lineno}')
            frame = frame.f_back
        del frame
        self.samples[' <- '.join(stack[:10])] += 1
        words = self.reader.words if self.reader is not None else None
        self.last_sample = dict(phase=self.phase, item=self.item,
            active_seconds=self.clock.elapsed,
            cache_info={name: getattr(words, name).cache_info()._asdict()
                        for name in ('node', 'source_lookup', 'intern', 'origin', 'slice', 'block')} if words else {})

    def emit(self):
        super().emit()
        self.save_samples()

    def save_samples(self):
        atomic(self.folder/'runtime/profile_48h.json', dict(
            method='guard-cooperative stack samples; not unbiased CPU profiling',
            last_sample=self.last_sample, samples=self.samples.most_common(100)))

    def show(self, phase, done, total, force=False):
        if not self.phase:
            print('[authorized override] Effective limit: 48 cumulative active hours; '
                  'supersedes the unchanged Patch 1 historical 24h banner. '
                  f'Previously consumed: {self.clock.previous/3600:.3f} h. '
                  'Proof rules and checkpoints unchanged.', flush=True)
        super().show(phase, done, total, force)


def main(argv=None):
    previous = verifier.Progress
    verifier.Progress = Progress
    try:
        return verifier.main(argv)
    finally:
        verifier.Progress = previous


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (Exception, KeyboardInterrupt) as error:
        print(f'[stopped] {error}\nKeep checkpoints; effective ceiling is 48 cumulative active hours.', flush=True)
        raise
