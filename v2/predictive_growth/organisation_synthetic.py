"""Fixed, synthetic-only mechanism checks for the first organisation package."""
import hashlib

import numpy as np

from .organisation_oracle import hybrid, labelled_source, observable, pass_once


FAMILIES = tuple(f'F{i}' for i in range(8))
LENGTHS = (4096, 16384)
DEVELOPMENT_SEEDS = tuple(range(1, 17))
ACCEPTANCE_SEEDS = tuple(range(101, 117))


def _counts(family, n, seed):
    q = n // 64
    if family == 'F0':
        return [32] * q
    if family == 'F1':
        return [32 + 8 * (-1) ** (i // 4) for i in range(q)]
    if family == 'F2':
        left = [16 + (16 * i // (q // 2 - 1)) for i in range(q // 2)]
        return left + [64 - value for value in reversed(left)]
    if family in ('F3', 'F5'):
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence((3, n, seed))))
        signs = np.array([1] * (q // 2) + [-1] * (q // 2))
        rng.shuffle(signs)
        source = [32 + 8 * int(sign) for sign in signs]
    else:
        source = [32] * q
    quarters = [source[i:i + q // 4] for i in range(0, q, q // 4)]
    order = [0, 1, 2, 3] if seed % 2 else [2, 3, 0, 1]
    target = [value for j in order + list(reversed(order)) for value in quarters[j]]
    joins = [q // 4 * j for j in range(1, 8)]
    if family in ('F4', 'F5'):
        for join in joins:
            sign = 1 if seed % 2 else -1
            target[join - 1] += 8 * sign
            target[join] -= 8 * sign
    return target


def _bit_digest(family, n, seed, counts):
    digest = hashlib.sha256()
    family_id = int(family[1:])
    for index, count in enumerate(counts):
        rng = np.random.Generator(np.random.PCG64(
            np.random.SeedSequence((family_id, n, seed, index))))
        cell = np.array([1] * count + [0] * (64 - count), dtype=np.uint8)
        rng.shuffle(cell)
        digest.update(np.packbits(cell, bitorder='big').tobytes())
    return digest.hexdigest().upper()


def _observable_bits(labelled):
    return ''.join(row[0] for row in observable(labelled))


def run_synthetic():
    rows = []
    for family in FAMILIES:
        for n in LENGTHS:
            for seed in DEVELOPMENT_SEEDS + ACCEPTANCE_SEEDS:
                if family == 'F6':
                    template = '((01)1)((11)0)0011'
                    text = template * ((n + sum(ch in '01' for ch in template) - 1)
                                       // sum(ch in '01' for ch in template))
                    labelled = labelled_source(text, 'synthetic')
                    plain = pass_once(labelled)
                    old = hybrid(labelled, 251, 53, 7)
                    new = hybrid(labelled, 307, 71, 7)
                    direct_bits = _observable_bits(plain)
                    chunked_bits = [_observable_bits(old), _observable_bits(new)]
                    row = dict(family=family, n=n, seed=seed, phase='acceptance' if seed > 100 else 'development',
                               source_bits=sum(ch in '01' for ch in text),
                               direct_bits=len(direct_bits),
                               chunked_bits=[len(bits) for bits in chunked_bits],
                               engineering_dependent=any(bits != direct_bits for bits in chunked_bits),
                               observable_sha256=[hashlib.sha256(bits.encode('ascii')).hexdigest().upper()
                                                  for bits in (direct_bits, *chunked_bits)],
                               bit_digest=hashlib.sha256(text.encode('ascii')).hexdigest().upper())
                elif family == 'F7':
                    left, right = '(00)1', '0(01)'
                    a = _observable_bits(pass_once(labelled_source(left, 'a')))
                    b = _observable_bits(pass_once(labelled_source(right, 'b')))
                    if a == b or left.replace('(', '').replace(')', '') != right.replace('(', '').replace(')', ''):
                        raise AssertionError('F7 structural insufficiency witness broken')
                    copies, remainder = divmod(n, 3)
                    filler = ('', '0', '01')[remainder]
                    source_a = left * copies + filler
                    source_b = right * copies + filler
                    future_a = _observable_bits(pass_once(labelled_source(source_a, 'a')))
                    future_b = _observable_bits(pass_once(labelled_source(source_b, 'b')))
                    if source_a.replace('(', '').replace(')', '') != source_b.replace('(', '').replace(')', ''):
                        raise AssertionError('F7 embedded sources differ in observable bits')
                    if future_a == future_b:
                        raise AssertionError('F7 embedded witness lost its future difference')
                    row = dict(family=family, n=n, seed=seed, phase='acceptance' if seed > 100 else 'development',
                               same_observable_source=True, different_future=True,
                               source_bits=n, future_bits=[len(future_a), len(future_b)],
                               future_sha256=[hashlib.sha256(bits.encode('ascii')).hexdigest().upper()
                                              for bits in (future_a, future_b)],
                               witness=[left, right], future=[a, b])
                else:
                    counts = _counts(family, n, seed)
                    if any(not 0 <= value <= 64 for value in counts):
                        raise AssertionError(f'{family}: invalid synthetic count')
                    row = dict(family=family, n=n, seed=seed, phase='acceptance' if seed > 100 else 'development',
                               source_bits=n, target_bits=64 * len(counts),
                               target_ones=sum(counts), flat=(len(set(counts)) == 1),
                               bit_digest=_bit_digest(family, n, seed, counts))
                    if family == 'F0' and not row['flat']:
                        raise AssertionError('F0 must be non-informative for shape')
                    if family in ('F3', 'F4', 'F5') and row['target_ones'] != 64 * len(counts) // 2:
                        raise AssertionError('Synthetic paired changes must conserve ones')
                rows.append(row)
    return dict(schema_version=1, cases=rows, case_count=len(rows),
                numpy=np.__version__, families=FAMILIES,
                conclusion='Synthetic mechanism checks only; no HSI inference or predictor accuracy claim')
