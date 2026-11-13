"""B6fg internal auditor's checker; no import of the new producer."""
from . import excess_trim_check as prior


def verify(source, record, baseline, joint_saved, certificate, guard=lambda: None):
    raw, kept, old_deleted = prior.bind_saved(source, record, baseline, guard)
    prior.verify(source, record, baseline, joint_saved, guard)
    expected = []
    for name, restored, local, final in [('zero', 25, 10, 0), ('close', 26, 11, -1)]:
        guard()
        # Complement of the old deletions, independently of the producer's union.
        deleted = [p for p in old_deleted if p != restored]
        indices = [p for p in range(len(raw)) if p not in deleted]
        assert len(deleted) == 107 and len(indices) == 127
        assert [p for p in indices if p not in kept] == [restored]
        assert set(range(15, 25)).issubset(deleted)
        assert (26 if restored == 25 else 25) in deleted
        # Reconstruct identities a second way from the immutable local chunks.
        direct, offset = [], 0
        for chunk in record['chunks']:
            for i in range(len(chunk['tokens'])):
                if i >= chunk['drop'] or (chunk['id'] == 1 and i == local):
                    direct.append(offset + i)
            offset += len(chunk['tokens'])
        assert direct == indices
        word = ''.join(raw[p]['value'] for p in indices)
        description = prior.describe(word)
        assert description['balance']['final'] == final
        if name == 'zero':
            assert description['balance'] == prior.describe(record['actual'])['balance']
        local_indices = [raw[p]['local'] for p in indices if raw[p]['chunk'] == 1]
        size = len(record['chunks'][1]['tokens'])
        expected_local = ([10] + list(range(12, size)) if name == 'zero'
                          else list(range(11, size)))
        assert local_indices == expected_local
        # The zero-only mask has a hole; it is not any prefix-drop output.
        suffix = all(b == a + 1 for a, b in zip(local_indices, local_indices[1:]))
        assert suffix == (name == 'close') and local_indices[-1] == size - 1
        expected.append(dict(
            name=name, restored_tokens=[raw[restored]], retained_raw_positions=indices,
            deleted_raw_positions=deleted, word=word, description=description,
            chunk1_retained_local=local_indices, contiguous_suffix=suffix,
            drop_equivalent=11 if name == 'close' else None,
            selected_status=[prior.selected_status(raw, indices, item['raw_positions'],
                                                   item['run']['word'])
                             for item in baseline['occurrences']]))
    assert certificate == dict(arms=expected), 'Independent single-token certificate mismatch'
    return dict(status='passed', arms=2, raw_tokens=len(raw),
                retained_per_arm=127, deleted_per_arm=107,
                reused_endpoints_verified=2)


def fixtures(insert):
    """Artificial single-token masks only; no canonical source or new arms."""
    prior.fixtures(insert)
    raw = [dict(value=c) for c in '(010)1(10)']
    kept = [0, 1, 2, 5, 6, 7, 8, 9]
    deleted = [3, 4]
    for restored, expected in [(3, '(0101(10)'), (4, '(01)1(10)')]:
        indices, word = insert(raw, kept, [restored])
        complement = [p for p in range(len(raw)) if p not in
                      [d for d in deleted if d != restored]]
        assert indices == complement and word == expected
        assert [p for p in indices if p not in kept] == [restored]
        assert not prior.selected_status(raw, indices, [1, 2, 5], '011')['contiguous']
    assert prior.describe('(0101(10)')['balance'] == dict(final=1, minimum=0, balanced=False)
    assert prior.describe('(01)1(10)')['balance'] == dict(final=0, minimum=0, balanced=True)
    assert [3, 5, 6] != list(range(3, 7)) and [4, 5, 6] == list(range(4, 7))
    return dict(status='passed', checks=16, canonical_cases=0)
