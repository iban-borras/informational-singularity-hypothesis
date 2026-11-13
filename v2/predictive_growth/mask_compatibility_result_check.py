"""Separate B6eh result reconstruction; imports no producer implementation."""
import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def reconstruct(words):
    assert isinstance(words, list) and 0 < len(words) <= 2048
    classes = defaultdict(set)
    for word in words:
        assert isinstance(word, str) and 0 < len(word) <= 1 << 20
        assert word[0] == '(' and word[-1] == ')'
        stack = []
        mask = []
        bits = 0
        for pos, char in enumerate(word):
            if char == '(':
                stack.append(pos)
                mask.append(char)
            elif char == ')':
                assert stack
                stack.pop()
                assert stack or pos == len(word) - 1
                mask.append(char)
            else:
                assert char in ('0', '1') and stack
                bits += 1
                mask.append('b')
        assert not stack and bits
        classes[''.join(mask)].add(word)
    rows = [dict(mask=mask, members=[dict(word=w, sha256=hashlib.sha256(w.encode('ascii')).hexdigest().upper())
            for w in sorted(members)]) for mask, members in sorted(classes.items())]
    movable = sum(len(values) > 1 for values in classes.values())
    return dict(input_entries=len(words), distinct_words=len(set(words)), mask_classes=len(classes),
                nontrivial_classes=movable, classes=rows,
                gate='necessary-condition-present' if movable else 'no-content-mobility-within-pool',
                historical_domain_certified=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--receipt', type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    cfg, manifest = read(args.validation), read(args.run/'manifest.json')
    assert cfg['status'] == 'approved' and manifest['status'] == 'completed'
    assert digest(args.validation) == manifest['validation_sha256']
    assert cfg['inputs'] == manifest['inputs']
    for entry in cfg['inputs']:
        path = args.root/entry['path']
        assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256']
    for name, entry in manifest['artifacts'].items():
        path = args.run/name
        assert path.stat().st_size == entry['bytes'] and digest(path) == entry['sha256']
    package = args.root/cfg['source_package']
    assert digest(package) == cfg['source_package_sha256']
    bindings = {row['path']: row for row in read(package)['entries']}
    all_words, summaries = [], {}
    assert set(cfg['catalogs']) == {'old', 'new'}
    for name, relative in cfg['catalogs'].items():
        path, binding = args.root/relative, bindings[relative]
        assert path.stat().st_size == binding['bytes'] and path.stat().st_size <= 32 << 20
        assert digest(path) == binding['sha256']
        words = read(path)['catalog']['words']
        expected = reconstruct(words)
        expected.update(source=relative, source_sha256=binding['sha256'])
        assert read(args.run/(name+'.json')) == expected
        summaries[name] = {k: v for k, v in expected.items() if k != 'classes'}
        all_words.extend(words)
    expected = reconstruct(sorted(set(all_words)))
    assert read(args.run/'union.json') == expected
    summaries['union'] = {k: v for k, v in expected.items() if k != 'classes'}
    assert read(args.run/'summary.json') == dict(status='completed', pools=summaries,
        score_queries=0, H_P_passes=0, historical_domain_certified=False, union_is_enlarged_pool_only=True)
    receipt = dict(status='verified', frozen_inputs=len(cfg['inputs']),
        manifested_artifacts=len(manifest['artifacts']), pools=summaries,
        independent_character_walk=True, producer_imports=False,
        elapsed_seconds=time.monotonic()-started, checker_sha256=digest(Path(__file__)),
        validation_sha256=digest(args.validation), manifest_sha256=digest(args.run/'manifest.json'))
    with args.receipt.open('x', encoding='utf8') as target:
        json.dump(receipt, target, indent=2)
        target.write('\n')
    print('VERIFIED | B6eh | both full catalogs and union reconstructed | no historical certification')


if __name__ == '__main__':
    main()
