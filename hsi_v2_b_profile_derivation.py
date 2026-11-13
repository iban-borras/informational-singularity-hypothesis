"""B6ee reserved validation of a construction-derived rank profile."""
import argparse
import datetime
import hashlib
import json
import sys
import time
from pathlib import Path
from hsi_v2_b_seam_repair import Budget, ROOT, sha
from v2.predictive_growth import profile_derivation as study
from v2.predictive_growth import reduction_profile_scales as scales
from v2.predictive_growth import interiteration_lineages as evolution
from v2.predictive_growth import source_provenance as equality
from v2.predictive_growth import source_provenance_verify as independent
from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth.historical_bridge_certificate import require, Limit, model_text
from v2.predictive_growth.compressed_chains import Census
from v2.predictive_growth.seam_global_context_validation import literal_counts, weighted_counts


def block_graph(blocks, root, budget):
    rope = evolution.Rope(max_nodes=8000000, max_seconds=900, rss_limit=4 << 30)
    native = rope.guard
    def guard():
        budget.guard()
        native()
    rope.guard = guard
    return evolution.rope_to_graph(rope, rope.import_blocks(blocks, root), budget.guard)


def compare(b, label, actual, expected):
    if actual != expected:
        b.save('discrepancy.json', dict(target=label, actual=actual, expected=expected))
    study.compare(actual, expected)


def exact_pair(left, right, label, b):
    eq = equality.Equality(left, right, b.guard, limit=1000000)
    sizes = [g.summaries[g.root].chars for g in (left, right)]
    proof = eq.prove((0, left.root, 0, sizes[0]), (1, right.root, 0, sizes[1]))
    b.save(label+'_proof.json', dict(root=proof, records=eq.records, sizes=sizes))
    # Separate exact word algebra/decoder, not a hash equality test.
    arena = independent.Arena(b.guard)
    a = independent.binary(left.encode(16 << 20), arena)
    c = independent.binary(right.encode(16 << 20), arena)
    arena.equal(a[1][a[2]], c[1][c[2]])
    return dict(status='equal', chars=sizes[0], proof_records=len(eq.records),
                independent_split_pairs=len(arena.equal_pairs), independent_nodes=len(arena.nodes))


def execute(b, cfg):
    bank = study.prediction_bank()
    b.save('predictions_before_queries.json', bank)
    b.log('predictions', 'All targets and controls saved before construction; reserved within this stage')
    rows = []
    literal_bytes = 0
    for case in bank['literal']:
        n, q, decay = (case[k] for k in ('n', 'q', 'decay'))
        variants = []
        for reducer in ('and', 'xor'):
            b.guard()
            word, frame = study.literal_source(n, q, decay, reducer, b.guard)
            observed = []
            for t, expected in enumerate([case['snapshot'], *case['frames']]):
                current = word if t == 0 else frame
                require(len(current) <= 2 << 20, 'Per-word literal cap')
                literal_bytes += len(current)
                require(literal_bytes <= 64 << 20, 'Aggregate scanned literal cap')
                count = literal_counts(current)
                require(not any(count[k] for k in ('blocked', 'unmatched_open', 'unmatched_close')), 'Valid nonempty balanced literal family')
                observed.append(dict(chars=len(current), profile=count['ranks'], sha256=hashlib.sha256(current.encode()).hexdigest().upper()))
                compare(b, f'literal n={n} q={q} decay={decay} reducer={reducer} item={t}', count['ranks'], expected)
                if t > 0:
                    frame = study.prune_literal(frame, reducer)
            variants.append(dict(reducer=reducer, observations=observed))
        require([x['profile'] for x in variants[0]['observations']] == [x['profile'] for x in variants[1]['observations']], 'Reducer mask invariance')
        rows.append(dict(n=n, q=q, decay=decay, variants=variants,
                         distinct_snapshot_words=variants[0]['observations'][0]['sha256'] != variants[1]['observations'][0]['sha256']))
        b.save(f'literal_case_{len(rows):02d}.json', rows[-1])
        b.log('literal', f'{len(rows)}/20 policy cases; AND/XOR; {literal_bytes} characters scanned')
    b.save('literal_results.json', rows)
    compressed = []
    for case in bank['compressed']:
        n = case['n']
        b.log('compressed', f'n={n}; all {n+2} P horizons; physical occurrence weights')
        blocks, frame = frame_after_prefix(n)
        require(len(blocks.nodes) < 8000000, 'Block node ceiling')
        wrapper = blocks.nodes[frame].children[0]
        require(blocks.nodes[wrapper].kind == 'wrap', 'Constructed exterior wrapper')
        snapshot_profile = study.block_profile(blocks, blocks.nodes[wrapper].children[0], b.guard)
        compare(b, f'compressed n={n} snapshot', snapshot_profile, case['snapshot'])
        actual = []
        for t, expected in enumerate(case['frames']):
            b.guard()
            out = study.block_profile(blocks, frame, b.guard)
            actual.append(dict(t=t, profile=out, chars=blocks.nodes[frame].chars))
            compare(b, f'compressed n={n} t={t}', out, expected)
            frame = blocks.prune(frame)
        compressed.append(dict(n=n, snapshot_profile=snapshot_profile, frames=actual, nodes=len(blocks.nodes)))
        b.save(f'compressed_case_{n}.json', compressed[-1])
    b.save('compressed_results.json', compressed)
    b.log('binding', 'Exact retained F0 and saved global P words; no raw source or H replay')
    part = json.loads((ROOT/cfg['partition']).read_text(encoding='utf-8'))
    source = part['source']
    require(sha(ROOT/source['path']) == source['sha256'], 'Retained source identity')
    saved = scales.decode((ROOT/source['path']).read_bytes(), 128 << 20, b.guard)
    saved.root = saved.sub(saved.root, *part['frames']['F0'])
    blocks, frame = frame_after_prefix(21)
    built = block_graph(blocks, frame, b)
    first = exact_pair(built, saved, 'F0_binding', b)
    after = block_graph(blocks, blocks.prune(frame), b)
    saved_p = scales.decode((ROOT/cfg['global_P']).read_bytes(), 128 << 20, b.guard)
    second = exact_pair(after, saved_p, 'P_binding', b)
    raw = after.encode(16 << 20)
    c = Census(guard=b.guard)
    fragment, initial, _ = c.parse(raw)
    counts = weighted_counts(c, fragment, b.guard)
    compare(b, 'historical P', counts['ranks'], bank['historical']['profile'])
    size = after.summaries[after.root].chars
    require(model_text(after, after.sub(after.root, 0, 1)) == '(' and
            model_text(after, after.sub(after.root, size-2, size)) == ')1', 'Physical surviving outer pair')
    inner = after.sub(after.root, 1, size-2)
    cc = Census(guard=b.guard)
    fi, _, _ = cc.parse(after.encode(16 << 20, inner))
    ci = weighted_counts(cc, fi, b.guard)
    expected_inner = dict(bank['historical']['profile']); expected_inner.pop('21')
    compare(b, 'historical interior', ci['ranks'], expected_inner)
    require(not any(ci[k] for k in ('blocked','unmatched_open','unmatched_close')), 'Interior balanced; boundary pair genuinely enclosing')
    residuals = {str(r):counts['ranks'].get(str(r), 0)-3*counts['ranks'].get(str(r+1), 0)+counts['ranks'].get(str(r+2), 0) for r in range(1,20)}
    require(residuals == {str(r):int(r == 19) for r in range(1,20)}, 'Complete finite recurrence boundary')
    b.save('historical_binding.json', dict(F0=first, P=second, source=source, F0_interval=part['frames']['F0'],
        counts=counts, inner_counts=ci, exterior=dict(open=0, close=size-2, rank=21), residuals=residuals,
        whole_raw_identity=False, construction_scope='retained pre-hybrid F22, n21 predecessor'))
    return dict(status='completed', literal_policy_cases=20, literal_reducer_cases=40,
        scanned_literal_chars=literal_bytes, compressed_n=list(study.COMPRESSED), all_predictions_match=True,
        historical_word_bindings=2, boundary_certified=True, new_H_passes=0,
        proof_is_structural_not_statistical=True, empirical_universal_law=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.validation.read_text(encoding='utf-8'))
    require(cfg['status'] == 'approved', 'Concrete audit gate')
    for row in cfg['inputs']:
        require(sha(ROOT/row['path']) == row['sha256'], 'Frozen identity '+row['path'])
    args.output.mkdir(parents=True, exist_ok=False)
    b = Budget(args.output, cfg)
    status = 'stopped-invalid'
    print('B6ee | structural derivation validation | 900s/4GiB/128MiB | worker1 | no resume; partial results retained', flush=True)
    try:
        result = execute(b, cfg)
        b.save('summary.json', result); status = result['status']
        b.log('completed', 'Reserved cases and exact historical binding finished; result review before interpretation')
    except Exception as exc:
        status = 'stopped-resource' if isinstance(exc, (Limit, MemoryError)) else 'stopped-invalid'
        b.save('error.json', dict(status=status, error=str(exc)))
        raise
    finally:
        b.save('events.json', b.events)
        b.save('manifest.json', dict(status=status, inputs=cfg['inputs'], validation_sha256=sha(args.validation),
            created_at=datetime.datetime.now(datetime.timezone.utc).isoformat(), invocation=[sys.executable, *sys.argv],
            elapsed_seconds=time.monotonic()-b.start, charged_prior_seconds=b.prior,
            cumulative_seconds=b.prior+time.monotonic()-b.start, rss_peak_bytes=b.peak, workers=1,
            limits=dict(seconds=900, rss_bytes=4 << 30, output_bytes=128 << 20),
            artifacts={p.name:dict(bytes=p.stat().st_size, sha256=sha(p)) for p in args.output.iterdir() if p.is_file()}))


if __name__ == '__main__':
    main()
