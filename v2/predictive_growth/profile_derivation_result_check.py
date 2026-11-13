"""B6ee bounded result validation by the separate internal auditor."""
import hashlib, json, time
from collections import Counter
from pathlib import Path
from v2.predictive_growth.historical_first_pass import frame_after_prefix
from v2.predictive_growth import source_provenance_verify as oracle
from v2.predictive_growth import reduction_profile_scales as scales
from v2.predictive_growth.compressed_chains import Census
from hsi_v2_b_profile_derivation import block_graph

START = time.monotonic()
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'hsi_agents_project/results/hsi_v2/profile_derivation'
RUN = BASE / 'B22_construction_reserved_20261110'
def read(path): return json.loads(path.read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest().upper()
def guard():
    if time.monotonic()-START > 90: raise RuntimeError('Bounded audit validation stop')

manifest = read(RUN/'manifest.json')
for row in manifest['inputs']:
    assert sha(ROOT/row['path']) == row['sha256']
for name, row in manifest['artifacts'].items():
    assert (RUN/name).stat().st_size == row['bytes'] and sha(RUN/name) == row['sha256']
cfg = read(BASE/'validation_20261110.json')
assert manifest['validation_sha256'] == sha(BASE/'validation_20261110.json')
assert manifest['inputs'] == cfg['inputs'] and manifest['status'] == 'completed'

def prune(word, reducer):
    # Independent character scanner: collect only currently innermost pairs.
    stack, edits = [], []
    for i, ch in enumerate(word):
        if ch == '(':
            if stack: stack[-1][1] = False
            stack.append([i, True])
        elif ch == ')':
            lo, leaf = stack.pop()
            if leaf:
                bits = word[lo+1:i]
                assert bits and set(bits) <= {'0','1'}
                bit = str(int(all(x == '1' for x in bits)) if reducer == 'and' else sum(map(int,bits)) % 2)
                edits.append((lo, i+1, bit))
    parts, cursor = [], 0
    for lo, hi, bit in edits:
        parts.extend((word[cursor:lo], bit)); cursor = hi
    parts.append(word[cursor:]); return ''.join(parts)

def profile(word):
    stack, out = [], Counter()
    for ch in word:
        if ch == '(': stack.append(0)
        elif ch == ')':
            rank = stack.pop()+1; out[str(rank)] += 1
            if stack: stack[-1] = max(stack[-1], rank)
    assert not stack
    return dict(out)

literal = read(RUN/'literal_results.json')
items = 0
for i, case in enumerate(literal, 1):
    assert read(RUN/f'literal_case_{i:02d}.json') == case
    for variant in case['variants']:
        guard(); word = ''; reducer = variant['reducer']
        for _ in range(case['n']):
            base = word+'0'; frame = '('+base+')1'; parts = [base]*case['q']
            while True:
                parts.append(frame)
                if not case['decay']: break
                after = prune(frame, reducer)
                if after == frame: break
                frame = after
            word = ''.join(parts)
        frame = '('+word+'0)1'
        for j, item in enumerate(variant['observations']):
            current = word if j == 0 else frame
            assert len(current) == item['chars']
            assert hashlib.sha256(current.encode()).hexdigest().upper() == item['sha256']
            assert profile(current) == item['profile']
            items += 1
            if j: frame = prune(frame, reducer)

bank = read(RUN/'predictions_before_queries.json')
compressed = read(RUN/'compressed_results.json')
for case, pred in zip(compressed, bank['compressed']):
    assert read(RUN/f"compressed_case_{case['n']}.json") == case
    assert case['n'] == pred['n'] and case['snapshot_profile'] == pred['snapshot']
    assert [x['profile'] for x in case['frames']] == pred['frames']

class Budget:
    guard = staticmethod(guard)
part = read(ROOT/cfg['partition'])
saved = scales.decode((ROOT/part['source']['path']).read_bytes(), 128<<20, guard)
saved.root = saved.sub(saved.root, *part['frames']['F0'])
blocks, frame = frame_after_prefix(21)
graphs = [(block_graph(blocks,frame,Budget()), saved)]
after = block_graph(blocks,blocks.prune(frame),Budget())
graphs.append((after, scales.decode((ROOT/cfg['global_P']).read_bytes(),128<<20,guard)))
proof_records = 0
for label, (left, right) in zip(('F0','P'), graphs):
    proof = read(RUN/(label+'_binding_proof.json'))
    a = oracle.Arena(guard)
    ids = [a.records(g.nodes) for g in (left,right)]
    def fragment(row):
        side,node,lo,hi = row
        return a.sub(ids[side][node],lo,hi)
    for i, record in enumerate(proof['records']):
        assert all(0 <= c < i for c in record['children'])
        a.equal(fragment(record['left']),fragment(record['right']))
    root = proof['records'][proof['root']]
    for side, key in enumerate(('left','right')):
        assert root[key][0] == side
        a.equal(fragment(root[key]),ids[side][(left,right)[side].root])
    a.equal(ids[0][left.root],ids[1][right.root])
    proof_records += len(proof['records'])

def forest_profile(graph, root):
    c = Census(guard=guard); (close,center,opens),_,_ = c.parse(graph.encode(16<<20,root))
    assert close == opens == 0
    counts=[]
    for node in c.nodes:
        out=Counter()
        if node.tag == 2: out = counts[node.a] + counts[node.b]
        elif node.tag == 3:
            assert node.rank > 0
            out=counts[node.a].copy(); out[str(node.rank)]+=1
        counts.append(out)
    return dict(counts[center])
binding = read(RUN/'historical_binding.json')
assert forest_profile(after,after.root) == binding['counts']['ranks']
size=after.summaries[after.root].chars
assert forest_profile(after,after.sub(after.root,1,size-2)) == binding['inner_counts']['ranks']
assert binding['counts']['finite'] == sum(binding['counts']['ranks'].values()) == 165580141
assert binding['exterior'] == {'open':0,'close':size-2,'rank':21}
assert binding['residuals'] == {str(r):int(r==19) for r in range(1,20)}
receipt=dict(status='verified',inputs=len(manifest['inputs']),artifacts=len(manifest['artifacts']),
    literal_observations_independently_rebuilt=items,literal_scanner_and_pruner_separate=True,
    compressed_frame_horizons=sum(len(c['frames']) for c in compressed),exact_records_checked=proof_records,
    exact_root_word_bindings=2,historical_profile_recount='bottom-up forest Counters; parser shared',
    historical_constructor_shared=True,source_is_retained_not_full_raw=True,
    prediction_status='operational reservation; historical n21/t1 exposed',
    elapsed_seconds=time.monotonic()-START,validator_sha256=sha(Path(__file__)),
    run_manifest_sha256=sha(RUN/'manifest.json'))
with (BASE/'independent_result_validation_20261110.json').open('x',encoding='utf-8') as f:
    json.dump(receipt,f,indent=2); f.write('\n')
print(json.dumps(receipt,indent=2))
