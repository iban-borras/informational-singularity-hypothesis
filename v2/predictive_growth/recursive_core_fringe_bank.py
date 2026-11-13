"""B6m literal parser controls and compressed repetition profiles; synthetic only."""
import json
import random
import sqlite3
import time

from . import fixed_policy as fixed
from . import fixed_policy_oracle as models
from . import fixed_policy_bank as old_bank
from . import recursive_core_fringe as core
from . import recursive_core_fringe_oracle as oracle
from . import recursive_core_fringe_codec as codec
from .module_mobility_disk import Store
from .grammar_module_bank import word
from .runtime import atomic, digest, read, sha


def literal(text, words):
    mask = text.translate(str.maketrans('01', '**'))
    library = {s.translate(str.maketrans('01', '**')): key for key, s in words.items()}
    pairs, stack = {}, []
    for i, c in enumerate(mask):
        if c == '(':
            stack.append(i)
        elif c == ')':
            if not stack:
                raise ValueError('Literal unmatched close')
            pairs[stack.pop()] = i+1
    if stack:
        raise ValueError('Literal unmatched open')
    tokens, cores = [], []
    def add(c, n):
        if tokens and tokens[-1][0] == 'run' and tokens[-1][1] == c:
            tokens[-1] = ('run', c, tokens[-1][2]+n)
        else:
            tokens.append(('run', c, n))
    def visit(lo, hi):
        i = lo
        while i < hi:
            if mask[i] == '(':
                end = pairs[i]; key = library.get(mask[i:end])
                if key is not None:
                    tokens.append(('core', *key)); cores.append((i, end, key)); i = end
                else:
                    add('(', 1); visit(i+1, end-1); add(')', 1); i = end
            else:
                add('*', 1); i += 1
    visit(0, len(text))
    return tokens, cores


def tokens(grammar, gid, limit=100000):
    out, todo = [], [gid]
    while todo:
        i = todo.pop()
        if i is None:
            continue
        n = grammar.node(i)
        if n['kind'] == 'cat':
            todo.extend(reversed(n['value']))
        elif n['kind'] == 'run':
            c, size = n['value']
            if out and out[-1][0] == 'run' and out[-1][1] == c:
                out[-1] = ('run', c, out[-1][2]+size)
            else:
                out.append(('run', c, size))
        else:
            out.append(('core', *n['value']))
        if len(out) > limit:
            raise ValueError('Literal token ceiling')
    return out


def cases():
    words = old_bank.literal(4, (2, 2, 2, 2)); out = []
    for (n, j), text in words.items():
        out.append((f'ideal-{n}-{j}', text))
    a, b = words[0, 0], words[1, 1]
    out += [('heterotypic', '('+a+b+')'), ('identical', '('+a+a+')'),
            ('fringe', '(11'+a+'0'+b+'101)'), ('wrong-bits', '(1)'),
            ('empty-group', '()'), ('all-bits', '010010'), ('empty', ''),
            ('nested-connector', '(('+a+'1)'+b+')')]
    rng = random.Random(7319)
    def sample(depth):
        if not depth or rng.random() < .35:
            return rng.choice(list(words.values()))
        return '('+''.join(rng.choice(('0', '1', ''))+sample(depth-1) for _ in range(rng.randrange(1, 4)))+')'
    for i in range(22):
        out.append((f'mixed-{i}', sample(2)))
    text = words[2, 0]
    out += [('same-H-q-wrong-mask', text[:2]+'0'+text[2:]), ('outside-leaf', '(00000000)')]
    return out


def one(folder, text, guard=lambda: None, skew=False, repeats=None, relabel=False):
    folder.mkdir(parents=True, exist_ok=True)
    g, candidates, frozen = fixed.model(4)
    atomic(folder/'model.json', dict(frozen=frozen, nodes=g.nodes,
        roots=[dict(n=n, j=j, node=r) for (n, j), r in candidates.items()]))
    library_bits = 8*(folder/'model.json').stat().st_size
    source_g = word(text, skew)
    if repeats is not None:
        for _ in range(repeats):
            source_g.root = source_g.cat(source_g.root, source_g.root)
    store = Store(folder/'source.sqlite', source_g, guard)
    contents = old_bank.forest(store, source_g.root); masks = [store.term(i)[7] for i in contents]
    store.db.commit(); store.close()
    if relabel:
        # Synthetic-only topological relabelling; semantic words stay unchanged.
        rename = lambda i: 3*i+17
        with sqlite3.connect(folder/'source.sqlite') as db:
            rows = list(db.execute('SELECT * FROM terms ORDER BY id'))
            db.execute('DELETE FROM terms')
            db.executemany('INSERT INTO terms VALUES(?,?,?,?,?,?,?,?)',
                [(rename(i), k, c, rename(a) if c < 0 else a, rename(b) if c < 0 else b,
                  bits, ones, rename(mask)) for i, k, c, a, b, bits, ones, mask in rows])
            db.execute('UPDATE fragments SET term=3*term+17')
        contents, masks = [rename(i) for i in contents], [rename(i) for i in masks]
    start = time.monotonic()
    s = core.Source(folder/'source.sqlite', folder/'plan.sqlite', guard)
    try:
        s.shapes(); planner = core.Decompose(s, g, candidates, frozen)
        pid, gid = planner.plan(masks); s.work.commit()
        meta = planner.grammar.node(gid) if gid is not None else None
        if repeats is None:
            words = old_bank.literal(4, frozen['policy'])
            expected_tokens, intervals = literal(text, words)
            if tokens(planner.grammar, gid) != expected_tokens:
                raise ValueError('Literal stack frontier differs')
            if meta is not None and meta['cores'] != len(intervals):
                raise ValueError('Literal maximal core count differs')
        else:
            intervals = None
        cost = {}
        for mode in ('dyadic', 'inline', 'reference'):
            compiler = codec.Codec(s.work, mode)
            if gid is None:
                # Empty synthetic sequence is a parser control, not a macro row.
                continue
            cost[mode] = compiler.compile(s, planner.grammar, g, candidates,
                [dict(key='x', masks=masks)], dict(x=dict(gid=gid)), library_bits)
            if repeats is None:
                nodes = [compiler.node(i) for i in range(cost[mode]['nodes'])]
                packed = codec.encode(nodes, cost[mode]['roots'])
                lib = {k: v.translate(str.maketrans('01', '**')) for k, v in words.items()}
                if oracle.decode(packed, lib) != [text.translate(str.maketrans('01', '**'))]:
                    raise ValueError('Independent literal codec round trip differs')
                if len(packed) != cost[mode]['recipe_bits']:
                    raise ValueError('Literal codec bit length differs')
        s.work.commit()
    finally:
        s.close()
    og, oc, of = models.reference(4)
    ref = oracle.Reader(folder/'source.sqlite', folder/'plan.sqlite', folder/'mask_review.sqlite', og, guard)
    try:
        ref.auxiliaries(); check = oracle.Check(ref, of, oc); check.grammars()
        roots, checked_gid = check.plan(pid)
        if not ref.same(roots, masks) or checked_gid != gid:
            raise ValueError('Independent root plan binding differs')
        ref.codec_candidates = oc
        for ordinal, mode in enumerate(cost):
            oracle.verify_codec(ref, mode, 'bank', [dict(key='x', masks=masks)], cost[mode], library_bits, ordinal)
    finally:
        ref.close()
    plan = oracle.readonly(folder/'plan.sqlite')
    s = core.Source(folder/'source.sqlite', folder/'analysis.sqlite', guard)
    try:
        s.shapes(); scorer = core.Analyse(s, plan, g, candidates)
        sid = scorer.score(gid, contents) if gid is not None else None
        row = s.work.execute('SELECT matched,mismatched,witness FROM scores WHERE id=?', (sid,)).fetchone() if sid else (0, 0, 'null')
        s.work.commit()
    finally:
        s.close(); plan.close()
    ref = oracle.Reader(folder/'source.sqlite', folder/'analysis.sqlite', folder/'content_review.sqlite', og, guard)
    try:
        ref.auxiliaries(); check = oracle.Check(ref, of, oc); check.grammars()
        if sid is not None:
            roots, checked_gid = check.score(sid)
            if not ref.same(roots, contents) or checked_gid != gid:
                raise ValueError('Independent root content binding differs')
    finally:
        ref.close()
    if intervals is not None:
        wrong = sum(text[a:b] != words[k] for a, b, k in intervals)
        if wrong != row[1]:
            raise ValueError('Literal content mismatch count differs')
    result = dict(chars=source_g.summaries[source_g.root].chars, core_count=meta['cores'] if meta else 0,
        type_counts=meta['types'] if meta else {}, core_bits=meta['core_bits'] if meta else 0,
        bits=meta['bits'] if meta else 0, matched=row[0], mismatched=row[1],
        witness=json.loads(row[2]), costs=cost, elapsed_seconds=time.monotonic()-start,
        repeated_power=repeats, source_ids_relabelled=relabel, library_payload_bits=library_bits,
        raw_HSI_reads=0, independently_verified=True)
    atomic(folder/'result.json', result)
    return result


def run(folder, code, guard=lambda: None, progress=lambda *a: None):
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(schema='b6m-synthetic-v1', code=code, cases=len(cases())+2)
    if (folder/'identity.json').exists() and read(folder/'identity.json') != identity:
        raise ValueError('Synthetic B6m identity differs; use a new directory')
    atomic(folder/'identity.json', identity)
    results = []
    bank = [(name, text, None) for name, text in cases()]+[
        ('repeat-2pow16', '((0)(0010100))', 16), ('repeat-2pow33', '((0)(0010100))', 33)]
    for i, (name, text, repeat) in enumerate(bank):
        target = folder/name
        marker = target/'checkpoint.json'
        if marker.exists():
            saved = read(marker)
            if saved['identity'] != digest(identity) or any(sha(target/n) != h for n, h in saved['artifacts'].items()):
                raise ValueError('Synthetic checkpoint identity differs')
            result = read(target/'result.json')
        else:
            if target.exists() and any(target.iterdir()):
                raise ValueError('Preserve interrupted synthetic case; choose a fresh bank directory')
            result = one(target, text, guard, bool(i % 2), repeat, bool(i % 3 == 0))
            atomic(marker, dict(identity=digest(identity), artifacts={n: sha(target/n) for n in
                ('source.sqlite', 'plan.sqlite', 'analysis.sqlite', 'model.json', 'result.json')}))
        results.append(dict(name=name, **result)); progress(i+1, len(bank))
    by_name = {r['name']: r for r in results}
    if (len(by_name['heterotypic']['type_counts']) < 2 or by_name['wrong-bits']['mismatched'] != 1
            or by_name['repeat-2pow33']['core_count'] <= 2**32):
        raise ValueError('Synthetic activity/large-multiplicity gate failed')
    report = dict(passed=True, cases=results, HSI_reads=0,
        scope='literal stack and proof replay; code identity bound; no HSI execution follows')
    atomic(folder/'report.json', report)
    names = ['identity.json', 'report.json', *(f'{name}/{n}' for name, _, _ in bank for n in
             ('source.sqlite', 'plan.sqlite', 'analysis.sqlite', 'model.json', 'result.json', 'checkpoint.json'))]
    atomic(folder/'manifest.json', dict(schema='b6m-synthetic-v1', code=code,
        artifacts={n: sha(folder/n) for n in names}))
    return report
