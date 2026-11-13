"""Synthetic-only B6l capability bank, including literal P/AND witnesses."""
import re
import time

from . import fixed_policy as core
from . import fixed_policy_oracle as oracle
from .grammar_module_bank import word
from .module_mobility_disk import Store
from .runtime import atomic, digest, read, sha


def expand(g, node, ceiling=1_000_000):
    if g.summaries[node].chars > ceiling:
        raise ValueError('Literal synthetic expansion ceiling')
    tag, value = g.nodes[node]
    if tag == 0:
        return ''
    if tag in (1, 2):
        return '(' if tag == 1 else ')'
    if tag == 3:
        if value[1] not in (0, value[0]):
            raise ValueError('Nonuniform literal run')
        return ('1' if value[1] else '0')*value[0]
    if tag == 5:
        return ''.join(expand(g, child, ceiling) for child in value)
    raise ValueError('Opaque synthetic word')


def literal(depth, policy):
    prune = lambda s: re.sub(r'\(([01]+)\)', lambda m: '1' if set(m[1]) == {'1'} else '0', s)
    a, out = '0', {(0, 0): '(0)'}
    for n in range(1, depth+1):
        stage, parts = a, [a]
        for _ in range(n):
            parts.append('('+stage+')1'); stage = prune(stage)
        a = ''.join(parts)+'01'+'0'*policy[n-1]
        stage = a
        for j in range(n+1):
            out[n, j] = '('+stage+')'; stage = prune(stage)
    return out


def forest(store, node):
    length, pos, roots = store.g.summaries[node].chars, 0, []
    for k in range(length.bit_length()-1, -1, -1):
        if length & (1 << k):
            _, term = store.build(node, pos, k); roots.append(term); pos += 1 << k
    return roots


def one(folder, text, frozen, g, candidates, guard=lambda: None, skew=False):
    folder.mkdir(parents=True, exist_ok=True)
    source_g = word(text, skew)
    store = Store(folder/'source.sqlite', source_g, guard)
    roots = forest(store, source_g.root)
    masks = [store.term(i)[7] for i in roots]
    store.db.commit(); store.close()
    source = core.Source(folder/'source.sqlite', folder/'work.sqlite', guard)
    try:
        source.shapes(); compare = core.Compare(source, g)
        features = source.features(masks, len(text))
        desc = core.descriptor(features, frozen, masks, compare, candidates)
        actual = core.content_result(desc, roots, compare, candidates)
        source.work.commit()
    finally:
        source.close()
    og, oc, of = oracle.reference(frozen['depth'], frozen['threshold_chars'], frozen['policy'])
    if of != frozen:
        raise ValueError('Whole-word P and closed-form model identities differ')
    ref = oracle.Oracle(folder/'source.sqlite', folder/'oracle.sqlite', og, guard)
    try:
        expected = ref.classify(masks, roots, len(text), of, oc)
        if actual != expected:
            raise ValueError('Independent synthetic classification differs')
    finally:
        ref.close()
    atomic(folder/'result.json', actual)
    return dict(state=actual['state'], chars=len(text), H=features['H'], q=features['q'],
                result_sha256=sha(folder/'result.json'))


def cases():
    out = []
    for policy in ((2, 2, 2, 2), (1, 2, 1, 2), (2, 1, 2, 1)):
        g, roots, frozen = core.model(4, policy=policy)
        words = literal(4, policy)
        for key, text in words.items():
            if expand(g, roots[key]) != text:
                raise ValueError('Closed-form model differs from literal simultaneous P')
            out.append((f'p{"".join(map(str, policy))}-n{key[0]}-j{key[1]}', text, frozen,
                        'model-compatible-identical-word'))
    g, roots, frozen = core.model(2, policy=(1, 2))
    out.append(('cross-policy', literal(2, (2, 1))[2, 2], frozen, 'same-mask-content-mismatch'))
    text = literal(2, (1, 2))[2, 0]
    # Extra interior bit leaves maximum height and the final bit-run unchanged.
    out.append(('same-H-q-different-mask', text[:2]+'0'+text[2:], frozen, 'outside-model-mask'))
    out.extend([('outside-leaf', '(00000000)', frozen, 'outside-model-index'),
                ('outside-index', '('*25+'0'+')'*25, frozen, 'outside-model-index')])
    return out


def run(folder, code, guard=lambda: None, progress=lambda *a: None):
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(schema='b6l-synthetic-v1', code=code, model='no HSI input', cases=len(cases()))
    if (folder/'identity.json').exists() and read(folder/'identity.json') != identity:
        raise ValueError('Synthetic bank identity differs; use a new directory')
    atomic(folder/'identity.json', identity)
    results = []
    bank = cases()
    for index, (name, text, frozen, state) in enumerate(bank):
        target = folder/name
        # A synthetic bank is short; committed cases resume by complete artifact identity.
        marker = target/'checkpoint.json'
        if marker.exists():
            saved = read(marker)
            files = saved['artifacts']
            if saved['identity'] != digest(identity) or any(sha(target/n) != h for n, h in files.items()):
                raise ValueError('Synthetic checkpoint differs')
            result = saved['result']
        else:
            if target.exists() and any(target.iterdir()):
                raise ValueError('Interrupted synthetic case retained; choose a fresh bank directory')
            g, roots, _ = core.model(frozen['depth'], policy=frozen['policy'])
            result = one(target, text, frozen, g, roots, guard, bool(index % 2))
            if result['state'] != state:
                raise ValueError('Synthetic activity/control state differs: '+name)
            files = {n: sha(target/n) for n in ('source.sqlite', 'result.json')}
            atomic(marker, dict(identity=digest(identity), artifacts=files, result=result))
        if result['state'] != state:
            raise ValueError('Resumed capability result differs')
        results.append(dict(name=name, **result)); progress(index+1, len(bank))
    g, roots, frozen = core.model()
    og, oroots, of = oracle.reference()
    if frozen != of or len(roots) != 253 or frozen['leaf_lengths'][-1] <= 0:
        raise ValueError('Full 253-type compressed-model reference differs')
    for key in roots:
        if g.summaries[roots[key]] != og.summaries[oroots[key]]:
            raise ValueError('Full-model summary differs')
    profile = folder/'compressed-profile'
    if not (profile/'checkpoint.json').exists():
        if profile.exists() and any(profile.iterdir()):
            raise ValueError('Interrupted compressed profile retained; choose a fresh bank')
        profile.mkdir()
        start = time.monotonic()
        store = Store(profile/'source.sqlite', g, guard)
        content = forest(store, roots[12, 0]); masks = [store.term(i)[7] for i in content]
        count = store.next_term; store.db.commit(); store.close()
        source = core.Source(profile/'source.sqlite', profile/'work.sqlite', guard)
        try:
            source.shapes(); compare = core.Compare(source, g)
            f = source.features(masks, g.summaries[roots[12, 0]].chars)
            actual = core.content_result(core.descriptor(f, frozen, masks, compare, roots), content, compare, roots)
        finally:
            source.close()
        ref = oracle.Oracle(profile/'source.sqlite', profile/'oracle.sqlite', og, guard)
        try:
            if actual != ref.classify(masks, content, f['chars'], of, oroots):
                raise ValueError('Compressed independent exact word profile differs')
        finally:
            ref.close()
        if actual['state'] != 'model-compatible-identical-word':
            raise ValueError('Compressed positive profile did not match')
        atomic(profile/'result.json', dict(state=actual['state'], chars=f['chars'], canonical_terms=count,
                                          elapsed_seconds=time.monotonic()-start, literal_expansion=False))
        atomic(profile/'checkpoint.json', dict(identity=digest(identity),
            artifacts={n: sha(profile/n) for n in ('source.sqlite', 'result.json')}))
    cp = read(profile/'checkpoint.json')
    if cp['identity'] != digest(identity) or any(sha(profile/n) != h for n, h in cp['artifacts'].items()):
        raise ValueError('Compressed profile checkpoint differs')
    report = dict(passed=True, cases=results, model_types=len(roots),
                  literal_P_and_independent_comparison=True, HSI_reads=0,
                  compressed_profile=read(profile/'result.json'),
                  model_max_chars=max(g.summaries[r].chars for r in roots.values()),
                  note='Full-depth profile compares construction summaries; exact word oracle is exercised on small policies.')
    atomic(folder/'report.json', report)
    names = ['identity.json', 'report.json', *(str(p.relative_to(folder)).replace('\\', '/')
             for p in folder.glob('*/checkpoint.json'))]
    manifest = dict(schema='b6l-synthetic-v1', code=code,
                    artifacts={n: sha(folder/n) for n in sorted(names)})
    atomic(folder/'manifest.json', manifest)
    return report
