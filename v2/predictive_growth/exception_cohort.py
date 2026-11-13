"""B6ad fixed-cohort recovery and matched replacements; reuse B6q/B6s kernels."""
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import groupby
import json

from .historical_bridge_certificate import Reader, require, model_text, differences


def sha(text):
    return hashlib.sha256(text.encode('ascii')).hexdigest().upper()


def select(classes, exception_rows, occurrence_rows):
    descriptors = {c['key']: c for c in classes}
    cases = []
    for row in sorted(exception_rows, key=lambda r: (int(r['ell']), r['class_key'])):
        c = descriptors[row['class_key']]
        for key in ('ell', 'chars', 'bits', 'score_id', 'grammar_root', 'mismatched_cores'):
            require(c[key] == int(row[key]), 'Inventory descriptor: '+key)
        members = sorted((r for r in occurrence_rows if r['class_key'] == c['key']),
                         key=lambda r: (int(r['start_char']), r['member']))
        require(len(members) == int(row['labelled_occurrences']), 'Inventory member count')
        for m in members:
            for key in ('score_id', 'grammar_root', 'mismatched_cores'):
                require(int(m[key]) == c[key], 'Member binding: '+key)
            require(int(m['stop_char'])-int(m['start_char']) == c['chars'], 'Member length')
            require(int(m['stop_bit'])-int(m['start_bit']) == c['bits'], 'Member bits')
        cases.append(dict(descriptor=c, members=members))
    require(len({m['member'] for x in cases for m in x['members']}) == len(occurrence_rows),
            'Duplicate or omitted members')
    return dict(cases=cases, control=descriptors['b24-c0000'])


def recover(reader, descriptor, mg, types, mismatch=True):
    result = reader.recover(descriptor, mismatch)
    grammar = reader.grammar(descriptor['grammar_root'])
    require((grammar['chars'], grammar['bits']) == (descriptor['chars'], descriptor['bits']),
            'Macro grammar dimensions')
    result['content_roots'] = json.loads(reader.row('scores', descriptor['score_id'])['roots'])
    for c in result['cores']:
        root = types[tuple(c['type'])]
        require((mg.summaries[root].chars, mg.summaries[root].bits) == (c['chars'], c['bits']),
                'Model/core dimensions')
        if c['chars'] > 65536:
            c['recovery'] = 'unresolved-core-character-ceiling'
            continue
        actual, ideal = reader.expand(c['roots']), model_text(mg, root)
        delta = differences(actual, ideal)
        require(bool(delta) == mismatch, 'Stored mismatch verdict')
        if mismatch:
            first, witness = delta[0], c['witness']
            require((first['offset_char'], first['source'], first['model']) ==
                    (witness['offset_char'], witness['source_symbol'], witness['model_symbol']),
                    'Complete comparison/first witness')
            require(reader.rank(c['roots'], first['offset_char']) == first['offset_bit'], 'Core bit rank')
        c.update(recovery='complete', actual=actual, ideal=ideal, differences=delta,
                 actual_sha256=sha(actual), ideal_sha256=sha(ideal),
                 actual_ones=actual.count('1'), ideal_ones=ideal.count('1'))
    return result


class SavedReader(Reader):
    """Replay only captured point-query records; cannot open a database."""
    def __init__(self, records, guard=lambda: None):
        self.guard, self.data = guard, {}
        for item in records:
            key = item['table'], item['row']['id']
            require(key not in self.data or self.data[key] == item['row'], 'Conflicting saved row')
            self.data[key] = item['row']
        self.term = lru_cache(4096)(self._term)

    def row(self, table, ident):
        self.guard()
        require((table, ident) in self.data, 'Missing saved query row')
        return self.data[table, ident]

    def close(self):
        self.term.cache_clear()


def catalogue(selection, recovered):
    physical, slots, pending = {}, [], []
    for case in selection['cases']:
        desc, members = case['descriptor'], case['members']
        if desc['key'] not in recovered:
            pending.extend(dict(member=m['member'], class_key=desc['key'], count=desc['mismatched_cores'],
                                reason='recovery-not-completed') for m in members)
            continue
        result = recovered[desc['key']]
        for m in members:
            require(json.loads(m['content_roots']) == result['content_roots'], 'Member content roots')
            first = min(c['start_char']+c['witness']['offset_char'] for c in result['cores'])
            require(first == int(m['first_offset_char']) and
                    first+int(m['start_char']) == int(m['first_difference_global_char']), 'Member witness alignment')
            for c in result['cores']:
                a, b = int(m['start_char'])+c['start_char'], int(m['start_char'])+c['stop_char']
                bit = int(m['start_bit'])+c['start_bit']
                slot = dict(member=m['member'], class_key=desc['key'], ell=desc['ell'],
                            score_id=c['score_id'], start_char=a, stop_char=b, start_bit=bit)
                if c['recovery'] != 'complete':
                    pending.append(dict(slot, count=1, reason=c['recovery']))
                    continue
                key = (a, b)
                if key not in physical:
                    physical[key] = dict(id=f'core-{len(physical):03d}', start_char=a, stop_char=b,
                        start_bit=bit, type=c['type'], actual=c['actual'], ideal=c['ideal'],
                        actual_sha256=c['actual_sha256'], ideal_sha256=c['ideal_sha256'],
                        differences=c['differences'], labels=[])
                p = physical[key]
                require((bit,c['type'],c['actual'],c['ideal']) ==
                        (p['start_bit'],p['type'],p['actual'],p['ideal']), 'Shared support disagreement')
                slot['physical_id'] = p['id']
                p['labels'].append(dict(member=m['member'], class_key=desc['key'], ell=desc['ell']))
                slots.append(slot)
    values, edges = list(physical.values()), []
    for i, a in enumerate(values):
        for b in values[i+1:]:
            if max(a['start_char'],b['start_char']) < min(a['stop_char'],b['stop_char']):
                kind = 'containment' if ((a['start_char'] <= b['start_char'] and b['stop_char'] <= a['stop_char'])
                    or (b['start_char'] <= a['start_char'] and a['stop_char'] <= b['stop_char'])) else 'overlap'
                edges.append(dict(a=a['id'], b=b['id'], kind=kind))
    return dict(physical=values, slots=slots, pending=pending, support_edges=edges)


def eligible(actual, ideal):
    return (len(actual) == len(ideal) > 2 and actual[0] == ideal[0] == '(' and
            actual[-1] == ideal[-1] == ')' and set(actual[1:-1]+ideal[1:-1]) <= {'0','1'}
            and '0' in actual and '0' in ideal)


def markov_counts(bits):
    return dict(ones=bits.count('1'), first=bits[:1], last=bits[-1:],
                pairs=dict(Counter(a+b for a,b in zip(bits,bits[1:]))))


def controls(actual):
    require(eligible(actual, actual), 'Controls require a zero-containing leaf')
    bits, result = actual[1:-1], []
    for family in ('density', 'markov1'):
        for rep in range(4):
            prefix = f'B6ad-v1:{sha(actual)}:{family}:{rep}:'
            def permute(values, stream):
                return [values[i] for i in sorted(range(len(values)), key=lambda i:
                        hashlib.sha256((prefix+stream+':'+str(i)).encode('ascii')).digest())]
            if family == 'density':
                changed = ''.join(permute(bits, 'bits'))
            else:
                runs = [(bit,len(list(group))) for bit,group in groupby(bits)]
                lengths = {bit: iter(permute([n for b,n in runs if b == bit], bit)) for bit in '01'}
                changed = ''.join(bit*next(lengths[bit]) for bit,_ in runs)
                require(markov_counts(changed) == markov_counts(bits), 'Markov control changed counts')
            require(len(changed) == len(bits) and changed.count('1') == bits.count('1'), 'Density control')
            result.append(dict(label=f'{family}-{rep}', family=family, replicate=rep,
                               replacement='('+changed+')', sha256=sha('('+changed+')')))
    return result
