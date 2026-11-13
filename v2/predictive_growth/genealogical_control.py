"""B6eg: fixed-slot conditional assignment families, not ancestry inference."""
from collections import Counter
from fractions import Fraction

LEVELS = (
    dict(name='C0', relations=[], anchors={}, expected=36, gate='viable'),
    dict(name='C1', relations=[(0,4)], anchors={}, expected=18, gate='viable'),
    dict(name='C2', relations=[(0,4),(2,6)], anchors={}, expected=10, gate='viable'),
    dict(name='C3', relations=[(0,4),(2,6),(0,2)], anchors={}, expected=2, gate='score-constant'),
    dict(name='C4', relations=[(0,4),(2,6),(0,2)], anchors={0:0}, expected=1, gate='locked'),
)


def classes(size, relations):
    if not 1 <= size <= 8:
        raise ValueError('Bounded slot domain')
    parent=list(range(size))
    def find(i):
        while parent[i]!=i:
            i=parent[i]
        return i
    for a,b in relations:
        if not (type(a) is int and type(b) is int and 0<=a<size and 0<=b<size):
            raise ValueError('Copy relation endpoint')
        ra,rb=find(a),find(b)
        parent[max(ra,rb)]=min(ra,rb)
    return [tuple(i for i in range(size) if find(i)==r) for r in sorted({find(i) for i in range(size)})]


def compatible(assignment, relations, anchors):
    if not assignment or len(assignment)>8 or any(type(x) is not int or x not in (0,1) for x in assignment):
        raise ValueError('Assignment alphabet/domain')
    for group in classes(len(assignment),relations):
        if len({assignment[i] for i in group})!=1:
            return False
    for i,value in anchors.items():
        if not (type(i) is int and 0<=i<len(assignment) and type(value) is int and value in (0,1)):
            raise ValueError('Anchor domain')
        if assignment[i]!=value:
            return False
    return True


def gate(assignments, values, observed, unresolved=False):
    if unresolved:
        return 'unresolved'
    if not assignments:
        return 'invalid-empty'
    if tuple(observed) not in {tuple(a) for a in assignments}:
        return 'invalid-observed-outside'
    if len(assignments)!=len(values) or any(v is None for v in values):
        return 'invalid-score-support'
    if len(assignments)==1:
        return 'locked'
    return 'score-constant' if len(set(values))==1 else 'viable'


def primary(record):
    observations=record['observations']
    if observations[0]['lag']!=1:
        raise ValueError('Fixed primary lag1')
    ratio=observations[0]['same']
    if ratio is None:
        return None
    return Fraction(ratio['numerator'],ratio['denominator'])


def filter_level(records, level, observed):
    if not records or len(records)>256:
        raise ValueError('Bounded complete input catalog')
    keys=[tuple(r['assignment']) for r in records]
    if len(set(keys))!=len(keys):
        raise ValueError('Duplicate origin assignment')
    selected=[r for r in records if compatible(r['assignment'],level['relations'],level['anchors'])]
    values=[primary(r) for r in selected]
    result=gate([r['assignment'] for r in selected],values,observed)
    counts=Counter(values)
    if None in counts:
        raise ValueError('Undefined score domain')
    return dict(level=level['name'],relations=level['relations'],anchors=level['anchors'],
                classes=classes(len(observed),level['relations']),assignments=[r['assignment'] for r in selected],
                feasible=len(selected),gate=result,
                spectrum=[dict(numerator=x.numerator,denominator=x.denominator,assignments=count) for x,count in sorted(counts.items())],
                fixed_slot_observable=True,recorded_pairs_relabelled=False)
