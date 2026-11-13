"""B6m complete per-band accounting; no decomposition or equality decisions."""
import json

from . import fixed_policy_io as old


STATES = ('core-free', 'single-type', 'heterotypic')
MODES = ('dyadic', 'inline', 'reference')


def ordered(classes, rows, ell):
    first = {}
    for r in rows:
        first[r['class_key']] = min(first.get(r['class_key'], r['start_char']), r['start_char'])
    return sorted((c for c in classes if c['ell'] == ell), key=lambda c: first[c['key']])


def descriptor(node, pid, gid):
    if node is None:
        raise ValueError('Empty macro word is outside the bound census')
    fields = ('chars', 'bits', 'core_chars', 'core_bits', 'cores', 'types')
    d = {k: node[k] for k in fields}
    d.update(plan_id=pid, grammar_root=gid, fringe_chars=node['chars']-node['core_chars'],
             fringe_bits=node['bits']-node['core_bits'], distinct_types=len(node['types']),
             composition=STATES[0 if not node['cores'] else 1 if len(node['types']) == 1 else 2])
    if min(d['fringe_chars'], d['fringe_bits']) < 0 or sum(d['types'].values()) != d['cores']:
        raise ValueError('Core/fringe accounting differs')
    return d


def answer(desc, sid, row):
    matched, mismatched, witness = row
    if matched+mismatched != desc['cores'] or bool(mismatched) != (witness != 'null'):
        raise ValueError('Content result core partition differs')
    return dict(desc, score_id=sid, matched_cores=matched, mismatched_cores=mismatched,
                first_difference=json.loads(witness),
                activity_eligible=desc['distinct_types'] >= 2 and mismatched == 0)


def readout(classes, rows, answers, costs, levels):
    if set(answers) != {c['key'] for c in classes}:
        raise ValueError('Complete class domain differs')
    output = []
    for r in rows:
        a = answers[r['class_key']]
        if (r['stop_char']-r['start_char'], r['stop_bit']-r['start_bit']) != (a['chars'], a['bits']):
            raise ValueError('Outer occurrence character/bit domain differs')
        entry = {k: v for k, v in r.items() if k != 'components'}
        entry.update(a)
        witness = a['first_difference']
        entry['first_difference_global_char'] = r['start_char']+witness['offset_char'] if witness else None
        output.append(entry)
    bands = []
    totals = ('chars', 'bits', 'core_chars', 'core_bits', 'fringe_chars', 'fringe_bits', 'cores')
    for ell in levels:
        group = [answers[c['key']] for c in classes if c['ell'] == ell]
        occurrences = [r for r in output if r['ell'] == ell]
        bit_classes = [a for a in group if a['bits']]
        def aggregate(values):
            return {k: sum(a[k] for a in values) for k in totals}
        def fraction(a, b):
            return None if not b else a/b
        def weighted(values):
            counts = aggregate(values)
            return dict(counts, core_char_fraction=fraction(counts['core_chars'], counts['chars']),
                        core_bit_fraction=fraction(counts['core_bits'], counts['bits']))
        bands.append(dict(ell=ell, classes=len(group), occurrences=len(occurrences),
            class_weighting=dict(mean_core_char_fraction=None if not group else sum(a['core_chars']/a['chars'] for a in group)/len(group),
                mean_core_bit_fraction=None if not bit_classes else sum(a['core_bits']/a['bits'] for a in bit_classes)/len(bit_classes),
                bit_fraction_class_denominator=len(bit_classes),
                **weighted(group)), labelled_occurrence_weighting=weighted(occurrences),
            states={s: dict(classes=sum(a['composition'] == s for a in group),
                            occurrences=sum(a['composition'] == s for a in occurrences)) for s in STATES},
            content_mismatch_classes=sum(a['mismatched_cores'] > 0 for a in group),
            activity_eligible_classes=sum(a['activity_eligible'] for a in group),
            activity_eligible_occurrences=sum(a['activity_eligible'] for a in occurrences),
            mask_description_costs=costs[str(ell)]))
    summary = dict(schema='b6m-readout-v1', outcome='descriptive-recursive-core-fringe-completed',
        classes=len(classes), occurrences=len(rows), bands=bands,
        activity='at least two distinct complete types AND zero core content mismatches; no action executed',
        supports='ordered grammar DAG; CAT offsets are cumulative chars/bits; outer rows give absolute origins',
        coverage='per band only; bands overlap and are never pooled',
        fringe='all uncovered positions retained; bit values unpredicted, not reconstructed',
        scope='retrospective structural description, not ancestry, significance, emergence or B24 transfer')
    return summary, output


def tables(run, classes, rows, answers, costs, levels):
    from .runtime import atomic
    summary, output = readout(classes, rows, answers, costs, levels)
    atomic(run/'summary.json', summary)
    atomic(run/'classes.json', [dict(key=c['key'], ell=c['ell'], **answers[c['key']]) for c in classes])
    atomic(run/'occurrences.csv', old.csv_bytes(output))
    return summary
