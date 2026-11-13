"""B6n compact first-witness inventory. No source reader, SQL or word oracle."""
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import stat
import time

import psutil


PREPARE = 'B23_prepare_20261019'
ANALYSE = PREPARE + '_analyse'
REVIEW = ANALYSE + '_review_patch1.json'
RECONCILIATION = 'readout_20261026/reconciliation.json'
LEVELS = tuple(range(24, 40, 2))
ALLOWLIST = tuple([f'{ANALYSE}/{n}' for n in ('manifest.json', 'classes.json', 'occurrences.csv', 'summary.json')]
    + [f'{PREPARE}/{n}' for n in ('manifest.json', 'identity.json', 'classes.json', 'mask_freeze.json', 'model.json')]
    + [REVIEW, RECONCILIATION]
    + [f'{PREPARE}/inputs/band-{ell}/{n}' for ell in LEVELS for n in ('classes.json', 'modules.csv')])
ANCHORS = {
    f'{PREPARE}/manifest.json': 'B0A24F24B25EB7D85842B4034519EAF2EE2670CDA8A971DC5FEB785464712F34',
    f'{ANALYSE}/manifest.json': 'F952362A0101CA252BC3C52D76DBFB86B06628B2C9B454581CACEC5E46F4941C',
    REVIEW: 'AF8A1DA06F59D8ADB3F34F9E7FD2519B5B0D56BD6DFF2E5B07F8F8333BC863E1',
    RECONCILIATION: '87894F4893504505DA4D9B34970B52723DA3A56CF153277FCAEC375DE4F4DA31',
}
EXPECTED = dict(classes=668, occurrences=5900, root_controls=34,
    mismatch_classes=34, mismatch_occurrences=61, activity_eligible_classes=600,
    activity_eligible_occurrences=1080, first_witness_positions=32,
    class_mismatched_cores=36, occurrence_mismatched_cores=65)
DESCRIPTOR = ('chars', 'bits', 'core_chars', 'core_bits', 'fringe_chars', 'fringe_bits',
              'cores', 'types', 'distinct_types', 'composition', 'plan_id', 'grammar_root')
ANSWER = DESCRIPTOR + ('score_id', 'matched_cores', 'mismatched_cores', 'first_difference', 'activity_eligible')
LOCATION = ('module', 'start_char', 'stop_char', 'start_bit', 'stop_bit', 'ones')
SCOPE = ('First witnesses only; labelled rows and bands overlap. Reference identity is not '
         'historical ancestry, cause, independent replication or a complete error census.')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, 'Invalid integer: ' + label)
    return value


def canonical(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest().upper()


def json_value(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            require(key not in out, 'Duplicate JSON key: ' + key)
            out[key] = value
        return out
    def constant(value):
        raise ValueError('Non-finite JSON value: ' + value)
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


@dataclass(frozen=True)
class Limits:
    seconds: float = 60
    rss_bytes: int = 256 << 20
    file_bytes: int = 16 << 20
    total_bytes: int = 64 << 20

    def check(self):
        require(math.isfinite(self.seconds) and self.seconds > 0, 'Invalid time limit')
        for name in ('rss_bytes', 'file_bytes', 'total_bytes'):
            integer(getattr(self, name), name, 1)


class ResourceLimit(ValueError):
    """An incomplete resource-bounded inventory, never a scientific failure."""


class Guard:
    def __init__(self, limits):
        limits.check()
        self.limits, self.started = limits, time.monotonic()
        self.process, self.peak = psutil.Process(), 0

    def check(self):
        info = self.process.memory_info()
        self.peak = max(self.peak, info.rss, getattr(info, 'peak_wset', 0))
        if time.monotonic() - self.started > self.limits.seconds:
            raise ResourceLimit('Time limit exceeded; preserve this run')
        if self.peak > self.limits.rss_bytes:
            raise ResourceLimit('RAM limit exceeded; preserve this run')

    def status(self):
        return dict(elapsed_seconds=time.monotonic() - self.started, peak_rss_bytes=self.peak, workers=1)


class CompactInputs:
    """Stat every allowlisted input before opening one; never follow manifest paths."""
    def __init__(self, root, guard):
        self.root, self.guard = Path(root).resolve(strict=True), guard
        require(self.root.is_dir(), 'Input root is not a directory')
        self.paths, self.sizes, self.hashes, self.opened = {}, {}, {}, []
        for relative in ALLOWLIST:
            guard.check()
            path = self.root / relative
            require(path.resolve(strict=True).is_relative_to(self.root), 'Input escaped allowlist root: ' + relative)
            for part in (path, *path.parents):
                if part == self.root:
                    break
                linked = part.is_symlink() or bool(getattr(part.lstat(), 'st_file_attributes', 0)
                                                  & stat.FILE_ATTRIBUTE_REPARSE_POINT)
                require(not linked, 'Linked input: ' + relative)
            require(path.is_file(), 'Not a regular input file: ' + relative)
            size = path.stat().st_size
            require(size <= guard.limits.file_bytes, 'Input file exceeds size limit: ' + relative)
            self.paths[relative], self.sizes[relative] = path, size
        require(sum(self.sizes.values()) <= guard.limits.total_bytes, 'Total input size limit exceeded')

    def read(self, relative):
        require(relative in self.paths, 'Non-allowlisted read: ' + relative)
        self.guard.check()
        path = self.paths[relative]
        require(path.resolve(strict=True) == path and not path.is_symlink(), 'Input path changed: ' + relative)
        with path.open('rb') as stream:
            raw = stream.read(self.guard.limits.file_bytes + 1)
        self.opened.append(relative)
        require(len(raw) == self.sizes[relative], 'Input changed size: ' + relative)
        actual = digest(raw)
        if relative in self.hashes:
            require(self.hashes[relative] == actual, 'Input changed between reads: ' + relative)
        self.hashes[relative] = actual
        self.guard.check()
        return raw


def csv_rows(raw, fields):
    reader = csv.DictReader(io.StringIO(raw.decode('utf-8'), newline=''))
    require(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames))
            and set(reader.fieldnames) == set(fields), 'CSV schema differs')
    for row in reader:
        require(None not in row and all(v is not None for v in row.values()), 'Malformed CSV row')
        yield row


def csv_int(value):
    require(value.isascii() and value.isdecimal(), 'Invalid CSV integer: ' + value)
    return int(value)


def bindings(inputs, anchors, expected):
    values = {}
    for relative, wanted in anchors.items():
        raw = inputs.read(relative)
        require(digest(raw) == wanted, 'Frozen anchor differs: ' + relative)
        values[relative] = json_value(raw)
    pm, am = (values[f'{p}/manifest.json'] for p in (PREPARE, ANALYSE))
    require(pm['schema'] == 'b6m-prepare-v1' and am['schema'] == 'b6m-analyse-v1', 'Manifest schema differs')
    review = values[REVIEW]
    require(review['status'] == 'verified' and review['manifest_sha256'] == anchors[f'{ANALYSE}/manifest.json']
        and review['prepared_manifest_sha256'] == anchors[f'{PREPARE}/manifest.json'], 'Review identity binding differs')
    require(review['result_artifacts'] == am['artifacts'] and review['producer_code'] == am['code'],
            'Review artifact/code binding differs')
    for relative in ALLOWLIST:
        if relative in values:
            continue
        run, name = relative.split('/', 1)
        manifest = pm if run == PREPARE else am
        raw = inputs.read(relative)
        require(digest(raw) == manifest['artifacts'][name], 'Frozen compact hash differs: ' + relative)
        values[relative] = raw if relative.endswith('.csv') else json_value(raw)
    identity, freeze = (values[f'{PREPARE}/{n}.json'] for n in ('identity', 'mask_freeze'))
    require(identity['schema'] == 'b6m-source-v1' and identity['levels'] == list(LEVELS), 'Source schema/domain differs')
    # These are recorded historical fields, not measurements of this reader's I/O.
    source_sha = identity['source_database_sha256']
    require(isinstance(source_sha, str) and len(source_sha) == 64
            and all(c in '0123456789ABCDEF' for c in source_sha), 'Invalid source identity')
    require(freeze['identity'] == inputs.hashes[f'{PREPARE}/identity.json']
        and freeze['classes_sha256'] == inputs.hashes[f'{PREPARE}/classes.json']
        and freeze['costs_sha256'] == pm['artifacts']['costs.json']
        and freeze['plan_database_sha256'] == pm['artifacts']['plan.sqlite']
        and freeze['content_comparisons_performed'] == 0, 'Mask freeze binding differs')
    reconciliation = values[RECONCILIATION]
    require(reconciliation['status'] == 'reconciled', 'Missing compact reconciliation')
    prefix = 'hsi_agents_project/results/hsi_v2/recursive_core_fringe/'
    for relative, actual in inputs.hashes.items():
        recorded = reconciliation['sources'].get(prefix + relative)
        if recorded is not None:
            require(recorded == actual, 'Reconciliation identity differs: ' + relative)
    for key in ('classes', 'occurrences'):
        require(identity[key] == review[key] == expected[key], 'Verified domain count differs: ' + key)
    return values, source_sha


def corpus(values, guard):
    classes, rows = {}, {}
    for ell in LEVELS:
        guard.check()
        prefix = f'{PREPARE}/inputs/band-{ell}/'
        band_rows = []
        for raw in csv_rows(values[prefix + 'modules.csv'], LOCATION + ('components',)):
            row = {k: csv_int(raw[k]) for k in LOCATION}
            require(row['module'] == len(band_rows), 'Duplicate or non-contiguous module join')
            require(row['stop_char'] > row['start_char'] and row['stop_bit'] >= row['start_bit']
                and row['ones'] <= row['stop_bit'] - row['start_bit'], 'Invalid outer coordinates')
            parts = json_value(raw['components'])
            require(isinstance(parts, list) and parts, 'Missing ordered components')
            for part in parts:
                require(set(part) == {'level', 'proof', 'content_root', 'mask_root'}, 'Component schema differs')
                for key, val in part.items():
                    integer(val, 'component ' + key)
                require(part['level'] <= 63, 'Component level outside bounded integer domain')
            require(sum(1 << p['level'] for p in parts) == row['stop_char'] - row['start_char'],
                    'Component coverage differs')
            row.update(ell=ell, components=parts)
            band_rows.append(row)
        members = set()
        source_classes = values[prefix + 'classes.json']
        require(isinstance(source_classes, list), 'Census class schema differs')
        for index, c in enumerate(source_classes):
            key = f'b{ell}-c{index:04d}'
            integer(c['chars'], 'census chars', 1)
            require(len(c['contents']) == 1 and c['modules'], 'Census content class is not flat')
            content = c['contents'][0]
            require(content['count'] == len(c['modules']) and content['representative_module'] in c['modules'],
                    'Census representative/count differs')
            require(isinstance(c['mask_roots'], list) and isinstance(content['roots'], list), 'Invalid root tuples')
            for root in c['mask_roots'] + content['roots']:
                integer(root, 'canonical root')
            classes[key] = dict(ell=ell, chars=c['chars'], masks=c['mask_roots'], roots=content['roots'], modules=c['modules'])
            for module in c['modules']:
                integer(module, 'member module')
                require(module not in members and module < len(band_rows), 'Duplicate or missing class/module join')
                members.add(module)
                row = band_rows[module]
                require([p['mask_root'] for p in row['components']] == c['mask_roots']
                    and [p['content_root'] for p in row['components']] == content['roots']
                    and row['stop_char'] - row['start_char'] == c['chars'], 'Class/component root binding differs')
                row['class_key'] = key
                rows[ell, module] = row
        require(members == set(range(len(band_rows))), 'Incomplete census partition')
    return classes, rows


def validate_answers(values, classes, rows, guard):
    model = values[f'{PREPARE}/model.json']
    require(set(model) == {'frozen', 'nodes', 'roots'}, 'Model schema differs')
    types = {f'{t["n"]},{t["j"]}' for t in model['frozen']['types']}
    require(len(types) == len(model['frozen']['types']) == len(model['roots']), 'Model type domain differs')
    require({f'{t["n"]},{t["j"]}' for t in model['roots']} == types, 'Model root/type binding differs')
    for root in model['roots']:
        integer(root['node'], 'model root')
        require(root['node'] < len(model['nodes']), 'Model root outside frozen graph')
    prepared = values[f'{PREPARE}/classes.json']
    require(set(prepared) == set(classes), 'Prepared class domain differs')
    answers = {}
    for a in values[f'{ANALYSE}/classes.json']:
        guard.check()
        require(set(a) == set(ANSWER) | {'key', 'ell'}, 'Analysis class schema differs')
        key = a['key']
        require(key in classes and key not in answers, 'Duplicate or missing analysis class join')
        c = classes[key]
        require(a['ell'] == c['ell'] and a['chars'] == c['chars'], 'Analysis class identity differs')
        require({k: a[k] for k in DESCRIPTOR} == prepared[key], 'Prepared descriptor/ID binding differs')
        for k in set(ANSWER) - {'types', 'composition', 'first_difference', 'activity_eligible'}:
            integer(a[k], k)
        require(a['cores'] == a['matched_cores'] + a['mismatched_cores'], 'Core content partition differs')
        require(a['chars'] == a['core_chars'] + a['fringe_chars']
            and a['bits'] == a['core_bits'] + a['fringe_bits'] and a['bits'] <= a['chars'], 'Character/bit partition differs')
        require(set(a['types']) <= types and len(a['types']) == a['distinct_types'], 'Unknown/incorrect core types')
        for val in a['types'].values():
            integer(val, 'type multiplicity', 1)
        require(sum(a['types'].values()) == a['cores'], 'Type multiplicity differs')
        composition = 'core-free' if not a['cores'] else 'single-type' if len(a['types']) == 1 else 'heterotypic'
        require(a['composition'] == composition, 'Composition state differs')
        require(type(a['activity_eligible']) is bool and a['activity_eligible'] ==
                (a['distinct_types'] >= 2 and a['mismatched_cores'] == 0), 'Eligibility differs')
        w = a['first_difference']
        require((w is not None) == (a['mismatched_cores'] > 0), 'Witness/mismatch binding differs')
        if w is not None:
            require(set(w) == {'kind', 'offset_char', 'source_symbol', 'model_symbol'} and w['kind'] == 'symbol',
                    'Witness schema differs')
            integer(w['offset_char'], 'first witness offset')
            require(w['offset_char'] < a['chars'] and {w['source_symbol'], w['model_symbol']} == {'0', '1'},
                    'Witness support/symbols differ')
        answers[key] = a
    require(set(answers) == set(classes), 'Analysis omitted classes')
    seen = set()
    fields = set(ANSWER) | set(LOCATION) | {'class_key', 'ell', 'first_difference_global_char'}
    for raw in csv_rows(values[f'{ANALYSE}/occurrences.csv'], fields):
        guard.check()
        entry = {}
        for k, val in raw.items():
            if k in ('types', 'first_difference', 'first_difference_global_char'):
                entry[k] = json_value(val)
            elif k == 'activity_eligible':
                require(val in ('True', 'False'), 'Invalid CSV boolean')
                entry[k] = val == 'True'
            elif k in ('composition', 'class_key'):
                entry[k] = val
            else:
                entry[k] = csv_int(val)
        key = entry['ell'], entry['module']
        require(key in rows and key not in seen, 'Duplicate or missing occurrence join')
        seen.add(key)
        row = rows[key]
        require(all(entry[k] == row[k] for k in LOCATION + ('class_key', 'ell')), 'Occurrence metadata/coordinates differ')
        a = answers[row['class_key']]
        require(all(entry[k] == a[k] for k in ANSWER), 'Occurrence class payload differs')
        require(entry['stop_bit'] - entry['start_bit'] == a['bits'], 'Occurrence bit support differs')
        w = a['first_difference']
        require(entry['first_difference_global_char'] == (row['start_char'] + w['offset_char'] if w else None),
                'Global witness coordinate differs')
    require(seen == set(rows), 'Analysis omitted occurrences')
    return answers


def aggregate(answers, rows):
    totals = ('chars', 'bits', 'core_chars', 'core_bits', 'fringe_chars', 'fringe_bits', 'cores')
    bands = []
    for ell in LEVELS:
        ac = [a for a in answers.values() if a['ell'] == ell]
        ar = [answers[r['class_key']] for r in rows.values() if r['ell'] == ell]
        bands.append(dict(ell=ell, classes=len(ac), occurrences=len(ar),
            content_mismatch_classes=sum(a['mismatched_cores'] > 0 for a in ac),
            activity_eligible_classes=sum(a['activity_eligible'] for a in ac),
            activity_eligible_occurrences=sum(a['activity_eligible'] for a in ar),
            class_weighting={k: sum(a[k] for a in ac) for k in totals},
            labelled_occurrence_weighting={k: sum(a[k] for a in ar) for k in totals},
            states={s: dict(classes=sum(a['composition'] == s for a in ac),
                            occurrences=sum(a['composition'] == s for a in ar))
                    for s in ('core-free', 'single-type', 'heterotypic')}))
    return bands


def inventory(values, source_sha, guard, expected=EXPECTED):
    classes, rows = corpus(values, guard)
    answers = validate_answers(values, classes, rows, guard)
    counts = dict(classes=len(classes), occurrences=len(rows),
        root_controls=sum(a['cores'] == 1 and a['core_chars'] == a['chars'] and not a['mismatched_cores'] for a in answers.values()),
        mismatch_classes=sum(a['mismatched_cores'] > 0 for a in answers.values()),
        mismatch_occurrences=sum(answers[r['class_key']]['mismatched_cores'] > 0 for r in rows.values()),
        activity_eligible_classes=sum(a['activity_eligible'] for a in answers.values()),
        activity_eligible_occurrences=sum(answers[r['class_key']]['activity_eligible'] for r in rows.values()),
        class_mismatched_cores=sum(a['mismatched_cores'] for a in answers.values()),
        occurrence_mismatched_cores=sum(answers[r['class_key']]['mismatched_cores'] for r in rows.values()))
    summary = values[f'{ANALYSE}/summary.json']
    require(summary['schema'] == 'b6m-readout-v1' and summary['classes'] == len(classes)
            and summary['occurrences'] == len(rows), 'Readout summary domain differs')
    bands = aggregate(answers, rows)
    require(len(summary['bands']) == len(bands), 'Readout band domain differs')
    for old, new in zip(summary['bands'], bands):
        for k, value in new.items():
            if k in ('class_weighting', 'labelled_occurrence_weighting'):
                require(all(old[k][t] == v for t, v in value.items()), 'Readout weighted totals differ')
            else:
                require(old[k] == value, 'Readout band summary differs: ' + k)
    exceptions, occurrences, groups = [], [], {}
    group_specs = {
        'point': ('first_difference_global_char',),
        'outer_interval': ('start_char', 'stop_char'),
        'component_address': ('content_root', 'component_level', 'offset_inside_component_char'),
        'component_proof': ('proof',),
        'content_roots': ('content_roots',), 'mask_roots': ('mask_roots',),
        'plan_reference': ('plan_id',), 'grammar_reference': ('grammar_root',), 'score_reference': ('score_id',),
    }
    for key, a in answers.items():
        if not a['mismatched_cores']:
            continue
        w = a['first_difference']
        exceptions.append(dict(class_key=key, ell=a['ell'], labelled_occurrences=len(classes[key]['modules']),
            **{k: a[k] for k in ANSWER if k != 'first_difference'},
            first_offset_char=w['offset_char'], source_symbol=w['source_symbol'], model_symbol=w['model_symbol'],
            first_witness_only=True, unresolved_additional_mismatched_cores=a['mismatched_cores'] - 1,
            source_database_sha256=source_sha))
    for (ell, module), row in sorted(rows.items()):
        guard.check()
        a = answers[row['class_key']]
        if not a['mismatched_cores']:
            continue
        w = a['first_difference']; position = row['start_char'] + w['offset_char']
        start = row['start_char']; selected = None
        for index, part in enumerate(row['components']):
            stop = start + (1 << part['level'])
            if start <= position < stop:
                selected = dict(component_index=index, component_start_char=start, component_stop_char=stop,
                    component_level=part['level'], offset_inside_component_char=position-start,
                    **{k: part[k] for k in ('proof', 'content_root', 'mask_root')})
                break
            start = stop
        require(selected is not None and row['start_char'] <= position < row['stop_char'], 'Witness outside components')
        entry = dict(member=f'b{ell}:m{module}', class_key=row['class_key'], ell=ell,
            **{k: row[k] for k in LOCATION}, **selected,
            **{k: a[k] for k in ('plan_id', 'grammar_root', 'score_id', 'mismatched_cores')},
            first_offset_char=w['offset_char'], first_difference_global_char=position,
            source_symbol=w['source_symbol'], model_symbol=w['model_symbol'], first_witness_only=True,
            content_roots=classes[row['class_key']]['roots'], mask_roots=classes[row['class_key']]['masks'],
            source_database_sha256=source_sha)
        for name, fields in group_specs.items():
            identity = {k: entry[k] for k in fields}
            identity['dictionary_sha256'] = (values[f'{PREPARE}/manifest.json']['artifacts']['plan.sqlite']
                if name in ('plan_reference', 'grammar_reference') else
                values[f'{ANALYSE}/manifest.json']['artifacts']['analysis.sqlite'] if name == 'score_reference' else source_sha)
            key = name, canonical(identity)
            if key not in groups:
                groups[key] = dict(id=f'{name}-{sum(g[0] == name for g in groups):04d}', kind=name,
                                  identity=identity, members=[], source_symbols=set())
            group = groups[key]
            group['members'].append(entry['member']); group['source_symbols'].add(entry['source_symbol'])
            entry[name + '_group'] = group['id']
        occurrences.append(entry)
    for group in groups.values():
        if group['kind'] in ('point', 'component_address'):
            require(len(group['source_symbols']) == 1, 'Same source address has inconsistent witness symbols')
        group['source_symbols'] = sorted(group['source_symbols'])
    counts['first_witness_positions'] = sum(k[0] == 'point' for k in groups)
    require(counts == expected, 'Bound inventory counts differ: ' + json.dumps(counts, sort_keys=True))
    for k, val in values[RECONCILIATION].items():
        if k in counts:
            require(counts[k] == val, 'Reconciliation count differs: ' + k)
    gaps = dict(first_witness_only=True, unresolved_second_cores=[
        dict(class_key=a['class_key'], unresolved_additional_mismatched_cores=a['unresolved_additional_mismatched_cores'],
             members=[r['member'] for r in occurrences if r['class_key'] == a['class_key']],
             next_evidence='Directed score/grammar certificate traversal; outside this inventory')
        for a in exceptions if a['unresolved_additional_mismatched_cores']],
        missing_for_every_witness=['mismatched core type and complete support', 'all differing bits',
            'historical ancestry and causal mechanism', 'witness bit rank (only structural-character offset is known)'],
        scope=SCOPE)
    return exceptions, occurrences, dict(scope=SCOPE, groups=list(groups.values())), gaps, dict(counts=counts, bands=bands, scope=SCOPE)


def csv_bytes(rows):
    require(bool(rows), 'Empty exception output outside bound domain')
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, sort_keys=True, separators=(',', ':')) if isinstance(v, (dict, list)) else v
                         for k, v in row.items()})
    return stream.getvalue().encode('utf-8')


def execute(input_root, output, limits=Limits(), *, anchors=ANCHORS, expected=EXPECTED, command=None, protocol=None):
    guard = Guard(limits)
    inputs = CompactInputs(input_root, guard)  # All paths/sizes checked before the first content read.
    output = Path(output).resolve()
    require(not output.exists(), 'Output already exists; use a new directory, never overwrite a completed run')
    require(not output.is_relative_to(inputs.root) and not inputs.root.is_relative_to(output), 'Output overlaps frozen input root')
    output.mkdir(parents=True, exist_ok=False)
    def event(phase, **fields):
        record = dict(phase=phase, utc=datetime.now(timezone.utc).isoformat(), **guard.status(), **fields)
        with (output / 'events.jsonl').open('ab') as stream:
            stream.write(canonical(record))
    try:
        event('compact-input-validation', files=len(ALLOWLIST), input_bytes=sum(inputs.sizes.values()))
        values, source_sha = bindings(inputs, anchors, expected)
        event('class-occurrence-joins', classes=expected['classes'], occurrences=expected['occurrences'])
        ec, eo, wg, gaps, summary = inventory(values, source_sha, guard, expected)
        guard.check()
        summary.update(schema='b6n-core-exception-inventory-v1', status='completed',
            limits=asdict(limits), **guard.status(), source_database_sha256=source_sha,
            io=dict(input_files_opened=inputs.opened, unique_input_files=len(inputs.hashes),
                    input_bytes=sum(inputs.sizes.values()), data_read_policy='explicit compact allowlist only',
                    source_payload_reads=0, sqlite_reads=0,
                    evidence='All data opens pass CompactInputs.read; no source/SQL readers are imported or invoked'))
        outputs = {'exception_classes.csv': csv_bytes(ec), 'exception_occurrences.csv': csv_bytes(eo),
            'witness_groups.json': canonical(wg), 'dependency_gaps.json': canonical(gaps), 'summary.json': canonical(summary)}
        for name, raw in outputs.items():
            guard.check()
            with (output / name).open('xb') as stream:
                stream.write(raw)
        event('completed', counts=summary['counts'], stop='No further stage or source query follows')
        outputs['events.jsonl'] = (output / 'events.jsonl').read_bytes()
        repo = Path(__file__).resolve().parents[2]
        code_paths = ('v2/predictive_growth/core_exception_inventory.py', 'hsi_v2_b_core_exception_inventory.py',
                      'tests/test_core_exception_inventory.py')
        code = {name: digest((repo / name).read_bytes()) for name in code_paths}
        guard.check()
        manifest = dict(schema='b6n-core-exception-inventory-manifest-v1', status='completed',
            command=command, completed_utc=datetime.now(timezone.utc).isoformat(), limits=asdict(limits),
            **guard.status(), code=code, input_root=str(inputs.root), input_hashes=inputs.hashes,
            input_sizes=inputs.sizes, output_hashes={n: digest(raw) for n, raw in outputs.items()},
            source_identity_only=source_sha, protocol=protocol, scope=SCOPE)
        with (output / 'manifest.json').open('xb') as stream:
            stream.write(canonical(manifest))
        return summary
    except Exception as error:
        event('failed', status='resource-unresolved' if isinstance(error, ResourceLimit) else 'failed',
            error=type(error).__name__ + ': ' + str(error), stop='Preserved partial output; no automatic retry or expansion')
        raise
