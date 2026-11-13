"""Small synthetic compact artifacts; never load production source/certificates."""
import copy
import csv
import io
import json
from pathlib import Path

import pytest

from v2.predictive_growth import core_exception_inventory as inv
import hsi_v2_b_core_exception_inventory as cli


def encoded_csv(rows, fields):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, separators=(',', ':')) if isinstance(v, (dict, list)) or v is None else v
                         for k, v in row.items()})
    return out.getvalue().encode()


@pytest.fixture
def fixture(tmp_path):
    root = tmp_path / 'inputs'
    root.mkdir()
    p, a = inv.PREPARE, inv.ANALYSE
    source_sha, plan_sha, analysis_sha = 'A' * 64, 'B' * 64, 'C' * 64
    expected = dict(classes=4, occurrences=5, root_controls=1, mismatch_classes=2,
        mismatch_occurrences=3, activity_eligible_classes=1, activity_eligible_occurrences=1,
        first_witness_positions=2, class_mismatched_cores=3, occurrence_mismatched_cores=4)
    answers, raw_bands, source_classes, occurrences = [], {}, {}, []
    specs = [(24, 0, [(0, 0)], 3, 1, 1, 0, None),
             (24, 1, [(10, 5), (20, 15)], 6, 4, 2, 1, 3),
             (26, 0, [(8, 3)], 8, 6, 3, 2, 5),
             (26, 1, [(40, 30)], 6, 4, 2, 0, None)]
    for ell, index, origins, chars, bits, cores, mismatched, offset in specs:
        key = f'b{ell}-c{index:04d}'
        levels = [1, 0] if chars == 3 else [2, 1] if chars == 6 else [2, 2]
        parts = [dict(level=k, proof=100*ell+index*10+j, content_root=1000+index*10+j,
                      mask_root=2000+index*10+j) for j, k in enumerate(levels)]
        types = {'0,0': 1} if cores == 1 else {'0,0': cores-1, '1,1': 1}
        w = None if offset is None else dict(kind='symbol', offset_char=offset, source_symbol='0', model_symbol='1')
        desc = dict(chars=chars, bits=bits, core_chars=chars if chars != 8 else 6,
            core_bits=bits if chars != 8 else 4, fringe_chars=0 if chars != 8 else 2,
            fringe_bits=0 if chars != 8 else 2, cores=cores, types=types, distinct_types=len(types),
            composition='single-type' if cores == 1 else 'heterotypic', plan_id=ell*10+index,
            grammar_root=ell*100+index)
        answer = dict(key=key, ell=ell, **desc, score_id=ell*1000+index,
            matched_cores=cores-mismatched, mismatched_cores=mismatched, first_difference=w,
            activity_eligible=len(types) >= 2 and mismatched == 0)
        answers.append(answer)
        modules = []
        for start_char, start_bit in origins:
            module = len(raw_bands.setdefault(ell, []))
            modules.append(module)
            row = dict(module=module, start_char=start_char, stop_char=start_char+chars,
                start_bit=start_bit, stop_bit=start_bit+bits, ones=0, components=copy.deepcopy(parts))
            raw_bands[ell].append(row)
            occurrences.append(dict(**{k: row[k] for k in inv.LOCATION},
                **{k: answer[k] for k in inv.ANSWER}, class_key=key, ell=ell,
                first_difference_global_char=None if w is None else start_char+offset))
        source_classes.setdefault(ell, []).append(dict(chars=chars,
            mask_roots=[part['mask_root'] for part in parts], modules=modules,
            contents=[dict(roots=[part['content_root'] for part in parts], count=len(modules),
                           representative_module=modules[0])]))
    identity = dict(schema='b6m-source-v1', levels=list(inv.LEVELS), classes=4, occurrences=5,
        source_database='DO-NOT-OPEN/shared.sqlite', source_database_sha256=source_sha,
        raw_snapshot_reads=77, B24_reads=99)  # Historical assertions must not serve as I/O evidence.
    prepared = {row['key']: {k: row[k] for k in inv.DESCRIPTOR} for row in answers}
    model = dict(frozen=dict(types=[dict(n=0,j=0,chars=3), dict(n=1,j=1,chars=3)]),
        nodes=[[0,None], [1,None]], roots=[dict(n=0,j=0,node=0), dict(n=1,j=1,node=1)])
    bands = []
    for ell in inv.LEVELS:
        ac = [r for r in answers if r['ell'] == ell]
        ar = [r for r in occurrences if r['ell'] == ell]
        totals = ('chars','bits','core_chars','core_bits','fringe_chars','fringe_bits','cores')
        bands.append(dict(ell=ell, classes=len(ac), occurrences=len(ar),
            content_mismatch_classes=len([r for r in ac if r['mismatched_cores']]),
            activity_eligible_classes=len([r for r in ac if r['activity_eligible']]),
            activity_eligible_occurrences=len([r for r in ar if r['activity_eligible']]),
            class_weighting={k: sum(r[k] for r in ac) for k in totals},
            labelled_occurrence_weighting={k: sum(r[k] for r in ar) for k in totals},
            states={s: dict(classes=len([r for r in ac if r['composition'] == s]),
                            occurrences=len([r for r in ar if r['composition'] == s]))
                    for s in ('core-free','single-type','heterotypic')}))
    documents = {f'{p}/identity.json': identity, f'{p}/classes.json': prepared,
        f'{p}/model.json': model, f'{a}/classes.json': answers,
        f'{a}/summary.json': dict(schema='b6m-readout-v1', classes=4, occurrences=5, bands=bands)}

    def save(mutate=None):
        docs = copy.deepcopy(documents)
        br, sc, occ = copy.deepcopy(raw_bands), copy.deepcopy(source_classes), copy.deepcopy(occurrences)
        if mutate:
            mutate(docs, br, sc, occ)
        raw = {name: inv.canonical(value) for name, value in docs.items()}
        for ell in inv.LEVELS:
            prefix = f'{p}/inputs/band-{ell}/'
            raw[prefix+'classes.json'] = inv.canonical(sc.get(ell, []))
            raw[prefix+'modules.csv'] = encoded_csv(br.get(ell, []), inv.LOCATION+('components',))
        raw[f'{a}/occurrences.csv'] = encoded_csv(occ, list(occurrences[0]))
        freeze = dict(identity=inv.digest(raw[f'{p}/identity.json']),
            classes_sha256=inv.digest(raw[f'{p}/classes.json']), costs_sha256='D'*64,
            plan_database_sha256=plan_sha, content_comparisons_performed=0)
        raw[f'{p}/mask_freeze.json'] = inv.canonical(freeze)
        pm = dict(schema='b6m-prepare-v1', artifacts={name[len(p)+1:]: inv.digest(data)
            for name, data in raw.items() if name.startswith(p+'/')}, code={})
        pm['artifacts'].update({'costs.json':'D'*64, 'plan.sqlite':plan_sha})
        am = dict(schema='b6m-analyse-v1', artifacts={name[len(a)+1:]: inv.digest(data)
            for name, data in raw.items() if name.startswith(a+'/')}, code={})
        am['artifacts']['analysis.sqlite'] = analysis_sha
        raw[f'{p}/manifest.json'] = inv.canonical(pm)
        raw[f'{a}/manifest.json'] = inv.canonical(am)
        review = dict(status='verified', manifest_sha256=inv.digest(raw[f'{a}/manifest.json']),
            prepared_manifest_sha256=inv.digest(raw[f'{p}/manifest.json']), result_artifacts=am['artifacts'],
            producer_code=am['code'], classes=4, occurrences=5)
        raw[inv.REVIEW] = inv.canonical(review)
        reconcile = dict(status='reconciled', **expected, sources={
            'hsi_agents_project/results/hsi_v2/recursive_core_fringe/'+name: inv.digest(data)
            for name, data in raw.items()})
        raw[inv.RECONCILIATION] = inv.canonical(reconcile)
        for name, data in raw.items():
            path = root/name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        anchors = {name: inv.digest(raw[name]) for name in inv.ANCHORS}
        return anchors
    return root, expected, save


def run(fixture, tmp_path, mutate=None, name='out'):
    root, expected, save = fixture
    return inv.execute(root, tmp_path/name, anchors=save(mutate), expected=expected)


def test_complete_inventory_groups_and_preserves_every_member(fixture, tmp_path, monkeypatch):
    root, expected, save = fixture
    anchors = save()
    forbidden = root / 'plan.sqlite'
    forbidden.write_bytes(b'Never read even though present')
    reads = []
    original = Path.open
    def audited_open(path, mode='r', *args, **kwargs):
        if 'r' in mode and path.is_relative_to(root):
            relative = path.relative_to(root).as_posix()
            assert relative in inv.ALLOWLIST
            assert path.suffix not in ('.sqlite', '.gz')
            reads.append(relative)
        return original(path, mode, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', audited_open)
    result = inv.execute(root, tmp_path/'out', anchors=anchors, expected=expected)
    assert result['counts'] == expected
    assert set(reads) == set(inv.ALLOWLIST) and len(reads) == len(inv.ALLOWLIST)
    assert result['io']['source_payload_reads'] == result['io']['sqlite_reads'] == 0
    assert result['io']['input_files_opened'] == reads
    groups = json.loads((tmp_path/'out/witness_groups.json').read_text())['groups']
    point = [g for g in groups if g['kind'] == 'point']
    assert sorted(len(g['members']) for g in point) == [1, 2]
    address = [g for g in groups if g['kind'] == 'component_address']
    assert sorted(len(g['members']) for g in address) == [1, 2]
    for kind in {g['kind'] for g in groups}:
        members = [m for g in groups if g['kind'] == kind for m in g['members']]
        assert len(members) == len(set(members)) == 3
    with (tmp_path/'out/exception_occurrences.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    row = next(r for r in rows if r['member'] == 'b26:m0')
    assert (row['component_index'], row['component_start_char'], row['component_stop_char'],
            row['offset_inside_component_char']) == ('1','12','16','1')
    gaps = json.loads((tmp_path/'out/dependency_gaps.json').read_text())
    assert gaps['unresolved_second_cores'] == [dict(class_key='b26-c0000',
        unresolved_additional_mismatched_cores=1, members=['b26:m0'],
        next_evidence='Directed score/grammar certificate traversal; outside this inventory')]
    manifest = json.loads((tmp_path/'out/manifest.json').read_text())
    for name, sha in manifest['output_hashes'].items():
        assert inv.digest((tmp_path/'out'/name).read_bytes()) == sha
    assert len(manifest['code']) == 3


@pytest.mark.parametrize('mutation,match', [
    (lambda d,b,c,o: o[1].update(start_char=11), 'coordinates'),
    (lambda d,b,c,o: o[1].update(first_difference_global_char=14), 'Global witness'),
    (lambda d,b,c,o: o.append(copy.deepcopy(o[0])), 'occurrence join'),
    (lambda d,b,c,o: c[24][1]['modules'].append(0), 'representative/count'),
    (lambda d,b,c,o: b[24][1]['components'][0].update(level=3), 'Component coverage'),
    (lambda d,b,c,o: b[24][1]['components'][0].update(content_root=999), 'root binding'),
    (lambda d,b,c,o: d[f'{inv.ANALYSE}/classes.json'][1].update(score_id=987), 'class payload'),
    (lambda d,b,c,o: d[f'{inv.ANALYSE}/classes.json'][1].update(plan_id=987), 'ID binding'),
    (lambda d,b,c,o: d[f'{inv.ANALYSE}/classes.json'].append(copy.deepcopy(d[f'{inv.ANALYSE}/classes.json'][0])), 'class join'),
    (lambda d,b,c,o: d[f'{inv.ANALYSE}/summary.json'].update(schema='wrong'), 'summary domain'),
    (lambda d,b,c,o: d[f'{inv.ANALYSE}/summary.json']['bands'][0]['class_weighting'].update(bits=99), 'weighted totals'),
    (lambda d,b,c,o: d[f'{inv.PREPARE}/model.json']['roots'][0].update(n=4), 'root/type'),
    (lambda d,b,c,o: d[f'{inv.ANALYSE}/classes.json'][1]['first_difference'].update(offset_char=6), 'support/symbols'),
    (lambda d,b,c,o: b[24][0].update(module=1), 'module join'),
])
def test_corrupted_compact_semantics_stop_after_resigned_fixture(fixture, tmp_path, mutation, match):
    with pytest.raises(ValueError, match=match):
        run(fixture, tmp_path, mutation)
    assert not (tmp_path/'out/manifest.json').exists()
    events = [json.loads(line) for line in (tmp_path/'out/events.jsonl').read_text().splitlines()]
    assert events[-1]['phase'] == 'failed'


def test_file_hash_tampering_stops(fixture, tmp_path):
    root, expected, save = fixture
    anchors = save()
    path = root/f'{inv.ANALYSE}/classes.json'
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError, match='hash differs'):
        inv.execute(root, tmp_path/'out', anchors=anchors, expected=expected)


def test_missing_file_and_size_caps_checked_before_any_data_open(fixture, tmp_path, monkeypatch):
    root, expected, save = fixture
    anchors = save()
    opened = []
    original = inv.CompactInputs.read
    def record(self, name):
        opened.append(name)
        return original(self, name)
    monkeypatch.setattr(inv.CompactInputs, 'read', record)
    with pytest.raises(ValueError, match='file exceeds'):
        inv.execute(root, tmp_path/'small', inv.Limits(file_bytes=3), anchors=anchors, expected=expected)
    with pytest.raises(ValueError, match='Total input'):
        inv.execute(root, tmp_path/'total', inv.Limits(total_bytes=3), anchors=anchors, expected=expected)
    (root/inv.ALLOWLIST[-1]).unlink()
    with pytest.raises(FileNotFoundError):
        inv.execute(root, tmp_path/'missing', anchors=anchors, expected=expected)
    assert not opened
    assert not any((tmp_path/n).exists() for n in ('small','total','missing'))


def test_allowlist_rejects_extra_read_and_duplicate_json_keys(fixture):
    root, _, save = fixture
    save()
    reader = inv.CompactInputs(root, inv.Guard(inv.Limits()))
    with pytest.raises(ValueError, match='Non-allowlisted'):
        reader.read('../source.sqlite')
    assert reader.opened == []
    with pytest.raises(ValueError, match='Duplicate JSON'):
        inv.json_value('{"id":1,"id":2}')
    with pytest.raises(ValueError, match='Non-finite'):
        inv.json_value('{"x":NaN}')


def test_no_overwrite_or_nested_output(fixture, tmp_path):
    root, expected, save = fixture
    anchors = save()
    inv.execute(root, tmp_path/'out', anchors=anchors, expected=expected)
    manifest = (tmp_path/'out/manifest.json').read_bytes()
    with pytest.raises(ValueError, match='already exists'):
        inv.execute(root, tmp_path/'out', anchors=anchors, expected=expected)
    assert (tmp_path/'out/manifest.json').read_bytes() == manifest
    with pytest.raises(ValueError, match='overlaps'):
        inv.execute(root, root/'new-output', anchors=anchors, expected=expected)


def test_resource_guard_and_cli_error_are_actionable(tmp_path, capsys):
    guard = inv.Guard(inv.Limits(seconds=1))
    guard.started -= 2
    with pytest.raises(ValueError, match='Time limit'):
        guard.check()
    with pytest.raises(ValueError, match='RAM limit'):
        inv.Guard(inv.Limits(rss_bytes=1)).check()
    assert cli.main(['--input-root',str(tmp_path/'absent'),'--output',str(tmp_path/'out')]) == 1
    captured = capsys.readouterr()
    assert '1 worker' in captured.out and 'STOP:' in captured.err
    assert not (tmp_path/'out').exists()


def test_reference_groups_do_not_assert_ancestry_or_complete_errors(fixture, tmp_path):
    run(fixture, tmp_path)
    result = json.loads((tmp_path/'out/witness_groups.json').read_text())
    assert 'not historical ancestry' in result['scope']
    assert 'complete error census' in result['scope']
    assert {'point','component_address','component_proof','content_roots','mask_roots',
            'plan_reference','grammar_reference','score_reference','outer_interval'} == {g['kind'] for g in result['groups']}


def test_cli_protocol_binding_detects_tampering(tmp_path, monkeypatch):
    texts = {'docs/proposal.md': b'fixed scientific scope\n', 'msgs/authorization.md': b'execute the compact inventory\n'}
    for relative, raw in texts.items():
        path = tmp_path/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    expected = {relative: inv.digest(raw) for relative, raw in texts.items()}
    monkeypatch.setattr(cli, 'PROTOCOL', expected)
    binding = cli.protocol_binding(tmp_path)
    assert binding['hashes'] == expected
    (tmp_path/'docs/proposal.md').write_bytes(b'changed\n')
    with pytest.raises(ValueError, match='Protocol identity'):
        cli.protocol_binding(tmp_path)


def test_protocol_is_manifest_metadata_not_a_scientific_input(fixture, tmp_path):
    root, expected, save = fixture
    protocol = dict(hashes={'docs/proposal.md':'E'*64, 'msgs/authorization.md':'F'*64})
    inv.execute(root, tmp_path/'out', anchors=save(), expected=expected, protocol=protocol)
    manifest = json.loads((tmp_path/'out/manifest.json').read_text())
    assert manifest['protocol'] == protocol
    assert set(manifest['input_hashes']) == set(inv.ALLOWLIST)


def test_exhausted_runtime_emits_resource_unresolved_and_no_complete_manifest(fixture, tmp_path, monkeypatch):
    def exhausted(values, source_sha, guard, expected):
        guard.started -= guard.limits.seconds + 1
        guard.check()
    monkeypatch.setattr(inv, 'inventory', exhausted)
    with pytest.raises(inv.ResourceLimit, match='Time limit'):
        run(fixture, tmp_path)
    events = [json.loads(line) for line in (tmp_path/'out/events.jsonl').read_text().splitlines()]
    assert events[-1]['status'] == 'resource-unresolved'
    assert events[-1]['phase'] == 'failed'
    assert not (tmp_path/'out/manifest.json').exists()
    assert not (tmp_path/'out/summary.json').exists()
