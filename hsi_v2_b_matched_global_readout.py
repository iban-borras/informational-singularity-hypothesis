"""Read-only B6at arithmetic reconciliation and figure; no source evolution."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import hsi_v2_b_matched_global_passes as producer

FIELDS = ('chars', 'bits', 'ones')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def verify(certificates, responses, generics):
    checks, rows = 0, []
    def equal(a, b, reason):
        nonlocal checks
        if a != b:
            raise ValueError(reason)
        checks += 1
    def anatomy(before, after, recorded):
        # Forward accounting, independently of producer's inversion formula.
        l, w = recorded['leaves'], recorded['operands']
        equal(type(l) is int and type(w) is int and 0 <= l <= w, True, 'Leaf integers')
        equal(before['chars']-after['chars'], w+l, 'Character leaf accounting')
        equal(before['bits']-after['bits'], w-l, 'Bit leaf accounting')
    for policy in ('original', 'shifted'):
        cert = certificates[policy]
        equal(cert['status'], 'certified', 'Admission status')
        records = {r['label']: r for r in cert['controls']}
        equal(len(records), 8, 'Eight controls')
        expected_labels = {'baseline', *[f'{f}{i}' for i in range(4) for f in ('mixed', 'rank1')]}
        a, b = responses[policy]['Graph'], responses[policy]['Rope']
        equal(a, b, 'Graph/Rope reports')
        equal(len(a), 9, 'Nine responses')
        equal({r['label'] for r in a}, expected_labels, 'Fixed labels')
        base = next(r for r in a if r['label'] == 'baseline')
        anatomy(cert['baseline']['input'], cert['baseline']['first'], cert['baseline']['anatomy'])
        for r in a:
            equal(r['first'], cert['baseline']['first'], 'P1 counts')
            if r['label'] != 'baseline':
                c = records[r['label']]
                for k, value in cert['baseline'].items():
                    equal(c[k], value, 'Matched certificate '+k)
            anatomy(r['first'], r['second'], r['anatomy'])
            for k in FIELDS:
                equal(r['delta_second'][k], r['second'][k]-base['second'][k], 'P2 subtraction')
            for k in ('leaves', 'operands'):
                equal(r['delta_anatomy'][k], r['anatomy'][k]-base['anatomy'][k], 'Leaf subtraction')
            dl, dw = r['delta_anatomy']['leaves'], r['delta_anatomy']['operands']
            equal(r['delta_second']['bits'], dl-dw, 'Delta bit anatomy')
            equal(r['delta_second']['chars'], -dl-dw, 'Delta character anatomy')
            if r['label'].startswith('rank1'):
                equal(r['delta_second']['bits'], 0, 'Rank-1 bit null')
                equal(r['delta_second']['chars'], 0, 'Rank-1 character null')
            rows.append(dict(policy=policy, **r))
    def counts(text):
        return dict(chars=len(text), bits=text.count('0')+text.count('1'), ones=text.count('1'))
    for r in generics:
        words = [r['original'], r['swapped']]
        equal(counts(words[0]), counts(words[1]), 'Generic input counts')
        for stage in ('first', 'second'):
            words = [re.sub(r'\([01]+\)', lambda m: str(int('0' not in m[0])), t) for t in words]
            equal(words, r[stage], 'Generic literal '+stage)
            if stage == 'first': equal(counts(words[0]), counts(words[1]), 'Generic P1 match')
        for k in FIELDS:
            equal(r['delta_second'][k], counts(words[1])[k]-counts(words[0])[k], 'Generic difference')
    return dict(status='verified', arithmetic_checks=checks, policies=2, controls=16,
                source_decodings=0, new_P_passes=0, external_review=False), rows


def figure(folder, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, policy, title in zip(axes, ('original', 'shifted'), ('Història O', 'Història S')):
        selected = [r for r in rows if r['policy'] == policy and r['label'] != 'baseline']
        ax.bar(range(8), [r['delta_second']['bits'] for r in selected],
               color=['#297b96' if r['label'].startswith('mixed') else '#c28a3e' for r in selected])
        ax.set_xticks(range(8), [r['label'].replace('mixed', 'M').replace('rank1', 'R') for r in selected])
        ax.axhline(0, color='#444', linewidth=.8)
        ax.set_title(title)
        ax.grid(axis='y', alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(y=.16)
        for i, r in enumerate(selected):
            value = r['delta_second']['bits']
            ax.annotate(f'{value:+d}' if value else '0', (i, value), xytext=(0, 4 if value >= 0 else -13),
                        textcoords='offset points', ha='center', fontsize=9)
    axes[0].set_ylabel('Diferència de bits després de P2')
    fig.suptitle('B6at · Mateixos recomptes a l’entrada i després de P1', fontsize=13)
    fig.text(.5, .025, 'M: rang 1 ↔ rang 2 · R: rang 1 ↔ rang 1. Controls relacionats; sense inferència d’especificitat HSI.',
             ha='center', fontsize=9)
    fig.subplots_adjust(left=.09, right=.98, bottom=.16, top=.82, wspace=.13)
    for ext in ('png', 'svg'):
        fig.savefig(folder/('matched_global_passes.'+ext), dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    run, folder = a.run_dir.resolve(), a.output_dir.resolve()
    producer.require(run.is_relative_to(producer.BASE) and folder.is_relative_to(producer.BASE)
                     and not folder.exists(), 'Bounded fresh readout')
    m = read(run/'manifest.json')
    producer.require(m['status'] == 'completed', 'Completed source run')
    for name, identity in m['artifacts'].items():
        producer.require(producer.sha(run/name) == identity, 'Run artifact identity '+name)
    for name, identity in m['code'].items():
        producer.require(producer.sha(producer.ROOT/name) == identity, 'Frozen producer code')
    certificates = {p: read(run/(p+'_certificate.json')) for p in ('original', 'shifted')}
    responses = {p: {e: read(run/f'{p}_{e}_responses.json') for e in ('Graph', 'Rope')}
                 for p in certificates}
    verification, rows = verify(certificates, responses, read(run/'generic_controls.json'))
    folder.mkdir(parents=True)
    for name, obj in [('verification.json', verification), ('analysis.json', dict(rows=rows, summary=read(run/'summary.json')))]:
        with (folder/name).open('x', encoding='utf-8') as f:
            json.dump(obj, f, indent=2); f.write('\n')
    figure(folder, rows)
    manifest = dict(schema='b6at-readout-v1', status='completed', created_utc=datetime.now(timezone.utc).isoformat(),
                    source_manifest_sha256=producer.sha(run/'manifest.json'), code_sha256=producer.sha(Path(__file__)),
                    artifacts={p.name: producer.sha(p) for p in folder.iterdir() if p.is_file()})
    with (folder/'manifest.json').open('x', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2); f.write('\n')
    print(f'Verified {verification["arithmetic_checks"]} saved-record checks; 16 controls; no source evolution.\nReadout: {folder}')


if __name__ == '__main__':
    main()
