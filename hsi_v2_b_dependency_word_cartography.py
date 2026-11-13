"""B6a: map frozen words, losses and certified copy supports; no refitting."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import sys

import numba
import numpy as np

from hsi_v2_b_dependency_grammar_source import RunBudget
from v2.predictive_growth import dependency_word_cartography as cart
from v2.predictive_growth import dependency_grammar_readout as reader
from v2.predictive_growth.runtime import atomic, check_manifest, digest, lock, read, schedule, sha


REPO = Path(__file__).resolve().parent
BASE = Path('D:/Iban/Projectes/HSI/results/hsi_v2')
SOURCE = BASE/'ordered_composition/B23_B24_20261007'
PREPARED = BASE/'dependency_grammar/B23_B24_prepare_20261008'
EVALUATED = PREPARED.with_name(PREPARED.name+'_evaluate')
READOUT = REPO/'results/hsi_v2/dependency_grammar/B23_B24_readout_20261008'
EXPECTED = dict(source='4758225C474FD64C258DD415C4183C4B5DCD7A4D5628DBE66BB531767CB43254',
    prepared='03885ACFCA4DE93788B517E86BE97D31D13C78CABA96379C7778AB2965085C22',
    evaluated='78341916BE6B470E6C3236AFD1DC3EF3686D36F071C40272D0A5112E27FCF39D',
    readout='A499785602BBB25C542D1E33A0E48D226EB2AE8352A563AF11EBBE4BF12228DB')
SPEC = REPO.parent/'docs/HSI_v2_B6a_Frozen_Word_Cartography_Proposal_v0.1.md'
AUTH = REPO.parent/'msgs/20261008T2049_iban_to-ariadna-grace-sofia_b6a-cartography-authorized.md'
SPEC_SHA = 'FF306B259528F6FE72CF8C3F1CBE6433EFF28A3B402F9BE83719B2710CA32A72'
CODE = [Path(__file__), REPO/'hsi_v2_b_dependency_grammar_source.py',
    *[REPO/'v2/predictive_growth'/name for name in ('dependency_word_cartography.py',
      'dependency_grammar_source.py', 'dependency_grammar.py', 'dependency_grammar_oracle.py',
      'dependency_grammar_readout.py', 'runtime.py')], REPO/'tests/test_dependency_word_cartography.py']


def locations(args):
    run = args.run_dir.resolve()
    inputs = {k: getattr(args, k+'_run').resolve() for k in EXPECTED}
    if any(run == p or run in p.parents or p in run.parents for p in inputs.values()):
        raise ValueError('Use separate non-nested output and input directories')
    return run, inputs


def input_identity(inputs):
    pm, pi = reader.inventory(inputs['prepared'], EXPECTED['prepared'])
    em, ei = reader.inventory(inputs['evaluated'], EXPECTED['evaluated'])
    if (pm['stage'] != 'prepare' or em['stage'] != 'evaluate'
            or ei['prepared_manifest_sha256'] != EXPECTED['prepared']
            or ei['prepared_identity_sha256'] != pm['identity_sha256']
            or pi['bindings'] != ei['bindings']):
        raise ValueError('Frozen B6 stage chain differs')
    for relative, expected in pi['code'].items():
        path = (REPO/relative).resolve()
        if REPO not in path.parents or sha(path) != expected:
            raise ValueError('Reused B6 code changed: '+relative)
    if pi['source_manifest_sha256'] != EXPECTED['source']:
        raise ValueError('Frozen B6 source identity differs')
    parent = cart.source.parent(inputs['source'], EXPECTED['source'])
    if (cart.source.bindings(parent, cart.source.registry()) != pi['bindings']
            or pi['parent_identity'] != parent['identity_sha256']):
        raise ValueError('Pinned B5/B6 panel bindings differ')
    if sha(inputs['readout']/'manifest.json') != EXPECTED['readout']:
        raise ValueError('Derived B6 readout manifest differs')
    rm = check_manifest(inputs['readout'])
    if (rm['prepared_manifest_sha256'] != EXPECTED['prepared']
            or rm['evaluated_manifest_sha256'] != EXPECTED['evaluated']
            or rm['readout_code_sha256'] != sha(REPO/'v2/predictive_growth/dependency_grammar_readout.py')):
        raise ValueError('Derived B6 readout parent chain differs')
    if sha(SPEC) != SPEC_SHA:
        raise ValueError('Approved B6a proposal changed')
    return dict(schema_version=1, stage=cart.STAGE, inputs={k: str(p) for k, p in inputs.items()},
        manifests=EXPECTED, bindings=pi['bindings'], parent_identity=parent['identity_sha256'],
        prepared_artifacts=pm['artifacts'], evaluated_artifacts=em['artifacts'],
        design_sha256=SPEC_SHA, authorization_sha256=sha(AUTH),
        code={p.relative_to(REPO).as_posix(): sha(p) for p in CODE},
        python=sys.version, numpy=np.__version__, numba=numba.__version__,
        sampled_rss_ceiling_bytes=20*2**30, active_seconds_ceiling=86400,
        snapshot_reads=0, refits=0, new_references=0)


def command(args):
    values = [sys.executable, Path(__file__).resolve(), '--run-dir', args.run_dir.resolve(),
              '--workers', args.workers, '--execute']
    for k in EXPECTED:
        values += ['--'+k+'-run', getattr(args, k+'_run').resolve()]
    return '& '+' '.join("'"+str(v).replace("'", "''")+"'" for v in values)


def execute(args, run, inputs):
    print('[inputs] Verifying frozen B6 outputs and pinned B5 event bindings; no snapshots', flush=True)
    identity = input_identity(inputs)
    if (run/'identity.json').exists() and read(run/'identity.json') != identity:
        raise ValueError('Run identity changed; preserve it and use a new directory')
    if (run/'manifest.json').exists():
        check_manifest(run)
        print(f'[verified complete] No panels repeated\nManifest SHA-256: {sha(run/"manifest.json")}')
        return
    atomic(run/'identity.json', identity)
    previous = read(run/'budget.json').get('active_seconds', 0.) if (run/'budget.json').exists() else 0.
    if not isinstance(previous, (int, float)) or not 0 <= previous < 86400:
        raise ValueError('Active-time budget exhausted or malformed')
    clock = RunBudget(run, previous=previous, seconds=86400, rss_limit=20*2**30)
    token, bindings = digest(identity), identity['bindings']
    print(f'[start] B6a / frozen-word cartography; {len(bindings)} panels; all budgets and q\n'
          f'Output: {run}\nResume: {command(args)}\n'
          'Limits: 20 GiB sampled aggregate RSS; 24 active h; 1 GiB retained output.\n'
          'Completed panels resume; interrupted panels restart. No fitting or reference generation.', flush=True)
    try:
        tasks = []
        for b in bindings:
            folder = run/'panels'/b['key']
            if cart.checkpoint(folder, token, b) is not None:
                continue
            suffix = 'panels/'+b['key']+'/checkpoint.json'
            tasks.append(dict(folder=str(folder), binding=b, identity=token,
                source=str(inputs['source']), prepared=str(inputs['prepared']), evaluated=str(inputs['evaluated']),
                parent_identity=identity['parent_identity'],
                prepared_checkpoint=identity['prepared_artifacts'][suffix],
                evaluated_checkpoint=identity['evaluated_artifacts'][suffix], seconds=86400-clock.elapsed))
        print(f'[resume] {len(bindings)-len(tasks)}/{len(bindings)} verified panels; '
              f'{args.workers} workers; compiled exact event/word lookup', flush=True)
        schedule(cart.panel, tasks, args.workers, clock, 'words / supports / ancestry')
        payloads = [cart.checkpoint(run/'panels'/b['key'], token, b)['payload'] for b in bindings]
        print('[readout] Merging complete word/length/copy ledgers; no winner selection', flush=True)
        cart.merge_tables(run, bindings)
        stats = read(inputs['readout']/'statistics.json')
        atomic(run/'redundancy.json', {k: stats[k] for k in (
            'equal_budget_loss_and_context_panels', 'left_right_pairs', 'left_right_training_token_twins',
            'left_right_target_token_twins', 'distinct_training_target_token_pairs', 'predictive_states_distinct')})
        for name in ('model_states.json', 'token_twins.json'):
            atomic(run/name, (inputs['readout']/name).read_bytes())
        summary = dict(outcome=cart.OUTCOME, panels=len(bindings),
            rows=sum(p['rows'] for p in payloads), scored_rows=sum(p['scored_rows'] for p in payloads),
            retrospective=True, no_statistical_inference=True, refits=0, snapshot_reads=0,
            grouping_is_not_context_truncation=True, unmatched_is_not_novel=True,
            diagnostics_columns=cart.DIAGNOSTICS, partitions=cart.PARTITIONS)
        if summary['rows'] != stats['all']['rows'] or summary['scored_rows'] != stats['all']['scored']:
            raise ValueError('Cartography domain differs from B6')
        atomic(run/'summary.json', summary)
        atomic(run/'report.md', ("# B6a frozen-word cartography\n\n"
            "Outcome: "+cart.OUTCOME+"\n\n"
            f"Completed panels: {summary['panels']}; original scoring rows: {summary['rows']}; "
            f"scored: {summary['scored_rows']}; empty: {summary['rows']-summary['scored_rows']}.\n"
            "Every word, length and ancestry partition conserved its paired B6 counts/loss sums.\n\n"
            "Read words.csv, lengths.csv, ancestry.csv and rows.csv together.\n"
            "rows.csv retains every scale/phase/ownership/budget/q, including empty rows.\n"
            "model_states.json and token_twins.json are unchanged B6 redundancy tables.\n"
            "Losses are bits per dependency token; signed contributions are loss sums.\n"
            "Diagnostics: union/hull/gaps in structural characters and observable bits.\n"
            "Exact matches require coordinates, rank/output and ordered training events.\n"
            "Fallback has no grammar word; -1 candidate counts mean not applicable/unknown.\n"
            "Unknown/unmatched is not new material. All views are historically exposed.\n"
            "Length grouping is not a causal ablation or proof of Markov sufficiency.\n"
            "Do not pool overlapping q/phase/ownership/budget views as independent samples.\n"
            "No inference, infinite hierarchy, physical mechanism or B25 forecast follows.\n").encode())
        atomic(run/'environment.json', dict(python=sys.version, numpy=np.__version__,
            numba=numba.__version__, platform=platform.platform(), workers=args.workers, command=sys.argv))
        clock.sample()
        for name in ('progress.json', 'budget.json'):
            atomic(run/name, dict(status='completed', completed=len(bindings), total=len(bindings),
                active_seconds=clock.elapsed, sampled_peak_rss_bytes=clock.peak, workers_active=0))
        files = [p for p in sorted(run.rglob('*')) if p.is_file() and p != run/'manifest.json']
        if sum(p.stat().st_size for p in files) > 1 << 30:
            raise RuntimeError('Final output ceiling reached; keep checkpoints')
        atomic(run/'manifest.json', dict(stage=cart.STAGE, outcome=cart.OUTCOME, identity_sha256=token,
            completed_utc=datetime.now(timezone.utc).isoformat(),
            artifacts={p.relative_to(run).as_posix(): sha(p) for p in files}))
        check_manifest(run)
        print(f'[completed] {len(bindings)}/{len(bindings)} panels | {clock.elapsed/60:.1f} active min | '
              f'peak sampled RAM {clock.peak/2**20:.0f} MiB\nOutcome: {cart.OUTCOME}\n'
              f'Manifest SHA-256: {sha(run/"manifest.json")}', flush=True)
    except BaseException as exc:
        if not (run/'manifest.json').exists():
            for name in ('progress.json', 'budget.json'):
                atomic(run/name, dict(status='stopped', reason=repr(exc), active_seconds=clock.elapsed,
                    sampled_peak_rss_bytes=clock.peak, workers_active=0))
        print(f'[stopped] {exc}\nKeep {run}; resolve the cause, then repeat the SAME command.', flush=True)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 5), default=4)
    for name, default in (('source', SOURCE), ('prepared', PREPARED), ('evaluated', EVALUATED), ('readout', READOUT)):
        parser.add_argument('--'+name+'-run', type=Path, default=default)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error('Use --execute; production is launched explicitly by Iban')
    run, inputs = locations(args)
    with lock(run):
        run.mkdir(parents=True, exist_ok=True)
        execute(args, run, inputs)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
