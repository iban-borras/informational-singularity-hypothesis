"""Finite cost trajectories over serialized exact states; no source constructor."""
from dataclasses import asdict
from pathlib import Path

from . import operation_state_adapter as adapter
from . import operation_state_cost as cost
from . import operation_state_graph as graph
from .runtime import atomic, digest, sha


HORIZON = 4


def measure(payload, ceiling, guard=lambda: None):
    g = graph.decode(payload, ceiling)
    guard()
    inventory = graph.inventory(g, ceiling)
    guard()
    if inventory['representation'] != 'lossless-by-construction':
        raise ValueError('Sequential baseline requires a lossless state')
    return dict(actual_bytes=len(payload), inventory=inventory,
                summary=asdict(g.summaries[g.root]))


def check_state(run, row, operator, step, input_sha, ceiling):
    if (row['operator'], row['step'], row['input_sha256']) != (operator, step, input_sha):
        raise ValueError('Checkpoint path/input chain changed')
    if row['status'] == 'exact-state-update':
        path = (Path(run)/row['state_file']).resolve()
        if not path.is_relative_to(Path(run).resolve()) or sha(path) != row['state_sha256']:
            raise ValueError('Sequential checkpoint state changed')
        measured = measure(path.read_bytes(), ceiling)
        if digest(measured) != digest({k: row[k] for k in measured}):
            raise ValueError('Sequential checkpoint accounting changed')
    elif (row['status'] != 'codec-limit-exceeded' or row['required_bytes'] <= ceiling or
          any(row[k] is not None for k in (
              'state_file', 'state_sha256', 'actual_bytes', 'summary', 'inventory'))):
        raise ValueError('Invalid sequential stop record')


def path_worker(task):
    run, operator = Path(task['run']), task['operator']
    folder = run/operator
    folder.mkdir(parents=True, exist_ok=True)
    clock = adapter.ActiveBudget(folder, seconds=task['seconds'], rss_limit=task['rss'])
    ceiling, rows, previous = task['ceiling'], [], None
    stopped = False
    for step in range(HORIZON+1):
        clock.sample()
        if stopped:
            rows.append(dict(operator=operator, step=step, input_sha256=None,
                status='not-attempted-after-stop', reason='previous-codec-limit',
                state_file=None, state_sha256=None, actual_bytes=None, summary=None,
                inventory=None, required_bytes=None, elapsed_seconds=0, peak_rss_bytes=0,
                origin='not-attempted'))
            continue
        input_sha = previous['state_sha256'] if previous else None
        checkpoint = folder/f'step_{step}.json'
        row = adapter.checkpoint(checkpoint, task['identity'])
        if row is not None:
            check_state(run, row, operator, step, input_sha, ceiling)
            print(f'[{operator} {step}/{HORIZON}] verified checkpoint reused', flush=True)
        else:
            started = adapter.active_seconds()
            if step <= 1:
                seed = task['initial'] if step == 0 else task['first']
                path = Path(seed['path'])
                if sha(path) != seed['sha256']:
                    raise ValueError('Inherited state changed')
                payload = path.read_bytes()
                info = measure(payload, ceiling, clock.sample)
                if step == 0:
                    if (info['summary']['bits'], info['summary']['ones']) != tuple(task['source_counts']):
                        raise ValueError('Initial source counts differ')
                elif info['summary'] != seed['summary']:
                    raise ValueError('Inherited first-operation summary differs')
                reason, detail, origin = '', {}, 'inherited-fixed-state'
            else:
                before = run/previous['state_file']
                if sha(before) != input_sha:
                    raise ValueError('Previous serialized state changed')
                print(f'[{operator} {step}/{HORIZON}] advancing from '
                      f'{previous["actual_bytes"]:,} description bytes; '
                      'no source refresh', flush=True)
                payload, reason, detail = cost.advance_probe(before.read_bytes(), ceiling,
                    operator, task['geometry'], clock.sample)
                origin = 'serialized-previous-state'
                if payload is None and reason not in (
                        'output-byte-budget-exceeded', 'output-codec-limit-exceeded'):
                    raise ValueError(f'Unexpected information stop from an exact state: {reason}')
                info = measure(payload, ceiling, clock.sample) if payload is not None else None
            clock.sample()
            row = dict(operator=operator, step=step, input_sha256=input_sha,
                status='exact-state-update' if payload is not None else 'codec-limit-exceeded',
                reason=reason, state_file=None, state_sha256=None, actual_bytes=None,
                summary=None, inventory=None, required_bytes=detail.get('required_bytes'),
                elapsed_seconds=adapter.active_seconds()-started,
                peak_rss_bytes=clock.peak, origin=origin)
            if payload is not None:
                name = f'{operator}/state_{step}.bin'
                atomic(run/name, payload)
                row.update(info, state_file=name, state_sha256=sha(run/name))
            adapter.checkpoint(checkpoint, task['identity'], row)
            check_state(run, row, operator, step, input_sha, ceiling)
            if payload is not None:
                print(f'[{operator} {step}/{HORIZON}] {row["actual_bytes"]:,} bytes | '
                      f'{row["summary"]["bits"]:,} observable bits | '
                      f'{row["elapsed_seconds"]:.1f}s | worker RAM '
                      f'{clock.peak/2**20:.0f} MiB peak | {origin}', flush=True)
            else:
                print(f'[{operator} {step}/{HORIZON}] codec stop: '
                      f'{row["required_bytes"]:,} required bytes; '
                      f'ceiling {ceiling:,}; remaining steps not attempted', flush=True)
        rows.append(row)
        previous = row
        stopped = row['status'] == 'codec-limit-exceeded'
    atomic(folder/'progress.json', dict(status='completed', operator=operator,
        completed_slots=len(rows), codec_limited=stopped, elapsed_seconds=clock.elapsed,
        peak_rss_bytes=clock.peak))
    return rows


def validate_paths(run, rows, seeds, ceiling):
    if len(rows) != 2*(HORIZON+1) or {(r['operator'], r['step']) for r in rows} != {
            (op, step) for op in ('P', 'H') for step in range(HORIZON+1)}:
        raise ValueError('Incomplete or duplicate sequential trajectory')
    for operator in ('P', 'H'):
        previous, stopped = None, False
        for row in sorted((r for r in rows if r['operator'] == operator), key=lambda r: r['step']):
            step = row['step']
            if stopped:
                if (row['status'], row['reason'], row['input_sha256'], row['state_sha256'],
                        row['state_file'], row['actual_bytes'], row['summary'], row['inventory']) != (
                        'not-attempted-after-stop', 'previous-codec-limit', None, None,
                        None, None, None, None):
                    raise ValueError('Invalid skipped-step record')
                continue
            check_state(run, row, operator, step,
                        previous['state_sha256'] if previous else None, ceiling)
            if step <= 1:
                expected = seeds['initial'] if step == 0 else seeds['first'][operator]
                if row['state_sha256'] != expected['sha256']:
                    raise ValueError('Inherited state identity changed')
            stopped = row['status'] == 'codec-limit-exceeded'
            previous = row


def cost_rows(rows):
    output = []
    for operator in ('P', 'H'):
        previous, peak = None, 0
        for row in sorted((r for r in rows if r['operator'] == operator), key=lambda r: r['step']):
            size, summary = row['actual_bytes'], row['summary']
            if size is not None:
                peak = max(peak, size)
            out = dict(operator=operator, step=row['step'], status=row['status'],
                origin=row['origin'], description_bytes=size, delta_bytes=None,
                cost_ratio=None, peak_retained_bytes=peak, structural_chars=None,
                observable_bits=None, ones=None, bytes_per_observable_bit=None,
                reachable_records=None, required_bytes=row['required_bytes'],
                elapsed_seconds=row['elapsed_seconds'], peak_worker_rss_bytes=row['peak_rss_bytes'])
            if size is not None:
                out.update(delta_bytes=size-previous if previous is not None else None,
                    cost_ratio=size/previous if previous else None,
                    structural_chars=summary['chars'], observable_bits=summary['bits'],
                    ones=summary['ones'], bytes_per_observable_bit=size/summary['bits'] if summary['bits'] else None,
                    reachable_records=row['inventory']['reachable_nodes'])
                previous = size
            output.append(out)
    return output
