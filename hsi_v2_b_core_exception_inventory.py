"""B6n compact exception inventory; explicit foreground invocation only."""
import argparse
from pathlib import Path
import sys

from v2.predictive_growth.core_exception_inventory import Limits, ResourceLimit, digest, execute, require


PROTOCOL = {
    'docs/HSI_v2_B6n_Minimal_Predictive_State_Proposal_v0.1.md':
        'D9860B3CFCB61CB85A5C7F0B65BCF9768C6262CE3B5C81F5BBEB7C51BBCBE48A',
    'msgs/20261026T1305_iban_to-ariadna_b6n-execution-go.md':
        'D9D5BC913BD336555955D9DE8FD8F438C7E2FAD2CC98ABA48B6F254AE9E8C17E',
}


def protocol_binding(workspace):
    """Explicit policy documents, separate from the 27 scientific inputs."""
    hashes = {}
    for relative, expected in PROTOCOL.items():
        path = workspace / relative
        require(path.stat().st_size <= 16 << 20, 'Protocol document exceeds size limit: ' + relative)
        with path.open('rb') as stream:
            raw = stream.read((16 << 20) + 1)
        require(len(raw) <= 16 << 20 and digest(raw) == expected, 'Protocol identity differs: ' + relative)
        hashes[relative] = digest(raw)
    return dict(workspace=str(workspace), hashes=hashes, role='proposal and direct execution authorization')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seconds', type=float, default=60)
    parser.add_argument('--memory-mib', type=int, default=256)
    parser.add_argument('--file-mib', type=int, default=16)
    parser.add_argument('--total-mib', type=int, default=64)
    args = parser.parse_args(argv)
    print(f'B6n compact inventory | 27 allowlisted files | 1 worker | time cap {args.seconds:g} s | '
          f'RAM cap {args.memory_mib} MiB | source and SQL readers disabled', flush=True)
    try:
        result = execute(args.input_root, args.output,
            Limits(args.seconds, args.memory_mib << 20, args.file_mib << 20, args.total_mib << 20),
            command=[sys.executable, str(Path(__file__).resolve()), *(sys.argv[1:] if argv is None else argv)],
            protocol=protocol_binding(Path(__file__).resolve().parent.parent))
    except Exception as error:
        status = 'RESOURCE-UNRESOLVED' if isinstance(error, ResourceLimit) else 'ERROR'
        print(f'{status}: {error}\nSTOP: preserve partial output; inspect events.jsonl if created. '
              'No further stage was started.', file=sys.stderr, flush=True)
        return 1
    c = result['counts']
    print(f'Completed: {c["classes"]} classes / {c["occurrences"]} labelled rows reconciled; '
          f'{c["mismatch_classes"]} exception classes / {c["mismatch_occurrences"]} rows / '
          f'{c["first_witness_positions"]} first-witness positions.\n'
          f'Elapsed {result["elapsed_seconds"]:.2f} s | peak sampled RAM {result["peak_rss_bytes"] / (1 << 20):.1f} MiB | '
          f'1 worker | manifest: {args.output / "manifest.json"}\n'
          'STOP: first-witness inventory only; no ancestry claim, SQL, intervention or B24 stage follows.', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
