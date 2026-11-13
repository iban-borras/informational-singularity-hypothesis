"""Predeclared source metadata and partitions. No source payload I/O."""
from pathlib import Path

SCALES = (16, 64, 256, 1024, 4096)
MODELS = ('global', 'copy', 'drift', 'scale0', 'scale2')
N = {19: 3975956062, 20: 11198388932, 21: 31450144109,
     22: 88092828216, 23: 246162834941, 24: 686779035011}
STRUCTURAL = {19: 4102448032, 20: 11529549212, 21: 32317132981,
              22: 90362617148, 23: 252105209576, 24: 702337796227}
COMPRESSED = {19: 98133700, 20: 267015750, 21: 723794138,
              22: 1953550892, 23: 5264486973, 24: 14161177449}
SOURCE_SHA = {
    19: 'BBC2C50BE8B9CBFEA0D755C4CB68572623D7B9821EF2321DB1F702B058F12718',
    20: 'B1FE25ACB1729C4862BE843559696206896402E3698E5F2F671F3E37795CA3D8',
    23: '9BCBCDBB7C3E5D9CAEBB1D4C47403F36FB08DCC5DFFCB0716163BAD9705BD1B7',
    24: 'B766982BDB9AF90975F8E4D0B7D92D413964E402DBB32044C2FC8EBF0AE57702',
}
SIDECAR_SHA = {
    19: 'D5C18F41E8D7A1F71CF8031A49FFCCFCB15BD31B7932A1F22FC11B065C50E9CF',
    20: 'C46BBB6A01F83E349283743AC6BE90F06FB05992B764B5D71095A4C001BBAD4B',
    21: '959597851472077578A263D72BE28237F2E2AD48E87BA327048927D0F7A31FD3',
    22: '678B12EE5C51D0F04E3233AE791C0599C6DFF1D136156107E25D3EF1E54552DA',
    23: '1C76FE8DEE4B0DCF0B5B371746136CFA15ADC583FF54717EE6630DD875646C21',
    24: '9B9AC11AD1858EE98FE13EB19A402FB7C3A447811438CC59EB7AE591E89F6851',
}
SOURCE_ROOT = Path('D:/Iban/Projectes/HSI/results/level0/phi_snapshots/var_B')
OUTPUT_ROOT = Path('D:/Iban/Projectes/HSI/results/hsi_v2/b_growth_forecast')
EPSILON, TAU = 1/1024, 1/64
NUMERIC_ATOL = 2e-10


def partition(start, stop, k):
    if not (0 <= start < stop and 1 <= k <= stop-start):
        raise ValueError('Invalid nonempty partition')
    return [start+j*(stop-start)//k for j in range(k+1)]


def domains(n, total, seed_length=None):
    if total <= 2*n+3:
        raise ValueError('Closure domain is empty or unknown')
    result = dict(full=(0, total), P=(0, n), C=(n, 2*n+3),
                  T=(2*n+3, total), G=(n, total))
    if seed_length is not None and seed_length < total:
        result['accumulated'] = (seed_length, total)
    return result


def production_job(depth):
    supports = {'full': (0, N[depth])} if depth == 19 else domains(
        N[depth-1], N[depth], N[20] if depth > 20 else None)
    return dict(depth=depth, observable=N[depth], structural=STRUCTURAL[depth],
                compressed=COMPRESSED[depth], expected_sha256=SOURCE_SHA.get(depth),
                sidecar_sha256=SIDECAR_SHA[depth], supports=supports,
                parent_length=N.get(depth-1) if depth > 19 else None, k=4096)
