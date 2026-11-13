"""Fixed B6v synthetic inputs. Never imported by the autonomous worker."""
from itertools import product

from .boundary_memory import cases as previous_cases


def cases():
    out = []

    def add(panel, text, halo, geometry, horizons, **extra):
        out.append(dict(name=f'{panel}-{len(out):04d}', panel=panel, text=text,
                        halo=halo, geometry=list(geometry), horizons=horizons, **extra))

    for c in previous_cases():
        if c['panel'] == 'E' and c['halo'] == c['family_r']:
            add('E', c['text'], c['halo'], c['geometry'], 4, target_h=2)
        if (c['panel'] == 'U' and c['halo'] == c['family_r']
                and c['family_r'] in (0, 2, 8) and c['depth'] in (0, 2, 4)):
            add('U', c['text'], c['halo'], c['geometry'], c['depth']+3, target_h=c['depth']+2)
        if c['panel'] == 'D' and c['halo'] in (0, 1):
            add('D', c['text'], c['halo'], c['geometry'], 5, target_h=3)
    geometries = ((64, 5, 1), (7, 5, 2), (64, 4, 3), (64, 64, 1))
    for template in ('((x)xx)', '((xx)xx)', '(xx)(xx)', '(x(x)xx)', 'x(xx)x'):
        for bits in product('01', repeat=template.count('x')):
            values = iter(bits)
            text = ''.join(next(values) if c == 'x' else c for c in template)
            for halo in (0, 1):
                for geometry in geometries:
                    add('exhaustive', text, halo, geometry, 4, template=template)
    for n in (8, 32, 128, 512):
        for depth in (1, 4):
            for order, bits in [('alternating', '01'*n), ('grouped', '0'*n+'1'*n)]:
                for geometry in ((4096, 64, 8), (4096, 4096, 1)):
                    add('scale', '('*depth+bits+')'*depth, 0, geometry, 6,
                        n=n, depth=depth, order=order)
    for text in ('(0011)', '(0101)', '((1)0011)', '((1)0101)'):
        for geometry in ((64, 4, 1), (64, 5, 2), (64, 64, 1)):
            add('cut_pairs', text, 0, geometry, 4)
    if len(out) != 685:
        raise ValueError('Fixed B6v bank count changed')
    return out
