"""Exact projected-stage reference; no observed data or source-file access."""
from dataclasses import dataclass

from .block_probe import Blocks


@dataclass
class Reference:
    graph: Blocks
    stages: list

    def root(self, depth):
        return self.stages[depth][0]

    def length(self, depth):
        return self.graph.nodes[self.root(depth)].bits

    def supports(self, depth):
        total = self.length(depth)
        if depth == 19:
            return {'full': (0, total)}
        parent = self.length(depth-1)
        result = dict(full=(0, total), P=(0, parent), C=(parent, 2*parent+3),
                      T=(2*parent+3, total), G=(parent, total))
        if depth > 20:
            result['accumulated'] = (self.length(20), total)
        return result


def build(depth=24):
    if type(depth) is not int or not 1 <= depth <= 24:
        raise ValueError('Reference depth must be an integer in 1..24; no B25')
    g = Blocks()
    stages = [(g.empty,)]
    for n in range(depth):
        previous = stages[-1]
        current = []
        for j in range(n+2):
            parts = [previous[min(j, n)], g.zero]
            for q in range(j, n+1):
                parts.extend((previous[q], g.zero, g.one))
            parts.extend((g.zero, g.one)*(j+1))
            current.append(g.concat(*parts))
        stages.append(tuple(current))
    return Reference(g, stages)


def validate_result(result, depth, supports, bins=4096):
    """Reject domain disagreement before considering any count match."""
    spec = result['spec']
    if (type(spec['depth']) is not int or spec['depth'] != depth
            or type(spec['observable']) is not int
            or spec['observable'] != supports['full'][1]):
        raise ValueError(f'B{depth}: depth/length disagrees with derived reference')
    expected = {name: list(span) for name, span in supports.items()}
    if spec['supports'] != expected or set(result['profiles']) != set(expected):
        raise ValueError(f'B{depth}: archived support inventory disagrees')
    if type(spec['k']) is not int or spec['k'] != bins:
        raise ValueError(f'B{depth}: unexpected bin resolution')
    for name, (start, stop) in supports.items():
        p = result['profiles'][name]
        if p['start'] != start or p['stop'] != stop or len(p['counts']) != bins:
            raise ValueError(f'B{depth}/{name}: profile boundaries or count length differ')
        widths = [(start+(i+1)*(stop-start)//bins)-(start+i*(stop-start)//bins)
                  for i in range(bins)]
        if any(type(c) is not int or not 0 <= c <= w for c, w in zip(p['counts'], widths)):
            raise ValueError(f'B{depth}/{name}: invalid integer count')


def comparison(predicted, observed, k):
    if len(predicted) != len(observed) or len(predicted) % k:
        raise ValueError('Incompatible nested partitions')
    stride = len(predicted)//k
    delta = [sum(predicted[j:j+stride])-sum(observed[j:j+stride])
             for j in range(0, len(predicted), stride)]
    return dict(k=k, cells=k, mismatches=sum(d != 0 for d in delta),
                maximum_absolute_count_error=max(map(abs, delta), default=0),
                total_signed_count_error=sum(delta))
