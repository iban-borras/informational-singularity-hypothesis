"""Fixed-budget density transport through the ideal projected-stage recurrence."""
from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    length: int
    densities: tuple[float, ...]

    @property
    def bins(self):
        return len(self.densities)

    def pieces(self):
        return ((self.length*i//self.bins,
                 self.length*(i+1)//self.bins, value)
                for i, value in enumerate(self.densities))


def from_counts(length, counts):
    bins = len(counts)
    if length < bins or not bins:
        raise ValueError('Each source cell needs positive width')
    return Profile(length, tuple(counts[i] / (length*(i+1)//bins-length*i//bins)
                                 for i in range(bins)))


def _curve(parts):
    edges, heights, cumulative = [0], [], [0.0]
    for part in parts:
        if isinstance(part, int):
            part = Profile(1, (float(part),))
        if part.length < 1:
            continue
        offset = edges[-1]
        for start, stop, density in part.pieces():
            if not 0 <= density <= 1 or start >= stop:
                raise ValueError('Invalid transport component')
            edges.append(offset+stop)
            heights.append(density)
            cumulative.append(cumulative[-1]+(stop-start)*density)
    return edges, heights, cumulative


def _mass(curve, position):
    edges, heights, cumulative = curve
    if not 0 <= position <= edges[-1]:
        raise ValueError('Transport query outside domain')
    index = min(bisect_right(edges, position)-1, len(heights)-1)
    return cumulative[index]+(position-edges[index])*heights[index]


def project(parts, budget):
    curve = _curve(parts)
    length = curve[0][-1]
    if length < 1:
        raise ValueError('Projected stage must be nonempty')
    bins = min(budget, length)
    edges = [length*i//bins for i in range(bins+1)]
    masses = [_mass(curve, edge) for edge in edges]
    densities = tuple(max(0.0, min(1.0, (masses[i+1]-masses[i])/
                                         (edges[i+1]-edges[i]))) for i in range(bins))
    return Profile(length, densities)


def next_stages(previous, budget):
    """Equation (A); no held-out profile or target length is an input."""
    n = len(previous)-1
    result = []
    for j in range(n+2):
        parts = [previous[min(j, n)], 0]
        for q in range(j, n+1):
            parts.extend((previous[q], 0, 1))
        parts.extend((0, 1)*(j+1))
        result.append(project(parts, budget))
    return tuple(result)


def region_densities(profile, start, stop, bins):
    if not 0 <= start < stop <= profile.length or bins > stop-start:
        raise ValueError('Invalid scoring region')
    curve = _curve((profile,))
    edges = [start+(stop-start)*i//bins for i in range(bins+1)]
    masses = [_mass(curve, edge) for edge in edges]
    return [(masses[i+1]-masses[i])/(edges[i+1]-edges[i]) for i in range(bins)]
