"""Slow synthetic-only witnesses, independent of the production arithmetic."""
from fractions import Fraction


def project(raw, symbols):
    values = []
    for index in range(symbols):
        code = (raw[index//4] >> (6-2*(index % 4))) & 3
        if code in (0, 1):
            values.append(code)
    return bytes(values)


def integrals(curve, queries):
    edges, left, right = [[Fraction(float(x)) for x in vector] for vector in curve]
    result = []
    for a, b in zip(queries, queries[1:]):
        a, b = Fraction(int(a)), Fraction(int(b))
        mass = Fraction(0)
        for i in range(len(left)):
            lo, hi = max(a, edges[i]), min(b, edges[i+1])
            if lo < hi:
                slope = (right[i]-left[i])/(edges[i+1]-edges[i])
                intercept = left[i]-slope*edges[i]
                mass += slope*(hi*hi-lo*lo)/2+intercept*(hi-lo)
        result.append(float(mass/(b-a)))
    return result


def expanded_copy(word):
    return word+bytes([0])+word+bytes([0, 1])
