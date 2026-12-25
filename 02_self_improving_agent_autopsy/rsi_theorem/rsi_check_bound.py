"""Check the sharp bound against every vertex of small clipped cubes."""

from fractions import Fraction as Q
from itertools import product

from rsi_gain_bound import need, witness


def vertices(h, d, a):
    best = None
    for v in product((0, 1), repeat=len(h)):
        u = sum(x * y for x, y in zip(h, v, strict=True))
        cost = sum(x * y for x, y in zip(d, v, strict=True))
        options = [Q(cost)] if u >= a else []
        for j, x in enumerate(h):
            if x:
                change = (a - u) / x
                if 0 <= v[j] + change <= 1:
                    options.append(cost + change * d[j])
        if options:
            best = min(options) if best is None else min(best, *options)
    return best


def run():
    cases = 0
    for i, j, k, l in product(range(-2, 3), repeat=4):
        h = (i, j, -i - j)
        d = (k, l, -k - l)
        lim = sum(max(v, 0) for v in h)
        if not lim:
            continue
        for a in (Q(lim, 4), Q(lim, 2), Q(lim)):
            need(witness(h, d, a)[0] == vertices(h, d, a), "vertex test")
            cases += 1
    print("Verified", cases, "finite cases by enumeration")


if __name__ == "__main__":
    run()
