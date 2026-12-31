"""Six jump vectors for five predetermined frequencies in Paper II.

The deterministic part certifies a nearby exact solution using integers.
The simulation uses the printed decimal centre, converted to binary64.
Run python3 -B reproduce.py --only six_jumps.
"""
import math
import sys

import numpy as np

from experiments import ALPHA, B, SEED, TRIALS
from interpolation_experiment import SIX
from lattice_experiments import pvalues

K = 22
X = 2 * np.pi * K
A = (2, 3, 5, 7)
C = (3, -5, 7, -2)
FIVE = [(1., 1.)] + [(math.sqrt(a), math.copysign(math.sqrt(abs(c)), c))
                      for a, c in zip(A, C)]
EXTRA = (math.sqrt(7), math.sqrt(2))
NAMES = ('five', 'five_plus_opposite', 'universal_six')
# Order is p, r, u, v. Weights p, 1-p-r, r correspond to y = u, -3, v.
DECIMALS = ('0.337267456787234', '0.561874699194382',
            '3.030269863413543', '-14.163008494006291')
CENTRE = np.array(DECIMALS, dtype=float)
P, R, U, V = CENTRE
Y = np.array([U, -3., V])
W = np.array([P, 1-P-R, R])


def newton():
    """Reproduce the approximate centre from a coarser starting point."""
    z = np.array([.34, .56, 3.03, -14.16])
    a, b = np.array(FIVE[1:]).T
    theta = 2 * np.pi * (K*a - np.rint(K*a))
    s, c = np.sin(theta)[:, None], 1 - np.cos(theta)[:, None]
    for _ in range(8):
        p, r, u, v = z
        arg = np.outer(b, [u, -3, v])
        g = c * (1 - np.cos(arg)) - s * np.sin(arg)
        dg = b[:, None] * (c * np.sin(arg) - s * np.cos(arg))
        J = np.column_stack((g[:, 0]-g[:, 1], g[:, 2]-g[:, 1],
                             p*dg[:, 0], r*dg[:, 2]))
        z -= np.linalg.solve(J, g @ [p, 1-p-r, r])
    return z


# Fixed-point intervals. Only integers occur in the certificate.
D = 10**32


class Interval:
    """Endpoints are signed multiples of 1/D, rounded outwards."""
    def __init__(self, low, high=None):
        self.lo = low
        self.hi = low if high is None else high

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __neg__(self):
        return Interval(-self.hi, -self.lo)

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        if type(other) is int:
            ends = (self.lo * other, self.hi * other)
            return Interval(min(ends), max(ends))
        ends = [a*b for a in (self.lo, self.hi) for b in (other.lo, other.hi)]
        return Interval(min(ends)//D, -((-max(ends))//D))

    def div(self, n):
        if n <= 0:
            raise ValueError("Positive divisor required")
        return Interval(self.lo//n, -((-self.hi)//n))

    def bound(self):
        return max(abs(self.lo), abs(self.hi))


ZERO, ONE = Interval(0), Interval(D)


def atan_reciprocal(q):
    # After 24 terms the alternating tail lies in [0, q^(-49)/49].
    s = sum((ONE.div((2*j+1)*q**(2*j+1)) * (-1)**j for j in range(24)), ZERO)
    return s + Interval(0, ONE.div(49*q**49).hi)


def root(n):
    k = math.isqrt(n*D*D)
    return Interval(k, k+1)


def trig(x):
    """Enclose sin and cos by Taylor through degree 24 and six doublings."""
    x = x.div(64)
    if x.bound() > D:
        raise ValueError('Taylor argument too large')
    s, c, term = ZERO, ONE, ONE
    for j in range(1, 25):
        term = (term*x).div(j)
        if j % 2:
            s = s + term * (-1)**(j//2)
        else:
            c = c + term * (-1)**(j//2)
    e = ONE.div(math.factorial(25)).hi
    s, c = s + Interval(-e, e), c + Interval(-e, e)
    for _ in range(6):
        s, c = s*c*2, c*c - s*s
    return s, c


def enclosure(radius):
    """g-averages and Jacobian on a closed max-norm box, radius in 1/D."""
    pi = atan_reciprocal(5)*16 - atan_reciprocal(239)*4
    z = [int(s.replace('.', ''))*(D//10**15) for s in DECIMALS]
    p, r, u, v = [Interval(h-radius, h+radius) for h in z]
    if min(p.lo, r.lo, (ONE-p-r).lo, u.lo, -3*D-v.hi) <= 0:
        raise ValueError("Invalid support or weights")
    f, J = [], []
    for a, c, j in zip(A, C, (31, 38, 49, 58)):
        s, t = trig(pi*2*(root(a)*K - ONE*j))
        b = root(abs(c)) * (1 if c > 0 else -1)
        g, dg = [], []
        for y in (u, ONE*(-3), v):
            h, l = trig(b*y)
            g.append((ONE-t)*(ONE-l) - s*h)
            dg.append(b*((ONE-t)*h - s*l))
        f.append(p*g[0] + (ONE-p-r)*g[1] + r*g[2])
        J.append([g[0]-g[1], g[2]-g[1], p*dg[0], r*dg[2]])
    return f, J


def certify():
    """Prove contraction of z -> z - M f(z) on the cube of radius 1e-12."""
    M = ((751, 488, 27, 36), (-490, -588, -99, -394),
         (-107, 734, 564, -417), (-468, 631, -409, 318))  # units 1/1000
    radius = D//10**12
    f, _ = enclosure(0)
    _, J = enclosure(radius)
    def apply(row, col):
        return sum((x*m for x, m in zip(col, row)), ZERO).div(1000)
    err = max(apply(row, f).bound() for row in M)
    lip = max(sum(((ONE if i == j else ZERO) - apply(row, col)).bound()
                  for j, col in enumerate(zip(*J))) for i, row in enumerate(M))
    # A Lipschitz constant <1 also implies M has full rank via M J.
    res = max(x.bound() for x in f)
    if not (lip < D and err*D + lip*radius < radius*D):
        raise ArithmeticError("Contraction check failed")
    return res, err, lip


def discrepancies(pairs, delta=1.):
    a, b = np.array(pairs).T
    x = 2 * np.pi * (K*a - np.rint(K*a))
    y = np.outer(b, Y)
    joint = (np.cos(x[:, None] + y)-1) @ W
    margins = np.cos(x)-1 + (np.cos(y)-1) @ W
    return np.exp(delta*margins)*np.expm1(delta*(joint-margins))


def increments(rng, m, shared):
    """Return first coordinate in multiples of X and actual second coordinate."""
    marks = rng.poisson(W[None, :, None]/2, (2, 3, m))
    d = marks[0] - marks[1]
    x = d.sum(axis=0) if shared else rng.poisson(.5, m) - rng.poisson(.5, m)
    return x, U*d[0] - 3*d[1] + V*d[2]


def scores(x, y, orders):
    """Group equal increments. At first frequency 1 the character is constant."""
    a, b = np.array(FIVE[1:] + [EXTRA] + SIX[2:]).T
    xd, i, nx = np.unique(x, return_inverse=True, return_counts=True)
    yd, j, ny = np.unique(y, return_inverse=True, return_counts=True)
    theta = 2 * np.pi * (K*a - np.rint(K*a))
    u = np.exp(1j * np.outer(theta, xd))
    v = np.exp(1j * np.outer(b, yd))
    u -= (u @ nx / x.size)[:, None]
    v -= (v @ ny / y.size)[:, None]
    cells = xd.size * yd.size
    weights = (u[:, :, None] * v[:, None, :]).reshape(-1, cells)
    keys = cells * np.arange(len(orders))[:, None] + yd.size * i + j[orders]
    counts = np.bincount(keys.ravel(), minlength=cells * len(orders))
    z = np.einsum('kj,bj->bk', weights, counts.reshape(-1, cells)) / x.size
    terms = np.abs(z)**2
    five = terms[:, :4].sum(axis=1)
    return np.column_stack((five, five + terms[:, 4], terms[:, 5:].sum(axis=1)))


def simulate(row, m, shared, trials=TRIALS):
    def stream(k):
        return np.random.Generator(np.random.PCG64([SEED, row, m, k]))
    rng, ranks = stream(0), stream(1)
    orders = np.broadcast_to(np.arange(m), (B + 1, m)).copy()
    d = np.empty((trials, 3), dtype=np.int8)
    for i in range(trials):
        x, y = increments(rng, m, shared)
        orders[1:] = ranks.permuted(np.broadcast_to(orders[0], (B, m)), axis=1)
        d[i] = pvalues(scores(x, y, orders), ranks.random()) <= ALPHA
    return d


def main():
    print(f'Python {sys.version.split()[0]}, NumPy {np.__version__}')
    print(f'PCG64([{SEED}, row, m, k]), k=0 data, 1 permutations and tie breaker')
    print(f'{TRIALS} trials, B={B}, alpha={ALPHA}')
    print('Five locations (1,1), (sqrt(2),sqrt(3)), (sqrt(3),-sqrt(5)),')
    print('              (sqrt(5),sqrt(7)), (sqrt(7),-sqrt(2)). Add (sqrt(7),sqrt(2)).')
    print('Jump vectors ±(44π,y) with y=u,-3,v and respective masses p,1-p-r,r split equally.')
    print('Centre p,r,u,v:', *DECIMALS)
    print('Newton output:', *(f'{x:.12f}' for x in newton()))
    print('Certificate on the max-norm cube of radius 1e-12. Integer upper bounds:')
    for label, val in zip(('||f(centre)||', '||Mf(centre)||', 'sup ||I-MJ||'), certify()):
        print(f'  {label} <= {val}/{D}')
    print('Population F at decimal centre (binary64), shared clock, unit step:')
    for group, pairs in [('five', FIVE), ('extra', [EXTRA]), ('E6', SIX)]:
        print(group, *(f'{z:.12f}' for z in discrepancies(pairs)))
    for row, shared in [(70, False), (71, True)]:
        print(f'Row {row}, shared={shared}, order:', *NAMES)
        for m in (32, 128):
            d = simulate(row, m, shared)
            p = d.mean(axis=0)
            print(f'  m={m} counts', *d.sum(axis=0))
            print('    % (SE pp)', *(f'{100*r:.2f} ({100*math.sqrt(r*(1-r)/TRIALS):.2f})'
                                     for r in p))
            for k in (1, 2):
                diff = d[:, k] - d[:, 0]
                print(f'    {NAMES[k]} minus five {100*diff.mean():+.2f} pp '
                      f'(SE {100*diff.std(ddof=1)/math.sqrt(TRIALS):.2f}) '
                      f'discordant {(diff>0).sum()} vs {(diff<0).sum()}', flush=True)


if __name__ == '__main__':
    main()

