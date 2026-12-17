"""Exact checks for the Fano scalar potential and the distinct Steane code.

Run with Python, NumPy and SymPy. The scalar fields commute. Identifying
their supports with Pauli operators is a separate test, not quantization.
"""
from functools import reduce
from itertools import combinations, permutations
from operator import xor

import numpy as np
import sympy as sp

POINTS = range(1, 8)
LINES = [t for t in combinations(POINTS, 3) if reduce(xor, t) == 0]
CHECKS = [tuple(v for v in POINTS if v not in t) for t in LINES]
PLANES = [q for q in combinations(range(8), 4) if reduce(xor, q) == 0]


def code_check():
    """Enumerate all Hamming words and both Steane logical basis states."""
    def mask(support):
        return sum(1 << (v-1) for v in support)

    words = {mask(c) for c in CHECKS} | {0}
    one = {x ^ 127 for x in words}
    assert len(words) == len(one) == 8 and words.isdisjoint(one)
    hamming = {x for x in range(128)
               if all((x & c).bit_count() % 2 == 0 for c in words)}
    assert hamming == words | one
    for c in words:
        for state in (words, one):
            assert {x ^ c for x in state} == state  # X check
            assert all((x & c).bit_count() % 2 == 0 for x in state)  # Z check
    for line in map(mask, LINES):
        assert {x ^ line for x in words} == one  # logical X
        assert all((x & line).bit_count() % 2 == 0 for x in words)
        assert all((x & line).bit_count() % 2 == 1 for x in one)  # logical Z
    assert set(PLANES) == set(CHECKS) | {(0, *t) for t in LINES}
    print("7 logical supports / 7 check supports / 14 affine planes")
    print("On the code: sum XXX = 7 X_L, sum ZZZ = 7 Z_L; each check sum = 7 I")


def symmetries():
    """All 8! actions on the zero-sum hyperplane, using integer numerators."""
    H = np.array([[(-1)**((a & i).bit_count()) for i in POINTS] for a in range(8)])
    assert not H.sum(0).any() and np.array_equal(H.T @ H, 8 * np.eye(7))
    # y = H x / sqrt(8); sum y^3 = 6 F / sqrt(8).
    tensor = np.einsum("ai,aj,ak->ijk", H, H, H)
    labels = np.arange(1, 8)
    assert np.array_equal(tensor, 8 * (labels[:, None, None] ^ labels[None, :, None]
                                        ^ labels[None, None, :] == 0))
    triples, complements = np.array(LINES)-1, np.array(CHECKS)-1
    # Preserving B forces the images of each coordinate axis to have B=0.
    # Identify *all* actions satisfying this necessary test, then verify
    # sufficiency on their monomials (including signs), not random vectors.
    transforms = H.T @ H[np.array(list(permutations(range(8))))]
    on_axes = sum(np.prod(transforms[:, support, :], axis=1) for support in complements)
    keep = np.all(on_axes == 0, axis=1)
    signed = (np.abs(transforms) == 8).sum((1, 2)) == 7
    assert np.array_equal(keep, signed) and keep.sum() == 1344
    mapping = transforms[keep] // 8
    index, signs = np.argmax(abs(mapping), axis=2), mapping.sum(axis=2)
    for supports in (triples, complements):
        assert np.all(signs[:, supports].prod(2) == 1)
        transformed = np.sort((1 << index[:, supports]).sum(2), axis=1)
        assert np.all(transformed == np.sort((1 << supports).sum(1)))
    print("Cubic actions:", len(transforms), "also preserving B:", keep.sum())


def interaction(x, supports):
    return sum(sp.prod(x[i] for i in t) for t in supports)


def field_theory(dimension):
    """MS at d=4-epsilon. dimension here is field count, not spacetime d.

    V = M R/2 - g F + u R² + v B + w D in seven fields. In eight fields
    replace B by all affine planes and omit the explicit cubic. Derive the
    one-loop polynomial from the Hessian before finding its real roots.
    """
    x = sp.symbols("x:8")
    M, g, u, v, w, t = sp.symbols("M g u v w t")
    fields = x[-dimension:]
    R = sum(y**2 for y in fields)
    D = sum(y**4 for y in fields)
    F = interaction(x, LINES)
    B = interaction(x, CHECKS)
    planes = interaction(x, PLANES)
    assert sp.expand(planes - x[0]*F - B) == 0
    if dimension == 7:
        cubic, quartic = F, B
        y = [sum((-1)**((i & a).bit_count())*x[i] for i in POINTS)
             / sp.sqrt(8) for a in range(8)]
        assert sp.expand(8*sum(z**4 for z in y) - 3*R**2 + 2*D - 24*B) == 0
        assert sp.expand(sum(F.diff(z)**2 for z in fields) - (R**2-D)/2 - 6*B) == 0
    elif dimension == 8:
        cubic, quartic = 0, planes
    else:
        raise ValueError("seven or eight fields only")
    V = M*R/2 - g*cubic + u*R**2 + v*quartic + w*D
    hessian = sp.hessian(V, fields)
    trace = sp.Poly(sum(z**2 for z in hessian)/2, *fields)
    coeff = trace.coeff_monomial
    a = coeff(x[1]**2*x[2]**2)/2
    b = coeff(x[4]*x[5]*x[6]*x[7])
    c = coeff(x[1]**4) - a
    mass = 2 * coeff(x[1]**2)
    coupling = -coeff(x[1]*x[2]*x[3])
    expected = dimension*M**2/2 + mass*R/2 - coupling*cubic + a*R**2 + b*quartic + c*D
    assert sp.expand(trace.as_expr() - expected) == 0
    print(f"\n{dimension} fields: one-loop numerators (divide by 16 pi²)")
    print("M, g:", mass, coupling)
    print("u, v, w:", a, b, c)
    if dimension == 7:
        assert c.subs(w, 0) == -v**2
        assert sp.expand((b + 12*c).subs(v, -12*w)) == 0
        K = 7*u + v + w
        aligned = {y: t for y in fields}
        aligned[M] = 3*g*t - 4*K*t**2
        parallel = t*(8*K*t - 3*g)
        transverse = 4*g*t + (8*w-6*v)*t**2
        assert all(not sp.expand(V.diff(y).subs(aligned)) for y in fields)
        predicted = sp.eye(7)*transverse + sp.ones(7)*(parallel-transverse)/7
        assert (hessian.subs(aligned) - predicted).applyfunc(sp.expand).is_zero_matrix
        assert not sp.factor(V.subs(aligned).subs(t, g/(2*K)))
        print("Aligned Hessian eigenvalues (1,6):", parallel, transverse)
    else:
        axis = {y: 0 for y in x[1:]}
        axis.update({x[0]: t, M: -4*(u+w)*t**2})
        assert all(not sp.expand(V.diff(y).subs(axis)) for y in fields)
        masses = sp.diag(8*(u+w)*t**2, *([-4*w*t**2]*7))
        assert (hessian.subs(axis) - masses).applyfunc(sp.expand).is_zero_matrix
        print("Axis Hessian eigenvalues (1,7):", masses[0, 0], masses[1, 1])

    # Divide the dimensionless quartics by 16 pi² epsilon. IR attraction
    # requires positive eigenvalues of d beta / d coupling with mu d/d mu.
    beta = sp.Matrix([a-u, b-v, c-w])
    jac = beta.jacobian((u, v, w))
    roots = sp.solve_poly_system(beta, u, v, w)
    real = [r for r in roots if all(z.is_real for z in r)]
    assert len(roots) == 8 and len(real) == 6
    print("Real roots and quartic eigenvalues / epsilon:")
    for root in real:
        eig = jac.subs(dict(zip((u, v, w), root))).eigenvals()
        values = sorted(value for value, count in eig.items() for _ in range(count))
        assert min(values) < 0
        print(root, values)


if __name__ == "__main__":
    code_check()
    symmetries()
    field_theory(7)
    field_theory(8)
