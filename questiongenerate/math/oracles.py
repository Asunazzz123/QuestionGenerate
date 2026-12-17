"""Independent exact solvers used by the dataset audit."""

from itertools import product

import sympy as sp

X, Y = sp.symbols("x y", real=True)
Z = sp.Symbol("z")


def components(value):
    values = sp.expand(value).as_real_imag()
    if any(part.is_Integer is not True for part in values):
        raise ValueError(f"oracle did not obtain a Gaussian integer: {value}")
    return tuple(map(int, values))


def evaluate_at(expression, x, y):
    return expression.subs({X: x, Y: y})


def fiber_multiplicity(p, n):
    domain = sp.GF(p) if p else sp.QQ
    polynomial = sp.Poly(Z**n - 1, Z, domain=domain)
    _, layers = polynomial.sqf_list()
    multiplicities = {exponent for _, exponent in layers}
    if len(multiplicities) != 1:
        raise ValueError("the geometric branches do not have a common multiplicity")
    return sum(factor.degree() for factor, _ in layers), multiplicities.pop()


def infinitesimal_base_change(m, n, s, p):
    e, x, t = sp.symbols("e x t")
    equations = [(x**m - t**n).subs(t, e**p), e**s]
    basis = sp.groebner(equations, x, e, domain=sp.QQ)
    leading_terms = [poly.LM(order=basis.order).exponents for poly in basis.polys]
    x_bound = min(x_power for x_power, e_power in leading_terms if e_power == 0)
    e_bound = min(e_power for x_power, e_power in leading_terms if x_power == 0)
    dimension = sum(
        not any(i >= x_power and j >= e_power for x_power, e_power in leading_terms)
        for i, j in product(range(x_bound), range(e_bound))
    )
    jacobian = sp.Matrix(equations).jacobian((x, e)).subs({x: 0, e: 0})
    return dimension, 2 - jacobian.rank()


def wirtinger_distance(x, y, a, b, power):
    squared_distance = (X - a)**2 + (Y - b)**2
    f = squared_distance**power
    real_gradient = sp.diff(f, X) + sp.I * sp.diff(f, Y)
    return components(evaluate_at(real_gradient / 2, x, y))


def vector_field_bracket(x, y, m, n, a, b):
    def v(f):
        return a * Z**m * sp.diff(f, Z)

    def w(f):
        return b * Z**n * sp.diff(f, Z)

    return components((v(w(Z)) - w(v(Z))).subs(Z, x + sp.I * y))


def complex_pullback(x, y, m, n, a, b):
    f = a * (X + sp.I * Y)**m + b * (X - sp.I * Y)**n
    dx, dy = (evaluate_at(sp.diff(f, variable), x, y) for variable in (X, Y))
    dz, dzbar = sp.Matrix([[1, 1], [sp.I, -sp.I]]).inv() * sp.Matrix([dx, dy])
    return components(dz) + components(dzbar)


def exterior_derivative(x, y, m, n, r, s, a, b):
    z, zbar = X + sp.I * Y, X - sp.I * Y
    p, q = a * z**m * zbar**n, b * z**r * zbar**s
    dx_coefficient, dy_coefficient = p + q, sp.I * (p - q)
    in_real_frame = sp.diff(dy_coefficient, X) - sp.diff(dx_coefficient, Y)
    wedge_change = sp.Matrix([[1, sp.I], [1, -sp.I]]).det()
    return components(evaluate_at(in_real_frame / wedge_change, x, y))


def real_coframe_determinant(matrix):
    a, b, c, d = [sp.Matrix([[r, -i], [i, r]]) for r, i in matrix]
    return (int(a.row_join(b).col_join(c.row_join(d)).det()),)


def hermitian_curvature(a, b, c):
    metric = sp.exp(2 * (a * X**2 + b * X * Y + c * Y**2)) * sp.eye(2)
    variables = X, Y
    inv = metric.inv()

    def christoffel(i, j, k):
        return sum(
            inv[i, l] * (sp.diff(metric[k, l], variables[j])
                         + sp.diff(metric[j, l], variables[k])
                         - sp.diff(metric[j, k], variables[l])) / 2
            for l in range(2)
        )

    origin = {X: 0, Y: 0}
    gamma_122 = christoffel(0, 1, 1)
    gamma_112 = christoffel(0, 0, 1)
    derivative = (sp.diff(gamma_122, X) - sp.diff(gamma_112, Y)).subs(origin)
    quadratic = sum(
        (christoffel(0, 0, l) * christoffel(l, 1, 1)
         - christoffel(0, 1, l) * christoffel(l, 0, 1)).subs(origin)
        for l in range(2)
    )
    # At the origin the metric is the identity, so R^1_212 is the sectional curvature.
    return (int(derivative + quadratic),)


ORACLES = {
    "fiber_multiplicity": fiber_multiplicity,
    "infinitesimal_base_change": infinitesimal_base_change,
    "wirtinger_distance": wirtinger_distance,
    "vector_field_bracket": vector_field_bracket,
    "complex_pullback": complex_pullback,
    "exterior_derivative": exterior_derivative,
    "real_coframe_determinant": real_coframe_determinant,
    "hermitian_curvature": hermitian_curvature,
}
