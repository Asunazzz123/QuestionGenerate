"""Parameter generators and reference solutions for the supported math families."""

from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Variant:
    parameters: dict
    statement: str
    answer: tuple[int, ...]
    solution: str


def fiber_multiplicity(rng: Random) -> Variant:
    p = rng.choice((0, 2, 3, 5))
    n = rng.randint(2, 18)
    reduced_degree = n
    if p:
        while reduced_degree % p == 0:
            reduced_degree //= p
    multiplicity = n // reduced_degree
    return Variant(
        {"p": p, "n": n},
        f"设 k 为特征是 {p} 的代数闭域。两条仿射直线分别以 t=x^{n} 和 t=y^{n}"
        " 映到同一条仿射直线。求纤维积的底层约化概形的不可约分支数，以及每个分支在原纤维积中的泛点重数。"
        "按 [分支数, 泛点重数] 输出。",
        (reduced_degree, multiplicity),
        f"仿射纤维积的坐标环由关系 x^{n}-y^{n} 给出。写 n=mq。"
        "特征为零时取 q=1；正特征 p 下取整除 n 的最大 p 次幂为 q。"
        "于是关系可写成 (x^m-y^m)^q。"
        f"剩下的 m 个单位根互异，故 m={reduced_degree}，每个线性因子的重数为 {multiplicity}。",
    )


def infinitesimal_base_change(rng: Random) -> Variant:
    m, n, s, p = rng.randint(1, 5), rng.randint(1, 4), rng.randint(2, 6), rng.randint(1, 4)
    return Variant(
        {"m": m, "n": n, "s": s, "p": p},
        f"在 Q 上，设 X=Spec(Q[t,x]/(x^{m}-t^{n})) 并用 t 投影到 Spec(Q[t])。"
        f"沿 Spec(Q[e]/(e^{s})) 到 Spec(Q[t]) 的态射 t↦e^{p} 作基变换，"
        "记所得仿射概形的坐标环为 A。求 A 的 Q-向量空间维数与 e=x=0 处的 Zariski 切空间维数。"
        "按 [坐标环维数, 切空间维数] 输出。",
        (m * s, 1 if min(m, p * n) == 1 else 2),
        f"基变换后 A=Q[e,x]/(e^{s}, x^{m}-e^{p*n})。第二个关系关于 x 首一，"
        f"所以 A 在 Q[e]/(e^{s}) 上自由，秩为 {m}。"
        "切空间维数由原点处两条关系的线性部分决定。e 的幂关系没有线性项，"
        "第二条关系在任一指数为 1 时提供一个独立线性约束。",
    )


def xy(rng: Random) -> tuple[int, int]:
    return rng.choice((1, 2, -1, -2)), rng.choice((1, 2, -1, -2))


def xy_label(x: int, y: int) -> str:
    if not y:
        return str(x)
    unit = "i" if abs(y) == 1 else f"{abs(y)}i"
    if not x:
        return unit if y > 0 else f"-{unit}"
    sign = "+" if y > 0 else "-"
    return f"{x}{sign}{unit}"


def gaussian_components(value: complex) -> tuple[int, int]:
    if not (value.real.is_integer() and value.imag.is_integer()):
        raise ValueError(f"expected Gaussian integer, got {value}")
    return int(value.real), int(value.imag)


def wirtinger_distance(rng: Random) -> Variant:
    x, y = xy(rng)
    a, b = rng.randint(-2, 2), rng.randint(-2, 2)
    power = rng.randint(1, 3)
    if (x, y) == (a, b):
        a += 1
    dx, dy = x - a, y - b
    factor = power * (dx * dx + dy * dy) ** (power - 1)
    return Variant(
        {"x": x, "y": y, "a": a, "b": b, "power": power},
        f"令 f(z)=|z-({xy_label(a, b)})|^{2*power}。"
        f"取标准 Wirtinger 导数，求 ∂f/∂z̄ 在 z={xy_label(x, y)} 处的值。"
        "按 [实部, 虚部] 输出。",
        (factor * dx, factor * dy),
        f"令 w=z-({xy_label(a, b)})。有 f=(w w̄)^{power} 且 ∂f/∂z̄={power}(w w̄)^{power-1}w。"
        "将给定点代入即可。",
    )


def vector_field_bracket(rng: Random) -> Variant:
    x, y = xy(rng)
    m, n = rng.sample(range(1, 6), 2)
    a, b = rng.randint(1, 4), rng.choice((-3, -2, 1, 2, 3))
    coefficient = a * b * (n - m) * complex(x, y) ** (m + n - 1)
    return Variant(
        {"x": x, "y": y, "m": m, "n": n, "a": a, "b": b},
        f"在复平面上取全纯向量场 V=({a})z^{m}∂/∂z 与 W=({b})z^{n}∂/∂z。"
        f"按 [V,W]f=V(Wf)-W(Vf) 的约定，求点 z={xy_label(x, y)} "
        "处 [V,W] 对 ∂/∂z 的系数。按 [实部, 虚部] 输出。",
        gaussian_components(coefficient),
        f"写 V=f∂z 与 W=g∂z，交换子系数为 fg′−gf′，此处等于 ({a*b*(n-m)})z^{m+n-1}。"
        "按给定点求值。",
    )


def complex_pullback(rng: Random) -> Variant:
    x, y = xy(rng)
    m, n = rng.randint(1, 4), rng.randint(1, 4)
    a, b = rng.randint(1, 4), rng.choice((-3, -2, 1, 2, 3))
    z = complex(x, y)
    dz = gaussian_components(a * m * z ** (m - 1))
    dzbar = gaussian_components(b * n * z.conjugate() ** (n - 1))
    return Variant(
        {"x": x, "y": y, "m": m, "n": n, "a": a, "b": b},
        f"设光滑映射 F:C→C 的目标坐标 w 满足 w=({a})z^{m}+({b})z̄^{n}。"
        f"在 z={xy_label(x, y)} 处写 F*dw=A dz+B dz̄，"
        "按 [A 的实部, A 的虚部, B 的实部, B 的虚部] 输出。",
        dz + dzbar,
        f"拉回 F*dw=d(F)，对 z、z̄ 分别作 Wirtinger 微分，系数为 "
        f"A=({a*m})z^{m-1}、B=({b*n})z̄^{n-1}。",
    )


def exterior_derivative(rng: Random) -> Variant:
    x, y = xy(rng)
    a, b = rng.randint(1, 4), rng.randint(1, 4)
    m, n, r, s = (rng.randint(1, 4) for _ in range(4))
    z, zbar = complex(x, y), complex(x, -y)
    coefficient = b * r * z ** (r - 1) * zbar ** s - a * n * z ** m * zbar ** (n - 1)
    return Variant(
        {"x": x, "y": y, "m": m, "n": n, "r": r, "s": s, "a": a, "b": b},
        f"复平面上给定 1-形式 ω=({a})z^{m}z̄^{n} dz+({b})z^{r}z̄^{s} dz̄。"
        f"求点 z={xy_label(x, y)} 处 dω 中 dz∧dz̄ 的系数。按 [实部, 虚部] 输出。",
        gaussian_components(coefficient),
        f"若 ω=P dz+Q dz̄，则 dω=(∂Q/∂z−∂P/∂z̄) dz∧dz̄。"
        f"本题系数为 ({b*r})z^{r-1}z̄^{s}−({a*n})z^{m}z̄^{n-1}，再对给定点求值。",
    )


def real_coframe_determinant(rng: Random) -> Variant:
    while True:
        a, b, c, d = (complex(rng.randint(-3, 3), rng.randint(-3, 3)) for _ in range(4))
        determinant = a * d - b * c
        if determinant:
            break
    a_label, b_label, c_label, d_label = (xy_label(*gaussian_components(z)) for z in (a, b, c, d))
    real, imag = gaussian_components(determinant)
    return Variant(
        {"matrix": [list(gaussian_components(z)) for z in (a, b, c, d)]},
        f"令 A=[[{a_label}, {b_label}], [{c_label}, {d_label}]]。在 C² 上定义列向量 φ=A dz，"
        "其中 dz=(dz₁,dz₂)ᵀ。"
        "把 φ 的实部和虚部按 (Re φ₁, Im φ₁, Re φ₂, Im φ₂) 排列。"
        "求将 (dx₁,dy₁,dx₂,dy₂) 映到上述实余标架的实矩阵行列式。按 [行列式] 输出。",
        (real * real + imag * imag,),
        f"复线性映射的实化行列式等于 |det_C A|²。"
        f"本题 det_C A={xy_label(real, imag)}，模平方为 {real*real+imag*imag}。",
    )


def hermitian_curvature(rng: Random) -> Variant:
    a, b, c = rng.randint(-4, 4), rng.choice((-3, -2, 1, 2, 3)), rng.randint(-4, 4)
    return Variant(
        {"a": a, "b": b, "c": c},
        f"在复平面取度量 ds²=exp(2u)(dx²+dy²)，其中 u=({a})x²+({b})xy+({c})y²。"
        "取单位球面的 Gauss 曲率为正的约定，求原点的 Gauss 曲率。按 [曲率] 输出。",
        (-2 * (a + c),),
        f"共形度量的曲率为 -exp(-2u)Δu。原点 u=0，"
        f"而 Δu=2({a}+{c})，混合项 xy 对 Laplacian 无贡献。",
    )


FAMILIES = {
    "fiber_multiplicity": fiber_multiplicity,
    "infinitesimal_base_change": infinitesimal_base_change,
    "wirtinger_distance": wirtinger_distance,
    "vector_field_bracket": vector_field_bracket,
    "complex_pullback": complex_pullback,
    "exterior_derivative": exterior_derivative,
    "real_coframe_determinant": real_coframe_determinant,
    "hermitian_curvature": hermitian_curvature,
}
