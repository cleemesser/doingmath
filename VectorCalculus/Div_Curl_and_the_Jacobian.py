# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.6
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Divergence and Curl as Pieces of the derivative of a field, $DF$
#
# ### What the derivative of a vector field is, and how $\operatorname{div}$ and $\operatorname{curl}$ relate to it.
#
# First some defintions. A vector field is a type of function. We will use a capital $F$ to differentiate from a generic function. We will focus first on special case that is relevant for many applications, a function on 3D space that assigns a vector to each point of this space. This could represent the velocity of the wind in the atmosphere or velocity of a fluid in a container, or the force exerted on a body in space by gravity or an electric field. It is could to keep this $n=3$ case in mind as we go through the more abstract aspects of the math.
#
#  Let's define a vector field $F:\mathbb{R}^n \to \mathbb{R}^n$. We will use capital $F$ for field to distinguish it from other function types. (We note that because it maps a space back to itself, it is special among smooth maps and called an "endomorphism".)
#
# The derivative of $F$ at a point, $p \in \mathbb{R}^n$, is a **linear** map from a space to itself. The local vector space, which is like a copy of the original space reproduced at each point, is called the tangent space at $p$, and denoted $T_p\mathbb{R}^n$. Given this we can define the derivative as:
#
# $$DF(p) : T_p\mathbb{R}^n \longrightarrow T_p\mathbb{R}^n .$$
#
# ### More generally, when the function maps from one space to a different space
# For a general differentiable map $f : M \to N$ the derivative maps $T_pM \to T_{f(p)}N$, between two *different*
# spaces. If $f$ meets the usual smoothness conditins, it still has a derivative $Df$. But $Df$ has no trace, no eigenvalues and no symmetric part in general. Only when the domain and the image of $f$ are the same space does $DF(p)$ become a matrix you are allowed to take the trace of.
#
# ### Brief aside: Viewing linear functions as matrices.
# We can talk about these linear functions as matrices. If we want to emphasize the difference between a linear function, $L$ and its matrix form I will put square brackets. The matrix form of $L$ is then $[L]$. But usually we will just be a little loose with our language and and talk about the matrix $[L]$ as if it *was* the linear function $L$.
#
# Any square matrix splits into a symmetric and an antisymmetric part. The symmetric part then
# splits again, into a multiple of the identity plus a trace-free remainder. That gives three
# pieces:
#
# $$DF \;=\; (\text{isotropic scaling}) \;+\; (\text{trace-free symmetric part}) \;+\; (\text{antisymmetric part})$$
#
# and explicitly:
#
# $$DF \;=\; \underbrace{\tfrac{1}{n}(\operatorname{tr} DF)\,I}_{\substack{\text{isotropic scaling}\\ \text{(uniform dilation)}}}
#            \;+\; \underbrace{S_0}_{\substack{\text{trace-free symmetric}\\ \text{(infinitismal shear)}}}
#            \;+\; \underbrace{A}_{\substack{\text{antisymmetric}\\ \text{(infinitesimal rotation)}}}$$
#
# The word *isotropic* is doing real work there. $\tfrac{1}{n}(\operatorname{tr}DF)I$ is not "the
# diagonal of $DF$". It is the diagonal's average, copied into every diagonal slot.
#
# Any way in which
# the stretching depends on direction is a departure from that average. Those departures live in
# $S_0$, whose own diagonal is usually nonzero. So scaling is split across the first *and* second
# pieces. Only the isotropic part of it sits in the first.
#
# Here is an example in $\mathbb{R}^3$. Take $F(x,y,z) = (3x,\,0,\,0)$, which pulls material along
# the $x$-axis and leaves it alone in $y$ and $z$. Its derivative is constant, and splits as
#
# $$DF \;=\; \begin{pmatrix}3&0&0\\0&0&0\\0&0&0\end{pmatrix}
# \;=\; \underbrace{\begin{pmatrix}1&0&0\\0&1&0\\0&0&1\end{pmatrix}}_{\tfrac{1}{3}(\operatorname{tr}DF)\,I}
# \;+\; \underbrace{\begin{pmatrix}2&0&0\\0&-1&0\\0&0&-1\end{pmatrix}}_{S_0}
# \;+\; \underbrace{\vphantom{\begin{pmatrix}1\\1\\1\end{pmatrix}}0}_{A}$$
#
# Read the two nonzero pieces. The first says *expand evenly at rate $1$ in every direction*. The
# second says *and on top of that, stretch at rate $2$ along $x$ while contracting at rate $1$ in
# $y$ and $z$*. Neither piece describes $F$. Only the sum does.
#
# Notice that the first piece assigns
# motion to $y$ and $z$, where $F$ moves nothing at all. The average of $(3,0,0)$ knows nothing
# about which direction was the stretched one.
#
# Now compare $G(x,y,z) = (x,y,z)$, a uniform radial expansion. Both fields have
# $\operatorname{div} = 3$ and $\operatorname{curl} = 0$, so div and curl report them as the same
# field. Both multiply volume at the same rate $e^{3t}$ along their flows, which *is* what the
# divergence measures. But $G$ inflates a ball into a bigger ball, while $F$ draws it out into a
# cigar. That whole difference is $S_0 = \operatorname{diag}(2,-1,-1)$, the piece neither operator
# sees.
#
# The claim of this notebook is that
#
# > divergence is the first piece and curl is the third, and *the middle piece is invisible to
# > both*.
#
# In $\mathbb{R}^3$ that middle piece holds 5 of the 9 components. So "div and curl" is not a full
# description of $DF$. It reads two of the three parts and throws away the largest one. Knowing this
# tells you what div and curl can and cannot see. It also tells you why curl is a *vector* only in
# three dimensions, and why div needs less structure than curl.
#
# Gradient enters from the other end.
# It is the operator that *builds* vector fields whose third piece is zero.
#
# We then take Spivak's view, from *Calculus on Manifolds*. The important object is not
# $\operatorname{div}$ or $\operatorname{curl}$, but the exterior derivative $d$. This can act on
# different forms built from $F$. $d$ plus a metric and an orientation provides all you need for differentiation.
# It includes as special cases the vector-valued curl and the classical Green, Stokes and Gauss theorems.
#
# Code tests every claim here. `np.allclose` tests the numbers. Where the claim is an identity
# for *all* fields, SymPy tests it symbolically over generic functions. A symbolic test of that
# kind is a proof, not a test of a few examples. JAX automatic differentiation tests each
# divergence a second time, independently of the finite differences.
#
# Prerequisites. Sections 1–9 need only a first undergraduate course in linear algebra (matrices,
# transpose, trace, eigenvalues, the dot product) and multivariable calculus. Section 10 is a
# closing note for readers who want the group-theoretic statement. Nothing before it depends on that
# language.
#
# ### Contents
#
# 1. The decomposition of $DF$ and the two projections
# 2. Gradient: the operator that *makes* fields with no rotation part
# 3. What is invariant: why $\operatorname{tr}$ is cheap and the antisymmetric part is expensive
# 4. Divergence = rate of change of volume (Liouville)
# 5. Curl = twice the angular velocity (Cauchy–Stokes)
# 6. The Spivak view: it is all $d$
# 7. Why curl is a vector only when $n = 3$
# 8. What div and curl do *not* see, and what they still determine
# 9. A coda: Jacobians of learned flows
# 10. Advanced note: why these three pieces, and why *only* div and curl

# %%
import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
from scipy.linalg import expm, polar
sp.init_printing()

plt.rcParams.update(
    {
        "figure.facecolor": "#0f0f0f",
        "axes.facecolor": "#1a1a2e",
        "axes.edgecolor": "#444",
        "axes.labelcolor": "#ccc",
        "text.color": "#eee",
        "xtick.color": "#aaa",
        "ytick.color": "#aaa",
        "grid.color": "#333",
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
        "font.family": "monospace",
    }
)

BLUE = "#4fc3f7"
ORANGE = "#ffb74d"
GREEN = "#81c784"
RED = "#ef5350"
PURPLE = "#ce93d8"
YELLOW = "#ffd54f"
GREY = "#888888"


# %%
s0 = sp.Matrix([[2,1,0], [0,-1, 0], [0,0,-1]])
s0, sp.exp(s0), sp.exp(s0) @ sp.exp(s0)


# %% [markdown]
# ### What is the cross product?
#
# To understand the cross product ($v \times w$) and the curl ($\nabla \times F$) it is good to review that there is a special situation in the 3D vector space that is a mapping between the 3D vectors and 3x3 antisymmetric matrices. Then 
#
# #### The mapping between 3D vectors and 3x3 antisymmetric matrices.
# The hat map $\widehat{\;\cdot\;}$ and the vee map $\mathrm{vee}$ come next. An antisymmetric
# $3\times3$ matrix has zeros on the diagonal and only three independent entries. So it holds
# exactly as much information as a vector in $\mathbb{R}^3$. The two maps that translate between
# them are
#
# $$\mathrm{hat}(w) = \widehat{w}\;=\;\begin{pmatrix} 0 & -w_3 & w_2\\ w_3 & 0 & -w_1\\ -w_2 & w_1 & 0\end{pmatrix} \;=\; W,
# \qquad\qquad
# \mathrm{vee}\!\begin{pmatrix} 0 & -w_3 & w_2\\ w_3 & 0 & -w_1\\ -w_2 & w_1 & 0\end{pmatrix} \;=\; W^{\vee} \;=\; (w_1,\,w_2,\,w_3)^T \;=\; w.$$
#
#
#
# In words, hat takes a vector and builds the antisymmetric matrix that acts as "cross with that
# vector", $\widehat{w}\,v = w\times v$. The vee map is its inverse. It reads the three independent
# entries $\mathrm{vee}(A)=(A_{32},\,A_{13},\,A_{21})$ back off as a vector. The two are inverse to
# each other, because $\mathrm{vee}(\widehat{w})=w$ and $\widehat{\mathrm{vee}(A)}=A$ for every antisymmetric $A$.
#
# So "antisymmetric $3\times3$ matrix" and "vector in $\mathbb{R}^3$" are now two equivalent ways to describe the same thing. That bijection is the whole reason that we can write a curl as a vector in three dimensions. §7 shows that it exists in no other dimension. [This is the same convention as
# the `LieGroups/SO3_Lie_Theory` notebook.]
#
# ### Next steps beyond the cross product and the curl.
# Though we will cover this in another place. Since the cross product really only works in 3D. What works in other dimnensions. It turns out antisymmetric objects can still represent rotations, they just don't neatly map back to their original space. Geometrically, you can get a hint of why this is true in that a rotation in 3D can be defined by its axis and the axis can be defined by a vector (at least mostly, this is why sometimes we get the term "pseudovector" in cross products). However in 2D and 4D and higher, rotations are not defined by a single axis in the base space, instead, they are defined by the planes they sweep through. So there the direction that is developed usally is the wedge prodcut and anti-symmetric (differential) forms. For example, even in 4D, $v \wedge w$ can define a plane for $v,w \in \mathbb{R}^4$.
#
#


# %% [markdown]
# ## Numerical toolkit
#
# A finite-difference Jacobian, the three projections, and a pair of maps we will use throughout.
#


# %%
def jacobian(F, p, h=1e-6):
    """Finite-difference Jacobian, J[i, j] = ∂F_i/∂x_j, of a vector field F at p."""
    p = np.asarray(p, dtype=float)
    n = p.size
    J = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = h
        J[:, j] = (np.asarray(F(p + e), float) - np.asarray(F(p - e), float)) / (2 * h)
    return J


def sym(J):
    """Symmetric part ½(J + Jᵀ) — the rate-of-strain tensor."""
    return 0.5 * (J + J.T)


def skew(J):
    """Antisymmetric part ½(J − Jᵀ) — the spin tensor."""
    return 0.5 * (J - J.T)


def iso(J):
    """Isotropic part (tr J / n) I — pure dilation."""
    n = J.shape[0]
    return (np.trace(J) / n) * np.eye(n)


def dev(J):
    """Trace-free symmetric part (the deviatoric strain) — what div and curl never see."""
    return sym(J) - iso(J)


def hat(w):
    """ℝ³ → antisymmetric 3×3 matrices:  hat(w) v = w × v."""
    wx, wy, wz = w
    return np.array([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]], dtype=float)


def vee(A):
    """Antisymmetric 3×3 matrices → ℝ³, the inverse of hat."""
    return np.array([A[2, 1], A[0, 2], A[1, 0]], dtype=float)


# hat and vee are mutually inverse bijections between ℝ³ and the antisymmetric 3×3 matrices
_w = np.array([0.3, -1.2, 0.8])
_v = np.array([1.0, 2.0, -0.5])
_A = (
    np.arange(9).reshape(3, 3) - np.arange(9).reshape(3, 3).T
)  # some antisymmetric matrix
print("hat(w) is antisymmetric    :", np.allclose(hat(_w), -hat(_w).T))
print("hat(w) v == w × v          :", np.allclose(hat(_w) @ _v, np.cross(_w, _v)))
print("vee(hat(w)) == w           :", np.allclose(vee(hat(_w)), _w))
print("hat(vee(A)) == A  (A skew) :", np.allclose(hat(vee(_A)), _A))


def div(F, p, h=1e-6):
    return np.trace(jacobian(F, p, h))


def curl3(F, p, h=1e-6):
    """curl of a field on ℝ³, read off the antisymmetric part: curl F = 2·vee(skew DF)."""
    return 2.0 * vee(skew(jacobian(F, p, h)))


def curl2(F, p, h=1e-6):
    """The scalar curl in the plane: ∂ₓF_y − ∂_yF_x."""
    J = jacobian(F, p, h)
    return J[1, 0] - J[0, 1]


# %% [markdown]
# ### A second differentiator: JAX
#
# Every derivative above comes from finite differences. A finite difference has two errors. The
# step $h$ causes a truncation error, and the subtraction of nearly equal numbers causes a rounding
# error. Automatic differentiation (exact derivatives by the chain rule, applied to the code) has
# no truncation error. JAX computes $DF(p)$ to floating-point precision. Each section below
# repeats its divergence test with JAX. If two methods with independent errors agree, the result is
# stronger than either method alone.
#
# The example fields take a second argument, `xp`, the array namespace. With `xp=np`, the default,
# a field is plain NumPy and stays fast in the long simulations. With `xp=jnp`, JAX can trace it.
# One definition serves both methods, so both methods differentiate the same function.
#
# Two JAX operators give the divergence:
#
# * `jax.jacfwd(F)(p)` builds the whole matrix $DF(p)$, and $\operatorname{div}F = \operatorname{tr}DF$.
# * `jax.jvp(F, (p,), (v,))` gives the product $DF(p)\,v$ without the matrix. The divergence is
#   then $\sum_i e_i\cdot DF(p)\,e_i$, one product for each basis vector $e_i$.


# %%
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)  # float64, to match the NumPy side


def jacobian_ad(F, p):
    """DF(p) by forward-mode autodiff. F takes the array namespace as xp."""
    return np.asarray(jax.jacfwd(lambda q: F(q, xp=jnp))(jnp.asarray(p, float)))


def div_ad(F, p):
    """div F = tr DF, with DF from autodiff."""
    return float(np.trace(jacobian_ad(F, p)))


def div_jvp(F, p):
    """div F = Σ eᵢ·DF eᵢ, one Jacobian-vector product per axis, without forming DF."""
    p = jnp.asarray(p, float)
    Fj = lambda q: F(q, xp=jnp)
    E = jnp.eye(p.size)
    return float(sum(jax.jvp(Fj, (p,), (E[i],))[1][i] for i in range(p.size)))


def curl3_ad(F, p):
    """curl F = 2·vee(skew DF), with DF from autodiff."""
    return 2.0 * vee(skew(jacobian_ad(F, p)))


def curl2_ad(F, p):
    J = jacobian_ad(F, p)
    return J[1, 0] - J[0, 1]


# %% [markdown]
# ## 1. The decomposition of $DF$, and the two projections
#
# Write $J = [DF(p)]$, an $n\times n$ matrix. The splitting
#
# $$J \;=\; \underbrace{\tfrac{\operatorname{tr}J}{n}I}_{\text{dilation}}
#   \;+\;\underbrace{\left(\tfrac{J+J^{\mathsf T}}{2}-\tfrac{\operatorname{tr}J}{n}I\right)}_{S_0,\ \text{anisotropic stretch}}
#   \;+\;\underbrace{\tfrac{J-J^{\mathsf T}}{2}}_{A,\ \text{rotation}}$$
#
# is linear algebra: every matrix is (symmetric part) + (antisymmetric part), and every symmetric
# matrix is (multiple of $I$) + (trace-free symmetric). $S_0$ stands for symmetric with zero trace. Counting dimensions,
#
# $$\underbrace{n^2}_{\text{full matrix}} \;=\; \underbrace{1}_{\text{dilation}}
#   \;+\; \underbrace{\tfrac{n(n+1)}{2}-1}_{\text{trace-free symmetric}}
#   \;+\; \underbrace{\tfrac{n(n-1)}{2}}_{\text{antisymmetric}} .$$
#
# In $n=3$ that reads $9 = 1 + 5 + 3$: one number, five, and three. Section §10 says why the split is forced rather than
# merely convenient.
#
# The two classical operators are the two "easy" summands:
#
# $$\boxed{\operatorname{div}F \;=\; \operatorname{tr}DF} \qquad\qquad
#   \boxed{A\,v \;=\; \tfrac12\,(\operatorname{curl}F)\times v \quad\text{in } \mathbb{R}^3}$$
#
# That is, $\operatorname{curl}F = 2\,\mathrm{vee}(A)$. Divergence *is* the trace. Curl *is* (twice) the
# antisymmetric part, repackaged as a vector by the hat map. Nothing else about $DF$ appears.

# %% [markdown]
# ### What does the divergence tell you?
#
# The divergence at a point tells you about the rate of expansion or contraction of a small region. For a fluid, if you had a small droplet of fluid (or region of gas), if it is positive it means that the droplet is expanding. If it is negative, the droplet is contracting. This could be because fluid is being injected into the system or for a gas, it might actually be expanding. If it is zero, that means there is no change. For a fluid, if this is true everywhere, this would be saying that the fluid is incompressible and no new fluid enters the system or exits it.
#
# The divergence is not a full account of the stretching action of $DF$, just the average. Here are some examples with the same average growth but different types of growth:
#
# In the plane, $[DF]_p = \begin{pmatrix}2&0\\0&0\end{pmatrix}$ stretches $x$ and leaves $y$
# alone. $[DF]_p = \begin{pmatrix}1&0\\0&1\end{pmatrix}$ expands evenly in every direction. The two have the same divergence, $2$.
#
# What tells them apart is $S_0 = \begin{pmatrix}1&0\\0&-1\end{pmatrix}$. That matrix is
# diagonal and traceless. div and curl leave that part out. So knowing $\left. \nabla \cdot F \right|_{p} = 2$ does not distinguish bewteen even and uneven scaling.
#
# "Diagonal versus off-diagonal" is not a property of the map either. It is a property of the basis
# you wrote the map in. Rotate $\operatorname{diag}(1,-1)$ by $45^\circ$ and you get
# $\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$. That is the same deformation, seen in a turned frame.
#
# As a result, the split below is into isotropic, trace-free and antisymmetric parts.
# Rotations preserve those three. Rotations do not preserve where the entries sit.
#
# Below we will verify these identities numerically using numpy and if available JAX.

# %%
print("same div, different geometry -- the first piece cannot tell these apart:")
for Jd, name in (
    (np.diag([1.0, 1.0]), "diag( 1, 1)  uniform expansion"),
    (np.diag([2.0, 0.0]), "diag( 2, 0)  stretch x only"),
    (np.diag([3.0, -1.0]), "diag( 3,-1)  stretch x, squeeze y"),
):
    print(
        f"  {name:34s} div = {np.trace(Jd):+.0f}"
        f"   iso diag = {np.diag(iso(Jd))}   S0 diag = {np.diag(dev(Jd))}"
    )

# S0 carries a diagonal of its own: the deviations of diag J from its average
Janis = np.array([[3.0, 1.0], [0.5, -1.0]])
print("\nJ =", Janis.tolist())
print("  diag J   :", np.diag(Janis))
print("  iso diag :", np.diag(iso(Janis)), "  <- the average of diag J, repeated")
print("  S0  diag :", np.diag(dev(Janis)), "  <- the deviations from that average")
assert np.allclose(np.diag(iso(Janis)) + np.diag(dev(Janis)), np.diag(Janis))

# the R^3 example from the introduction: a uniaxial stretch is not a pure dilation
J3 = np.diag([3.0, 0.0, 0.0])  # F(x,y,z) = (3x, 0, 0)
G3 = np.eye(3)  # G(x,y,z) = (x,  y,  z)
print("\nR^3:  F = (3x,0,0)   vs   G = (x,y,z)")
print(f"  div F = {np.trace(J3):+.0f}   div G = {np.trace(G3):+.0f}   -> identical")
print("  S0 of F diag :", np.diag(dev(J3)), "  S0 of G diag :", np.diag(dev(G3)))
assert np.allclose(iso(J3), np.eye(3))
assert np.allclose(dev(J3), np.diag([2.0, -1.0, -1.0]))
assert np.allclose(skew(J3), 0.0)
assert np.isclose(np.trace(J3), np.trace(G3))  # same div, different geometry

# and 'diagonal' is basis-dependent: 45 degrees turns one strain atom into the other
_th = np.pi / 4
R45 = np.array([[np.cos(_th), -np.sin(_th)], [np.sin(_th), np.cos(_th)]])
print(
    "\nR(45) diag(1,-1) R(45)^T =\n", np.round(R45 @ np.diag([1.0, -1.0]) @ R45.T, 12)
)
assert np.allclose(
    R45 @ np.diag([1.0, -1.0]) @ R45.T, np.array([[0.0, 1.0], [1.0, 0.0]])
)


# %% [markdown]
# ### The general case, symbolically
#
# The example above was a single matrix. You can do the same accounting for every matrix at once.
# Write a completely general Jacobian, and let $m$ be the mean of its diagonal:
#
# $$DF = \begin{pmatrix}a&b&c\\d&e&f\\g&h&i\end{pmatrix},
#   \qquad m \;=\; \tfrac{1}{3}\operatorname{tr}DF \;=\; \tfrac{a+e+i}{3}.$$
#
# Define $\sigma_1,\sigma_2,\sigma_3$, the diagonal of $S_0$, as how far each diagonal entry sits
# from that mean:
#
# $$\sigma_1 = a - m = \tfrac{2a-e-i}{3}, \qquad
#   \sigma_2 = e - m = \tfrac{2e-a-i}{3}, \qquad
#   \sigma_3 = i - m = \tfrac{2i-a-e}{3}.$$
#
# The diagonal of $DF$ is then $(m+\sigma_1,\; m+\sigma_2,\; m+\sigma_3)$, and the $\sigma_k$ always
# satisfy
#
# $$\sigma_1 + \sigma_2 + \sigma_3 = 0,$$
#
# so they carry two independent numbers, not three.
#
# That settles the question this subsection opened with. The diagonal of $DF$ holds three degrees of
# freedom. Divergence sees exactly one of them, the mean $m$. The other two are the $\sigma_k$,
# which sit in $S_0$. Neither div nor curl reaches $S_0$.
#
# The off-diagonal entries split the same
# way. Their symmetric halves $\tfrac{b+d}{2}$, $\tfrac{c+g}{2}$, $\tfrac{f+h}{2}$ also join $S_0$.
# That gives $S_0$ five components in all, $2 + 3$, which is the $5$ in $9 = 1 + 5 + 3$. The
# antisymmetric halves are the curl.

# %%
# Generic entries, so the identities below are proofs rather than spot checks.
syms = sp.symbols("a b c d e f g h i", real=True)
Jg = sp.Matrix(3, 3, syms)
m_g = sp.Rational(1, 3) * Jg.trace()

iso_g = m_g * sp.eye(3)
S0_g = sp.simplify((Jg + Jg.T) / 2 - iso_g)
A_g = sp.simplify((Jg - Jg.T) / 2)
sigma = [sp.simplify(S0_g[k, k]) for k in range(3)]

print("mean of the diagonal   m =", m_g)
for k, s_k in enumerate(sigma, start=1):
    print(f"  sigma_{k} = J[{k - 1},{k - 1}] - m =", s_k)
print("\ndiagonal of DF = (m + sigma_1, m + sigma_2, m + sigma_3) =")
print("  ", [sp.simplify(m_g + s_k) for s_k in sigma])
print(
    "\nsigma_1 + sigma_2 + sigma_3 =",
    sp.simplify(sum(sigma)),
    " -> 2 free numbers, not 3",
)
print("div DF =", sp.expand(Jg.trace()), " -> touches the diagonal only through m")

assert sp.simplify(Jg - (iso_g + S0_g + A_g)).is_zero_matrix  # the split is exact
assert sp.simplify(sum(sigma)) == 0  # only two sigmas are free
assert sp.simplify(S0_g.trace()) == 0  # S0 is trace-free
assert sp.simplify(S0_g - S0_g.T).is_zero_matrix  # ... and symmetric
assert sp.simplify(A_g + A_g.T).is_zero_matrix  # A is antisymmetric
assert sp.simplify(Jg.trace() - 3 * m_g) == 0  # div fixes m, and nothing more
S0_g


# %%
# A field with all three parts nonzero: dilation + strain + swirl, plus nonlinearity.
def F3(p, xp=np):
    x, y, z = p
    return xp.array(
        [
            x + 2.0 * y + 0.3 * y * z,
            -1.0 * x + 0.5 * y * y + z**2,
            0.7 * xp.sin(2.0 * x) * z - 0.4 * x * y,
        ]
    )


p = np.array([0.4, -0.7, 1.1])
J = jacobian(F3, p)
D, S0, A = iso(J), dev(J), skew(J)

print("J = DF(p) =\n", np.round(J, 6))
print("\n  dilation  (tr J / 3) I =\n", np.round(D, 6))
print("\n  shear     S₀ =\n", np.round(S0, 6))
print("\n  rotation  A =\n", np.round(A, 6))

print("\nJ == D + S₀ + A :", np.allclose(J, D + S0 + A))
print("S₀ symmetric, trace-free :", np.allclose(S0, S0.T), np.isclose(np.trace(S0), 0))
print("A antisymmetric          :", np.allclose(A, -A.T))

# the two projections are exactly div and curl
print("\ndiv F  = tr DF          :", np.isclose(div(F3, p), np.trace(J)))
print("curl F = 2·vee(skew DF) :", np.round(curl3(F3, p), 6))

# and A acts as a cross product with ½ curl
w = 0.5 * curl3(F3, p)
v = np.array([0.3, 1.2, -0.8])
print("A v == ½ curl F × v     :", np.allclose(A @ v, np.cross(w, v)))
print("A == hat(½ curl F)      :", np.allclose(A, hat(w)))

# the three summands are mutually orthogonal in the Frobenius inner product ⟨X,Y⟩ = tr(XᵀY)
fro = lambda X, Y: float(np.trace(X.T @ Y))
print(
    "\nFrobenius-orthogonal: ⟨D,S₀⟩ = %.2e, ⟨D,A⟩ = %.2e, ⟨S₀,A⟩ = %.2e"
    % (fro(D, S0), fro(D, A), fro(S0, A))
)
print(
    "Pythagoras ‖J‖² = ‖D‖² + ‖S₀‖² + ‖A‖² :",
    np.isclose(fro(J, J), fro(D, D) + fro(S0, S0) + fro(A, A)),
)

# %% [markdown]
# The last two tests matter. The splitting is an orthogonal decomposition, so
# $\|DF\|^2 = \|D\|^2 + \|S_0\|^2 + \|A\|^2$ is a real budget. That budget lets us ask what
# *fraction* of the derivative div and curl capture at a point.

# %%
budget = {
    "dilation  (div)": fro(D, D),
    "shear     (invisible)": fro(S0, S0),
    "rotation  (curl)": fro(A, A),
}
total = sum(budget.values())
print("How much of ‖DF‖² each summand holds, at p =", p)
for k, v_ in budget.items():
    print(f"  {k:24s} {v_ / total:6.1%}")
print(
    f"\n  seen by div+curl: {(budget['dilation  (div)'] + budget['rotation  (curl)']) / total:.1%}"
)

# %% [markdown]
# The same derivative with JAX in place of finite differences. This field also has a closed-form
# divergence, $\operatorname{div}F = 1 + y + 0.7\sin 2x$. As a result, the test has a third,
# exact reference.

# %%
J_ad = jacobian_ad(F3, p)
x_, y_, z_ = p
div_closed = 1.0 + y_ + 0.7 * np.sin(2.0 * x_)  # ∂ₓF₁ + ∂_yF₂ + ∂_zF₃ by hand

print(
    "DF(p), finite differences vs JAX : max |diff| =", f"{np.abs(J - J_ad).max():.1e}"
)
print("div F  closed form 1 + y + 0.7 sin 2x :", f"{div_closed:+.15f}")
print("div F  = tr DF, finite differences    :", f"{div(F3, p):+.15f}")
print("div F  = tr jax.jacfwd(F)             :", f"{div_ad(F3, p):+.15f}")
print("div F  = Σ eᵢ·jax.jvp(F, eᵢ)          :", f"{div_jvp(F3, p):+.15f}")
print("curl F, finite differences :", np.round(curl3(F3, p), 9))
print("curl F, JAX                :", np.round(curl3_ad(F3, p), 9))

assert np.allclose(J, J_ad, atol=1e-8)
assert np.isclose(
    div(F3, p), div_closed, rtol=0, atol=1e-8
)  # finite differences: ~1e-10
assert np.isclose(
    div_ad(F3, p), div_closed, rtol=0, atol=1e-14
)  # autodiff: rounding only
assert np.isclose(div_jvp(F3, p), div_closed, rtol=0, atol=1e-14)
assert np.allclose(curl3(F3, p), curl3_ad(F3, p), atol=1e-8)

# %% [markdown]
# ### The three atoms
#
# Every $DF$ is a mix of three basic planar motions. Each one is drawn below as a field. Beside it
# is what its flow $e^{tJ}$ does to a small circle of material points. The circle grows, or distorts
# at fixed area, or turns rigidly.

# %%
atoms = [
    (np.array([[1.0, 0.0], [0.0, 1.0]]), "dilation   J = I", BLUE),
    (np.array([[1.0, 0.0], [0.0, -1.0]]), "strain S₀  J = diag(1,−1)", ORANGE),
    (np.array([[0.0, 1.0], [1.0, 0.0]]), "strain S₀  J = [[0,1],[1,0]]", YELLOW),
    (np.array([[0.0, -1.0], [1.0, 0.0]]), "rotation   J = [[0,−1],[1,0]]", GREEN),
]

fig, axes = plt.subplots(1, 4, figsize=(18, 5.4))
fig.suptitle(
    "The three atoms of DF:  isotropic scaling (div ≠ 0),  two strains — the same one 45° apart"
    "  (div = curl = 0),  rotation (curl ≠ 0)"
    "\nblue circle = material points at t = 0;  colored curve = the same points at t = 0.4",
    color="white",
    fontsize=11,
)
th = np.linspace(0, 2 * np.pi, 200)
circle = np.stack([np.cos(th), np.sin(th)])
gx, gy = np.meshgrid(np.linspace(-2, 2, 15), np.linspace(-2, 2, 15))
for ax, (M, title, color) in zip(axes, atoms):
    U = M[0, 0] * gx + M[0, 1] * gy
    V = M[1, 0] * gx + M[1, 1] * gy
    ax.quiver(gx, gy, U, V, color="#555", alpha=0.9)
    ax.plot(circle[0], circle[1], color="#bbb", lw=1.4, ls="--")
    img = expm(0.4 * M) @ circle
    ax.plot(img[0], img[1], "-", color=color, lw=2.6)
    # material vectors, to show what happens to a frame
    for e, c in [(np.array([1.0, 0.0]), RED), (np.array([0.0, 1.0]), PURPLE)]:
        w_ = expm(0.4 * M) @ e
        ax.annotate(
            "", xy=w_, xytext=(0, 0), arrowprops=dict(arrowstyle="->", color=c, lw=2)
        )
    ax.set_title(
        f"{title}\ndiv = {np.trace(M):+.0f}   curl = {M[1, 0] - M[0, 1]:+.0f}",
        color="#ccc",
        fontsize=9,
    )
    ax.set_aspect("equal")
    ax.set_xlim(-2.1, 2.1)
    ax.set_ylim(-2.1, 2.1)
plt.tight_layout(rect=[0, 0, 1, 0.90])
plt.show()

print(
    "Note the two middle panels: div = 0 AND curl = 0, yet DF ≠ 0 and the circle is visibly"
)
print("deformed. Those are the components div and curl are blind to.")

# %% [markdown]
# ## 2. Gradient: the operator that *makes* fields with no rotation part
#
# There is a third classical operator, and it works in the opposite direction. Divergence and curl
# take a vector field apart, because they are projections of $DF$. Gradient builds a vector field
# instead. It takes a scalar function $f:\mathbb{R}^n\to\mathbb{R}$ and produces a vector field. Its
# role here is that the fields it produces have a very particular $DF$.
#
# ### First: $\nabla f$ is not "the derivative of $f$"
#
# The derivative of a scalar function at $p$ is the linear map
#
# $$Df(p):\mathbb{R}^n\to\mathbb{R},\qquad Df(p)\,v \;=\; \left.\frac{d}{dt}\right\rvert_0 f(p+tv),$$
#
# which takes a direction and returns a rate. That is a row, not a column. It is a linear
# functional, not a vector. To make it point somewhere, you have to turn a linear functional into a
# vector. The tool for that is an inner product. So the gradient is defined by
#
# $$\big\langle \nabla f(p),\, v \big\rangle \;=\; Df(p)\,v \quad\text{for every } v .$$
#
# With the ordinary dot product this comes out as the familiar
# $\nabla f = (\partial_1 f,\dots,\partial_n f)$. That is why the definition is easy to miss. But
# change the inner product to $\langle u,v\rangle_M = u^{\mathsf T}Mv$, for any symmetric
# positive-definite $M$, and the
# *same* function has a *different* gradient:
#
# $$\nabla_{\!M} f \;=\; M^{-1}\nabla f .$$
#
# Same $f$, same derivative, different arrow. Gradient is the first place in vector calculus where a
# metric gets used without being mentioned. That theme comes back in §3 for curl.


# %%
def grad(f, p, h=1e-6):
    """∇f: the vector of partial derivatives (the gradient for the ordinary dot product)."""
    p = np.asarray(p, float)
    g = np.zeros(p.size)
    for i in range(p.size):
        e = np.zeros(p.size)
        e[i] = h
        g[i] = (f(p + e) - f(p - e)) / (2 * h)
    return g


def hessian(f, p, h=1e-4):
    """D(∇f), the matrix of second partials, by centered differences of the gradient field.

    Accurate (O(h²)) but symmetric *by construction*: the centered stencil gives H[i, j] and H[j, i]
    as the same expression, so this function cannot be used to test equality of mixed partials. Use
    ``hessian_onesided`` for that.
    """
    return jacobian(lambda q: grad(f, q, h), p, h)


def hessian_onesided(f, p, h=1e-4):
    """The same Hessian from a one-sided outer difference — a stencil that is NOT i↔j symmetric.

    Only first-order accurate, but its antisymmetric part is then a genuine measurement rather than
    an identity of the formula, so watching ‖skew‖ → 0 as h → 0 actually tests Clairaut's theorem.
    """
    p = np.asarray(p, float)
    g0 = grad(f, p, h)
    H = np.zeros((p.size, p.size))
    for j in range(p.size):
        e = np.zeros(p.size)
        e[j] = h
        H[:, j] = (grad(f, p + e, h) - g0) / h
    return H


def grad_metric(f, p, M, h=1e-6):
    """∇_M f, the gradient with respect to ⟨u,v⟩_M = uᵀMv — i.e. M⁻¹∇f."""
    return np.linalg.solve(M, grad(f, p, h))


# a scalar function and a non-standard inner product
def fscalar(q):
    x, y = q
    return x**2 * y - 0.5 * y**3 + np.sin(x * y)


M = np.array([[2.0, 0.6], [0.6, 1.0]])  # symmetric positive definite
q = np.array([0.7, -0.4])
v = np.array([0.35, 1.1])

gE = grad(fscalar, q)
gM = grad_metric(fscalar, q, M)
Dv = (fscalar(q + 1e-6 * v) - fscalar(q - 1e-6 * v)) / 2e-6  # directional derivative

print("directional derivative D_v f          :", f"{Dv:+.8f}")
print("⟨∇f, v⟩   with the dot product        :", f"{gE @ v:+.8f}")
print("⟨∇_M f, v⟩_M with the M inner product :", f"{gM @ M @ v:+.8f}")
print("\nboth reproduce D_v f :", np.allclose([gE @ v, gM @ M @ v], Dv, atol=1e-6))
print("but they are different vectors:")
print("   ∇f   =", np.round(gE, 6))
print(
    "   ∇_M f =",
    np.round(gM, 6),
    "  ← same function, different metric, different arrow",
)

# %% [markdown]
# ### Then: a gradient field has $A = 0$, everywhere
#
# Now put $F = \nabla f$ into §1. Its derivative is the Hessian, the matrix of second partials,
#
# $$D(\nabla f) \;=\; \operatorname{Hess} f \;=\; \left[\partial_i\partial_j f\right],$$
#
# and mixed partials are equal ($\partial_i\partial_j f = \partial_j\partial_i f$, Clairaut's
# theorem), so the Hessian is symmetric. Read that through the three-way split of §1:
#
# | | for a general $F$ | for $F = \nabla f$ |
# |---|---|---|
# | dilation | $\tfrac{1}{n}(\operatorname{div}F)I$ | $\tfrac{1}{n}(\Delta f)\,I$ |
# | strain $S_0$ | trace-free symmetric | trace-free part of $\operatorname{Hess}f$ |
# | rotation $A$ | $\tfrac12$ the curl | $\;\mathbf{0}$, always |
#
# Three things follow, and none of them is a calculation:
#
# 1. $\operatorname{curl}\nabla f = 0$. This is not an identity you grind out in coordinates. The
#    spin part of a Hessian is zero because the Hessian is symmetric. Symmetry of second partials
#    *is* curl-grad-zero.
# 2. $\operatorname{div}\nabla f = \operatorname{tr}\operatorname{Hess}f = \Delta f$, the Laplacian.
#    The Laplacian is the trace of the Hessian, in the same way that the divergence is the trace of $DF$. It is
#    the same projection, one step further along.
# 3. A gradient field never spirals. A symmetric matrix has real eigenvalues and perpendicular
#    eigenvectors. So near a critical point the flow $\dot x = -\nabla f$ can only stretch or
#    compress along $n$ perpendicular axes. Spiraling needs complex eigenvalues, and complex
#    eigenvalues need a nonzero antisymmetric part. A gradient field has none.
#
# The converse of (1) says that a curl-free field is locally a gradient. That is the Poincaré lemma,
# and it needs an assumption about the *shape of the domain*. §6 and §8 come back to it.

# %%
# (1) and (2), proven for a GENERIC f with SymPy — true for every smooth scalar function
xs, ys, zs = sp.symbols("x y z", real=True)
f_gen = sp.Function("f")(xs, ys, zs)
Hess = sp.Matrix(3, 3, lambda i, j: sp.diff(f_gen, (xs, ys, zs)[i], (xs, ys, zs)[j]))
print("Hess f symmetric for every f :", sp.simplify(Hess - Hess.T) == sp.zeros(3, 3))
print("  ⇒ antisymmetric part ≡ 0   ⇒ curl ∇f ≡ 0")
lap = sum(sp.diff(f_gen, c, 2) for c in (xs, ys, zs))
print("tr Hess f == Δf              :", sp.simplify(Hess.trace() - lap) == 0)


# (1)–(3) again, numerically on a concrete function of three variables
def fs3(p, xp=np):
    x, y, z = p
    return x**2 * y + xp.sin(y * z) - 0.3 * x * z**2


p = np.array([0.4, -0.7, 1.1])
H = hessian(fs3, p)
gradfield = lambda w: grad(fs3, w, h=1e-4)

print("\nHessian of a concrete f at p:\n", np.round(H, 5))
print(
    "\ncurl(∇f)                           :", np.round(curl3(gradfield, p, h=1e-4), 6)
)
print("div(∇f) = tr Hess                  :", f"{np.trace(H):+.6f}")
print(
    "Δf by direct second differences    :",
    f"{sum((fs3(p + e) - 2 * fs3(p) + fs3(p - e)) / 1e-8 for e in 1e-4 * np.eye(3)):+.6f}",
)
print("eigenvalues of Hess (all real)     :", np.round(np.linalg.eigvalsh(H), 5))
print("  ⇒ the gradient flow has no rotation anywhere: A ≡ 0")

# A real test of Clairaut: with a stencil that does not build the symmetry in, ‖skew‖ → 0 like O(h).
print("\nantisymmetric part of a one-sided Hessian (not symmetric by construction):")
for hh in [1e-2, 1e-3, 1e-4]:
    print(
        f"   h = {hh:7.0e}:  ‖skew(Hess)‖ = {np.linalg.norm(skew(hessian_onesided(fs3, p, hh))):.3e}"
    )
print("   → 0 like O(h): the symmetry belongs to f, not to the difference formula.")

# %% [markdown]
# JAX gives the same three facts with no step size. `jax.grad` builds $\nabla f$ exactly, and
# `jax.jacfwd` of that gradient is the Hessian. Here $\Delta f = 2y - (y^2+z^2)\sin(yz) - 0.6x$ by
# hand.

# %%
grad_f = jax.grad(lambda q: fs3(q, xp=jnp))  # ∇f as a function, from autodiff
H_ad = np.asarray(jax.jacfwd(grad_f)(jnp.asarray(p)))  # D(∇f) = Hess f
x_, y_, z_ = p
lap_closed = 2 * y_ - (y_**2 + z_**2) * np.sin(y_ * z_) - 0.6 * x_

print(
    "Hess f, finite differences vs JAX : max |diff| =", f"{np.abs(H - H_ad).max():.1e}"
)
print("‖skew Hess f‖ (JAX)               :", f"{np.linalg.norm(skew(H_ad)):.1e}")
print("curl(∇f) (JAX)                    :", curl3_ad(lambda q, xp: grad_f(q), p))
print("Δf closed form                    :", f"{lap_closed:+.15f}")
print(
    "div(∇f) = tr D(∇f) (JAX)          :", f"{div_ad(lambda q, xp: grad_f(q), p):+.15f}"
)
print(
    "Δf = tr jax.hessian(f)            :",
    f"{np.trace(jax.hessian(lambda q: fs3(q, xp=jnp))(p)):+.15f}",
)

assert np.allclose(H, H_ad, atol=1e-5)  # the finite-difference Hessian has h = 1e-4
assert np.allclose(H_ad, H_ad.T, rtol=0, atol=1e-14)  # Clairaut, to rounding
assert np.allclose(curl3_ad(lambda q, xp: grad_f(q), p), 0.0, atol=1e-14)
assert np.isclose(div_ad(lambda q, xp: grad_f(q), p), lap_closed, rtol=0, atol=1e-14)

# %% [markdown]
# ### And the special case that ties §1 to the rest of the notebook
#
# Now set the *first* summand to zero as well. Take a gradient field with $\Delta f = 0$, which
# makes $f$ a harmonic function. Its Hessian is symmetric *and* trace-free. So it is pure strain,
# the one piece of $DF$ that neither divergence nor curl can see.
#
# $$\Delta f = 0 \quad\Longleftrightarrow\quad
# \operatorname{div}\nabla f = 0 \ \text{ and }\ \operatorname{curl}\nabla f = 0
# \quad\Longleftrightarrow\quad \operatorname{Hess}f = S_0 .$$
#
# This is where the notebook's running examples come from. $f = xy$ is harmonic, so
# $\nabla f = (y,\,x)$ has zero divergence and zero curl even though $DF\neq 0$. That is the field
# §8 uses to show what the two operators miss. Harmonic functions are exactly the scalar potentials
# whose fields are invisible to div and curl. As a result, they are exactly the ambiguity in the
# Helmholtz decomposition.

# %%
harmonics = [
    (lambda q: q[0] * q[1], "f = xy", "∇f = (y, x)"),
    (lambda q: 0.5 * (q[0] ** 2 - q[1] ** 2), "f = (x²−y²)/2", "∇f = (x, −y)"),
    (
        lambda q: np.exp(q[0]) * np.cos(q[1]),
        "f = eˣ cos y",
        "∇f = (eˣcos y, −eˣ sin y)",
    ),
]
q = np.array([0.7, -0.3])
print("harmonic f  ⇒  ∇f is pure strain: div = curl = 0 but DF ≠ 0")
for fh, name, gname in harmonics:
    Hh = hessian(fh, q)
    gf = lambda w: grad(fh, w, h=1e-4)
    print(
        f"  {name:16s} {gname:26s} Δf = {np.trace(Hh):+.2e}"
        f"   curl ∇f = {curl2(gf, q, h=1e-4):+.2e}   ‖Hess‖ = {np.linalg.norm(Hh):.4f}  ← nonzero"
    )

# a non-harmonic f, for contrast: the dilation part survives
Hd = hessian(lambda w: 0.5 * (w[0] ** 2 + w[1] ** 2), q)
print(
    f"\n  f = (x²+y²)/2    ∇f = (x, y)                Δf = {np.trace(Hd):+.4f}   ← a source: div ≠ 0"
)

# %%
fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
fig.suptitle(
    "Gradient: perpendicular to the level sets — but only with respect to the inner product used to build it",
    color="white",
    fontsize=11,
)
gx, gy = np.meshgrid(np.linspace(-1.6, 1.6, 240), np.linspace(-1.6, 1.6, 240))
qx, qy = np.meshgrid(np.linspace(-1.35, 1.35, 8), np.linspace(-1.35, 1.35, 8))


def unit(U, V):
    """Direction only: here the angle carries the message, not the arrow length."""
    m = np.hypot(U, V)
    d = np.where(m == 0, 1.0, m)
    return U / d, V / d, m


# (a) an ordinary f: ∇f ⟂ the level sets, and the field has no circulation
Fa = lambda X, Y: X**2 * Y - 0.5 * Y**3
axes[0].contour(gx, gy, Fa(gx, gy), levels=15, colors="#7d7da0", linewidths=1.0)
U, V = 2 * qx * qy, qx**2 - 1.5 * qy**2
u, v, mag = unit(U, V)
axes[0].quiver(qx, qy, u, v, mag, cmap="viridis", alpha=0.95, scale=13)
axes[0].set_title(
    "(a)  f = x²y − y³/2,  arrows = ∇f\nperpendicular to every contour;  curl ∇f ≡ 0",
    color="#ccc",
    fontsize=9,
)

# (b) a harmonic f: the gradient field is pure strain — invisible to div and curl
axes[1].contour(gx, gy, gx * gy, levels=17, colors="#7d7da0", linewidths=1.0)
u, v, mag = unit(qy.copy(), qx.copy())
axes[1].quiver(qx, qy, u, v, mag, cmap="plasma", alpha=0.95, scale=13)
axes[1].set_title(
    "(b)  f = xy  is harmonic,  ∇f = (y, x)\nΔf = 0 ⇒ div = 0 AND curl = 0,  yet DF ≠ 0",
    color="#ccc",
    fontsize=9,
)

# (c) the same f as (a), but with the gradient taken in a skewed inner product
axes[2].contour(gx, gy, Fa(gx, gy), levels=15, colors="#7d7da0", linewidths=1.0)
Minv = np.linalg.inv(M)
ue, ve, _ = unit(U, V)
um, vm, _ = unit(Minv[0, 0] * U + Minv[0, 1] * V, Minv[1, 0] * U + Minv[1, 1] * V)
axes[2].quiver(
    qx, qy, ue, ve, color=BLUE, alpha=0.95, scale=13, label="∇f  (dot product)"
)
axes[2].quiver(
    qx, qy, um, vm, color=ORANGE, alpha=0.95, scale=13, label="∇_M f  (M inner product)"
)
axes[2].legend(fontsize=8, loc="upper left", framealpha=0.9)
axes[2].set_title(
    "(c)  same f, two inner products\nthe orange arrows are NOT ⟂ to the contours in this drawing",
    color="#ccc",
    fontsize=9,
)
for ax in axes:
    ax.set_aspect("equal")
    ax.set_xlim(-1.65, 1.65)
    ax.set_ylim(-1.65, 1.65)
plt.tight_layout(rect=[0, 0, 1, 0.92])
plt.show()

print(
    "Panel (c): 'the gradient points uphill, perpendicular to the level sets' is a statement about"
)
print(
    "an inner product, not about f. Change the inner product and the arrow moves; the contours do not."
)

# %% [markdown]
# ## 3. What is invariant: why $\operatorname{tr}$ is cheap and the antisymmetric part is expensive
#
# Change coordinates linearly, $y = Px$. A vector field transforms as $\tilde F(y) = P\,F(P^{-1}y)$,
# so its derivative is conjugated:
#
# $$D\tilde F \;=\; P\,(DF)\,P^{-1}.$$
#
# The two projections then behave very differently:
#
# * $\operatorname{tr}(PJP^{-1}) = \operatorname{tr}J$ for every invertible $P$. The trace does not
#   care which coordinates you use. So divergence survives any change of frame at all. It needs only
#   a notion of *volume*, not of length or angle.
# * $\operatorname{skew}(PJP^{-1}) = P\,\operatorname{skew}(J)\,P^{-1}$ only if
#   $P^{\mathsf T}P \propto I$. The inner product defines the transpose, so the
#   symmetric/antisymmetric split is a *metric* notion. Curl needs a metric. To be a vector rather
#   than a 2-form, curl also needs an orientation.
#
# This is not a fine point. It is the reason divergence works on any manifold that has a volume form
# ($\mathcal{L}_F\mu = (\operatorname{div}F)\,\mu$), while curl-as-a-vector does not.

# %%
Jrot = np.array([[0.0, -1.0], [1.0, 0.0]])  # pure rotation field (−y, x): div 0, curl 2

Pstretch = np.array([[2.0, 0.0], [0.0, 1.0]])  # non-orthogonal: shear - an anisotropic stretch
th0 = 0.7
Q = np.array([[np.cos(th0), -np.sin(th0)], [np.sin(th0), np.cos(th0)]])  # orthogonal

for name, P in [("stretch diag(2,1)", Pstretch), ("rotation by 0.7 rad", Q)]:
    Jc = P @ Jrot @ np.linalg.inv(P)
    print(f"\nconjugating by {name}:")
    print("   J~ =\n", np.round(Jc, 4))
    print(
        f"   tr  : {np.trace(Jrot) + 0.0:+.4f} → {np.round(np.trace(Jc), 12) + 0.0:+.4f}"
        f"   (invariant: {np.isclose(np.trace(Jrot), np.trace(Jc))})"
    )
    print(f"   curl: {Jrot[1, 0] - Jrot[0, 1]:+.4f} → {Jc[1, 0] - Jc[0, 1]:+.4f}")
    print(
        "   skew(P J P⁻¹) == P skew(J) P⁻¹ :",
        np.allclose(skew(Jc), P @ skew(Jrot) @ np.linalg.inv(P)),
    )
    strained = not np.allclose(sym(Jc), 0, atol=1e-12)
    print(
        "   symmetric part now nonzero?",
        strained,
        " →  the pure rotation has picked up a strain part"
        if strained
        else " →  still a pure rotation: orthogonal changes preserve the split",
    )

# %% [markdown]
# So in the stretched coordinates the *same physical motion* acquires a strain part and a different
# curl, while the divergence is untouched. Divergence is invariant under *all* invertible changes of frame. Curl transforms correctly only under the *orthogonal* ones, which preserve the
# inner product. (§2 met the same fact one step earlier: the gradient itself already depends on which inner
# product you use.)
#
# > On a manifold, $DF$ for a vector field $F$ on $M$ has a meaning only after you choose a
# > connection $\nabla$. Then $\operatorname{div}F = \operatorname{tr}\nabla F$. For the Levi-Civita
# > connection, the trace removes the dependence on the connection. A better definition uses no
# > connection at all: $\mathcal{L}_F\mu = (\operatorname{div}_\mu F)\,\mu$ for a volume form $\mu$.
# > §6 shows that the two definitions agree.

# %% [markdown]
# ## 4. Divergence = rate of change of volume (Liouville)
#
# Let $\varphi_t$ be the flow of $F$, and let $\Phi_t(p) = D\varphi_t(p)$ be the Jacobian of that
# flow. It solves the variational equation, the equation of motion for the flow Jacobian,
#
# $$\dot\Phi_t \;=\; DF(\varphi_t(p))\,\Phi_t, \qquad \Phi_0 = I .$$
#
# Jacobi's formula, $\frac{d}{dt}\det \Phi = \det\Phi\,\operatorname{tr}(\Phi^{-1}\dot\Phi)$, then
# gives Liouville's formula
#
# $$\frac{d}{dt}\det\Phi_t \;=\; \operatorname{div}F(\varphi_t(p))\;\det\Phi_t
# \qquad\Longrightarrow\qquad
# \det D\varphi_t(p) \;=\; \exp\!\int_0^t \operatorname{div}F(\varphi_s(p))\,ds .$$
#
# At $t=0$ this says
#
# $$\left.\frac{d}{dt}\right\rvert_{0}\det D\varphi_t \;=\; \operatorname{tr}DF \;=\;\operatorname{div}F.$$
#
# In words: divergence is the rate at which the flow expands volume, measured logarithmically. The
# `GeometricLinearAlgebra/04_Volume_Determinant_Trace` notebook does the linear case,
# $\frac{d}{dt}\big\rvert_0\det(I+tT) = \operatorname{tr}T$. This is its nonlinear form.


# %%
def flow_with_jacobian(F, p0, T, n=4000):
    """RK4 on the augmented state (x, Φ) with Φ̇ = DF(x) Φ, Φ(0) = I.

    Returns the trajectory, the flow Jacobians along it, and ∫ div F dt.
    """
    p0 = np.asarray(p0, float)
    d = p0.size
    x, Phi, integral = p0.copy(), np.eye(d), 0.0
    dt = T / n
    xs, Phis, integrals = [x.copy()], [Phi.copy()], [0.0]

    def rhs(x, Phi):
        return np.asarray(F(x), float), jacobian(F, x) @ Phi

    for _ in range(n):
        div_before = np.trace(jacobian(F, x))
        k1x, k1P = rhs(x, Phi)
        k2x, k2P = rhs(x + 0.5 * dt * k1x, Phi + 0.5 * dt * k1P)
        k3x, k3P = rhs(x + 0.5 * dt * k2x, Phi + 0.5 * dt * k2P)
        k4x, k4P = rhs(x + dt * k3x, Phi + dt * k3P)
        x = x + (dt / 6) * (k1x + 2 * k2x + 2 * k3x + k4x)
        Phi = Phi + (dt / 6) * (k1P + 2 * k2P + 2 * k3P + k4P)
        integral += (
            0.5 * dt * (div_before + np.trace(jacobian(F, x)))
        )  # trapezoid, O(dt²)
        xs.append(x.copy())
        Phis.append(Phi.copy())
        integrals.append(integral)
    return np.array(xs), np.array(Phis), np.array(integrals)


# a compressible planar field with position-dependent divergence
def Fcomp(q, xp=np):
    x, y = q
    return xp.array(
        [x - x**3 / 3.0 - y, x + 0.5 * y - 0.4 * x * y + 0.2 * xp.sin(3 * x)]
    )


q0 = np.array([0.6, 0.2])
T = 1.5
xs, Phis, integ = flow_with_jacobian(Fcomp, q0, T, n=3000)
ts = np.linspace(0, T, len(xs))

dets = np.array([np.linalg.det(P_) for P_ in Phis])
print("det Dφ_T (integrated variational equation) :", f"{dets[-1]:.8f}")
print("exp ∫₀ᵀ div F dt (quadrature along orbit)  :", f"{np.exp(integ[-1]):.8f}")
print(
    "Liouville, det Dφ_t = exp ∫ div F :", np.allclose(dets, np.exp(integ), rtol=1e-5)
)

# and the t = 0 statement, d/dt|₀ det Dφ_t = div F(p)
eps = 1e-5
_, Pe, _ = flow_with_jacobian(Fcomp, q0, eps, n=20)
print(
    "\nd/dt|₀ det Dφ_t = div F(p) :",
    np.isclose((np.linalg.det(Pe[-1]) - 1.0) / eps, div(Fcomp, q0), atol=1e-4),
    f"   ({(np.linalg.det(Pe[-1]) - 1.0) / eps:.6f} vs {div(Fcomp, q0):.6f})",
)

# %% [markdown]
# The divergence in Liouville's formula, again with JAX. Here $\operatorname{div}F = 1.5 - x^2 - 0.4x$
# by hand. `jax.vmap` evaluates the autodiff divergence at every point of the orbit in one call.
# Then the quadrature of that divergence must give the same $\det D\varphi_T$.

# %%
div_Fcomp = lambda q: jnp.trace(jax.jacfwd(lambda r: Fcomp(r, xp=jnp))(q))
divs_ad = np.asarray(jax.vmap(div_Fcomp)(jnp.asarray(xs)))  # div F at every orbit point
divs_closed = 1.5 - xs[:, 0] ** 2 - 0.4 * xs[:, 0]
integ_ad = np.trapezoid(divs_ad, ts)

print("div F(q0): closed form", f"{1.5 - q0[0] ** 2 - 0.4 * q0[0]:+.12f}")
print("           finite diff", f"{div(Fcomp, q0):+.12f}")
print("           JAX        ", f"{div_ad(Fcomp, q0):+.12f}")
print(
    "max |div_JAX − div_closed| along the orbit :",
    f"{np.abs(divs_ad - divs_closed).max():.1e}",
)
print("exp ∫₀ᵀ div F dt, JAX divergence           :", f"{np.exp(integ_ad):.8f}")
print("det Dφ_T (integrated variational equation) :", f"{dets[-1]:.8f}")

assert np.allclose(divs_ad, divs_closed, rtol=0, atol=1e-14)
assert np.isclose(np.exp(integ_ad), dets[-1], rtol=1e-5)

# %% [markdown]
# The same statement, done with real area: carry a small disc of material points along the flow and
# watch its area. The area ratio has to equal $\det D\varphi_t$.

# %%
th = np.linspace(0, 2 * np.pi, 400)
r0 = 0.12
blob0 = q0[:, None] + r0 * np.stack([np.cos(th), np.sin(th)])


def advect(F, pts, T, n=1500):
    """RK4-advect a set of points (2, N) for time T."""
    p = np.array(pts, float)
    dt = T / n
    for _ in range(n):
        k1 = np.stack([F(c) for c in p.T], axis=1)
        k2 = np.stack([F(c) for c in (p + 0.5 * dt * k1).T], axis=1)
        k3 = np.stack([F(c) for c in (p + 0.5 * dt * k2).T], axis=1)
        k4 = np.stack([F(c) for c in (p + dt * k3).T], axis=1)
        p = p + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return p


def shoelace(pts):
    x, y = pts
    return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


snap_ts = [0.0, 0.5, 1.0, 1.5]
blobs = [advect(Fcomp, blob0, t) if t > 0 else blob0 for t in snap_ts]
areas = np.array([shoelace(b) for b in blobs])
pred = np.array(
    [np.linalg.det(Phis[np.argmin(abs(ts - t))]) for t in snap_ts]
) * shoelace(blob0)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))
fig.suptitle(
    "Divergence is the logarithmic rate of volume change:  area(t) / area(0) = det Dφ_t = exp ∫ div F dt",
    color="white",
    fontsize=11,
)
gx, gy = np.meshgrid(np.linspace(-2, 2.4, 19), np.linspace(-1.6, 2.4, 19))
U = np.zeros_like(gx)
V = np.zeros_like(gy)
for i in range(gx.shape[0]):
    for j in range(gx.shape[1]):
        U[i, j], V[i, j] = Fcomp([gx[i, j], gy[i, j]])
mag = np.hypot(U, V)
ax1.quiver(gx, gy, U / mag, V / mag, mag, cmap="viridis", alpha=0.75)
for b, t, c in zip(blobs, snap_ts, [BLUE, GREEN, YELLOW, RED]):
    ax1.fill(b[0], b[1], color=c, alpha=0.35)
    ax1.plot(b[0], b[1], "-", color=c, lw=2, label=f"t = {t}")
ax1.plot(xs[:, 0], xs[:, 1], "-", color="white", lw=1.2, alpha=0.8)
ax1.set_title("a material disc carried by the flow", color="#ccc", fontsize=10)
ax1.set_aspect("equal")
ax1.legend(fontsize=8, loc="upper left")

ax2.plot(
    ts, dets, "-", color=BLUE, lw=2.5, label=r"$\det D\varphi_t$ (variational eq.)"
)
ax2.plot(
    ts,
    np.exp(integ),
    "--",
    color=ORANGE,
    lw=2,
    label=r"$\exp\int_0^t \mathrm{div}\,F\,ds$",
)
ax2.plot(
    snap_ts,
    areas / shoelace(blob0),
    "o",
    color=GREEN,
    ms=9,
    label="measured area ratio",
)
ax2.axhline(1.0, color=GREY, lw=1, ls=":")
ax2.set_xlabel("t")
ax2.set_ylabel("volume ratio")
ax2.set_title("three ways to the same curve", color="#ccc", fontsize=10)
ax2.grid(True)
ax2.legend(fontsize=8)
plt.tight_layout()
plt.show()

print("measured area ratio  :", np.round(areas / shoelace(blob0), 5))
print("predicted det Dφ_t   :", np.round(pred / shoelace(blob0), 5))
print("agree :", np.allclose(areas, pred, rtol=5e-3))

# %% [markdown]
# Corollary (Liouville's theorem). $\operatorname{div}F \equiv 0 \iff$ the flow preserves volume.
# For a Hamiltonian field $F = (\partial_p H, -\partial_q H)$ the divergence is
# $\partial_q\partial_p H - \partial_p\partial_q H = 0$, identically. Phase-space volume is
# conserved because divergence is a trace, and the Hamiltonian Jacobian is traceless by
# construction.

# %%
Hq, Hp = sp.symbols("q p", real=True)
H = Hp**2 / 2 + Hq**4 / 4 - Hq**2 / 2  # a double-well Hamiltonian
XH = sp.Matrix([sp.diff(H, Hp), -sp.diff(H, Hq)])
JH = XH.jacobian([Hq, Hp])
print("Hamiltonian vector field X_H =", sp.simplify(XH.T))
print("DX_H =", sp.simplify(JH).tolist())
print(
    "div X_H = tr DX_H =", sp.simplify(JH.trace()), "  (identically zero for every H)"
)

# %% [markdown]
# ## 5. Curl = twice the angular velocity (Cauchy–Stokes)
#
# For short times $\varphi_t \approx \mathrm{id} + tF$, so $D\varphi_t \approx I + tJ$ with
# $J = DF$. Take the polar decomposition $D\varphi_t = R_t U_t$, which splits a matrix into a
# rotation and a stretch. Here $R_t$ is orthogonal and $U_t$ is symmetric positive definite. To
# first order,
#
# $$R_t \;=\; I + tA + O(t^2), \qquad U_t \;=\; I + tS + O(t^2),$$
#
# because $I + tJ = I + t(S+A)$, and the symmetric/antisymmetric split *is* the linearized polar
# decomposition. So the antisymmetric part is the instantaneous rigid-body rotation rate of the
# material, with angular velocity
#
# $$\omega \;=\; \mathrm{vee}(A) \;=\; \tfrac12\operatorname{curl}F .$$
#
# This is Cauchy's and Stokes' decomposition of the motion near a point (Stokes 1845, §1):
# translation, plus dilation, plus strain, plus rigid rotation. The factor $\tfrac12$ is *not* a
# convention. It is the price of turning a 2-form into a vector. It is also why a paddle wheel in a
# fluid spins at $\tfrac12\lvert\operatorname{curl}u\rvert$, not $\lvert\operatorname{curl}u\rvert$.

# %%
p = np.array([0.4, -0.7, 1.1])
J = jacobian(F3, p)
for t in [0.1, 0.01, 0.001]:
    Phi = expm(t * J)  # the linearized flow's Jacobian
    R, U = polar(Phi)
    # rotation vector of R, to first order:  R ≈ I + t A  ⇒  vee(skew(R − I)) / t → ω
    omega_num = vee(skew(R - np.eye(3))) / t
    print(
        f"t = {t:6.3f}:  ω from polar decomposition = {np.round(omega_num, 5)}"
        f"   ‖ω − ½curl F‖ = {np.linalg.norm(omega_num - 0.5 * curl3(F3, p)):.2e}"
    )
print("\n½ curl F(p) =", np.round(0.5 * curl3(F3, p), 5))
print("\nand the stretch U_t = I + tS + O(t²) recovers the symmetric part:")
for t in [0.1, 0.01, 0.001]:
    U = polar(expm(t * J))[1]
    print(
        f"t = {t:6.3f}:  U symmetric: {np.allclose(U, U.T)}"
        f"   ‖(U − I)/t − S‖ = {np.linalg.norm((U - np.eye(3)) / t - sym(J)):.2e}   (falls like O(t) ✓)"
    )

# %% [markdown]
# ### The paddle wheel, and why the *average* matters
#
# Take a material line element $a$ at $p$. The flow carries it as $\dot a = J a$. Its angular
# velocity in the plane is
#
# $$\omega(a) \;=\; \frac{a \wedge Ja}{\lvert a\rvert^{2}}
#   \;=\; \underbrace{\tfrac12\operatorname{curl}F}_{\text{same for every }a}
#      \;+\; \underbrace{S_{21}\!\left(a_1^2-a_2^2\right)+(S_{22}-S_{11})a_1a_2}_{\text{strain: depends on the direction }a}.$$
#
# The strain term averages to zero over directions, so
#
# $$\boxed{\ \big\langle \omega(a)\big\rangle_{a\in S^{1}} \;=\; \tfrac12\operatorname{curl}F\ }$$
#
# In words: curl is twice the mean angular velocity of material line elements. It is not the rotation rate of any one of them.
#
# The classic example is simple shear $u = (y, 0)$. Its
# streamlines are perfectly straight, yet its curl is $-1$. The horizontal arm of a cross does not
# rotate at all. The vertical arm tips over at rate $-1$. The mean of the two is $-\tfrac12$.


# %%
def omega_of_direction(J, ang):
    a = np.array([np.cos(ang), np.sin(ang)])
    Ja = J @ a
    return a[0] * Ja[1] - a[1] * Ja[0]  # a ∧ Ja, with |a| = 1


shear = np.array([[0.0, 1.0], [0.0, 0.0]])  # u = (y, 0)
angs = np.linspace(0, 2 * np.pi, 721)
om = np.array([omega_of_direction(shear, a) for a in angs])
curl_shear = shear[1, 0] - shear[0, 1]

print("simple shear u = (y, 0):")
print("  div  =", np.trace(shear), "   curl =", curl_shear)
print("  ω(horizontal arm) =", omega_of_direction(shear, 0.0))
print("  ω(vertical arm)   =", omega_of_direction(shear, np.pi / 2))
print(
    "  mean over directions =",
    np.round(om[:-1].mean(), 10),
    " == ½ curl =",
    0.5 * curl_shear,
)
print("  ⟨ω⟩ == ½ curl :", np.isclose(om[:-1].mean(), 0.5 * curl_shear))

# same check on the general 3D field, per coordinate plane
J = jacobian(F3, p)
for k, (i, j) in enumerate([(1, 2), (2, 0), (0, 1)]):
    Jp = J[np.ix_([i, j], [i, j])]
    mean_om = np.mean([omega_of_direction(Jp, a) for a in angs[:-1]])
    print(
        f"  plane ({'xyz'[i]},{'xyz'[j]}): ⟨ω⟩ = {mean_om:+.6f}   ½(curl F)_{'xyz'[k]} = {0.5 * curl3(F3, p)[k]:+.6f}"
    )

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.6))
fig.suptitle(
    "Simple shear u = (y, 0): straight streamlines, zero divergence, and curl = −1"
    "\ncurl is TWICE the MEAN angular velocity of material line elements — no single arm reports it",
    color="white",
    fontsize=11,
)

# left: a material cross advected by the shear
gx, gy = np.meshgrid(np.linspace(-1.5, 1.5, 15), np.linspace(-1.2, 1.2, 13))
ax1.quiver(gx, gy, gy, np.zeros_like(gx), color="#555", alpha=0.9)
for t, alpha in [(0.0, 1.0), (0.4, 0.55), (0.8, 0.3)]:
    M = expm(t * shear)
    for a0, c, lab in [
        (np.array([0.8, 0.0]), RED, "horizontal arm"),
        (np.array([0.0, 0.8]), PURPLE, "vertical arm"),
    ]:
        a = M @ a0
        ax1.annotate(
            "",
            xy=a,
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=c, lw=2.6, alpha=alpha),
        )
        ax1.annotate(
            "",
            xy=-a,
            xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color=c, lw=2.6, alpha=alpha),
        )
    th_ = np.linspace(0, 2 * np.pi, 200)
    c_ = M @ np.stack([0.8 * np.cos(th_), 0.8 * np.sin(th_)])
    ax1.plot(c_[0], c_[1], "-", color=GREEN, lw=1.6, alpha=alpha)
ax1.set_title("a material cross + circle at t = 0, 0.4, 0.8", color="#ccc", fontsize=10)
ax1.set_aspect("equal")
ax1.set_xlim(-1.6, 1.6)
ax1.set_ylim(-1.3, 1.3)

# right: ω as a function of the arm's direction
ax2.plot(
    angs,
    om,
    "-",
    color=BLUE,
    lw=2.5,
    label=r"$\omega(a)$, angular velocity of arm at angle $a$",
)
ax2.axhline(
    0.5 * curl_shear,
    color=ORANGE,
    lw=2.2,
    ls="--",
    label=r"$\frac{1}{2}\,\mathrm{curl}\,u$ = mean",
)
ax2.axhline(0.0, color=RED, lw=1.4, ls=":", label="horizontal arm: does not rotate")
ax2.axhline(-1.0, color=PURPLE, lw=1.4, ls=":", label="vertical arm: rate −1")
ax2.set_xlabel("direction of the material line element (rad)")
ax2.set_ylabel(r"$\omega$")
ax2.set_xlim(0, 2 * np.pi)
ax2.grid(True)
ax2.set_ylim(-1.15, 0.78)
ax2.legend(fontsize=8, loc="upper right", framealpha=0.9)
ax2.set_title(
    "the strain term averages away; the spin term does not", color="#ccc", fontsize=10
)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 6. The Spivak view: it is all $d$
#
# *Calculus on Manifolds* refuses to treat div, grad and curl as three separate operators. There is
# one operator, the exterior derivative $d$, used in three different degrees. The metric and the
# orientation are what make it look like three.
#
# From a vector field $F$ on $\mathbb{R}^n$ build two forms:
#
# | object | built with | formula in $\mathbb{R}^3$ |
# |---|---|---|
# | $F^\flat \in \Omega^1$ | the metric | $F_1\,dx + F_2\,dy + F_3\,dz$ |
# | $\eta_F = \iota_F\mu \in \Omega^{n-1}$ | a volume form $\mu$ | $F_1\,dy\wedge dz + F_2\,dz\wedge dx + F_3\,dx\wedge dy$ |
#
# Then:
#
# $$\big(dF^\flat\big)_{ij} \;=\; \partial_i F_j - \partial_j F_i \;=\; 2A_{ji}
# \qquad\qquad
# d\,\eta_F \;=\; (\operatorname{div}F)\,\mu .$$
#
# The first says that the exterior derivative of $F^\flat$ *is* the antisymmetric part of $DF$,
# times two. It lives in the space $\Lambda^2$ of 2-forms. The second says that the exterior
# derivative of $\iota_F\mu$ *is* the divergence. Cartan's magic formula reads
# $\mathcal{L}_F\mu = d\iota_F\mu + \iota_F\,d\mu = d\iota_F\mu$, because $d\mu = 0$. So the second
# statement is exactly the volume statement of §4:
#
# $$\mathcal{L}_F\,\mu \;=\; (\operatorname{div}F)\,\mu .$$
#
# In $\mathbb{R}^3$, with the Hodge star $\star$ supplied by the metric and the orientation,
#
# $$\operatorname{curl}F \;=\; \big(\star\, d\, F^\flat\big)^{\sharp}, \qquad\qquad
#   \operatorname{div}F \;=\; \star\, d\, \star\, F^\flat ,$$
#
# and $\operatorname{grad}f = (df)^\sharp$. The chain
# $\Omega^0 \xrightarrow{d} \Omega^1 \xrightarrow{d} \Omega^2 \xrightarrow{d} \Omega^3$ is the de
# Rham complex. There $d^2 = 0$ says $\operatorname{curl}\operatorname{grad} = 0$ and
# $\operatorname{div}\operatorname{curl} = 0$. The Poincaré lemma (Spivak Ch. 4) is the converse of
# both on a star-shaped domain.
#
# Below we implement $d$ and $\star$ from the definitions and run them on generic functions. That
# way a `simplify(...) == 0` is a theorem about *all* smooth fields, not a test of a few examples.

# %%
X, Y, Z = sp.symbols("x y z", real=True)
CO = (X, Y, Z)

# generic components — nothing is assumed about them
f = sp.Function("f")(X, Y, Z)
Fc = [
    sp.Function("F1")(X, Y, Z),
    sp.Function("F2")(X, Y, Z),
    sp.Function("F3")(X, Y, Z),
]


def d(form):
    """Exterior derivative of a k-form {sorted index tuple: coefficient} on ℝ³.

    d(c dx^I) = Σ_i ∂_i c  dx^i ∧ dx^I, reordered to increasing indices; the sign is
    (−1)^{#{ j ∈ I : j < i }}.
    """
    out = {}
    for I, c in form.items():
        for i in range(3):
            if i in I:
                continue
            Jn = tuple(sorted(I + (i,)))
            sign = (-1) ** Jn.index(i)
            out[Jn] = sp.expand(out.get(Jn, 0) + sign * sp.diff(c, CO[i]))
    return {I: sp.simplify(c) for I, c in out.items() if sp.simplify(c) != 0}


def _perm_sign(t):
    s = 1
    for a in range(len(t)):
        for b in range(a + 1, len(t)):
            if t[a] > t[b]:
                s = -s
    return s


def star(form):
    """Euclidean Hodge star on ℝ³, orientation dx∧dy∧dz."""
    out = {}
    for I, c in form.items():
        Ic = tuple(i for i in range(3) if i not in I)
        out[Ic] = sp.simplify(out.get(Ic, 0) + _perm_sign(I + Ic) * c)
    return {I: c for I, c in out.items() if c != 0}


def flat(Fv):
    """F ↦ F♭ = Σ Fᵢ dxⁱ  (needs the metric)."""
    return {(i,): Fv[i] for i in range(3)}


def sharp(one_form):
    """(·)♯, the inverse of ♭ in an orthonormal frame."""
    return [sp.simplify(one_form.get((i,), 0)) for i in range(3)]


def show(form):
    lbl = {
        (): "1",
        (0,): "dx",
        (1,): "dy",
        (2,): "dz",
        (0, 1): "dx∧dy",
        (0, 2): "dx∧dz",
        (1, 2): "dy∧dz",
        (0, 1, 2): "dx∧dy∧dz",
    }
    return "  +  ".join(f"({sp.simplify(c)}) {lbl[I]}" for I, c in sorted(form.items()))


# --- the two headline identities, proven for generic F ---
DF = sp.Matrix(3, 3, lambda i, j: sp.diff(Fc[i], CO[j]))
A_sym = (DF - DF.T) / 2
div_sym = sp.simplify(DF.trace())
curl_sym = sp.Matrix(
    [
        sp.diff(Fc[2], Y) - sp.diff(Fc[1], Z),
        sp.diff(Fc[0], Z) - sp.diff(Fc[2], X),
        sp.diff(Fc[1], X) - sp.diff(Fc[0], Y),
    ]
)

dFflat = d(flat(Fc))
print("d(F♭) =", show(dFflat))
print(
    "\n(dF♭)_{ij} == 2 A_{ji} for all i<j :",
    all(
        sp.simplify(dFflat.get((i, j), 0) - 2 * A_sym[j, i]) == 0
        for i, j in [(0, 1), (0, 2), (1, 2)]
    ),
)

eta = star(flat(Fc))  # ι_F μ  (equals ⋆F♭ in an orthonormal frame)
print("\nι_F μ = ⋆F♭ =", show(eta))
print("d(ι_F μ) =", show(d(eta)))
print("d(ι_F μ) == (div F) dx∧dy∧dz :", sp.simplify(d(eta)[(0, 1, 2)] - div_sym) == 0)

print(
    "\n⋆d⋆F♭ == div F   :",
    sp.simplify(star(d(star(flat(Fc)))).get((), 0) - div_sym) == 0,
)
print(
    "(⋆dF♭)♯ == curl F :",
    all(sp.simplify(a - b) == 0 for a, b in zip(sharp(star(d(flat(Fc)))), curl_sym)),
)

# --- d² = 0 gives the two classical vanishing identities, for free ---
print("\nd(df) = 0            ⇒ curl grad f = 0 :", d(d({(): f})) == {})
print("d(dF♭) = 0           ⇒ div curl F  = 0 :", d(d(flat(Fc))) == {})

# %% [markdown]
# ### Stokes' theorem is the coordinate-free *definition*
#
# The identity $\int_{\partial c}\omega = \int_c d\omega$ holds for every chain $c$ (Spivak Ch.
# 4–5). Shrink the chain to a point, and the two statements above become limits. Those limits
# mention no coordinates at all:
#
# $$\operatorname{div}F(p)\;=\;\lim_{V\downarrow p}\frac{1}{\lvert V\rvert}\oint_{\partial V}F\cdot n\,dA,
# \qquad
# \big(\operatorname{curl}F\cdot n\big)(p)\;=\;\lim_{\Sigma\downarrow p}\frac{1}{\lvert \Sigma\rvert}\oint_{\partial\Sigma}F\cdot dr .$$
#
# This is the physicist's definition: flux per unit volume, circulation per unit area. It also shows
# why the trace and the antisymmetric part were the right things to look at. They are the two pieces
# of $DF$ that survive integration over a small sphere. The trace-free symmetric part integrates to
# zero over any sphere, which is why div and curl cannot see it.
#
# Both limits converge like $O(r^2)$, and we can do better than a test of the slope. Averaging a
# smooth $g$ over a ball of radius $r$ in $\mathbb{R}^n$ gives
# $\bar g = g(p) + \frac{r^2}{2(n+2)}\Delta g(p) + O(r^4)$, so we can *predict* the leading errors:
#
# $$\frac{\oint_{\partial\Sigma}F\cdot dr}{\lvert\Sigma\rvert} - \operatorname{curl}F
#   \;\simeq\; \frac{r^2}{8}\,\Delta(\operatorname{curl}F),
# \qquad
# \frac{\oint_{\partial V}F\cdot n\,dA}{\lvert V\rvert} - \operatorname{div}F
#   \;\simeq\; \frac{r^2}{10}\,\Delta(\operatorname{div}F).$$
#
# One corollary: if $\operatorname{div}F$ is an affine function of position, the flux ratio is
# *exact* at every radius. That is the mean-value property. Curvature is what makes this a limit at
# all.


# %%
def circulation_over_area(F, p, r, n=800):
    """(1/πr²) ∮ F·dr around a circle of radius r about p, in the plane."""
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = p[:, None] + r * np.stack([np.cos(t), np.sin(t)])
    tang = r * np.stack([-np.sin(t), np.cos(t)])  # dr/dt
    vals = np.stack([F(c) for c in pts.T], axis=1)
    return np.sum(np.sum(vals * tang, axis=0)) * (2 * np.pi / n) / (np.pi * r**2)


def flux_over_volume(F, p, r, nphi=64, nth=32):
    """(1/(4/3 πr³)) ∮ F·n dA over a sphere of radius r about p (Gauss–Legendre × trapezoid)."""
    u, wu = np.polynomial.legendre.leggauss(nth)  # u = cos θ ∈ [−1, 1]
    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    wphi = 2 * np.pi / nphi
    U, PH = np.meshgrid(u, phi, indexing="ij")
    W = np.outer(wu, np.full(nphi, wphi))
    s = np.sqrt(1 - U**2)
    nrm = np.stack([s * np.cos(PH), s * np.sin(PH), U])  # outward unit normal
    pts = p[:, None, None] + r * nrm
    vals = np.empty_like(pts)
    for i in range(pts.shape[1]):
        for j in range(pts.shape[2]):
            vals[:, i, j] = F(pts[:, i, j])
    integrand = np.sum(vals * nrm, axis=0) * r**2  # dA = r² du dφ
    return np.sum(integrand * W) / (4.0 / 3.0 * np.pi * r**3)


p3 = np.array([0.4, -0.7, 1.1])
p2 = np.array([0.6, 0.2])
rs = np.array([0.4, 0.2, 0.1, 0.05, 0.025])

curl_exact = curl2(Fcomp, p2)
div_exact = div(F3, p3)
circ = np.array([circulation_over_area(Fcomp, p2, r) for r in rs])
flux = np.array([flux_over_volume(F3, p3, r) for r in rs])

print(f"scalar curl at p = {p2}:  exact {curl_exact:.8f}")
for r, c in zip(rs, circ):
    print(
        f"   r = {r:6.4f}:  circulation/area = {c:.8f}   err = {abs(c - curl_exact):.2e}"
    )
print(f"\ndivergence at p = {p3}:  exact {div_exact:.8f}")
for r, fx in zip(rs, flux):
    print(
        f"   r = {r:6.4f}:  flux/volume      = {fx:.8f}   err = {abs(fx - div_exact):.2e}"
    )

# the error must fall like r², with the coefficient predicted above
slope_c = np.polyfit(np.log(rs), np.log(abs(circ - curl_exact)), 1)[0]
slope_f = np.polyfit(np.log(rs), np.log(abs(flux - div_exact)), 1)[0]
print(
    f"\nconvergence order:  circulation {slope_c:.2f},  flux {slope_f:.2f}   (both ≈ 2 ✓)"
)


def laplacian(g, p, h=1e-3):
    """Δg by second differences, for a scalar function of a point."""
    p = np.asarray(p, float)
    out = -2.0 * g(p) * p.size
    for i in range(p.size):
        e = np.zeros(p.size)
        e[i] = h
        out += g(p + e) + g(p - e)
    return out / h**2


lap_curl = laplacian(lambda q: curl2(Fcomp, q, h=1e-5), p2)
lap_div = laplacian(lambda q: div(F3, q, h=1e-5), p3)
print(f"\nΔ(curl F) = {lap_curl:+.4f}   ⇒ predicted error  (r²/8)·Δcurl")
print(f"Δ(div  F) = {lap_div:+.4f}   ⇒ predicted error  (r²/10)·Δdiv")
for r, c, fx in zip(rs, circ, flux):
    print(
        f"   r = {r:6.4f}:  circ err {c - curl_exact:+.3e} vs {r**2 / 8 * lap_curl:+.3e}"
        f"    flux err {fx - div_exact:+.3e} vs {r**2 / 10 * lap_div:+.3e}"
    )
print(
    "\nleading-order error coefficients match :",
    np.allclose(circ[-3:] - curl_exact, rs[-3:] ** 2 / 8 * lap_curl, rtol=0.05),
    np.allclose(flux[-3:] - div_exact, rs[-3:] ** 2 / 10 * lap_div, rtol=0.05),
)

# JAX: the exact div and curl, and their Laplacians by nested autodiff. The finite-difference
# Laplacians above nest two difference formulas, so each one loses digits to both step sizes.
div_F3 = lambda q: jnp.trace(jax.jacfwd(lambda r: F3(r, xp=jnp))(q))
curl_Fcomp = lambda q: (lambda Jq: Jq[1, 0] - Jq[0, 1])(
    jax.jacfwd(lambda r: Fcomp(r, xp=jnp))(q)
)
lap_div_ad = float(jnp.trace(jax.hessian(div_F3)(jnp.asarray(p3))))
lap_curl_ad = float(jnp.trace(jax.hessian(curl_Fcomp)(jnp.asarray(p2))))
# by hand: div F3 = 1 + y + 0.7 sin 2x,  curl Fcomp = 2 − 0.4y + 0.6 cos 3x
lap_div_closed = -2.8 * np.sin(2 * p3[0])
lap_curl_closed = -5.4 * np.cos(3 * p2[0])
print("\n                finite diff     JAX              closed form")
print(
    f"div F        {div_exact:+.10f}  {div_ad(F3, p3):+.13f}  {1 + p3[1] + 0.7 * np.sin(2 * p3[0]):+.13f}"
)
print(
    f"curl F       {curl_exact:+.10f}  {curl2_ad(Fcomp, p2):+.13f}  {2 - 0.4 * p2[1] + 0.6 * np.cos(3 * p2[0]):+.13f}"
)
print(f"Δ(div F)     {lap_div:+.10f}  {lap_div_ad:+.13f}  {lap_div_closed:+.13f}")
print(f"Δ(curl F)    {lap_curl:+.10f}  {lap_curl_ad:+.13f}  {lap_curl_closed:+.13f}")
assert np.isclose(div_ad(F3, p3), div_exact, atol=1e-8)
assert np.isclose(curl2_ad(Fcomp, p2), curl_exact, atol=1e-8)
assert np.isclose(lap_div_ad, lap_div_closed, rtol=0, atol=1e-12)
assert np.isclose(lap_curl_ad, lap_curl_closed, rtol=0, atol=1e-12)
assert np.isclose(lap_div, lap_div_ad, rtol=1e-3)  # nested differences: ~4 digits
assert np.isclose(lap_curl, lap_curl_ad, rtol=1e-3)

fig, ax = plt.subplots(figsize=(7.2, 5.2))
ax.loglog(
    rs,
    abs(circ - curl_exact),
    "o-",
    color=BLUE,
    lw=2,
    ms=8,
    label=f"|circ/area − curl|  (slope {slope_c:.2f})",
)
ax.loglog(
    rs,
    abs(flux - div_exact),
    "s-",
    color=ORANGE,
    lw=2,
    ms=8,
    label=f"|flux/vol − div|  (slope {slope_f:.2f})",
)
ax.loglog(rs, 0.5 * rs**2, "--", color=GREY, lw=1.5, label=r"$O(r^2)$ reference")
ax.set_xlabel("radius r of the shrinking chain")
ax.set_ylabel("error")
ax.set_title(
    "Stokes' theorem as a definition\nflux/volume → div,  circulation/area → curl",
    color="#ccc",
    fontsize=10,
)
ax.grid(True, which="both")
ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. Why curl is a vector only when $n = 3$
#
# The antisymmetric part $A$ is an antisymmetric $n\times n$ matrix, and that space has dimension
# $\binom{n}{2}=\tfrac{n(n-1)}{2}$. To see that, count the entries strictly above the diagonal. The
# hat/vee bijection of the toolkit turned such a matrix into a vector. For that to be possible at
# all you need
#
# $$\binom{n}{2} \;=\; n \qquad\Longleftrightarrow\qquad n = 3 .$$
#
# That is the whole story of the "vector curl". In other dimensions $dF^\flat$ still exists, and it
# is still the antisymmetric part of $DF$. But it is not a vector:
#
# | $n$ | antisymmetric matrices: $\binom{n}{2}$ | what "curl" is | decomposition $n^2 = 1 + (\tfrac{n(n+1)}{2}-1) + \binom{n}{2}$ |
# |---|---|---|---|
# | 2 | 1 | a scalar, $\partial_xF_y-\partial_yF_x$ | $4 = 1 + 2 + 1$ |
# | 3 | 3 | a vector (strictly, a pseudo-vector) | $9 = 1 + 5 + 3$ |
# | 4 | 6 | a bivector, for example $F_{\mu\nu}=\partial_\mu A_\nu-\partial_\nu A_\mu$ in electromagnetism | $16 = 1 + 9 + 6$ |
# | $n$ | $\binom{n}{2}$ | a 2-form | (no short name) |
#
# The electromagnetic field tensor is literally "the curl of the 4-potential", $F = dA$. Its six
# components are $\mathbf E$ and $\mathbf B$. They split into three "electric" and three "magnetic"
# only because $\binom{4}{2} = 3 + 3$. The cross product and the vector curl are $n=3$ coincidences.
# The invariant object is the antisymmetric matrix, which is the 2-form of §6.
#
# The counting above is correct but thin. It says that a vector curl *cannot* exist elsewhere, but
# it does not say what does exist instead.
# [`The_Antisymmetric_Part_of_DF`](The_Antisymmetric_Part_of_DF.py) starts from this section and
# answers that question. It covers these topics:
#
# * The spin bivector as $\lfloor n/2\rfloor$ rotation planes.
# * A sharper reason that $n=3$ is alone. A bivector needs one plane and a normal line, which is why
#   $n=5$ does not sneak through.
# * $\mathbf E$ and $\mathbf B$ as one bivector in $\mathbb{R}^{1,3}$.
# * $\nabla F = \nabla\cdot F + \nabla\wedge F$ as the single operator behind both.
# * The question that this section invites. $\mathbb{R}^7$ does have a cross product, but it is not
#   $SO(7)$-equivariant, so it gives no curl.

# %%
print("n×n matrices:  n² = 1 (dilation) + [n(n+1)/2 − 1] (shear) + n(n−1)/2 (rotation)")
for n in range(2, 8):
    a, b, c = 1, n * (n + 1) // 2 - 1, n * (n - 1) // 2
    assert a + b + c == n * n
    print(
        f"  n = {n}:  {n * n:3d} = {a} + {b:2d} + {c:2d}"
        f"   curl is a {'scalar' if c == 1 else 'vector' if c == n else f'{c}-component 2-form'}"
        f"{'   ← the only n with as many antisymmetric matrices as dimensions' if c == n and n > 2 else ''}"
    )

# in 2D the whole antisymmetric part is one number, and it IS the scalar curl
Jp = jacobian(Fcomp, p2)
print(f"\n2D: the antisymmetric part has a single free entry:\n{np.round(skew(Jp), 6)}")
print(
    f"    its single free entry ×2 = {2 * skew(Jp)[1, 0]:.6f} == scalar curl {curl2(Fcomp, p2):.6f}"
)

# %% [markdown]
# ## 8. What div and curl do *not* see, and what they still determine
#
# ### Pointwise: almost everything
#
# Both operators kill the trace-free symmetric part $S_0$, the rate of strain. In $\mathbb{R}^3$
# that is 5 of the 9 components. So two fields can have the same divergence and the same curl at
# every point and still have completely different derivatives.
#
# The cleanest example is $F(x,y) = (y, x)$. It is the gradient of $xy$, so
# $\operatorname{curl}F=0$. It is trace-free, so $\operatorname{div}F=0$. And yet
# $DF = \left[\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right] \ne 0$. It is pure strain: a
# saddle that stretches along $y=x$ and compresses along $y=-x$ at the same rate.
#
# Its potential $xy$
# is harmonic, which by §2 is exactly the statement $\operatorname{div}=\operatorname{curl}=0$. A
# gradient field has no spin part at all. A *harmonic* potential removes the dilation part too, so
# nothing but strain is left.

# %%
invisible = [
    (lambda q: np.array([q[1], q[0]]), "F = (y, x)   = ∇(xy)"),
    (lambda q: np.array([q[0], -q[1]]), "F = (x, −y)  = ∇((x²−y²)/2)"),
    (
        lambda q: np.array([q[0] ** 2 - q[1] ** 2, -2 * q[0] * q[1]]),
        "F = Re/Im of z̄²  (harmonic)",
    ),
]
q = np.array([0.7, -0.3])
print("fields that div and curl cannot distinguish from F ≡ 0:")
for Fi, name in invisible:
    Ji = jacobian(Fi, q)
    print(
        f"  {name:32s} div = {np.trace(Ji):+.2e}   curl = {Ji[1, 0] - Ji[0, 1]:+.2e}"
        f"   ‖DF‖_F = {np.linalg.norm(Ji):.4f}  ← nonzero!"
    )

# %% [markdown]
# ### Globally: nearly everything, by Helmholtz
#
# Global information repairs the pointwise blindness. Helmholtz (1858) showed that on
# $\mathbb{R}^3$, a field that decays fast enough at infinity is fixed by its divergence and its
# curl:
#
# $$F \;=\; -\nabla\phi \;+\; \nabla\times \mathbf{A},\qquad
# \phi(x)=\frac{1}{4\pi}\!\int\!\frac{\operatorname{div}F(y)}{\lvert x-y\rvert}dy,\quad
# \mathbf{A}(x)=\frac{1}{4\pi}\!\int\!\frac{\operatorname{curl}F(y)}{\lvert x-y\rvert}dy .$$
#
# Two fields with the same div and curl differ by a field that is both curl-free and
# divergence-free, so each of its components is harmonic. Add the decay condition, and Liouville's
# theorem for harmonic functions forces it to vanish. On a general compact manifold the leftover
# space is not zero, but it is *finite dimensional*. It is the space of harmonic forms, and by the
# Hodge theorem it is isomorphic to the de Rham cohomology $H^k_{dR}(M)$. The gap between "pointwise
# blind" and "globally determined" is exactly topology.
#
# We can watch this happen. The two "invisible" fields above are harmonic, so they *are* the
# ambiguity. On a domain with a hole, a genuinely nonzero example shows up.


# %%
# The vortex field: curl-free and divergence-free away from the origin, yet with circulation 2π
# around any loop enclosing it. On the punctured plane its 1-form is closed but not exact —
# H¹(ℝ²∖{0}) = ℝ. This is the Poincaré lemma failing when the domain is not star-shaped.
def vortex(q, xp=np):
    x, y = q
    r2 = x * x + y * y
    return xp.array([-y / r2, x / r2])


for test_p in [np.array([1.0, 0.0]), np.array([0.3, 1.4]), np.array([-2.0, 0.5])]:
    Jv = jacobian(vortex, test_p, h=1e-5)
    print(
        f"  at {np.round(test_p, 2)}:  div = {np.trace(Jv):+.2e}   curl = {Jv[1, 0] - Jv[0, 1]:+.2e}"
        f"   ‖skew‖ = {np.linalg.norm(skew(Jv)):.2e}"
    )

t = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
for R in [0.5, 1.0, 2.5]:
    pts = R * np.stack([np.cos(t), np.sin(t)])
    tang = R * np.stack([-np.sin(t), np.cos(t)])
    vals = np.stack([vortex(c) for c in pts.T], axis=1)
    circ_R = np.sum(np.sum(vals * tang, axis=0)) * (2 * np.pi / len(t))
    print(f"  ∮ F·dr on the circle r = {R}:  {circ_R:.8f}   (= 2π = {2 * np.pi:.8f})")
print(
    "\ncurl ≡ 0 everywhere on the domain, yet the circulation is 2π on every enclosing loop:"
)
print(
    "the 1-form is closed but not exact. Poincaré's lemma needs a star-shaped domain."
)

# %% [markdown]
# With JAX, the divergence and the curl of the vortex are zero to rounding, not only to the
# accuracy of a step size.

# %%
for test_p in [np.array([1.0, 0.0]), np.array([0.3, 1.4]), np.array([-2.0, 0.5])]:
    d_fd, d_ad = div(vortex, test_p, h=1e-5), div_ad(vortex, test_p)
    c_ad = curl2_ad(vortex, test_p)
    print(
        f"  at {np.round(test_p, 2)}:  div finite diff = {d_fd:+.1e}   div JAX = {d_ad:+.1e}"
        f"   curl JAX = {c_ad:+.1e}"
    )
    assert abs(d_ad) < 1e-14 and abs(c_ad) < 1e-14

# %% [markdown]
# ### The bigger picture: the linearization at a zero of $F$
#
# Here is one more reason to watch $DF$ rather than its two projections. At a zero of $F$, $DF$ *is*
# the local dynamics. In the plane the classification is by trace and determinant, and only the
# trace is the divergence. The sign of $\tau^2 - 4\Delta$ decides whether an equilibrium spirals.
# That quantity involves the strain part, which neither div nor curl reports.

# %%
print(
    "2D linear fields, all with div = 0 — the same divergence, entirely different dynamics:"
)
cases = [
    (np.array([[0.0, -1.0], [1.0, 0.0]]), "centre (pure rotation)"),
    (np.array([[0.0, 1.0], [1.0, 0.0]]), "saddle (pure strain)"),
    (np.array([[0.0, -2.0], [0.5, 0.0]]), "centre, elliptic orbits"),
    (np.array([[1.0, -1.0], [1.0, -1.0]]), "degenerate shear"),
]
for M, name in cases:
    tau, Delta = np.trace(M), np.linalg.det(M)
    ev = np.linalg.eigvals(M)
    print(
        f"  {name:26s} div = {tau:+.1f}  curl = {M[1, 0] - M[0, 1]:+.2f}  det = {Delta:+.2f}"
        f"  eigenvalues = {np.round(ev, 3)}"
    )
print(
    "\ndiv fixes only Σλ; the rest of the spectrum lives in the parts div and curl discard."
)

# %% [markdown]
# ## 9. Coda: Jacobians of learned flows
#
# The same decomposition is the working vocabulary for the Jacobian of a learned map. If you work on latent-space geometry, that is worth knowing.
#
# * Continuous normalizing flows. For $\dot z = F_\theta(z)$, the instantaneous change-of-variables
#   formula is $\frac{d}{dt}\log p(z(t)) = -\operatorname{div}F_\theta(z(t))$. That is §4, Liouville
#   run backwards. This identity is what makes neural ODEs tractable. You need only the *trace* of
#   the Jacobian, one of the three summands. You can estimate that trace with a single matrix-vector
#   product. Hutchinson's estimator gives $\operatorname{tr}J = \mathbb{E}_v[v^{\mathsf T}Jv]$.
# * The other two summands are usually what interpretability work is after. The trace-free symmetric
#   part $S_0$ is the local uneven stretching. Its spectrum is the local condition number. You see
#   that spectrum as the singular values of the Jacobian, and it controls how a metric is distorted
#   between latent and data space. The antisymmetric part $A$ is the local frame rotation. It moves
#   features without changing any density or any length.
# * A residual block $x \mapsto x + \varepsilon f(x)$ has Jacobian $I + \varepsilon Df$, which is
#   exactly the $t\to 0$ flow of §5. Dilation controls the log-volume, strain controls conditioning,
#   and spin controls the frame twist.
#
# The next cell tests the change-of-variables identity against the flow Jacobian that we already
# computed.

# %%
# log p_T(φ_T(x)) = log p_0(x) − ∫₀ᵀ div F dt   ⇔   p_T(φ_T(x)) · det Dφ_T = p_0(x)
Sigma = np.array([[0.6, 0.15], [0.15, 0.4]])
Sinv = np.linalg.inv(Sigma)
logp0 = lambda z: -0.5 * z @ Sinv @ z - 0.5 * np.log(np.linalg.det(2 * np.pi * Sigma))

rng = np.random.default_rng(0)
zs = rng.multivariate_normal(np.zeros(2), Sigma, size=6)
print("instantaneous change of variables  d/dt log p = −div F,  T = 1.5")
errs = []
for z0 in zs:
    _, Ph, ig = flow_with_jacobian(Fcomp, z0, 1.5, n=1500)
    lhs = logp0(z0) - ig[-1]  # transported log-density at φ_T(z0)
    rhs = logp0(z0) - np.log(np.linalg.det(Ph[-1]))  # via the flow Jacobian
    errs.append(abs(lhs - rhs))
    print(
        f"  z0 = {np.round(z0, 3)}   log p_T = {lhs:+.6f}  (via det Dφ_T: {rhs:+.6f})"
    )
print("\n−∫div F dt == −log det Dφ_T :", np.allclose(errs, 0, atol=2e-3))

# Hutchinson: the trace — i.e. the divergence — from matrix-vector products alone
J = jacobian(F3, p3)
rng = np.random.default_rng(1)
for m in [100, 10_000, 1_000_000]:
    v = rng.choice([-1.0, 1.0], size=(m, 3))  # Rademacher probes
    est = np.mean(np.einsum("ij,jk,ik->i", v, J, v))
    print(
        f"  Hutchinson tr J with m = {m:9,d} probes: {est:+.5f}   (exact {np.trace(J):+.5f})"
    )

# %% [markdown]
# ## 10. Advanced note: why these three pieces, and why *only* div and curl
#
# *Everything above needs only a first course in linear algebra. This closing section names the
# structure in the language of group representations. It then proves something the earlier sections
# asserted without proof. Divergence and curl are not two natural operators among several. Up to
# scale, they are the only ones.*
#
# ### The names
#
# Write $\mathfrak{gl}(n)$ for the vector space of all real $n\times n$ matrices (the Lie algebra of
# the invertible group $GL(n)$). The rotation group $SO(n)$ acts on it by conjugation,
# $J\mapsto RJR^{\mathsf T}$. The splitting of §1 is then
#
# $$\mathfrak{gl}(n)\;=\;\underbrace{\mathbb{R}\,I}_{\dim 1}\;\oplus\;
#   \underbrace{\operatorname{Sym}_0(n)}_{\dim\frac{n(n+1)}{2}-1}\;\oplus\;
#   \underbrace{\mathfrak{so}(n)}_{\dim\frac{n(n-1)}{2}},$$
#
# Every rotation carries each summand to itself, and no summand holds a smaller subspace with that
# property. A summand like that is called an irreducible representation of $SO(n)$. This is the
# precise sense in which the three-way split is canonical rather than a convenient choice. It is the
# *finest* split compatible with rotational symmetry. So any rotationally sensible way of taking
# $DF$ apart has to be built from these three blocks and no others.
#
# In $\mathbb{R}^3$ the summands have dimensions $1,5,3$. These are the familiar spin
# $0\oplus2\oplus1$ of a rank-2 Cartesian tensor, written
# $\mathbf 3\otimes\mathbf 3 = \mathbf 1\oplus\mathbf 5\oplus\mathbf 3$. The antisymmetric summand
# $\mathfrak{so}(n)$ is the same thing as $\Lambda^2(\mathbb{R}^n)$, the 2-forms of §6. That is why
# the exterior derivative $dF^\flat$ and the spin part of $DF$ are one object. It is also why "curl
# is a vector" needs $\dim\mathfrak{so}(3)=3$.
#
# ### The uniqueness statement
#
# Complete reducibility plus Schur's lemma turn the decomposition into a counting theorem. Take the
# space of $SO(n)$-equivariant linear maps from $\mathfrak{gl}(n)$ into a given irreducible
# representation $W$. Its dimension equals the multiplicity of $W$ in $\mathfrak{gl}(n)$. The
# multiplicity is how many copies of $W$ the splitting contains. So:
#
# * Scalars. When $n\ge3$, the trivial representation appears in $\mathfrak{gl}(n)$ with
#   multiplicity 1, on the $\mathbb{R}I$ line alone. So up to a constant, $\operatorname{tr}$ is the
#   *only* rotation-invariant linear functional of $DF$. Divergence is the one first-order
#   rotationally invariant scalar you can build from a vector field.
# * Vectors. The defining representation $\mathbb{R}^3$ appears in $\mathfrak{gl}(3)$ with
#   multiplicity 1, in $\mathfrak{so}(3)$ alone. So curl is the one first-order equivariant vector,
#   up to scale. The factor of 2 in $\operatorname{curl}=2\,\mathrm{vee}(A)$ is exactly that "up to
#   scale" freedom. §5 shows why $\tfrac12$ is the physically meaningful choice.
# * $n=2$ is the exception. $SO(2)$ is abelian and fixes $\mathfrak{so}(2)$ pointwise, so the trivial
#   representation appears with multiplicity 2. There are two invariant scalars in the plane,
#   divergence *and* the scalar curl. They are $SO(2)$-invariant but not $O(2)$-invariant, because a
#   reflection flips the sign of the scalar curl. That sign flip is what "pseudoscalar" means.
#
# We can measure all three multiplicities. Average the conjugation action over the group,
# $P(J)=\big\langle RJR^{\mathsf T}\big\rangle_{R\in SO(n)}$. That average is a projection onto the
# invariant subspace, so the rank of $P$ is the multiplicity of the trivial representation. We build
# $P$ by Monte-Carlo averaging over random rotations and read off its rank.


# %%
def random_rotation(rng, n):
    """A Haar-uniform element of SO(n), via a QR decomposition of a Gaussian matrix."""
    Q, R = np.linalg.qr(rng.normal(size=(n, n)))
    Q = Q * np.sign(np.diag(R))  # fix the QR sign ambiguity → Haar measure on O(n)
    if np.linalg.det(Q) < 0:  # then restrict to SO(n)
        Q[:, 0] *= -1
    return Q


def conjugation_matrices(rng, n, m):
    """m samples of the linear map J ↦ R J Rᵀ, each as an n²×n² matrix."""
    Rs = np.array([random_rotation(rng, n) for _ in range(m)])
    # (R J Rᵀ)_{ik} = R_{ia} J_{ab} R_{kb}   ⇒   operator[(i,k), (a,b)] = R_{ia} R_{kb}
    return np.einsum("mia,mkb->mikab", Rs, Rs).reshape(m, n * n, n * n), Rs


rng = np.random.default_rng(0)
print(
    "multiplicity of the trivial representation in gl(n)  =  rank of the averaging operator P"
)
print("(= how many independent rotation-invariant scalars can be built from DF)\n")
for n in (2, 3, 4):
    ops, _ = conjugation_matrices(rng, n, 40_000)
    P = ops.mean(axis=0)
    sv = np.linalg.svd(P, compute_uv=False)
    rank = int(np.sum(sv > 0.1))  # Monte-Carlo noise floor is ~1/√m ≈ 0.005
    print(
        f"  n = {n}:  rank P = {rank}   singular values {np.round(sv[:4], 4)} …"
        f"   {'div and the scalar curl' if rank == 2 else 'div alone'}"
    )

# for n = 3 the image really is the multiples of the identity
ops, _ = conjugation_matrices(np.random.default_rng(1), 3, 40_000)
P3 = ops.mean(axis=0)
U, sv, _ = np.linalg.svd(P3)
image = U[:, 0].reshape(3, 3)
image = image / image[0, 0]
print("\nfor n = 3 the one invariant direction, normalized:\n", np.round(image, 4))
print(
    "  ⇒ the only rotation-invariant linear functional of DF is J ↦ c·tr J:  divergence is unique."
)

# %% [markdown]
# Now the vector statement. A first-order equivariant vector built from $DF$ is a linear map
# $L:\mathfrak{gl}(3)\to\mathbb{R}^3$ with $L(RJR^{\mathsf T}) = R\,L(J)$ for every rotation. That
# is a linear condition on the 27 entries of $L$, and the dimension of its solution space is the
# multiplicity we want. We solve it numerically. Then we make sure that the answer is
# one-dimensional, spanned by $\mathrm{vee}\circ\operatorname{skew}$.

# %%
n = 3
rng = np.random.default_rng(2)
ops, Rs = conjugation_matrices(rng, n, 60)

# unknowns: the 3×9 matrix L.  Constraint for each R:  L·P_R − R·L = 0   (3×9 = 27 equations)
rows = []
basis = np.eye(3 * 9).reshape(3 * 9, 3, 9)
for P_R, R in zip(ops, Rs):
    for Lb in basis:
        rows.append((Lb @ P_R - R @ Lb).reshape(-1))
Aeq = np.array(rows).reshape(len(ops), 27, 27).transpose(0, 2, 1).reshape(-1, 27)

sv = np.linalg.svd(Aeq, compute_uv=False)
nullity = int(np.sum(sv < 1e-8 * sv[0]))
print(f"equivariant linear maps gl(3) → ℝ³:  solution space has dimension {nullity}")

Lsol = np.linalg.svd(Aeq)[2][-1].reshape(3, 9)
Lcurl = np.array(
    [vee(skew(np.eye(9)[k].reshape(3, 3))) for k in range(9)]
).T  # vee∘skew as a 3×9
scale = float(Lsol.ravel() @ Lcurl.ravel()) / float(
    Lcurl.ravel() @ Lcurl.ravel()
)  # least squares
print("  the recovered map, rescaled:\n", np.round(Lsol / scale, 6))
print("  vee∘skew itself:\n", np.round(Lcurl, 6))
print(
    "the solution is proportional to vee∘skew :",
    np.allclose(Lsol, scale * Lcurl, atol=1e-8),
)
print(
    "  ⇒ up to a constant, curl is the ONLY first-order equivariant vector built from DF."
)

# and the three summands are each carried to themselves by rotations (that is what "invariant" means)
J = jacobian(F3, np.array([0.4, -0.7, 1.1]))
R = random_rotation(np.random.default_rng(3), 3)
print("\nrotating the frame maps each summand into itself:")
print(
    "   iso (R J Rᵀ) == R iso(J) Rᵀ :", np.allclose(iso(R @ J @ R.T), R @ iso(J) @ R.T)
)
print(
    "   dev (R J Rᵀ) == R dev(J) Rᵀ :", np.allclose(dev(R @ J @ R.T), R @ dev(J) @ R.T)
)
print(
    "   skew(R J Rᵀ) == R skew(J) Rᵀ:",
    np.allclose(skew(R @ J @ R.T), R @ skew(J) @ R.T),
)

# %% [markdown]
# So the picture that the notebook opened with is not one convenient way of slicing $DF$ among
# many. It is the only rotationally coherent way. Divergence and curl give every scalar and vector
# that it can produce. Everything else about $DF$ lives in the 5-dimensional strain block. By the
# same counting argument, that block does not reduce to a scalar or a vector at all. That is the structural reason §8's
# "invisible" fields are invisible: there is no operator of div-or-curl type left to see them with.
#
# For further reading:
#
# * H. Weyl, *The Classical Groups*, Princeton, 1939. It covers the decomposition of tensor
#   representations of the orthogonal group.
# * W. Fulton and J. Harris, *Representation Theory: A First Course*, Springer, 1991. See §§1–3 for
#   Schur's lemma and multiplicity counting, and Ch. 19 for $\mathfrak{so}(n)$.
# * J. D. Jackson, *Classical Electrodynamics*, 3rd ed., Wiley, 1998, §4.1. It gives the physics
#   dictionary between $\mathbf 3\otimes\mathbf 3 = \mathbf
#   1\oplus\mathbf 5\oplus\mathbf 3$ and multipole moments.

# %% [markdown]
# ## Summary
#
# | question | answer | where it lives in $DF$ |
# |---|---|---|
# | What is $\operatorname{grad}f$? | the vector representing $Df$ under an inner product | not a part of $DF$. It *builds* fields with $A=0$ |
# | What is $\operatorname{div}F$? | $\operatorname{tr}DF$ | the isotropic part $\tfrac{\operatorname{tr}J}{n}I$ |
# | What is $\operatorname{curl}F$? | $2\,\mathrm{vee}(\operatorname{skew}DF)$, that is, $dF^\flat$ | the antisymmetric part $A$ |
# | What do they miss? | the rate of strain $S_0$ | the trace-free symmetric part, 5 of 9 components in $\mathbb{R}^3$ |
# | Why is $\operatorname{div}$ a trace? | $\left.\tfrac{d}{dt}\right\rvert_0\det D\varphi_t=\operatorname{tr}DF$ | volume rate (Liouville) |
# | Why the $\tfrac12$ in curl? | $A$ *is* the angular velocity, and curl is $2A$ | mean spin of material line elements |
# | What structure does each need? | $\operatorname{grad}$, $\operatorname{curl}$: an inner product ($+$ an orientation for a vector curl). $\operatorname{div}$: only a volume | the trace survives any change of frame, but the transpose does not |
# | Why is curl a vector only in 3D? | antisymmetric $n\times n$ matrices number $\binom{n}{2}$, and $\binom{n}{2}=n$ only at $n=3$ | the hat/vee bijection |
# | Why is $\operatorname{curl}\operatorname{grad}=0$? | $D(\nabla f)=\operatorname{Hess}f$ is symmetric | a gradient field has no antisymmetric part |
# | Why is $\Delta=\operatorname{div}\operatorname{grad}$? | $\operatorname{tr}\operatorname{Hess}f$ | the same trace, one step further along |
# | What is the invariant statement? | $df$, $dF^\flat=2A$, and $d\,\iota_F\mu=(\operatorname{div}F)\mu$ | one operator $d$, three degrees |
#
# The whole notebook in four sentences. $DF(p)$ is a square matrix acting on the tangent space.
# Every square matrix splits into dilation plus strain plus spin. Divergence reads the first part
# and curl reads the third. Gradient is the operator that manufactures the fields whose third part
# is zero.
#
# That is a full account of $DF$ only when the strain vanishes. It is a full account of $F$ only
# once you add global, topological information. And §10 shows there is no fourth operator waiting to
# be found.
#
# ## References
#
# ### The forms picture
#
# - M. Spivak, *Calculus on Manifolds*, Benjamin, 1965. Chapter 4 covers fields, forms, the Poincaré
#   lemma and Stokes' theorem for chains. Chapter 5 covers integration on manifolds, and its final
#   section derives Green's, Gauss's and Stokes's classical theorems as one theorem. Spivak's preface
#   states that div, grad and curl are dimension-3 disguises of $d$.
# - H. Flanders, *Differential Forms with Applications to the Physical Sciences*, Academic Press, 1963
#   The same programme, aimed at physicists. §2.6–2.8 do the $\mathbb{R}^3$ dictionary carefully.
# - V. I. Arnold, *Mathematical Methods of Classical Mechanics*, 2nd ed., Springer, 1989. Ch. 7
#   covers forms and §16 covers Liouville's theorem. It has the cleanest statement of
#   $\mathcal{L}_F\mu=(\operatorname{div}F)\mu$.
# - T. Frankel, *The Geometry of Physics*, 3rd ed., CUP, 2011. See §2.9 and §4.3 for what needs a
#   metric and what does not.
# - T. Needham, *Visual Differential Geometry and Forms*, Princeton, 2021. The picture-first
#   treatment of $d$ and of curl as a 2-form.
#
# ### The originals
#
# - J. C. Maxwell, "On the mathematical classification of physical quantities", *Proc. London Math.
#   Soc.* **s1-3** (1871), 224–233. This is where the names *curl*, *convergence* and *slope* were
#   coined, and where the vector versus pseudo-vector distinction is first argued.
# - G. G. Stokes, "On the theories of the internal friction of fluids in motion…", *Trans. Camb. Phil.
#   Soc.* **8** (1845), 287–319. §1 splits the relative motion near a point into dilation, strain
#   and rigid rotation. That is the Cauchy–Stokes decomposition of §5.
# - H. Helmholtz, "Über Integrale der hydrodynamischen Gleichungen, welche den Wirbelbewegungen
#   entsprechen", *J. reine angew. Math.* **55** (1858), 25–55. English translation by P. G. Tait,
#   *Phil. Mag.* **33** (1867), 485–512. This gives the decomposition and the vortex theorems.
# - J. Liouville, "Sur la théorie de la variation des constantes arbitraires", *J. Math. Pures Appl.*
#   **3** (1838), 342–349. This gives the formula of §4.
# - G. K. Batchelor, *An Introduction to Fluid Dynamics*, CUP, 1967. See §2.3, "Analysis of the
#   relative motion near a point". It is the modern textbook form of Stokes 1845, with the
#   paddle-wheel reading.
#
# ### The coda
#
# - R. T. Q. Chen, Y. Rubanova, J. Bettencourt, D. Duvenaud, "Neural Ordinary Differential Equations",
#   *NeurIPS* 2018. This gives the instantaneous change-of-variables formula
#   $\frac{d\log p}{dt}=-\operatorname{tr}\frac{\partial f}{\partial z}$.
# - W. Grathwohl, R. T. Q. Chen, J. Bettencourt, I. Sutskever, D. Duvenaud, "FFJORD: Free-form
#   Continuous Dynamics for Scalable Reversible Generative Models", *ICLR* 2019. This applies
#   Hutchinson's estimator to that trace.
# - M. F. Hutchinson, "A stochastic estimator of the trace of the influence matrix for Laplacian
#   smoothing splines", *Comm. Statist. Simulation Comput.* **18** (1989), 1059–1076.
#
# ### In this repository
#
# - `GeometricLinearAlgebra/04_Volume_Determinant_Trace.py` covers the linear case,
#   $\operatorname{tr}T=\frac{d}{dt}\big\rvert_0\det(I+tT)$ and $\det e^{tT}=e^{t\operatorname{tr}T}$.
# - `LieGroups/VectorField_View_Lie_Theory.py` covers flows, the Jacobi–Lie bracket, and $\exp$ as a
#   flow.
# - `LieGroups/SO3_Lie_Theory.py` covers the hat map from $\mathbb{R}^3$ to antisymmetric matrices,
#   used here to turn $A$ into $\tfrac12\operatorname{curl}F$.


# %% [markdown]
# ## Appendix: Clairaut's theorem
#
# §2 used one fact without proof. The Hessian of a smooth function is symmetric. As a result, a
# gradient field has no antisymmetric part, and $\operatorname{curl}\nabla f = 0$. The fact is
# Clairaut's theorem, also called Schwarz's theorem. In §6 the same fact appears as $d^2 = 0$.
#
# ### The statement
#
# Let $f$ be a real function on an open set $U \subset \mathbb{R}^n$, and let $p \in U$. Write
# $\partial_y\partial_x f$ for $\partial_y(\partial_x f)$, the derivative in $x$ first and then in
# $y$. Suppose that $\partial_x f$, $\partial_y f$, $\partial_y\partial_x f$ and
# $\partial_x\partial_y f$ exist on $U$. Suppose also that the two mixed partials are continuous at
# $p$. Then
#
# $$\partial_y\partial_x f(p) \;=\; \partial_x\partial_y f(p).$$
#
# The other coordinates stay fixed through the whole argument, so it is enough to prove the
# theorem for $n = 2$. A function of class $C^2$ (all second partials continuous) satisfies the
# hypothesis at every point. Spivak states the theorem as Theorem 2-5 of *Calculus on Manifolds*.
# His notation $D_{i,j}f$ means $D_j(D_i f)$, so the order of the indices is the reverse of the
# order of the operators.
#
# ### A proof with the mean value theorem
#
# Let $p = (a, b)$, and take small numbers $h \neq 0$ and $k \neq 0$. The proof studies one number,
# the second difference over the rectangle with corners $p$ and $(a+h, b+k)$:
#
# $$\Delta(h,k) \;=\; f(a+h,\,b+k) \;-\; f(a+h,\,b) \;-\; f(a,\,b+k) \;+\; f(a,\,b).$$
#
# The idea is to compute $\Delta$ in two orders. Each order gives one of the mixed partials.
#
# Step 1, $x$ first. Let $g(x) = f(x, b+k) - f(x, b)$. Then $\Delta = g(a+h) - g(a)$. The mean
# value theorem gives a number $\theta_1$ between $0$ and $1$ with
#
# $$\Delta \;=\; h\,g'(a+\theta_1 h) \;=\; h\,\big[\partial_x f(a+\theta_1 h,\, b+k) - \partial_x f(a+\theta_1 h,\, b)\big].$$
#
# The bracket is a difference of the function $y \mapsto \partial_x f(a+\theta_1 h, y)$. Apply the
# mean value theorem to it in $y$. This gives a number $\theta_2$ between $0$ and $1$ with
#
# $$\Delta \;=\; hk\;\partial_y\partial_x f(a+\theta_1 h,\; b+\theta_2 k).$$
#
# Step 2, $y$ first. Let $u(y) = f(a+h, y) - f(a, y)$. Then $\Delta = u(b+k) - u(b)$ is the same
# number, grouped the other way. The same two steps, in the other order, give
#
# $$\Delta \;=\; hk\;\partial_x\partial_y f(a+\theta_4 h,\; b+\theta_3 k).$$
#
# Step 3. Divide both results by $hk$:
#
# $$\partial_y\partial_x f(a+\theta_1 h,\; b+\theta_2 k) \;=\; \frac{\Delta(h,k)}{hk} \;=\; \partial_x\partial_y f(a+\theta_4 h,\; b+\theta_3 k).$$
#
# Both points lie in the rectangle. Let $h$ and $k$ go to $0$. Both points then go to $p$. The two
# mixed partials are continuous at $p$, so the left side goes to $\partial_y\partial_x f(p)$ and
# the right side goes to $\partial_x\partial_y f(p)$. The middle is one number for every $h$ and
# $k$, so the two limits are equal. $\blacksquare$
#
# The symmetry is in $\Delta$ itself. The second difference does not know which order you
# differentiate in. Continuity is the step that carries this symmetry from the rectangle to the
# point.
#
# ### Spivak's proof with Fubini's theorem
#
# Spivak gives the proof as Problem 3-28. Let $R = [a, a+h] \times [b, b+k]$. Integrate
# $\partial_y\partial_x f$ over $R$ as an iterated integral. The fundamental theorem of calculus,
# applied once in each variable, gives $\Delta(h,k)$. The other mixed partial gives
# $\Delta(h,k)$ in the same way. So
#
# $$\int_R \big(\partial_y\partial_x f - \partial_x\partial_y f\big) \;=\; 0 \qquad \text{for every rectangle } R .$$
#
# Suppose that the difference is positive at $p$. By continuity, it is positive on a small
# rectangle around $p$. Its integral over that rectangle is then positive. That is a
# contradiction. A negative difference fails the same way. So the difference at $p$ is $0$.
#
# ### Why the hypothesis is necessary
#
# Without continuity, the theorem is false. Spivak's Problem 2-24 gives the standard example:
#
# $$f(x,y) \;=\; \frac{xy\,(x^2-y^2)}{x^2+y^2}, \qquad f(0,0) = 0 .$$
#
# Both mixed partials exist everywhere, but $\partial_y\partial_x f(0,0) = -1$ and
# $\partial_x\partial_y f(0,0) = +1$. The proof fails at Step 3. At the origin
# $\Delta(h,k)/(hk) = (h^2-k^2)/(h^2+k^2)$. That quotient depends on the direction in which
# $(h,k)$ goes to $0$, so it has no limit. The next cell computes both mixed partials from the
# definition, and shows that the quotient has no limit.

# %%
# Clairaut fails without continuity: Spivak's Problem 2-24.
x, y = sp.symbols("x y", real=True)
h, k = sp.symbols("h k", real=True, nonzero=True)
f_bad = x * y * (x**2 - y**2) / (x**2 + y**2)  # with f(0, 0) = 0, so f = 0 on both axes

# first partials on the axes, from the limit definition
fx_on_y_axis = sp.limit(f_bad.subs({x: h, y: k}) / h, h, 0).subs(k, y)  # ∂ₓf(0, y)
fy_on_x_axis = sp.limit(f_bad.subs({x: h, y: k}) / k, k, 0).subs(h, x)  # ∂_yf(x, 0)
print("∂ₓf(0, y) =", fx_on_y_axis, "    ∂_yf(x, 0) =", fy_on_x_axis)

# the mixed partials at the origin: differentiate those lines once more
d_yx = sp.diff(fx_on_y_axis, y)  # ∂_y(∂ₓf)(0, 0)
d_xy = sp.diff(fy_on_x_axis, x)  # ∂ₓ(∂_yf)(0, 0)
print("∂_y∂ₓf(0,0) =", d_yx, "    ∂ₓ∂_yf(0,0) =", d_xy, "    -> not equal")
assert d_yx == -1 and d_xy == 1

# the mixed partial away from the origin is not continuous there
mixed = sp.factor(sp.diff(f_bad, x, y))
print("\n∂ₓ∂_yf away from the origin =", mixed)
print(
    "  on the x-axis:",
    sp.simplify(mixed.subs(y, 0)),
    "   on the y-axis:",
    sp.simplify(mixed.subs(x, 0)),
    "   -> no limit at (0, 0)",
)
assert sp.simplify(mixed.subs(y, 0)) == 1 and sp.simplify(mixed.subs(x, 0)) == -1

# where the proof breaks: Δ(h,k) = f(h,k) at the origin, and Δ/(hk) depends on the direction
quot = sp.simplify(f_bad.subs({x: h, y: k}) / (h * k))
print("\nΔ(h,k)/(hk) at the origin =", quot)
for s_ in [0.01, 0.5, 1.0, 2.0, 100.0]:
    hh = 1e-6
    print(
        f"  along k = {s_:6.2f}·h, h = {hh:.0e}:  Δ/(hk) = {float(quot.subs({h: hh, k: s_ * hh})):+.4f}"
    )
