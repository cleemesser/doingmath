// Lebesgue integration summary. Same content as Lebesgue-Integration-summary.tex,
// written in Typst for comparison.
#set document(title: "Lebesgue Integration")
#set page(paper: "a4", margin: 2cm, numbering: "1")
#set text(size: 10pt)
#set par(justify: true)
#set heading(numbering: "1.")
#show link: set text(fill: blue.darken(50%))
#show ref: set text(fill: blue.darken(50%))

#let one = $bold(1)$

#align(center)[
  #text(17pt)[Lebesgue Integration] \
  #v(2pt)
  #text(12pt)[A Summary, Compared with the Riemann Integral] \
  #v(6pt)
  Companion to `Spivak-Calculus-4thEd-summary.tex` (Ch. 13, Integrals)
]

#outline()

= The main idea

The Riemann integral cuts the _domain_ into small intervals. The Lebesgue integral cuts
the _range_ into small intervals. For each piece of the range, it measures the set of
points where $f$ takes values in that piece.

$
  underbrace(sum_k f(t_k) (x_k - x_(k-1)), "Riemann: cut the" x"-axis")
  #h(3em)
  underbrace(sum_k y_k thin m({x : y_k <= f(x) < y_(k+1)}), "Lebesgue: cut the" y"-axis")
$

Lebesgue compared this to counting money. You can add the coins in the order that you
take them from your pocket. Or you can sort the coins by value, and then multiply each
value by the number of coins.

The set ${x : y_k <= f(x) < y_(k+1)}$ is usually not an interval. For a discontinuous
$f$, it can be a scattered set. So the method needs a size for sets that are not
intervals. _Measure theory_ gives that size.

= The Riemann integral and its limits

Spivak (Ch. 13) defines the integral with lower and upper sums over a partition $P$ of
$[a, b]$:

$
  L(f, P) = sum_k m_k (x_k - x_(k-1)), quad
  U(f, P) = sum_k M_k (x_k - x_(k-1)),
$

where $m_k$ and $M_k$ are the infimum and supremum of $f$ on $[x_(k-1), x_k]$. The
function $f$ is integrable when $sup_P L(f, P) = inf_P U(f, P)$.

This definition works well for continuous functions. It has these limits:

+ It applies only to _bounded_ functions on _bounded_ intervals. Other cases need
  improper integrals, which are limits of Riemann integrals.
+ A bounded $f$ on $[a, b]$ is Riemann integrable if and only if its set of
  discontinuities has measure zero. This is the _Lebesgue criterion_. The Dirichlet
  function $one_QQ$ is discontinuous everywhere, so it is not Riemann integrable.
+ Limits can leave the class. List the rationals in $[0, 1]$ as $r_1, r_2, dots$. Let
  $f_n = 1$ on ${r_1, dots, r_n}$ and $0$ elsewhere. Each $f_n$ is Riemann integrable
  with integral $0$. But $f_n -> one_QQ$, which is not Riemann integrable.
+ The space of Riemann integrable functions is not _complete_ (every Cauchy sequence has
  a limit in the space). Analysis needs complete spaces.
+ The Fundamental Theorem has a gap. Volterra's function $F$ is differentiable
  everywhere and $F'$ is bounded, but $F'$ is not Riemann integrable. So
  $integral_a^b F' = F(b) - F(a)$ has no meaning in the Riemann sense.

= Measure

*Outer measure.* Cover a set $A subset.eq RR$ with countably many open intervals $I_k$,
and add their lengths $ell(I_k)$. The outer measure is the smallest total that you can
get:

$
  m^*(A) = inf { sum_(k=1)^infinity ell(I_k) : A subset.eq union.big_(k=1)^infinity I_k }.
$

*Measurable sets.* A set $A$ is _measurable_ if it splits every set $B$ additively (the
Carathéodory condition):

$
  m^*(B) = m^*(B inter A) + m^*(B without A) quad "for all" B subset.eq RR.
$

On measurable sets, $m = m^*$ is the _Lebesgue measure_. The measurable sets form a
_$sigma$-algebra_ (a collection closed under complements and countable unions).
Lebesgue measure has these properties:

- $m([a, b]) = b - a$, so it extends length.
- $m(A + c) = m(A)$, so it does not change under translation.
- $m(union.big_k A_k) = sum_k m(A_k)$ for disjoint $A_k$. This is _countable
  additivity_, and it is the property that Riemann's theory lacks.

*Measure zero.* A set $N$ has measure zero if $m(N) = 0$. Every countable set has
measure zero, for example $QQ$. Some uncountable sets also have measure zero, for
example the Cantor set. A statement holds _almost everywhere_ (a.e.) if it is true
except on a set of measure zero.

*Measurable functions.* A function $f$ is _measurable_ if the set ${x : f(x) > t}$ is
measurable for every $t in RR$. Sums, products, and pointwise limits of measurable
functions are measurable.

*Non-measurable sets.* They exist if you accept the axiom of choice (Vitali's
construction). But you cannot write one down explicitly. Every function that you meet
in practice is measurable.

= Building the integral in three steps

+ *Simple functions.* A simple function takes finitely many values:
  $phi = sum_(k=1)^n a_k one_(E_k)$, with measurable sets $E_k$. Its integral is
  $ integral phi dif m = sum_(k=1)^n a_k thin m(E_k). $
+ *Non-negative functions.* For measurable $f >= 0$, approximate $f$ from below by
  simple functions:
  $ integral f dif m = sup { integral phi dif m : 0 <= phi <= f, thin phi "simple" }. $
  The value can be $+infinity$.
+ *General functions.* Write $f = f^+ - f^-$ with $f^+ = max(f, 0)$ and
  $f^- = max(-f, 0)$. The function $f$ is _integrable_ if
  $integral abs(f) dif m < infinity$. Then
  $ integral f dif m = integral f^+ dif m - integral f^- dif m. $

*The layer-cake formula.* For $f >= 0$, the integral is a Riemann integral of the
measures of the level sets. This is the "cut the range" idea in one line:

$
  integral f dif m = integral_0^infinity m({x : f(x) > t}) dif t.
$

*Integrable means absolutely integrable.* A Lebesgue integral exists only if
$integral abs(f) < infinity$. So there is no Lebesgue version of a conditionally
convergent integral. For example, the improper Riemann integral
$integral_0^infinity (sin x)/x dif x = pi/2$ exists, but
$integral_0^infinity abs((sin x)/x) dif x = infinity$. So $(sin x)/x$ is not Lebesgue
integrable on $(0, infinity)$.

= Riemann and Lebesgue side by side

#table(
  columns: (22%, 1fr, 1fr),
  stroke: none,
  inset: (x: 4pt, y: 3pt),
  table.hline(stroke: 0.8pt),
  table.header([], [*Riemann*], [*Lebesgue*]),
  table.hline(stroke: 0.5pt),
  [What is cut into pieces], [the domain $[a, b]$], [the range of $f$],
  [Size of a piece], [length of an interval], [measure of a measurable set],
  [Domain], [a bounded interval (improper integral otherwise)],
    [any measure space, for example $RR^n$ or a probability space],
  [Which $f$], [bounded, with discontinuities on a set of measure zero],
    [measurable, with $integral abs(f) < infinity$],
  [$one_QQ$ on $[0, 1]$], [not integrable], [integral $= 0$, because $m(QQ) = 0$],
  [$(sin x)/x$ on $(0, infinity)$], [improper integral $= pi/2$], [not integrable],
  [Change $f$ on a set of measure zero], [can destroy integrability],
    [does not change the integral],
  [Limit of integrals], [needs uniform convergence],
    [monotone and dominated convergence theorems (@sec:conv)],
  [Space of integrable functions], [not complete], [$L^1$ is complete (Riesz–Fischer)],
  [Fundamental Theorem], [needs $F'$ Riemann integrable],
    [works for every absolutely continuous $F$],
  [Multiple integrals], [Fubini for continuous $f$ on rectangles],
    [Fubini–Tonelli for product measures],
  [Computing a value], [Riemann sums, quadrature],
    [the same value, when both integrals exist],
  table.hline(stroke: 0.8pt),
)

= Convergence theorems <sec:conv>

These theorems are the main reason to use the Lebesgue integral. Each one tells you when
you can move a limit through an integral.

/ Monotone convergence (MCT): If $0 <= f_1 <= f_2 <= dots.c$ and $f_n -> f$ a.e., then
  $ integral f_n dif m -> integral f dif m. $
/ Fatou's lemma: If $f_n >= 0$, then
  $ integral liminf_(n -> infinity) f_n dif m <= liminf_(n -> infinity) integral f_n dif m. $
/ Dominated convergence (DCT): If $f_n -> f$ a.e. and $abs(f_n) <= g$ for one integrable
  function $g$, then
  $ integral f_n dif m -> integral f dif m. $

*Why the hypotheses are necessary.* Mass can escape in two ways:

- Up a spike. Let $f_n = n thin one_((0, 1\/n))$. Then $f_n -> 0$ at every point, but
  $integral f_n = 1$ for all $n$. No integrable $g$ dominates all $f_n$.
- Out to infinity. Let $f_n = one_([n, n+1])$. Then $f_n -> 0$ at every point, but
  $integral f_n = 1$ for all $n$.

In both examples, Fatou's inequality is strict: $0 < 1$.

*Two consequences that you use often.*

- Term-by-term integration. If $sum_n integral abs(f_n) < infinity$, then
  $integral sum_n f_n = sum_n integral f_n$.
- Differentiation under the integral sign. If
  $abs(partial_theta f(theta, x)) <= g(x)$ with $g$ integrable, then
  $dif/(dif theta) integral f(theta, x) dif x = integral partial_theta f(theta, x) dif x$.

= The Fundamental Theorem, Lebesgue version

/ Differentiating an integral: If $f$ is integrable on $[a, b]$ and
  $F(x) = integral_a^x f dif m$, then $F'(x) = f(x)$ for almost every $x$. This is the
  _Lebesgue differentiation theorem_. The function $f$ does not need to be continuous.
/ Integrating a derivative: The equation $F(b) - F(a) = integral_a^b F' dif m$ holds if
  and only if $F$ is _absolutely continuous_. Absolutely continuous means that $F$ maps
  sets of small total length to sets of small total length.
/ A function that fails: The Cantor function $c$ is continuous and increasing on
  $[0, 1]$, and $c' = 0$ almost everywhere. But
  $c(1) - c(0) = 1 != 0 = integral_0^1 c'$. So $c$ is not absolutely continuous.
/ Volterra's function, again: If $F$ is differentiable everywhere and $F'$ is bounded,
  then $F'$ is Lebesgue integrable and $integral_a^b F' = F(b) - F(a)$. The Riemann
  theory cannot state this result.

= Where the Lebesgue integral is useful

/ Function spaces: The space $L^p = {f : integral abs(f)^p < infinity}$ with the norm
  $norm(f)_p = (integral abs(f)^p)^(1\/p)$ is complete. Two functions that are equal
  a.e. are the same element of $L^p$. The space $L^2$ is a Hilbert space (a complete
  space with an inner product). Existence proofs often build a Cauchy sequence and need
  its limit to stay in the space.
/ Fourier analysis: Fourier series converge in $L^2$ for every $f in L^2$. The
  Plancherel theorem states $norm(hat(f))_2 = norm(f)_2$. Carleson's theorem gives
  convergence a.e. for $f in L^2$.
/ Probability: A probability space $(Omega, cal(F), P)$ is a measure space with
  $P(Omega) = 1$. An expectation is a Lebesgue integral:
  $E[X] = integral_Omega X dif P$. One formula covers discrete, continuous, and mixed
  distributions. A density is a Radon–Nikodym derivative $p = dif P \/ dif lambda$. The
  laws of large numbers and the martingale theorems use MCT and DCT.
/ Multiple integrals: Tonelli's theorem lets you change the order of integration for
  $f >= 0$ with no other condition. Fubini's theorem lets you do this when
  $integral abs(f) < infinity$.
/ Differential equations: Sobolev spaces and weak derivatives are defined with $L^p$
  functions. Weak solutions of partial differential equations live in these spaces.
/ Machine learning: A training loss is often an expectation,
  $cal(L)(theta) = E[ell(theta, X)]$. Stochastic gradient descent uses
  $nabla_theta E[ell] = E[nabla_theta ell]$. DCT is the theorem that permits this
  exchange.

= When the Riemann integral is enough

- If $f$ is Riemann integrable on $[a, b]$, then $f$ is Lebesgue integrable, and the two
  integrals are equal.
- If an improper Riemann integral converges absolutely, then it equals the Lebesgue
  integral.
- For continuous or piecewise continuous functions on $[a, b]$, the Riemann definition
  is simpler and gives the same answer.
- Numerical quadrature evaluates $f$ at finitely many points. So in practice, every
  quadrature rule is a weighted Riemann sum.

= Notation

#table(
  columns: (auto, 1fr),
  stroke: none,
  inset: (x: 4pt, y: 3pt),
  table.hline(stroke: 0.8pt),
  table.header([*Symbol*], [*Meaning*]),
  table.hline(stroke: 0.5pt),
  [$m, lambda$], [Lebesgue measure on $RR$ or $RR^n$],
  [$mu$], [a general measure],
  [$m^*$], [Lebesgue outer measure],
  [$(X, cal(M), mu)$], [a measure space: a set, a $sigma$-algebra on it, and a measure],
  [$one_E$], [the indicator function of $E$ ($1$ on $E$, $0$ elsewhere)],
  [a.e.], [almost everywhere: except on a set of measure zero],
  [$f^+, f^-$], [the positive and negative parts of $f$],
  [$integral f dif mu$], [the Lebesgue integral of $f$ with respect to $mu$],
  [$L^1, L^p$], [integrable functions, and functions with $abs(f)^p$ integrable],
  [$norm(f)_p$], [the $L^p$ norm $(integral abs(f)^p dif mu)^(1\/p)$],
  [$dif P \/ dif lambda$], [Radon–Nikodym derivative (a density)],
  table.hline(stroke: 0.8pt),
)

= Further reading

- Spivak, _Calculus_, Ch. 13, for the Riemann side. Spivak, _Calculus on Manifolds_,
  Ch. 3, proves the Lebesgue criterion in $RR^n$ (Theorem 3-8).
- R. G. Bartle, _The Elements of Integration and Lebesgue Measure_. Short, and it starts
  from general measure spaces.
- E. M. Stein and R. Shakarchi, _Real Analysis_ (Princeton Lectures in Analysis III).
- T. Tao, _An Introduction to Measure Theory_. A free draft is on the author's web site.
- G. B. Folland, _Real Analysis: Modern Techniques and Their Applications_.
