# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "wigglystuff>=0.6.0",
#     "numpy",
#     "pandas",
#     "altair",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import pandas as pd
    import altair as alt
    from wigglystuff import FormulaDAG, TangleSlider

    return FormulaDAG, TangleSlider, alt, mo, np, pd


@app.cell
def _(mo):
    mo.md(r"""
    # Deriving the Boltzmann & Maxwell–Boltzmann Distributions: Static Inference vs. Kinetic Relaxation

    This notebook compares two foundational derivations of equilibrium statistical mechanics and uses **`wigglystuff.FormulaDAG`** to map how intermediate mathematical expressions flow into the final distributions:

    1. **Path A — Principle of Maximum Entropy (MaxEnt):** A *static, variational* derivation (Jaynes). We maximize Shannon entropy subject to known macroscopic moments (such as mean energy or velocity variance) via Lagrange multipliers.
    2. **Path B — Boltzmann Transport Equation & $H$-Theorem:** A *dynamical, kinetic* derivation. Binary elastic collisions under molecular chaos (*Stosszahlansatz*) drive the $H$-functional monotonically downward until detailed balance forces $\ln f(\mathbf{v})$ to be a linear combination of collisional invariants.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Assumptions behind the MaxEnt derivation (Path A)

    Path A is an inference argument, not a dynamical one. It produces the Boltzmann distribution
    only when the assumptions below hold. Each step in the Path A graph uses one or more of them.

    1. **A state space and a reference measure.** The distribution $p(x)$ is a density over a fixed
       set of states $x$, measured with a fixed volume element $dx$. The differential entropy
       $-\int p\ln p\,dx$ changes when you change variables, so the real quantity is the relative
       entropy $-\int p\ln\!\big(p/\mu\big)\,dx$ with respect to a reference density $\mu$. Using
       $-\int p\ln p\,dx$ assumes that $\mu$ is uniform in the chosen coordinates. For a classical
       gas, the correct choice is the Liouville measure $d^3x\,d^3p$ on phase space. In velocity
       coordinates this is uniform only because the mass is constant. The appendix at the end of
       this notebook explains this.

    2. **The constraints are all that is known.** The known information is a set of expectation
       values $\langle f_k(x)\rangle = c_k$, and nothing else. These are averages over the
       distribution, not measured values of single samples. MaxEnt does not choose the functions
       $f_k$. That choice is an input. A constraint on the mean energy gives the Boltzmann
       distribution. A constraint on the mean and the variance gives a Gaussian.

    3. **Entropy is the correct quantity to maximize.** MaxEnt picks the distribution that adds the
       least information beyond the constraints. The justification is a set of consistency axioms
       (Shannon, and Shore and Johnson). Under them, any other functional can give contradictory
       answers when the same information is combined in different orders.

    4. **A maximizer exists and is normalizable.** The constraints must be compatible, and the
       partition function $Z = \int \exp\!\big(-\sum_k \lambda_k f_k(x)\big)\,dx$ must be finite.
       For energy on an unbounded state space this requires $\beta > 0$. For velocity on the real
       line it requires $\lambda_2 > 0$. If the constraints do not confine the distribution, there
       is no maximum. For example, a constraint on the mean alone on all of $\mathbb R$ has none.

    5. **Stationarity gives the maximum.** The entropy is strictly concave in $p$, and the
       constraints are linear in $p$. So a stationary point of the Lagrange function is the unique global
       maximum, and the first-variation condition is enough. The term $\ln p$ also forces
       $p(x) > 0$ for every state.

    6. **The physical identifications.** The multiplier of the energy constraint is identified with
       $\beta = 1/k_B T$. This is a link to thermodynamics through $\partial S/\partial E = 1/T$,
       not a result of the maximization. The Maxwell–Boltzmann step also assumes a classical,
       non-relativistic energy $E = \tfrac12 m\lvert\mathbf v\rvert^2$ that does not depend on
       position. Because this energy is a sum over the three velocity components, the three
       components come out independent. Independence is a result, not an assumption.

    7. **Equilibrium and a classical state space.** The derivation has no time in it. It describes
       a system that is already in equilibrium, for example in contact with a heat bath that fixes
       $\langle E\rangle$. It does not explain how the system reaches equilibrium. Path B addresses
       that question. The states are also continuous and classical. Quantum gases use a different
       count of states and give the Fermi–Dirac or Bose–Einstein distributions.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Assumptions behind the kinetic derivation (Path B)

    Path B is a dynamical argument. It follows the one-particle distribution $f(\mathbf r, \mathbf v, t)$
    in time and shows that collisions drive it to the Maxwell–Boltzmann form. It holds only when the
    assumptions below hold. Each step in the Path B graph uses one or more of them.

    1. **A dilute gas.** One function $f(\mathbf r, \mathbf v, t)$ describes the gas. This needs a low
       density, so that the range of the interaction is much shorter than the mean free path (the
       average distance between collisions). Then only two-particle collisions matter, and three-body
       collisions are rare. The precise form is the Boltzmann–Grad limit: the number of particles
       $N \to \infty$ and their diameter $d \to 0$, with $N d^2$ fixed.

    2. **Short, local collisions.** A collision happens at one point in space and takes much less time
       than the time between collisions. The external force $\mathbf F$ changes slowly over the size
       of a collision, so it acts only in the streaming term. Long-range forces such as the Coulomb
       force break this assumption. Plasmas need the Vlasov or Landau equations.

    3. **Elastic collisions of structureless particles.** Each collision conserves particle number,
       momentum, and kinetic energy. These give the collisional invariants $1$, $\mathbf v$, and
       $\tfrac12 m\lvert\mathbf v\rvert^2$. The particles are monatomic, with no internal rotation or
       vibration. Internal degrees of freedom add more invariants, and inelastic collisions remove
       the energy invariant.

    4. **Microscopic reversibility.** The cross section $\sigma$ is the same for a collision and for
       its reverse, $(\mathbf v_1', \mathbf v_2') \to (\mathbf v_1, \mathbf v_2)$. This follows from
       the time-reversal and parity symmetry of the interaction. The derivation of the H-theorem
       uses it to symmetrize the collision integral, which gives the factor $\tfrac14$ and the
       logarithm that makes $dH/dt \le 0$.

    5. **Molecular chaos (Stosszahlansatz).** Two particles that are about to collide have
       uncorrelated velocities, so their joint distribution is $f(\mathbf v_1)\,f(\mathbf v_2)$. The
       assumption applies only before a collision. After a collision the velocities are correlated.
       This asymmetry is the source of the irreversibility. Newton's equations are reversible and do
       not imply it. This is Loschmidt's paradox. Lanford's theorem proves that molecular chaos holds
       in the Boltzmann–Grad limit for typical initial states, but only for a short time.

    6. **A bounded H and a smooth equilibrium.** $H$ must be bounded below, so that its decrease
       stops. This needs finite total energy and a confined gas. The step from $dH/dt = 0$ to
       detailed balance needs $f > 0$. The step from detailed balance to
       $\ln f = \alpha + \boldsymbol\gamma\cdot\mathbf v - \beta\,\tfrac12 m v^2$ needs $f$ to be
       continuous. Without continuity, the functional equation
       $\ln f_1' + \ln f_2' = \ln f_1 + \ln f_2$ has other solutions. The collision term alone gives a
       local Maxwellian, with $n$, $\mathbf u$, and $T$ that can depend on $\mathbf r$. The streaming
       term then makes them uniform in a confined gas at rest.

    7. **Classical particles and the physical identifications.** The collision term
       $f_1' f_2' - f_1 f_2$ ignores quantum statistics. Quantum gases add factors $(1 \pm f)$ (the
       Uehling–Uhlenbeck equation), which give the Fermi–Dirac or Bose–Einstein distributions. The
       multiplier $\beta$ is identified with $1/k_B T$, and $H$ is identified with $-S/k_B$, through
       the ideal-gas law and thermodynamics. These links are not results of the kinetic argument.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Notation: $p$, $f$, and the two meanings of $H$

    The two paths use different symbols because they describe different objects.

    1. **$p$ in Path A** is a probability density over states, normalized to one:
       $\int p\,dx = 1$. In the Boltzmann node, $x$ is the full microstate of all $N$ particles. In
       the variance and Maxwell–Boltzmann nodes, $x$ becomes the velocity of one particle.

    2. **$f$ in Path B** is Boltzmann's one-particle distribution function $f(\mathbf r, \mathbf v, t)$.
       It counts particles, not probability. Its velocity integral is the local number density,
       $\int f\,d^3v = n(\mathbf r, t)$, and its integral over position and velocity is the number of
       particles $N$. The two are related by $p(\mathbf v) = f(\mathbf v)/n$. This is why the kinetic
       Maxwell–Boltzmann formula carries a factor of $n$ and the MaxEnt formula does not.

    3. **$H$ has opposite signs in the two paths.** Shannon's entropy
       $H[p] = -\int p\ln p\,dx$ has a minus sign, and Path A maximizes it. Boltzmann's functional
       $H = +\int f\ln f\,d^3v$ has a plus sign, and Path B shows that it decreases. Because $f$ is
       normalized to $n$ and not to one, the two also differ by constants. The unified graph writes
       $H_{\text{Boltz}}$ for the second one.

    4. **$p$ also means momentum** in the appendix at the end of this notebook, where the phase-space
       coordinates are $(\mathbf x, \mathbf p)$. The meaning is clear from the context.

    5. **$\mathcal L$ in Path A is the Lagrange function**, not a Lagrangian. It is the objective of
       a constrained optimization plus one Lagrange multiplier for each constraint. The Lagrangian of
       mechanics, $L = T - V$, is a different object, and the name "Lagrange function" keeps the two
       apart.

    The section after the plots explains the two spaces, Γ-space and μ-space, in more detail.

    > **How to use the Formula DAGs below:** Hover or click on any formula node in the graph to highlight its upstream dependencies and downstream consequences.
    """)


@app.cell
def _(mo):
    view_mode = mo.ui.radio(
        options={
            "Unified View (Both Paths Converging)": "unified",
            "Path A Only: MaxEnt & Variance Constraint": "maxent",
            "Path B Only: Boltzmann Transport & H-Theorem": "kinetic",
        },
        value="Unified View (Both Paths Converging)",
        label="Select Derivation Graph View:",
    )
    view_mode
    return (view_mode,)


@app.cell
def _(FormulaDAG, mo, view_mode):
    maxent_formulas = [
        {
            "id": "shannon_h",
            "label": "Shannon Differential Entropy",
            "latex": r"H[p] = -\int p(x)\ln p(x)\,dx",
            "row": 0,
        },
        {
            "id": "norm_constraint",
            "label": "Normalization Constraint",
            "latex": r"\int p(x)\,dx = 1",
            "row": 0,
        },
        {
            "id": "moment_constraints",
            "label": "Known Macroscopic Moments",
            "latex": r"\langle f_k(x) \rangle = \int p(x)f_k(x)\,dx = c_k",
            "row": 0,
        },
        {
            "id": "lagrange_fn",
            "label": "Lagrange Function (Constrained Objective)",
            "latex": r"\mathcal{L}[p] = H[p] - \lambda_0\!\left(\int p\,dx - 1\right) - \sum_k \lambda_k\!\left(\int p f_k\,dx - c_k\right)",
            "uses": ["shannon_h", "norm_constraint", "moment_constraints"],
        },
        {
            "id": "stationarity",
            "label": "First Variation Stationarity",
            "latex": r"\frac{\delta \mathcal{L}}{\delta p(x)} = -\ln p(x) - 1 - \lambda_0 - \sum_k \lambda_k f_k(x) = 0",
            "uses": ["lagrange_fn"],
        },
        {
            "id": "exp_family",
            "label": "General MaxEnt Exponential Family",
            "latex": r"p(x) = \frac{1}{Z}\exp\!\left(-\sum_{k=1}^M \lambda_k f_k(x)\right)",
            "uses": ["stationarity"],
        },
        {
            "id": "boltzmann_dist",
            "label": "Canonical Boltzmann Distribution",
            "latex": r"p(x) = \frac{1}{Z}e^{-\beta E(x)}, \quad \beta = \frac{1}{k_B T}",
            "uses": ["exp_family"],
        },
        {
            "id": "variance_spec",
            "label": "Mean & Variance Specialization",
            "latex": r"f_1(x)=x,\; f_2(x)=(x-\mu)^2 \;\Longrightarrow\; \lambda_2 = \frac{1}{2\sigma^2}",
            "uses": ["exp_family"],
        },
        {
            "id": "maxwell_boltzmann",
            "label": "1D Maxwell–Boltzmann Velocity Distribution",
            "latex": r"p(v) = \sqrt{\frac{m}{2\pi k_B T}}\exp\!\left(-\frac{mv^2}{2k_B T}\right), \quad \sigma_v^2 = \frac{k_B T}{m}",
            "uses": ["boltzmann_dist", "variance_spec"],
        },
    ]

    kinetic_formulas = [
        {
            "id": "bte",
            "label": "Boltzmann Transport Equation (BTE)",
            "latex": r"\frac{\partial f}{\partial t} + \mathbf{v}\cdot\nabla_{\mathbf{r}} f + \frac{\mathbf{F}}{m}\cdot\nabla_{\mathbf{v}} f = \left(\frac{\partial f}{\partial t}\right)_{\text{coll}}",
            "row": 0,
        },
        {
            "id": "stosszahlansatz",
            "label": "Molecular Chaos (Stosszahlansatz)",
            "latex": r"\left(\frac{\partial f_1}{\partial t}\right)_{\text{coll}} = \int d^3v_2\,d\Omega\,\sigma(\Omega)|\mathbf{v}_1-\mathbf{v}_2|(f_1'f_2' - f_1f_2)",
            "row": 0,
        },
        {
            "id": "h_functional",
            "label": "Boltzmann H-Functional",
            "latex": r"H(t) = \int f(\mathbf{v}, t)\ln f(\mathbf{v}, t)\,d^3v = -\frac{S(t)}{k_B}",
            "row": 0,
        },
        {
            "id": "h_theorem",
            "label": "Boltzmann H-Theorem (Lyapunov Monotonicity)",
            "latex": r"\frac{dH}{dt} = \frac{1}{4}\int d^3v_1\,d^3v_2\,d\Omega\,\sigma|\mathbf{v}_1-\mathbf{v}_2|(f_1'f_2' - f_1f_2)\ln\!\left(\frac{f_1f_2}{f_1'f_2'}\right) \le 0",
            "uses": ["bte", "stosszahlansatz", "h_functional"],
        },
        {
            "id": "detailed_balance",
            "label": "Stationarity & Detailed Balance",
            "latex": r"\frac{dH}{dt} = 0 \;\Longleftrightarrow\; \ln f(\mathbf{v}_1') + \ln f(\mathbf{v}_2') = \ln f(\mathbf{v}_1) + \ln f(\mathbf{v}_2)",
            "uses": ["h_theorem"],
        },
        {
            "id": "collisional_invariants",
            "label": "Expansion in Collisional Invariants",
            "latex": r"\ln f(\mathbf{v}) = \alpha + \boldsymbol{\gamma}\cdot\mathbf{v} - \beta\!\left(\frac{1}{2}mv^2\right)",
            "uses": ["detailed_balance"],
        },
        {
            "id": "maxwell_boltzmann",
            "label": "Maxwell–Boltzmann Equilibrium Distribution",
            "latex": r"f(\mathbf{v}) = n\left(\frac{m}{2\pi k_B T}\right)^{3/2}\exp\!\left(-\frac{m|\mathbf{v}-\mathbf{u}|^2}{2k_B T}\right)",
            "uses": ["collisional_invariants"],
        },
    ]

    unified_formulas = [
        # Top row: foundational ingredients of both frameworks
        {
            "id": "shannon_h",
            "label": "Shannon Entropy Functional",
            "latex": r"H[p] = -\int p\ln p\,dx = -H_{\text{Boltz}}",
            "row": 0,
        },
        {
            "id": "constraints",
            "label": "Normalization & Moment Constraints",
            "latex": r"\int p\,dx = 1, \quad \langle f_k(x)\rangle = c_k",
            "row": 0,
        },
        {
            "id": "bte_coll",
            "label": "BTE + Stosszahlansatz",
            "latex": r"\partial_t f + \mathbf{v}\cdot\nabla_{\mathbf{r}} f = \int \sigma|\mathbf{v}_1-\mathbf{v}_2|(f_1'f_2'-f_1f_2)\,d^3v_2\,d\Omega",
            "row": 0,
        },
        # Path A intermediate steps
        {
            "id": "lagrange_fn",
            "label": "MaxEnt Lagrange Function & First Variation",
            "latex": r"\frac{\delta}{\delta p}\!\left(H[p] - \lambda_0\!\int p\,dx - \sum_k \lambda_k\!\int p f_k\,dx\right) = 0",
            "uses": ["shannon_h", "constraints"],
        },
        {
            "id": "exp_family",
            "label": "MaxEnt Exponential Family",
            "latex": r"p(x) = \frac{1}{Z}\exp\!\left(-\sum_k \lambda_k f_k(x)\right)",
            "uses": ["lagrange_fn"],
        },
        {
            "id": "boltzmann_dist",
            "label": "Boltzmann & Gaussian Variance Form",
            "latex": r"p(x) = \frac{1}{Z}e^{-\beta E(x)} \;\xrightarrow{\langle v^2\rangle = k_B T/m}\; \lambda_2 = \frac{m}{2k_B T}",
            "uses": ["exp_family"],
        },
        # Path B intermediate steps
        {
            "id": "h_theorem",
            "label": "H-Theorem (Entropy Production)",
            "latex": r"\frac{dH_{\text{Boltz}}}{dt} = -\frac{1}{k_B}\frac{dS}{dt} \le 0",
            "uses": ["bte_coll", "shannon_h"],
        },
        {
            "id": "collisional_invariants",
            "label": "Detailed Balance & Collisional Invariants",
            "latex": r"\ln f_1' + \ln f_2' = \ln f_1 + \ln f_2 \;\Longrightarrow\; \ln f = \alpha + \boldsymbol{\gamma}\cdot\mathbf{v} - \beta\frac{mv^2}{2}",
            "uses": ["h_theorem"],
        },
        # Convergence node
        {
            "id": "maxwell_boltzmann",
            "label": "Maxwell–Boltzmann Distribution (Equilibrium)",
            "latex": r"f_{\text{eq}}(\mathbf{v}) \propto \exp\!\left(-\frac{m|\mathbf{v}-\mathbf{u}|^2}{2k_B T}\right)",
            "uses": ["boltzmann_dist", "collisional_invariants"],
        },
    ]

    selected_map = {
        "unified": unified_formulas,
        "maxent": maxent_formulas,
        "kinetic": kinetic_formulas,
    }

    # Short names that \use{...} renders, where the left-hand side is a poor tag.
    _symbols = {
        "norm_constraint": r"\textstyle\int p = 1",
        "moment_constraints": r"\langle f_k \rangle",
        "constraints": r"\langle f_k \rangle",
        "stationarity": r"\delta\mathcal{L} = 0",
        "variance_spec": r"\lambda_2",
        "bte": r"\mathrm{BTE}",
        "bte_coll": r"\mathrm{BTE}",
        "stosszahlansatz": r"C[f]",
        "h_theorem": r"\dot H \le 0",
        "detailed_balance": r"\dot H = 0",
        "collisional_invariants": r"\ln f",
        "boltzmann_dist": r"e^{-\beta E}",
    }

    def _to_dag(specs):
        r"""Convert [{id, label, latex, uses, row}] into FormulaDAG's name -> spec mapping.

        FormulaDAG infers edges from \use{name} markers, so each parent listed in
        `uses` is appended as a "derived from" tail.
        """
        _out = {}
        for _s in specs:
            _tex = _s["latex"]
            if _s.get("uses"):
                _tex += r"\quad\Leftarrow\;" + r",\;".join(
                    rf"\use{{{_u}}}" for _u in _s["uses"]
                )
            _entry = {"tex": _tex, "label": _s["label"], "row": _s.get("row", 0)}
            if _s["id"] in _symbols:
                _entry["symbol"] = _symbols[_s["id"]]
            _out[_s["id"]] = _entry
        return _out

    dag = mo.ui.anywidget(FormulaDAG(_to_dag(selected_map[view_mode.value])))
    dag
    return (dag,)


@app.cell
def _(dag, mo):
    _selected = dag.widget.selected
    if _selected:
        _out = mo.callout(
            mo.md(f"**Active Formula Node:** `{_selected}`"),
            kind="info",
        )
    else:
        _out = mo.md(
            "*Tip: Click any node in the FormulaDAG above to inspect its derivation links.*"
        )
    _out


@app.cell
def _(TangleSlider, mo):
    temp_slider = mo.ui.anywidget(
        TangleSlider(
            amount=300.0,
            min_value=50.0,
            max_value=1200.0,
            step=10.0,
            suffix=" K",
            digits=0,
        )
    )
    mass_slider = mo.ui.anywidget(
        TangleSlider(
            amount=28.0,
            min_value=2.0,
            max_value=131.0,
            step=1.0,
            suffix=" amu",
            digits=0,
        )
    )
    mo.md(
        f"""
        ### Interactive Parameter Explorer: How Moments Determine the Distribution

        In the MaxEnt derivation, constraining the velocity variance $\\sigma_v^2 = \\frac{{k_B T}}{{m}}$ uniquely fixes the Lagrange multiplier $\\lambda_2 = \\frac{{1}}{{2\\sigma_v^2}} = \\frac{{m}}{{2 k_B T}}$.
        Drag the inline values below to adjust Temperature $T$ = {temp_slider} and Molecular Mass $m$ = {mass_slider}:
        """
    )
    return mass_slider, temp_slider


@app.cell
def _(alt, mass_slider, mo, np, pd, temp_slider):
    k_B = 1.380649e-23  # J / K
    amu = 1.660539e-27  # kg

    T = float(temp_slider.amount)
    m_kg = float(mass_slider.amount) * amu
    sigma_v = np.sqrt(k_B * T / m_kg)
    lambda_2 = 1.0 / (2.0 * sigma_v**2)

    v = np.linspace(-2500, 2500, 500)
    p_1d = (1.0 / np.sqrt(2 * np.pi * sigma_v**2)) * np.exp(-0.5 * (v / sigma_v) ** 2)

    v_speed = np.linspace(0, 2500, 500)
    p_speed = (
        4.0
        * np.pi
        * (m_kg / (2.0 * np.pi * k_B * T)) ** 1.5
        * (v_speed**2)
        * np.exp(-m_kg * (v_speed**2) / (2.0 * k_B * T))
    )

    df_1d = pd.DataFrame({"Velocity v (m/s)": v, "Probability Density p(v)": p_1d})
    df_3d = pd.DataFrame({"Speed |v| (m/s)": v_speed, "Speed Density f(|v|)": p_speed})

    chart_1d = (
        alt.Chart(df_1d)
        .mark_line(strokeWidth=2.5, color="#2563eb")
        .encode(
            x=alt.X("Velocity v (m/s):Q", scale=alt.Scale(domain=[-2500, 2500])),
            y=alt.Y("Probability Density p(v):Q"),
            tooltip=["Velocity v (m/s)", "Probability Density p(v)"],
        )
        .properties(
            title=f"1D Component p(v) (MaxEnt Gaussian, σ_v = {sigma_v:.1f} m/s)",
            width=340,
            height=240,
        )
    )

    chart_3d = (
        alt.Chart(df_3d)
        .mark_line(strokeWidth=2.5, color="#d97706")
        .encode(
            x=alt.X("Speed |v| (m/s):Q", scale=alt.Scale(domain=[0, 2500])),
            y=alt.Y("Speed Density f(|v|):Q"),
            tooltip=["Speed |v| (m/s)", "Speed Density f(|v|)"],
        )
        .properties(
            title=f"3D Maxwell–Boltzmann Speed Density (v_rms = {np.sqrt(3) * sigma_v:.1f} m/s)",
            width=340,
            height=240,
        )
    )

    summary = mo.md(
        rf"""
        * **Velocity Variance Constraint ($\sigma_v^2 = k_B T / m$):** `{sigma_v**2:,.1f}` $\text{{m}}^2/\text{{s}}^2$ ($\sigma_v = {sigma_v:.1f}\text{{ m/s}}$)
        * **MaxEnt Lagrange Multiplier ($\lambda_2 = \frac{{1}}{{2\sigma_v^2}}$):** `{lambda_2:.3e}` $\text{{s}}^2/\text{{m}}^2$
        * **Differential Entropy ($H[p] = \frac{{1}}{{2}}\ln(2\pi e \sigma_v^2)$):** `{0.5 * np.log(2 * np.pi * np.e * sigma_v**2):.3f}` nats
        """
    )

    mo.vstack([summary, mo.hstack([chart_1d, chart_3d])])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ### Two spaces, and the step from many particles to one

    The plots above show one-particle densities. The left plot is the density of one velocity
    component, and the right plot is the density of the speed. In the notation of Path B, each is
    $f/n$, the distribution of one particle chosen at random. The two derivations reach this
    one-particle density from different starting points.

    **Γ-space (Gibbs).** The state of the whole gas is one point
    $x = (\mathbf r_1, \mathbf v_1, \dots, \mathbf r_N, \mathbf v_N)$ in a $6N$-dimensional space.
    The canonical Boltzmann distribution $p(x) \propto e^{-\beta E(x)}$ of Path A is a density on
    this space. It describes the whole system, and it holds for any energy $E(x)$, including one
    with interactions between particles.

    **μ-space (Boltzmann).** The state of one particle is a point $(\mathbf r, \mathbf v)$ in a
    6-dimensional space. The function $f(\mathbf r, \mathbf v, t)$ of Path B is a density on this
    space. The gas is a cloud of $N$ points in it. Path B needs μ-space because the collision term
    $f_1' f_2' - f_1 f_2$ is a product of one-particle densities. That product has a meaning only
    when the state of one particle is the variable.

    **The step from many particles to one.** Each path has one step that turns the $N$-particle
    problem into a one-particle problem.

    1. In Path A the step sits between the Boltzmann node, where $x$ is a microstate, and the
       variance node, where $x$ is a velocity. It is valid for an ideal gas because the energy is a
       sum of one-particle energies, $E = \sum_i \tfrac12 m\lvert\mathbf v_i\rvert^2$. The
       exponential of a sum is a product, so $e^{-\beta E}$ factors into one identical factor per
       particle. Each factor is the one-particle Maxwell–Boltzmann distribution.

    2. In Path B the step is molecular chaos. Two particles that are about to collide are assumed to
       be independent, so their joint distribution is replaced by $f(\mathbf v_1)\,f(\mathbf v_2)$.
       This replacement closes the equation for $f$. Without it, the equation for $f$ needs the
       two-particle distribution, that equation needs the three-particle distribution, and so on.
       This chain of equations is the BBGKY hierarchy.

    Both steps are the same claim: the particles are independent. Path A gets independence from a
    property of the energy, which has no interaction terms. Path B gets it from a dynamical
    assumption about the particles just before each collision. This is the same pattern as in the
    comparison table below. Where Path A takes something as given, Path B derives it from an
    assumption about how the gas behaves.
    """)


@app.cell
def _(mo):
    mo.md(r"""
    ---

    ### Side-by-Side Comparison of the Two Derivations

    | Feature | Path A: Principle of Maximum Entropy (MaxEnt) | Path B: Boltzmann Transport Equation & $H$-Theorem |
    | :--- | :--- | :--- |
    | **Mathematical Mechanism** | Constrained variational optimization ($\delta \mathcal{L}/\delta p = 0$) | Kinetic PDE evolution + Lyapunov functional monotonicity ($dH/dt \le 0$) |
    | **Origin of Constraints** | Imposed externally as known expectation values ($\langle E \rangle$, $\langle x \rangle$, $\sigma^2$) | Selected dynamically as collisional invariants ($1, \mathbf{v}, \frac{1}{2}mv^2$) |
    | **Role of Variance** | Constraining $\langle (x-\mu)^2 \rangle = \sigma^2$ directly yields $\lambda_2 = \frac{1}{2\sigma^2}$ | Equipartition relates velocity variance to temperature via $\sigma_v^2 = \frac{k_B T}{m}$ |
    | **Source of Irreversibility** | None required (static Bayesian / information-theoretic inference) | *Stosszahlansatz* (molecular chaos breaks time-reversal symmetry before collisions) |
    | **What Each Path Assumes vs. Derives** | Assumes the constraints $\langle f_k \rangle = c_k$ (assumption A2) and assumes that the system is already in equilibrium (A7) | Derives the constraints as collisional invariants of elastic collisions (B3), and derives the approach to equilibrium from molecular chaos (B5). It pays with physical assumptions about the gas: dilute, short-range, elastic, and chaotic before each collision |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Appendix: Where the metric hides in $\nabla$

    ### Is the $\nabla$ in the BTE the gradient from `VectorCalculus/`?

    Yes. It is the same gradient, taken with the ordinary dot product. In
    `VectorCalculus/Div_Curl_and_the_Jacobian.py` the gradient comes from an inner product. For
    $\langle u, v\rangle_M = u^{\mathsf T} M v$, the gradient is the vector that satisfies

    $$\big\langle \nabla_{\!M} f,\, v \big\rangle_M \;=\; Df(p)\,v \quad\text{for every } v,
    \qquad\text{so}\qquad \nabla_{\!M} f = M^{-1}\nabla f .$$

    The BTE uses $\nabla$ in two terms, and the two terms treat the metric differently.

    ### The streaming term does not depend on the metric

    The term $\mathbf v\cdot\nabla_{\mathbf r} f$ is the left side of the definition above, with
    $v = \mathbf v$. The equation never uses $\nabla_{\mathbf r} f$ as an arrow on its own. It only uses
    the gradient dotted with a velocity, and that number is the directional derivative $Df\,\mathbf v$.
    The result is the same for every metric:

    $$\big\langle M^{-1}\nabla f,\, \mathbf v\big\rangle_M \;=\; \nabla f^{\mathsf T}\mathbf v \;=\; Df\,\mathbf v .$$

    So this $\nabla$ is the metric-free derivative $df$ acting on a vector, written in Euclidean
    notation.

    ### The force term hides the metric in $\mathbf F/m$

    A force is a covector (a linear map that takes a vector to a number), because
    $\mathbf F = -dU$. A covector cannot be dotted with $\nabla_{\mathbf v} f$ until something raises
    its index. The division by $m$ does that. The mass is the metric on velocity space, through the
    kinetic energy

    $$\tfrac12 m\lvert\mathbf v\rvert^2 \;=\; \tfrac12\,\mathbf v^{\mathsf T}(mI)\,\mathbf v .$$

    So $\mathbf F/m$ is $M^{-1}$ applied to a covector, with $M = mI$. This is the same operation as
    `grad_metric` in the VectorCalculus notebook. With a different mass in each direction, or in
    curvilinear coordinates, the acceleration becomes $a^i = g^{ij}F_j$. In curvilinear
    $(\mathbf x, \mathbf v)$ coordinates the BTE also gains the term
    $-\Gamma^i_{jk}v^jv^k\,\partial_{v^i}f$. The $\Gamma^i_{jk}$ are Christoffel symbols (corrections
    for a basis that changes from point to point). The Cartesian form of the equation hides this term.

    ### Phase space removes the metric from the operator

    If you write $f$ on phase space $(\mathbf x, \mathbf p)$ instead of $(\mathbf x, \mathbf v)$, the
    transport operator needs no inner product:

    $$\partial_t f + \frac{\partial H}{\partial p_i}\,\frac{\partial f}{\partial x^i} - \frac{\partial H}{\partial x^i}\,\frac{\partial f}{\partial p_i} \;=\; C[f], \qquad H = \tfrac12\, g^{ij}p_ip_j + U .$$

    Each term pairs an upper index with a lower index. The metric appears only inside the
    Hamiltonian $H$.

    ### Consequence for Path A (MaxEnt)

    The differential entropy $-\int p\ln p\,dx$ changes when you change variables. It needs a
    reference measure. The phase-space measure $d^3x\,d^3p$ is canonical (it needs no metric). In
    velocity coordinates the same measure carries the Jacobian $\sqrt{\det g}$, which is the mass again.
    The metric also enters this notebook through $\lvert\mathbf v_1-\mathbf v_2\rvert$ in the collision
    integral, through $v^2$ in the Maxwellian exponent, and through the volume element $d^3v$.

    ### A quick test for whether a $\nabla$ depends on the metric

    Look at what the $\nabla$ pairs with.

    1. If it pairs with a vector, as in $\mathbf v\cdot\nabla f$, it is really $df$. The metric cancels.
    2. If it stands alone as an arrow, the metric is present.
    3. If it pairs with something that started as a covector, as $\mathbf F$ does, the metric is
       present. The metric is the operation that turns the covector into a vector.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Demo: phase-space volume for a free particle in polar coordinates

    A free particle in the plane moves in a straight line. We describe its state in two charts
    (coordinate systems):

    1. Canonical: $(r, \theta, p_r, p_\theta)$, with $p_r = m\dot r$ and $p_\theta = m r^2\dot\theta$.
    2. Velocity: $(r, \theta, \dot r, \dot\theta)$.

    The metric in polar coordinates is $g = \operatorname{diag}(m,\; m r^2)$. It converts velocity
    to momentum, so the two volume elements are related by

    $$dr\,d\theta\,dp_r\,dp_\theta \;=\; \det g\;\, dr\,d\theta\,d\dot r\,d\dot\theta
    \;=\; m^2 r^2\;\, dr\,d\theta\,d\dot r\,d\dot\theta .$$

    Let $\Phi_t$ be the flow map, which takes a state at time $0$ to the state at time $t$. The
    factor by which $\Phi_t$ scales a small volume is $\det D\Phi_t$. The cell below computes this
    determinant by finite differences in both charts.

    Liouville's theorem predicts $\det D\Phi_t = 1$ in the canonical chart. In the velocity chart,
    the volume picks up the ratio of the metric factors at the start and the end, so the prediction
    is $\det D\Phi_t = r_0^2 / r(t)^2$. The velocity-chart volume grows when the particle passes
    close to the origin, although nothing physical is compressed or expanded.
    """)


@app.cell(hide_code=True)
def _(mo):
    r0_slider = mo.ui.slider(
        0.5, 3.0, step=0.05, value=1.0, label=r"$r_0$", show_value=True
    )
    theta0_slider = mo.ui.slider(
        -3.0, 3.0, step=0.05, value=0.3, label=r"$\theta_0$", show_value=True
    )
    rdot0_slider = mo.ui.slider(
        -2.0, 2.0, step=0.05, value=-1.0, label=r"$\dot r_0$", show_value=True
    )
    # θ̇₀ stays positive: θ̇₀ = 0 with ṙ₀ < 0 sends the particle through r = 0, where polar coordinates fail.
    thetadot0_slider = mo.ui.slider(
        0.1, 2.0, step=0.05, value=0.5, label=r"$\dot\theta_0$", show_value=True
    )
    mo.vstack(
        [
            mo.md(
                "**Initial state** $(r_0, \\theta_0, \\dot r_0, \\dot\\theta_0)$ for the polar-coordinates demo"
            ),
            mo.hstack([r0_slider, theta0_slider], justify="start"),
            mo.hstack([rdot0_slider, thetadot0_slider], justify="start"),
        ]
    )
    return r0_slider, rdot0_slider, theta0_slider, thetadot0_slider


@app.cell
def _(
    alt,
    mo,
    np,
    pd,
    r0_slider,
    rdot0_slider,
    theta0_slider,
    thetadot0_slider,
):
    _m = 2.0  # particle mass; det g = m^2 r^2 in polar velocity coordinates

    def _polar_flow(z, t):
        """Free-particle flow map in canonical polar coordinates z = (r, θ, p_r, p_θ).

        The particle moves in a straight line, so we convert to Cartesian, move it,
        and convert back. θ is unwrapped from the swept angle, so the map stays smooth.
        """
        _r, _th, _pr, _pth = z
        _er = np.array([np.cos(_th), np.sin(_th)])
        _eth = np.array([-np.sin(_th), np.cos(_th)])
        _x = _r * _er
        _p = _pr * _er + (_pth / _r) * _eth  # Cartesian momentum
        _xt = _x + _p * t / _m
        _rt = np.hypot(*_xt)
        _tht = _th + np.arctan2(_x[0] * _xt[1] - _x[1] * _xt[0], _x @ _xt)
        return np.array([_rt, _tht, _xt @ _p / _rt, _xt[0] * _p[1] - _xt[1] * _p[0]])

    def _v_to_p(w):
        """(r, θ, ṙ, θ̇) -> (r, θ, p_r, p_θ): lower the index with g = diag(m, m r²)."""
        _r, _th, _vr, _vth = w
        return np.array([_r, _th, _m * _vr, _m * _r**2 * _vth])

    def _p_to_v(z):
        """(r, θ, p_r, p_θ) -> (r, θ, ṙ, θ̇): raise the index with g⁻¹."""
        _r, _th, _pr, _pth = z
        return np.array([_r, _th, _pr / _m, _pth / (_m * _r**2)])

    def _velocity_flow(w, t):
        """The same physical flow, written in velocity coordinates."""
        return _p_to_v(_polar_flow(_v_to_p(w), t))

    def _jac_det(fn, z, t, h=1e-6):
        """det of the 4×4 Jacobian of z ↦ fn(z, t), by centered differences."""
        _J = np.empty((4, 4))
        for _j in range(4):
            _dz = np.zeros(4)
            _dz[_j] = h
            _J[:, _j] = (fn(z + _dz, t) - fn(z - _dz, t)) / (2 * h)
        return np.linalg.det(_J)

    # Initial state from the sliders above. Moving inward (ṙ₀ < 0) makes r(t) dip and recover.
    _w0 = np.array(
        [r0_slider.value, theta0_slider.value, rdot0_slider.value, thetadot0_slider.value]
    )  # (r, θ, ṙ, θ̇)
    _z0 = _v_to_p(_w0)
    _v0_sq = _w0[2] ** 2 + (_w0[0] * _w0[3]) ** 2  # speed² at t = 0
    _t_star = -_w0[0] * _w0[2] / _v0_sq  # time of closest approach to the origin
    # Add t* to the grid, so the sampled peak is the true peak even when it is sharp.
    _ts = np.linspace(0.0, 4.0, 81)
    if 0.0 < _t_star < _ts[-1]:
        _ts = np.sort(np.append(_ts, _t_star))
    _rows = []
    for _t in _ts:
        _rt = _polar_flow(_z0, _t)[0]
        _rows.append(
            {
                "t": _t,
                "r(t)": _rt,
                "det, (x, p) chart": _jac_det(_polar_flow, _z0, _t),
                "det, (x, v) chart": _jac_det(_velocity_flow, _w0, _t),
                "prediction r0²/r(t)²": _w0[0] ** 2 / _rt**2,
            }
        )
    polar_volume_df = pd.DataFrame(_rows)

    _liouville_ok = np.allclose(polar_volume_df["det, (x, p) chart"], 1.0, atol=1e-6)
    _metric_ok = np.allclose(
        polar_volume_df["det, (x, v) chart"],
        polar_volume_df["prediction r0²/r(t)²"],
        rtol=1e-6,
    )
    print("det in (x, p) chart == 1 for all t (Liouville):     ", _liouville_ok)
    print("det in (x, v) chart == r0²/r(t)² for all t (metric): ", _metric_ok)
    print("largest (x, v) volume factor:", polar_volume_df["det, (x, v) chart"].max())
    assert _liouville_ok and _metric_ok

    _long = polar_volume_df.melt(
        id_vars="t",
        value_vars=["det, (x, p) chart", "det, (x, v) chart", "prediction r0²/r(t)²"],
        var_name="quantity",
        value_name="volume factor",
    )
    _volume_chart = (
        alt.Chart(_long)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("t:Q", title="time t"),
            y=alt.Y("volume factor:Q", title="phase-volume factor det DΦ_t"),
            color=alt.Color(
                "quantity:N",
                scale=alt.Scale(
                    domain=[
                        "det, (x, p) chart",
                        "det, (x, v) chart",
                        "prediction r0²/r(t)²",
                    ],
                    range=["#2563eb", "#d97706", "#6b7280"],
                ),
            ),
            strokeDash=alt.condition(
                alt.datum.quantity == "prediction r0²/r(t)²",
                alt.value([5, 4]),
                alt.value([1, 0]),
            ),
            tooltip=["t", "quantity", "volume factor"],
        )
        .properties(
            title="Phase-volume factor det DΦ_t",
            width=340,
            height=240,
        )
    )
    _radius_chart = (
        alt.Chart(polar_volume_df)
        .mark_line(strokeWidth=2.5, color="#059669")
        .encode(x=alt.X("t:Q", title="time t"), y=alt.Y("r(t):Q", title="radius r(t)"))
        .properties(title="Radius along the trajectory", width=340, height=240)
    )
    _r_min = _w0[0] ** 2 * _w0[3] / np.sqrt(_v0_sq)  # |angular momentum| / (m · speed)
    _peak = polar_volume_df["det, (x, v) chart"].max()
    if 0.0 < _t_star <= _ts[-1]:
        _run_note = (
            rf"In this run the particle is closest to the origin at $t^\ast = {_t_star:.2f}$, "
            rf"with $r_{{\min}} = {_r_min:.3f}$. The predicted peak is "
            rf"$r_0^2 / r_{{\min}}^2 = {_w0[0] ** 2 / _r_min**2:.3f}$. The measured peak is ${_peak:.3f}$."
        )
    elif _t_star <= 0.0:
        _run_note = (
            r"In this run $\dot r_0 \ge 0$, so the particle moves away from the origin from the start. "
            r"$r(t)$ only grows, and the velocity-chart volume factor only falls."
        )
    else:
        _run_note = (
            rf"In this run the closest approach is at $t^\ast = {_t_star:.2f}$, after the end of the "
            r"plotted interval. Both $r(t)$ and the volume factor are still moving toward their extremes."
        )

    _volume_caption = mo.md(
        r"""
    **Left: phase-volume factor.** Each curve is $\det D\Phi_t$. This is the factor by which the flow
    scales a small 4D volume of initial states. The blue curve uses the canonical chart
    $(r, \theta, p_r, p_\theta)$. It stays at $1$ for every initial state. This is Liouville's theorem.
    The orange curve uses the velocity chart $(r, \theta, \dot r, \dot\theta)$. The dashed gray curve
    is the prediction $r_0^2 / r(t)^2$, and the orange curve lies on it.
    """
    )
    _radius_caption = mo.md(
        rf"""
    **Right: radius.** The particle moves on a straight line, so $r(t)$ falls to the closest-approach
    distance $r_{{\min}}$ and then rises. The orange curve on the left peaks where this curve has its
    minimum, because the velocity-chart factor is $r_0^2 / r(t)^2$. Nothing in the motion compresses
    or expands phase space. The change comes only from $\det g = m^2 r^2$, which is small near the
    origin. Changing $\theta_0$ changes neither plot, because a free particle has rotational symmetry.

    {_run_note}
    """
    )
    # Each caption is capped at about the chart's rendered width (340 px plot + axis), so the text
    # wraps under its own chart. Columns wrap onto separate rows when the cell is too narrow for both.
    _caption_style = {"max-width": "400px"}
    mo.hstack(
        [
            mo.vstack([_volume_chart, _volume_caption.style(_caption_style)]),
            mo.vstack([_radius_chart, _radius_caption.style(_caption_style)]),
        ],
        justify="start",
        align="start",
        gap=2,
        wrap=True,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ---

    ## Appendix: Why the Lagrange-function step is valid (Gibbs' inequality)

    The Path A graph finds the MaxEnt distribution by setting the first variation of the Lagrange
    function to zero. As a proof, that step has gaps. Lagrange multipliers in infinite dimensions
    need a differentiable objective and independent constraints. The derivative of $-p\ln p$ is
    infinite at $p = 0$. And a stationary point is only a candidate: it does not prove that a
    maximum exists. The argument below proves the result directly and uses no derivatives. The
    Lagrange function tells you which form to try. Gibbs' inequality proves that the form is correct.

    **The candidate.** Let $p^*(x) = e^{-\sum_k \lambda_k f_k(x)}/Z$, with the multipliers
    $\lambda_k$ chosen so that $p^*$ satisfies the constraints $\langle f_k\rangle = c_k$. Then
    $\ln p^* = -\ln Z - \sum_k \lambda_k f_k$.

    **Step 1: the cross term is the same for every feasible distribution.** Let $p$ be any density
    that satisfies the same constraints. Then

    $$-\int p\ln p^*\,dx \;=\; \ln Z + \sum_k \lambda_k \int p\,f_k\,dx \;=\; \ln Z + \sum_k \lambda_k c_k \;=\; H[p^*] .$$

    The last equality is the same calculation with $p = p^*$. The result depends on $p$ only through
    the constraint values, because the constraints are linear in $p$.

    **Step 2: the entropy gap is a divergence.** Subtract $H[p] = -\int p\ln p\,dx$:

    $$H[p^*] - H[p] \;=\; \int p\ln p\,dx - \int p\ln p^*\,dx \;=\; \int p\ln\frac{p}{p^*}\,dx \;=\; D(p\,\Vert\,p^*) .$$

    $D$ is the Kullback–Leibler divergence, a measure of how far $p$ is from $p^*$.

    **Step 3: Gibbs' inequality.** $D(p\,\Vert\,p^*) \ge 0$, with equality only when $p = p^*$ almost
    everywhere. This follows from $\ln u \le u - 1$:

    $$-D(p\,\Vert\,p^*) \;=\; \int p\ln\frac{p^*}{p}\,dx \;\le\; \int p\Big(\frac{p^*}{p} - 1\Big)dx \;=\; 1 - 1 \;=\; 0 .$$

    So $H[p] \le H[p^*]$ for every density that satisfies the constraints, and $p^*$ is the unique
    maximum.

    **What the proof still needs.** It needs multipliers that make $Z$ finite and that reproduce the
    constraint values. This is assumption 4 of Path A. Sometimes no such multipliers exist. For
    example, take a density on $\mathbb R$ with mean $0$, variance $1$, and third moment
    $\gamma \ne 0$. The candidate $e^{-\lambda_3 x^3}$ cannot be normalized unless $\lambda_3 = 0$, and
    then the third moment is $0$. Densities with third moment $\gamma$ come as close as you like to
    the Gaussian's entropy but never reach it, so no maximum exists. For the Boltzmann and
    Maxwell–Boltzmann cases, $\beta > 0$ and $\lambda_2 > 0$ give a finite $Z$, so the proof applies.

    **Numerical check.** The cell below takes the constraints of the variance node: mean $0$ and
    variance $\sigma^2$. Then $p^*$ is the Gaussian. The check compares it with four other densities
    that satisfy the same constraints, and it asserts each step of the proof.
    """)


@app.cell
def _(alt, mo, np, pd):
    # Constraints for this check: mean 0 and variance σ². The MaxEnt solution p* is the Gaussian.
    _sigma = 1.0

    def _log_p_star(x):
        """ln p*(x) for the Gaussian, written out so it never underflows in the tails."""
        return -(x**2) / (2 * _sigma**2) - 0.5 * np.log(2 * np.pi * _sigma**2)

    def _log_q_laplace(x):
        """ln q(x) for the Laplace density with variance σ². A contrast reference, not the MaxEnt p*."""
        return -np.abs(x) / _b - np.log(2 * _b)

    _a = np.sqrt(12.0) * _sigma  # uniform width with variance σ²
    _b = _sigma / np.sqrt(2.0)  # Laplace scale with variance σ²
    _nu = 5.0  # Student-t degrees of freedom (variance is finite for ν > 2)
    _s = _sigma * np.sqrt((_nu - 2.0) / _nu)  # Student-t scale with variance σ²

    # Mixture with variance σ²: 90% narrow Gaussian plus 10% wide Gaussian. Most of its mass sits
    # near 0, so ⟨|x|⟩ is smaller than the Laplace value. It tests the "no guarantee" claim below.
    _eps, _s1 = 0.1, 0.5 * _sigma
    _s2 = np.sqrt((_sigma**2 - (1 - _eps) * _s1**2) / _eps)

    def _normal_pdf(x, s):
        return np.exp(-(x**2) / (2 * s**2)) / np.sqrt(2 * np.pi * s**2)

    # name -> (density, support, closed-form entropy or None). Each density has mean 0, variance σ².
    _candidates = {
        "Gaussian (p*)": (
            lambda x: np.exp(_log_p_star(x)),
            (-15 * _sigma, 15 * _sigma),
            0.5 * np.log(2 * np.pi * np.e * _sigma**2),
        ),
        "uniform": (lambda x: np.full_like(x, 1.0 / _a), (-_a / 2, _a / 2), np.log(_a)),
        "Laplace": (
            lambda x: np.exp(-np.abs(x) / _b) / (2 * _b),
            (-60 * _sigma, 60 * _sigma),
            1.0 + np.log(2 * _b),
        ),
        # Unnormalized here. The loop below normalizes it numerically.
        "Student-t, ν = 5": (
            lambda x: (1 + (x / _s) ** 2 / _nu) ** (-(_nu + 1) / 2),
            (-400 * _sigma, 400 * _sigma),
            None,
        ),
        "Gaussian mixture (90% narrow)": (
            lambda x: (1 - _eps) * _normal_pdf(x, _s1) + _eps * _normal_pdf(x, _s2),
            (-60 * _sigma, 60 * _sigma),
            None,
        ),
    }

    _H_star = 0.5 * np.log(2 * np.pi * np.e * _sigma**2)  # H[p*] = ln Z + Σ λ_k c_k
    _rows = []
    _norms = {}
    for _name, (_pdf, (_lo, _hi), _H_closed) in _candidates.items():
        _x = np.linspace(
            _lo, _hi, 800_001
        )  # odd count, so x = 0 (the Laplace kink) is a grid point
        _p = _pdf(_x)
        _norms[_name] = np.trapezoid(_p, _x)
        _p = _p / _norms[_name]
        _log_p = np.log(np.where(_p > 0, _p, 1.0))  # p ln p → 0 where p = 0
        _H = -np.trapezoid(_p * _log_p, _x)
        _cross = -np.trapezoid(_p * _log_p_star(_x), _x)  # -∫ p ln p*
        _D = np.trapezoid(_p * (_log_p - _log_p_star(_x)), _x)  # D(p ‖ p*)
        _cross_q = -np.trapezoid(_p * _log_q_laplace(_x), _x)  # -∫ p ln q, Laplace q
        _abs_mean = np.trapezoid(
            np.abs(_x) * _p, _x
        )  # ⟨|x|⟩, not fixed by the constraints
        _rows.append(
            {
                "distribution": _name,
                "mean": np.trapezoid(_x * _p, _x),
                "variance": np.trapezoid(_x**2 * _p, _x),
                "H[p]": _H,
                "H[p] closed form": np.nan if _H_closed is None else _H_closed,
                "−∫ p ln p*": _cross,
                "−∫ p ln q (Laplace q)": _cross_q,
                "⟨|x|⟩/b + ln 2b": _abs_mean / _b + np.log(2 * _b),
                "H[p*] − H[p]": _H_star - _H,
                "D(p ‖ p*)": _D,
            }
        )
    gibbs_df = pd.DataFrame(_rows)

    _tol = dict(rtol=0, atol=1e-6)
    _checks = {
        "every candidate satisfies the constraints (mean 0, variance σ²)": np.allclose(
            gibbs_df["mean"], 0.0, **_tol
        )
        and np.allclose(gibbs_df["variance"], _sigma**2, **_tol),
        "numerical H[p] matches the closed form, where one exists": np.allclose(
            gibbs_df.dropna()["H[p]"], gibbs_df.dropna()["H[p] closed form"], **_tol
        ),
        "step 1: −∫ p ln p* = H[p*] for every feasible p": np.allclose(
            gibbs_df["−∫ p ln p*"], _H_star, **_tol
        ),
        "contrast: −∫ p ln q = ⟨|x|⟩/b + ln 2b, and it changes from row to row": np.allclose(
            gibbs_df["−∫ p ln q (Laplace q)"], gibbs_df["⟨|x|⟩/b + ln 2b"], **_tol
        )
        and gibbs_df["−∫ p ln q (Laplace q)"].std() > 1e-2,
        "no guarantee for q: the mixture's −∫ p ln q is below H[q], the Laplace row's value": bool(
            gibbs_df.set_index("distribution").loc[
                "Gaussian mixture (90% narrow)", "−∫ p ln q (Laplace q)"
            ]
            < gibbs_df.set_index("distribution").loc["Laplace", "H[p]"]
        ),
        "step 2: H[p*] − H[p] = D(p ‖ p*)": np.allclose(
            gibbs_df["H[p*] − H[p]"], gibbs_df["D(p ‖ p*)"], **_tol
        ),
        "step 3: D(p ‖ p*) ≥ 0, and = 0 only for p*": bool(
            (gibbs_df["D(p ‖ p*)"].iloc[1:] > 1e-3).all()
            and abs(gibbs_df["D(p ‖ p*)"].iloc[0]) < 1e-9
        ),
    }
    for _k, _ok in _checks.items():
        print(f"{_ok!s:5}  {_k}")
    assert all(_checks.values())

    _xs = np.linspace(-4 * _sigma, 4 * _sigma, 801)
    _curves = []
    for _name, (_pdf, (_lo, _hi), _) in _candidates.items():
        _inside = (_xs >= _lo) & (_xs <= _hi)
        _curves.append(
            pd.DataFrame(
                {
                    "x": _xs,
                    "density": np.where(_inside, _pdf(_xs), 0.0) / _norms[_name],
                    "distribution": _name,
                }
            )
        )
    _density_chart = (
        alt.Chart(pd.concat(_curves))
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("x:Q", title="x  (in units of σ)"),
            y=alt.Y("density:Q", title="density p(x)"),
            # Color and dash encode the same field with the same legend, so Vega-Lite merges them
            # into one legend. The legend draws short lines, so the mixture's dashes show there too.
            color=alt.Color(
                "distribution:N",
                scale=alt.Scale(
                    domain=list(_candidates),
                    range=["#2563eb", "#d97706", "#059669", "#9333ea", "#ec4899"],
                ),
                legend=alt.Legend(
                    symbolType="stroke", symbolStrokeWidth=3, symbolSize=300
                ),
            ),
            strokeDash=alt.StrokeDash(
                "distribution:N",
                scale=alt.Scale(
                    domain=list(_candidates),
                    range=[[1, 0], [1, 0], [1, 0], [1, 0], [6, 4]],
                ),
                legend=alt.Legend(
                    symbolType="stroke", symbolStrokeWidth=3, symbolSize=300
                ),
            ),
            tooltip=["distribution", "x", "density"],
        )
        .properties(
            title="Five densities with mean 0 and variance σ²", width=420, height=260
        )
    )
    _table = mo.ui.table(
        gibbs_df.drop(columns=["mean", "⟨|x|⟩/b + ln 2b"]).round(6),
        selection=None,
        show_column_summaries=False,
    )
    _caption = mo.md(
        r"""
    **The plot** shows five densities with the same mean and the same variance. They satisfy the
    same two constraints, but their shapes differ. The dashed pink curve is the Gaussian mixture. It
    has a tall, narrow peak at $0$ and wide, low tails. The narrow peak makes
    $\langle\lvert x\rvert\rangle$ small, and the wide tails bring the variance back up to
    $\sigma^2$. This shape matters in the last paragraph below.

    **The table** shows the three steps of the proof. The column $-\int p\ln p^*$ is the same for
    every row, which is step 1. The columns $H[p^*] - H[p]$ and $D(p\,\Vert\,p^*)$ are equal in each
    row, which is step 2. Every value of $D$ is positive except for the Gaussian itself, which is
    step 3. So the Gaussian has the largest entropy of the five. The uniform density, which is the
    least like a Gaussian, has the largest gap.

    **Why step 1 gives one value for every row.** For the Gaussian,
    $\ln p^* = -x^2/2\sigma^2 - \tfrac12\ln 2\pi\sigma^2$. So the cross term needs only
    $\langle x^2\rangle$, and the constraint fixes that average at $\sigma^2$ in every row. In
    general, $\ln p^*$ is a linear combination of the constraint functions, so the cross term
    depends on $p$ only through the constrained averages.

    **The contrast column.** The column $-\int p\ln q$ uses the Laplace density $q$ as the reference
    in place of $p^*$. Then $\ln q = -\lvert x\rvert/b - \ln 2b$, so the cross term needs
    $\langle\lvert x\rvert\rangle$. The constraints do not fix that average, so the column changes
    from row to row. Step 1 fails for $q$, and the proof does not go through. The Laplace density is
    the maximizer only under a constraint on $\langle\lvert x\rvert\rangle$.

    **The cross term as a code length.** $-\int p\ln p^*$ is the average number of nats (the
    natural-log unit of information) needed to encode samples from $p$ with a code designed for
    $p^*$. The MaxEnt code costs the same for every distribution that satisfies the constraints, so
    no feasible distribution can make it perform worse. The extra cost of using the code for $p^*$
    when the samples come from $p$ is $D(p\,\Vert\,p^*)$, the last column. A code designed for the
    Laplace density has no such guarantee. Its cost depends on a property of $p$ that the
    constraints leave free.

    **The Laplace code has no guarantee in either direction.** In the first four rows the Laplace
    column is lowest in the Laplace row, where it equals the Laplace entropy $H[q]$. The constraints
    do not make this happen. A density with variance $\sigma^2$ can have a smaller
    $\langle\lvert x\rvert\rangle$ than the Laplace value $b = \sigma/\sqrt2$, for example by putting
    most of its mass near $0$ and a little far out. The mixture row is such a density. Its
    $\langle\lvert x\rvert\rangle$ is about $0.58\,\sigma$, so the Laplace code costs it less than
    $H[q]$. For other densities the same code costs more, as the uniform row shows. The cost of the
    Laplace code goes up or down with a property that the constraints do not control. The cost of
    the MaxEnt code is the same for every row.
    """
    ).style({"max-width": "640px"})
    mo.vstack([_density_chart, _table, _caption])


if __name__ == "__main__":
    app.run()
