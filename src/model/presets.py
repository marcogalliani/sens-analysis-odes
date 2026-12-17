"""Model presets: a model structure, its default operating point and its default study.

A preset fixes which SB structure is explored (structural constants such as m = 0), the slider
ranges and defaults of the remaining parameters, the time scale, and the default experimental
setting (temperatures, sampling, benchmark designs, prediction target). Everything downstream works
on the common SB parameter vector θ = [k_ref, Ea, m, n, L0, C0, IC], so adding a preset never
touches the estimators or the design tools.
"""

from dataclasses import dataclass, field

import numpy as np

from .sb import R_GAS


@dataclass(frozen=True)
class Slider:
    lo: float
    hi: float
    default: float
    step: float
    label: str
    help: str | None = None
    is_int: bool = False


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    summary: str                         # markdown, shown in the sidebar
    parameterisations: tuple             # admissible keys of model.PARAMETERISATIONS
    ic_modes: tuple                      # admissible IC choices: "free", "eps", "zero"
    default_ic: str
    constants: dict                      # structural constants, e.g. {"m": 0.0}: never estimated
    sliders: dict                        # name → Slider (names: m n L0 C0 alpha0 log_eps Ea_kJ lnA k1 k2)
    rate_inputs: str                     # "lnA_Ea": ln A and Ea [kJ/mol]; "k1_k2": AccelStab's k1, k2
    T_star: float                        # internal base temperature of θ's k_ref [°C], not an input:
                                         # the reported k_ref sits at the design's optimal T_ref
    time_unit: str
    t_h: float                           # duration of the study
    n_state: Slider                      # state nodes per temperature
    temps: tuple                         # temperatures known to the design editor [°C]
    temps_on: tuple                      # the included ones
    n_samples: int                       # uniform samples per temperature for new temperatures
    t_pred: float                        # prediction target: time …
    T_pred: float                        # … and temperature [°C] (the storage condition)
    sigma: float                         # measurement noise SD (absolute prediction SDs only)
    oed: dict                            # optimal-design defaults
    rate_mode: str = "k"                 # default rate parameter (reparam.RATE_MODES)
    names: dict = field(default_factory=dict)    # plain display names overriding the defaults
    latex: dict = field(default_factory=dict)    # LaTeX symbols overriding the defaults
    benchmarks: dict = field(default_factory=dict)   # name → (temperatures, sampling times)
    initial_design: str | None = None    # benchmark loaded as the starting design
    refine: int = 10                     # RK4 substeps per state interval
    log_lam: Slider = Slider(-3.0, 6.0, 0.0, 0.25, "log₁₀ λ")   # tracking-penalty weight
    # LaTeX of the model, shown above the design (no $). Keys:
    #   "sliders"      k(T) as the sliders define it (the physics)
    #   "model"        {rate mode: [lines]} the rate law in the reported parameterisation, then
    #                  optionally its closed-form solution
    #   "observation"  y in terms of α
    #   "ic"           {IC mode: line}
    #   "reported"     {rate mode: [lines]} the reported parameters in terms of k(T), Ea
    #   "notes"        {rate mode: plain text} optional remarks
    # every rate mode of reparam.RATE_MODES and every IC mode of the preset needs an entry
    equations: dict = field(default_factory=dict)

    def rate_from_inputs(self, values, T_star):
        """(k_ref at T*, Ea [J/mol]) from the slider values: k(T) = A·exp(−Ea/(R·T))."""
        if self.rate_inputs == "k1_k2":
            lnA, Ea = values["k1"], values["k2"] * R_GAS
        else:
            lnA, Ea = values["lnA"], values["Ea_kJ"] * 1e3
        return float(np.exp(lnA - Ea / (R_GAS * (T_star + 273.15)))), float(Ea)


DISPLAY_NAMES = {"kref": "k_ref", "Ea": "Ea", "m": "m", "n": "n", "L0": "L0", "C0": "C0",
                 "alpha0": "α0", "Y0": "Y0", "eps": "ε"}


TREF = r"T_\mathrm{ref}"


def _arr(T0):
    """LaTeX of the Arrhenius factor exp[−Ea/R·(1/T − 1/T0)]."""
    return (r"\exp\!\left[-\frac{E_a}{R}\left(\frac{1}{T}-\frac{1}{" + T0
            + r"}\right)\right]")


SB = Preset(
    key="sb",
    title="Šesták–Berggren (two exponents)",
    summary="dα/dt = k(T)·αᵐ(1−α)ⁿ, y = C0 − (C0−L0)·α, with an Arrhenius rate "
            "k(T) = A·exp(−Ea/(R·T)).",
    parameterisations=("alpha",),
    ic_modes=("free", "eps"),
    default_ic="eps",
    constants={},
    sliders={
        "m": Slider(0.20, 2.00, 0.70, 0.05, "m"),
        "n": Slider(0.20, 2.50, 1.30, 0.05, "n"),
        "L0": Slider(0.02, 0.50, 0.20, 0.02, "L0"),
        "C0": Slider(0.70, 1.50, 1.00, 0.02, "C0"),
        "alpha0": Slider(0.005, 0.50, 0.05, 0.005, "α0",
                         "Initial conversion fraction α(0), an independent parameter in (0, 1). "
                         "α = 0 is a root of the SB rhs, so α0 must stay positive."),
        "log_eps": Slider(-6.0, -1.0, -3.0, 0.25, "log₁₀ ε",
                          "Known, fixed gap of the initial condition from the root of the rhs "
                          "(α = 0 ⇔ y = C0), as a conversion fraction. Not estimated."),
        "Ea_kJ": Slider(20.0, 90.0, 50.0, 2.0, "Ea [kJ/mol]"),
        # default: k(21 °C) = 2.5 at Ea = 50 kJ/mol
        "lnA": Slider(10.0, 35.0, 21.36, 0.01, "ln A",
                      "Log pre-exponential factor of k(T) = A·exp(−Ea/(R·T)). With Ea it fixes "
                      "the kinetics at every temperature, so changing the design never changes "
                      "the system. At fixed A, raising Ea slows every temperature down."),
    },
    rate_inputs="lnA_Ea",
    T_star=21.0,
    time_unit="",
    t_h=8.0,
    n_state=Slider(10, 80, 40, 5, "State nodes per temperature", is_int=True),
    temps=tuple(round(float(T), 1) for T in np.linspace(5.0, 37.0, 6)),
    temps_on=tuple(round(float(T), 1) for T in np.linspace(5.0, 37.0, 6)),
    n_samples=10,
    t_pred=16.0, T_pred=5.0, sigma=0.01,
    oed={"crit": "D", "budget": 60, "max_temps": 6, "max_rep": 1, "Tlo": 5.0, "Thi": 45.0,
         "Tstep": 2.5, "every": 1},
    equations={
        "sliders": r"k(T) = A\,\exp\!\left(-\frac{E_a}{RT}\right)",
        "model": {
            "k": [r"\frac{d\alpha}{dt} = k_\mathrm{ref}\," + _arr(TREF)
                  + r"\,\alpha^{m}(1-\alpha)^{n}"],
            "single": [r"\frac{d\alpha}{dt} = r\," + _arr("T_r")
                       + r"\left(\frac{\alpha}{\alpha_r}\right)^{m}"
                         r"\left(\frac{1-\alpha}{1-\alpha_r}\right)^{n}"],
            "two": [r"\frac{d\alpha}{dt} = r\," + _arr("T_r")
                    + r"\left(\frac{\alpha}{\alpha_r}\right)^{m}"
                      r"\left(\frac{1-\alpha}{1-\alpha_s}\right)^{n}"],
            "lnA": [r"\frac{d\alpha}{dt} = e^{\,k_1 - k_2/T}\,\alpha^{m}(1-\alpha)^{n}"],
            "plain": [r"\frac{d\alpha}{dt} = A\,e^{-E_a/(RT)}\,\alpha^{m}(1-\alpha)^{n}"],
        },
        "observation": r"y = C_0 - (C_0 - L_0)\,\alpha",
        "ic": {"free": r"\alpha(0) = \alpha_0",
               "eps": r"\alpha(0) = \varepsilon\ \text{(known)}"},
        "reported": {
            "k": [r"k_\mathrm{ref} = k(T_\mathrm{ref}) = A\,e^{-E_a/(R\,T_\mathrm{ref})}"],
            "single": [r"r = k(T_r)\,\alpha_r^{m}(1-\alpha_r)^{n}"
                       r" = \left.\frac{d\alpha}{dt}\right|_{\alpha_r,\,T_r}"],
            "two": [r"r = k(T_r)\,\alpha_r^{m}(1-\alpha_s)^{n}"],
            "lnA": [r"k_1 = \ln A,\quad k_2 = E_a/R"],
            "plain": [r"A,\ E_a\ \text{as in } k(T) = A\,e^{-E_a/(RT)}"],
        },
        "notes": {
            "plain": "No reference point: A is the rate extrapolated to 1/T = 0, far outside "
                     "the data, so it is strongly correlated with Ea.",
            "two": "r is a rate scale, not the rate at one conversion: α_r and α_s are chosen "
                   "separately, to decorrelate r from m and from n.",
        },
    },
)


def _factorial(temps, months):
    return (tuple(float(T) for T in temps), tuple(m / 12 for m in months))


ACCELSTAB = Preset(
    key="accelstab",
    title="AccelStab one-exponent (docs/examples)",
    summary="y = c0·(1 − (1−k3)·t·e^{k1 − k2/T})^{1/(1−k3)}: the SB α-model with m = 0, L0 = 0 and α(0) = 0, "
            "time in years. Ea = k2·R and k_ref = e^{k1 − k2/T}.",
    parameterisations=("alpha",),
    ic_modes=("zero",),
    default_ic="zero",
    constants={"m": 0.0, "L0": 0.0},
    sliders={
        "n": Slider(0.5, 6.0, 3.0, 0.1, "k3 (reaction order n)"),
        "C0": Slider(50.0, 150.0, 100.0, 1.0, "c0 (initial value C0)"),
        "k1": Slider(35.0, 55.0, 45.0, 0.25, "k1 = ln A",
                     "Log pre-exponential factor of k(T) = exp(k1 − k2/T), rate per year."),
        "k2": Slider(8000.0, 18000.0, 12900.0, 100.0, "k2 = Ea/R [K]",
                     "Activation energy over the gas constant."),
    },
    rate_inputs="k1_k2",
    T_star=20.0,
    time_unit="years",
    t_h=0.5,
    n_state=Slider(4, 121, 7, 1, "State nodes per temperature", is_int=True,
                   help="7 nodes on half a year = monthly pulls, the candidate grid of the "
                        "R example. Finer grids refine the tracking penalty; candidate times can "
                        "stay monthly (optimal design → candidate times every k nodes)."),
    temps=(5.0, 15.0, 25.0, 30.0, 35.0),
    temps_on=(5.0, 15.0, 25.0, 35.0),
    n_samples=7,
    t_pred=3.0, T_pred=5.0, sigma=5.0,
    oed={"crit": "D", "budget": 28, "max_temps": 7, "max_rep": 0, "Tlo": 5.0, "Thi": 35.0,
         "Tstep": 5.0, "every": 1},
    rate_mode="lnA",
    names={"n": "k3", "C0": "c0"},
    latex={"n": r"$k_3$", "C0": r"$c_0$"},
    benchmarks={"DOE1": _factorial((5, 15, 25, 35), range(7)),
                "DOE2": _factorial((15, 25, 30, 35), range(7))},
    initial_design="DOE1",
    refine=40,      # k(35 °C) ≈ 23/year on monthly intervals: 10 substeps leave |Δρ| ≈ 2e-5
    # the α-space data term carries (C0 − L0)² = 1e4: λ = 1e4 here weighs like λ = 1 on a unit scale
    log_lam=Slider(-2.0, 10.0, 4.0, 0.25, "log₁₀ λ"),
    equations={
        "sliders": r"k(T) = e^{\,k_1 - k_2/T}",
        "model": {
            "k": [r"\frac{d\alpha}{dt} = k_\mathrm{ref}\," + _arr(TREF)
                  + r"\,(1-\alpha)^{k_3}",
                  r"\Rightarrow\ y(t) = c_0\left[1-(1-k_3)\,k_\mathrm{ref}\," + _arr(TREF)
                  + r"\,t\right]^{\frac{1}{1-k_3}}"],
            "single": [r"\frac{d\alpha}{dt} = r\," + _arr("T_r")
                       + r"\left(\frac{1-\alpha}{1-\alpha_r}\right)^{k_3}",
                       r"\Rightarrow\ y(t) = c_0\left[1-(1-k_3)\,\frac{r}{(1-\alpha_r)^{k_3}}\,"
                       + _arr("T_r") + r"\,t\right]^{\frac{1}{1-k_3}}"],
            "two": [r"\frac{d\alpha}{dt} = r\," + _arr("T_r")
                    + r"\left(\frac{1-\alpha}{1-\alpha_s}\right)^{k_3}",
                    r"\Rightarrow\ y(t) = c_0\left[1-(1-k_3)\,\frac{r}{(1-\alpha_s)^{k_3}}\,"
                    + _arr("T_r") + r"\,t\right]^{\frac{1}{1-k_3}}"],
            "lnA": [r"\frac{d\alpha}{dt} = e^{\,k_1 - k_2/T}\,(1-\alpha)^{k_3}",
                    r"\Rightarrow\ y(t) = c_0\left[1-(1-k_3)\,t\,e^{\,k_1 - k_2/T}"
                    r"\right]^{\frac{1}{1-k_3}}"],
            "plain": [r"\frac{d\alpha}{dt} = A\,e^{-E_a/(RT)}\,(1-\alpha)^{k_3}",
                      r"\Rightarrow\ y(t) = c_0\left[1-(1-k_3)\,A\,e^{-E_a/(RT)}\,t"
                      r"\right]^{\frac{1}{1-k_3}}"],
        },
        "observation": r"y = c_0\,(1-\alpha)",
        "ic": {"zero": r"\alpha(0) = 0"},
        "reported": {
            "k": [r"k_\mathrm{ref} = k(T_\mathrm{ref}) = e^{\,k_1 - k_2/T_\mathrm{ref}}",
                  r"E_a = R\,k_2"],
            "single": [r"r = k(T_r)\,(1-\alpha_r)^{k_3}"
                       r" = \left.\frac{d\alpha}{dt}\right|_{\alpha_r,\,T_r}",
                       r"E_a = R\,k_2"],
            "two": [r"r = k(T_r)\,(1-\alpha_s)^{k_3}", r"E_a = R\,k_2"],
            "lnA": [r"k_1 = \ln A,\quad k_2 = E_a/R"],
            "plain": [r"A = e^{k_1},\quad E_a = R\,k_2"],
        },
        "notes": {
            "plain": "No reference point: A is the rate extrapolated to 1/T = 0, far outside "
                     "the data, so it is strongly correlated with Ea.",
            "two": "With m = 0 there is a single shape parameter k3, so the two-reference form "
                   "reduces to one reference conversion α_s (α_r drops out).",
        },
    },
)


PRESETS = {p.key: p for p in (SB, ACCELSTAB)}
