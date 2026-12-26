# ================================================================
# Code 1: Single-Pauli optimization and asymptotic analysis
# for randomized complete three-uniform hypergraph states
#
# Reproduces the finite-size numerical results and Figure 1 of:
# "Exact Asymptotic Switching of the Optimal Single-Pauli
# Detection Value in Randomized Complete Three-Uniform
# Hypergraph States"
#
# Implements the single-Pauli optimization, finite-size
# crossing analysis, and asymptotic branch comparison.
#
# Requirements:
#   numpy
#   scipy
#   pandas
#   matplotlib
#
# Outputs:
#   Figure 1 (PDF, PNG, SVG)
#   Table I (CSV, LaTeX)
# ================================================================

import math
from functools import lru_cache

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import brentq

# ------------------------------------------------
# 1. Exact permutation-reduced Pauli expectation
# ------------------------------------------------

def C(n, r):
    return math.comb(n, r) if 0 <= r <= n else 0


@lru_cache(maxsize=None)
def kraw(N, j, w):
    lo = max(0, w - (N - j))
    hi = min(j, w)
    return sum(
        (-1) ** s * C(j, s) * C(N - j, w - s)
        for s in range(lo, hi + 1)
    )


def D3(r, u, v):
    return C(u + v, 3) + C(r - u + v, 3) - 2 * C(v, 3)


def pauli_type_expectation(n, p, r, b, z):
    q = 1.0 - 2.0 * p
    s = 0.0
    for u in range(r + 1):
        A = kraw(r, b, u)
        if A == 0:
            continue
        for v in range(n - r + 1):
            B = kraw(n - r, z, v)
            if B == 0:
                continue
            s += A * B * (q ** D3(r, u, v))
    val = (1j ** b) * s / (2.0 ** n)
    if abs(val.imag) < 1e-13:
        return float(val.real)
    return val


# ------------------------------------------------
# 2. Global and weight-two branches
# ------------------------------------------------

def global_type(n):
    if n % 2 != 0:
        raise ValueError("n must be even")
    if n % 4 == 2:
        return (n, 0, 0)      # X^{\otimes n}
    else:
        return (n, n, 0)      # Y^{\otimes n}


def global_readout(n, p):
    return abs(pauli_type_expectation(n, p, *global_type(n)))


def xx(n, p):
    return abs(pauli_type_expectation(n, p, 2, 0, 0))


def yy(n, p):
    return abs(pauli_type_expectation(n, p, 2, 2, 0))


def weight_two_branch(n, p):
    return max(xx(n, p), yy(n, p))


def scaled_p(n, c):
    return 1.0 - c / C(n, 3)


# ------------------------------------------------
# 3. Full Pauli-class optimization for small n
# ------------------------------------------------

def best_type(n, p, exclude_global=False):
    best_value = -1.0
    best_type_found = None
    for r in range(1, n + 1):
        if exclude_global and r == n:
            continue
        for b in range(0, r + 1, 2):
            for z in range(n - r + 1):
                value = abs(pauli_type_expectation(n, p, r, b, z))
                if value > best_value + 1e-13:
                    best_value = value
                    best_type_found = (r, b, z)
    return best_value, best_type_found


# ------------------------------------------------
# 4. Finite-size crossing of global and weight-two branches
# ------------------------------------------------

def branch_crossing(n, c_max=6.0):
    M = C(n, 3)

    def f(c):
        p = 1.0 - c / M
        return global_readout(n, p) - weight_two_branch(n, p)

    a = 0.05
    fa = f(a)
    x = a + 0.05
    while x <= c_max:
        fx = f(x)
        if fa * fx <= 0:
            return brentq(f, a, x, xtol=1e-13, rtol=1e-13)
        a, fa = x, fx
        x += 0.05
    raise RuntimeError(f"No branch crossing found for n={n} within c <= {c_max}.")


# ------------------------------------------------
# 5. Main numerical audit
# ------------------------------------------------

c_star = 2.0 * math.log(2.0)

# All points shown in Panel (b) and in Table I (now including n = 6)
n_plot = [6, 8, 10, 12, 14, 20, 30, 40, 60, 80, 120]

# Values currently listed in the manuscript table (consistency check)
published_values = {
    6:   2.900431,
    8:   2.955419,
    10:  2.657614,
    12:  2.408551,
    14:  2.227494,
    20:  1.922225,
    30:  1.715127,
    40:  1.622605,
    60:  1.537221,
    80:  1.497093,
    120: 1.458603,
}

c_cross = {n: branch_crossing(n) for n in n_plot}

print("=" * 78)
print("FINAL NUMERICAL AUDIT")
print("=" * 78)
print(f"\nc_* = 2 ln 2 = {c_star:.15f}")

print("\n[1] Check against the values listed in the manuscript table")
max_diff = 0.0
for n, ref in published_values.items():
    computed = c_cross[n]
    diff = abs(computed - ref)
    max_diff = max(max_diff, diff)
    print(f"n={n:3d}: computed={computed:.12f}, "
          f"manuscript={ref:.6f}, difference={diff:.3e}")
assert max_diff < 1e-5
print(f"\nPASS: maximum deviation = {max_diff:.3e}")

# Monotonicity check (c_6 < c_8 is expected; decrease only for n >= 8)
print("\n[1b] Monotonicity of c_n")
vals = [c_cross[n] for n in n_plot]
for n1, n2, v1, v2 in zip(n_plot[:-1], n_plot[1:], vals[:-1], vals[1:]):
    print(f"  c_{n1} = {v1:.6f} -> c_{n2} = {v2:.6f}  "
          f"({'decrease' if v2 < v1 else 'INCREASE'})")


# ------------------------------------------------
# 6. Full small-n optimizer audit
# ------------------------------------------------

print("\n[2] Full Pauli-class optimization for n=6,8,10,12")
for n in [6, 8, 10, 12]:
    print(f"\n--- n = {n} ---")
    for c in [0.5, 1.0, 2.0, 3.0]:
        p = scaled_p(n, c)
        best_value, best_pauli = best_type(n, p)
        print(f"c={c:3.1f} | best={best_value:.10f} {best_pauli} | "
              f"global={global_readout(n, p):.10f} | "
              f"weight2={weight_two_branch(n, p):.10f}")


# ------------------------------------------------
# 7. Asymptotic branch audit
# ------------------------------------------------

print("\n[3] Fixed-c convergence of the two branches")
for c in [1.0, c_star, 2.0, 3.0]:
    print(f"\nc={c:.12f}, target global={math.exp(-c/2):.12f}")
    for n in [20, 40, 80, 160, 320]:
        p = scaled_p(n, c)
        print(f"  n={n:3d}: global={global_readout(n, p):.12f}, "
              f"weight2={weight_two_branch(n, p):.12f}")


# ------------------------------------------------
# 8. Table
# ------------------------------------------------

df = pd.DataFrame({
    "n": n_plot,
    "c_n": [c_cross[n] for n in n_plot],
})
df["c_n_minus_cstar"] = df["c_n"] - c_star

print("\n[4] Final table used by Figure 1")
print(df.to_string(
    index=False,
    formatters={
        "c_n": lambda x: f"{x:.12f}",
        "c_n_minus_cstar": lambda x: f"{x:+.12f}",
    },
))

df.to_csv("fig1_finite_crossing.csv", index=False)

latex_table = df.copy()
latex_table["c_n"] = latex_table["c_n"].map(lambda x: f"{x:.6f}")
latex_table["c_n_minus_cstar"] = latex_table["c_n_minus_cstar"].map(
    lambda x: f"{x:.6f}"
)
latex_body = latex_table[["n", "c_n", "c_n_minus_cstar"]].to_latex(
    index=False,
    header=["$n$", "$c_n$", "$c_n-2\\ln2$"],
    escape=False,
)
with open("fig1_finite_crossing_table.tex", "w", encoding="utf-8") as f:
    f.write(latex_body)


# ------------------------------------------------
# 9. Publication-quality figure
# ------------------------------------------------

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "stix",
    "font.size": 10.5,
    "axes.linewidth": 1.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})

CSTAR_LABEL = r"$c_\ast$"

fig, (axA, axB) = plt.subplots(
    1, 2, figsize=(7.2, 3.35), constrained_layout=True
)

# ---------------- Panel (a) ----------------
c_vals = np.linspace(0.0, 3.2, 1200)

axA.plot(c_vals, np.exp(-c_vals / 2.0), lw=1.8,
         label=r"Global branch: $e^{-c/2}$")
axA.plot(c_vals, np.full_like(c_vals, 0.5), lw=1.8, ls="--",
         label=r"Non-global limit: $1/2$")

axA.plot([c_star, c_star], [0.0, 0.5], color="0.5", ls=":", lw=1.0)
axA.plot([0.0, c_star], [0.5, 0.5], color="0.5", ls=":", lw=1.0)
axA.scatter([c_star], [0.5], color="black", s=28, zorder=5)

axA.set_xlim(0, 3.2)
axA.set_ylim(0, 1.05)
axA.set_xlabel(r"$c$")
axA.set_ylabel(r"$D_{\mathrm{P}}$")
axA.set_xticks([0, 1, c_star, 2, 3])
axA.set_xticklabels(["0", "1", CSTAR_LABEL, "2", "3"])
axA.legend(loc="upper right", frameon=False, fontsize=8, handlelength=2.2)
axA.annotate("(a)", xy=(0.03, 0.96), xycoords="axes fraction",
             fontsize=12, ha="left", va="top", fontweight="bold")

# ---------------- Panel (b) ----------------
n_all = np.array(n_plot, dtype=float)
c_all = np.array([c_cross[n] for n in n_plot], dtype=float)

# guide to the eye
axB.plot(n_all, c_all, lw=1.2, color="0.45", zorder=1)

# all points: one common marker, no legend
axB.scatter(n_all, c_all, color="black", s=42, zorder=3)

# asymptotic limit
axB.axhline(c_star, color="0.65", ls="--", lw=1.5, zorder=0)
axB.text(60.0, c_star - 0.04, r"$c_\ast=2\ln 2$",
         va="top", ha="left", fontsize=9)

axB.set_xlim(4, 125)
axB.set_ylim(1.25, 3.10)
axB.set_xlabel(r"$n$")
axB.set_ylabel(r"$c_n$")

# panel label at upper right (no legend there now; away from n=6 point)
axB.annotate("(b)", xy=(0.97, 0.96), xycoords="axes fraction",
             fontsize=12, ha="right", va="top", fontweight="bold")

# ---------------- Save ----------------
fig.savefig("fig1_transition.pdf", bbox_inches="tight", pad_inches=0.03)
fig.savefig("fig1_transition.png", dpi=600, bbox_inches="tight", pad_inches=0.03)
fig.savefig("fig1_transition.svg", bbox_inches="tight", pad_inches=0.03)
plt.show()

print("\n" + "=" * 78)
print("FILES CREATED")
print("=" * 78)
for name in ["fig1_transition.pdf", "fig1_transition.png",
             "fig1_transition.svg", "fig1_finite_crossing.csv",
             "fig1_finite_crossing_table.tex"]:
    print(name)
print("\nCHECK: all 11 points (n=6..120) are plotted with one marker style.")