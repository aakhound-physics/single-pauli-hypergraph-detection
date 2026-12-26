
# ================================================================
# Code 2: Helstrom comparison and trace-norm evaluation
# for randomized complete three-uniform hypergraph states
#
# Reproduces Table II of:
# "Exact Asymptotic Switching of the Optimal Single-Pauli
# Detection Value in Randomized Complete Three-Uniform
# Hypergraph States"
#
# Implements Eqs. (38)-(40) of the revised manuscript.
#
# Evaluates the Helstrom success probability using the trace
# norm of the generally non-symmetric matrix B, calculated
# as the sum of its singular values.
#
# Uses the optimized single-Pauli values obtained from Code 1
# for comparison with the Helstrom measurement.
#
# Requirements:
#   numpy
#   scipy
#   pandas
#
# Outputs:
#   table_II_helstrom.csv
#   table_II_helstrom.tex
# ================================================================

import math
import numpy as np
import pandas as pd
from scipy.linalg import svdvals


# ------------------------------------------------
# 1. Reference single-Pauli values from Code 1
# ------------------------------------------------
# These are the optimized D_P values obtained from the
# exhaustive Pauli-class optimization in Code 1.
#
# P_succ^(1P) = 1/2 + D_P/2
#
# If Code 1 is updated, these values should be updated
# accordingly.

PAULI_VALUES = {
    (6,  2.0): 0.4124929472,
    (6,  3.0): 0.2794352632,

    (8,  2.0): 0.3992413255,
    (8,  3.0): 0.2630488961,

    (10, 2.0): 0.3902142384,
    (10, 3.0): 0.2740922368,

    (12, 2.0): 0.3844502021,
    (12, 3.0): 0.2886124969,
}


# Published Helstrom values in Table II.
# Used only as numerical consistency checks.

PUBLISHED_HELSTROM = {
    (6,  2.0): 0.831596,
    (6,  3.0): 0.780870,

    (8,  2.0): 0.858782,
    (8,  3.0): 0.810247,

    (10, 2.0): 0.879405,
    (10, 3.0): 0.834509,

    (12, 2.0): 0.895170,
    (12, 3.0): 0.854015,
}


# ------------------------------------------------
# 2. Binomial coefficients
# ------------------------------------------------

def binom2(k):
    """Return C(k,2), elementwise for a NumPy array."""
    return k * (k - 1) // 2


def binom3(k):
    """Return C(k,3), elementwise for a NumPy array."""
    return k * (k - 1) * (k - 2) // 6


# ------------------------------------------------
# 3. Hamming weights and intersection weights
# ------------------------------------------------

def hamming_weight_table(number_of_bits):
    """
    Return the Hamming weights of all binary strings
    of length number_of_bits.
    """
    dimension = 1 << number_of_bits

    return np.array(
        [i.bit_count() for i in range(dimension)],
        dtype=np.int16
    )


# ------------------------------------------------
# 4. Construct the matrix B from Eq. (40)
# ------------------------------------------------

def construct_B(n, c):
    """
    Construct the 2^(n-1) x 2^(n-1) matrix B.

    Eq. (40):
    
    B[u,v] = 2^(-n) q_n^N(u,v),

    where

    N(u,v) = C(|v|,2) + C(|u|,3) + C(|v|,3)
             - 2 C(|u intersection v|,3),

    and

    q_n = 1 - 2c/C(n,3).

    The matrix is generally non-symmetric.
    """

    if n < 3:
        raise ValueError("n must be at least 3.")

    M = math.comb(n, 3)
    q = 1.0 - 2.0 * c / M

    if not (0.0 <= q <= 1.0):
        raise ValueError(
            f"Invalid q_n={q:.8f} for n={n}, c={c}."
        )

    number_of_bits = n - 1
    dimension = 1 << number_of_bits

    # Binary strings indexing the rows and columns.
    states = np.arange(dimension, dtype=np.uint16)

    # Hamming weights |u| and |v|.
    weights = hamming_weight_table(number_of_bits)

    # Hamming weights |u intersection v|.
    intersections = np.bitwise_and(
        states[:, None],
        states[None, :]
    )

    intersection_weights = hamming_weight_table(
        number_of_bits
    )[intersections]

    # Exponent in Eq. (40).
    #
    # Rows correspond to u and columns correspond to v.
    exponent = (
        binom2(weights)[None, :]
        + binom3(weights)[:, None]
        + binom3(weights)[None, :]
        - 2 * binom3(intersection_weights)
    )

    if np.any(exponent < 0):
        raise ArithmeticError(
            "A negative exponent was encountered."
        )

    # Matrix elements of B.
    B = np.power(
        q,
        exponent,
        dtype=np.float64
    ) / (2.0 ** n)

    return B


# ------------------------------------------------
# 5. Helstrom success probability from Eq. (39)
# ------------------------------------------------

def helstrom_success_probability(n, c):
    """
    Calculate

        P_succ^(H) = 1/2 + ||B||_1,

    where ||B||_1 is the trace norm, i.e. the sum
    of the singular values of B.
    """

    B = construct_B(n, c)

    # B is generally non-symmetric.
    # Therefore, use singular values, not eigenvalues.
    singular_values = svdvals(
        B,
        check_finite=False,
        overwrite_a=True
    )

    trace_norm = float(np.sum(singular_values))

    probability = 0.5 + trace_norm

    return probability, trace_norm


# ------------------------------------------------
# 6. Calculate all entries of Table II
# ------------------------------------------------

def calculate_table():

    rows = []

    for (n, c), Dp in PAULI_VALUES.items():

        P_1P = 0.5 + Dp / 2.0

        P_H, trace_norm = helstrom_success_probability(
            n, c
        )

        reference = PUBLISHED_HELSTROM[(n, c)]

        difference = abs(P_H - reference)

        rows.append({
            "n": n,
            "c": c,
            "D_P": Dp,
            "P_succ_1P": P_1P,
            "P_succ_H": P_H,
            "Trace_norm_B": trace_norm,
            "Helstrom_gap": P_H - P_1P,
            "Reference_H": reference,
            "Reference_difference": difference,
        })

    return pd.DataFrame(rows)


# ------------------------------------------------
# 7. Numerical audit
# ------------------------------------------------

def main():

    print("=" * 72)
    print("HELSTROM COMPARISON: NUMERICAL AUDIT")
    print("=" * 72)

    df = calculate_table()

    print("\nTable II: calculated probabilities\n")

    display_columns = [
        "n",
        "c",
        "D_P",
        "P_succ_1P",
        "P_succ_H",
        "Helstrom_gap",
    ]

    print(
        df[display_columns].to_string(
            index=False,
            formatters={
                "D_P": lambda x: f"{x:.9f}",
                "P_succ_1P": lambda x: f"{x:.9f}",
                "P_succ_H": lambda x: f"{x:.9f}",
                "Helstrom_gap": lambda x: f"{x:.9f}",
            }
        )
    )

    # ------------------------------------------------
    # Compare with the published Table II.
    # ------------------------------------------------

    max_difference = df["Reference_difference"].max()

    print("\n[1] Comparison with published Table II")

    for _, row in df.iterrows():

        print(
            f"n={int(row['n']):2d}, "
            f"c={row['c']:.0f}: "
            f"calculated={row['P_succ_H']:.9f}, "
            f"published={row['Reference_H']:.6f}, "
            f"difference={row['Reference_difference']:.3e}"
        )

    print(
        f"\nMaximum deviation = {max_difference:.3e}"
    )

    # The published values are rounded to six decimal places.
    assert max_difference < 1e-6, (
        "The calculated Helstrom values do not reproduce "
        "the published Table II."
    )

    print("PASS: All eight Helstrom values are reproduced.")

    # ------------------------------------------------
    # Check that Helstrom outperforms single-Pauli.
    # ------------------------------------------------

    print("\n[2] Helstrom versus single-Pauli measurement")

    assert np.all(
        df["P_succ_H"] > df["P_succ_1P"]
    ), (
        "Helstrom probability must exceed "
        "the single-Pauli probability."
    )

    print(
        "PASS: Helstrom success probability is higher "
        "in all eight cases."
    )

    # ------------------------------------------------
    # Check the reported increasing gap.
    # ------------------------------------------------

    print("\n[3] Increase of the Helstrom gap with n")

    for c in [2.0, 3.0]:

        subset = df[df["c"] == c].sort_values("n")

        gaps = subset["Helstrom_gap"].to_numpy()

        print(f"\nc = {c:.0f}")

        for _, row in subset.iterrows():
            print(
                f"n={int(row['n']):2d}: "
                f"gap={row['Helstrom_gap']:.9f}"
            )

        assert np.all(np.diff(gaps) > 0), (
            f"The Helstrom gap is not increasing "
            f"with n for c={c}."
        )

    print(
        "\nPASS: The Helstrom gap increases with n "
        "for both c=2 and c=3."
    )

    # ------------------------------------------------
    # Save CSV output.
    # ------------------------------------------------

    output_columns = [
        "n",
        "c",
        "D_P",
        "P_succ_1P",
        "P_succ_H",
        "Helstrom_gap",
    ]

    df[output_columns].to_csv(
        "table_II_helstrom.csv",
        index=False,
        float_format="%.9f"
    )

    
    # ------------------------------------------------
    # Save LaTeX table.
    # ------------------------------------------------

    latex_df = df[
        ["n", "c", "D_P", "P_succ_1P", "P_succ_H"]
    ].copy()

    latex_df["c"] = latex_df["c"].map(
        lambda x: f"{x:.0f}"
    )

    for column in ["D_P", "P_succ_1P", "P_succ_H"]:
        latex_df[column] = latex_df[column].map(
            lambda x: f"{x:.6f}"
        )

    # ------------------------------------------------
    # Export LaTeX table (compatible with pandas 3.x)
    # ------------------------------------------------

    headers = [
        r"$n$",
        r"$c$",
        r"$D_P$",
        r"$P_{\mathrm{succ}}^{(1P)}$",
        r"$P_{\mathrm{succ}}^{(H)}$",
    ]

    latex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\begin{tabular}{rrrrr}",
        r"\hline",
        " & ".join(headers) + r" \\",
        r"\hline",
    ]

    for _, row in latex_df.iterrows():
        cells = [str(value) for value in row]
        latex_lines.append(" & ".join(cells) + r" \\")

    latex_lines.extend([
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ])

    latex_text = "\n".join(latex_lines)

    with open(
        "table_II_helstrom.tex",
        "w",
        encoding="utf-8"
    ) as f:
        f.write(latex_text)

    print("LaTeX table exported successfully.")

    # ------------------------------------------------
    # Final output
    # ------------------------------------------------

    print("\n" + "=" * 72)
    print("FILES CREATED")
    print("=" * 72)

    print("table_II_helstrom.csv")
    print("table_II_helstrom.tex")

    print("\nFINAL RESULT: ALL CHECKS PASSED.")


if __name__ == "__main__":
    main()
