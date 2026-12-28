import os
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==================================================
# OUTPUT DIRECTORY
# ==================================================

OUT = os.path.join(os.getcwd(), "outputs")
os.makedirs(OUT, exist_ok=True)


# ==================================================
# MODEL PARAMETERS
# ==================================================

Nh, m = 137200, 2

b, p_hv, p_vh = 0.5, 0.4, 0.4

beta_hv = b * p_hv
beta_vh = b * p_vh

sigma_h = 0.2
gamma_h = 0.2
sigma_v = 0.1

mu_v = 1 / 14
Lambda_v = mu_v * m * Nh

t_start, t_end = 0, 180
Ih0 = 10

H = (0.03, 0.056, 1.0)
C_vals = (50, 100, 250, 500)

# Sh, Eh, Ih, Rh, Sv, Ev, Iv
Y7 = np.array(
    [Nh - Ih0, 0, Ih0, 0, m * Nh, 0, 0],
    dtype=float
)

# Sh, Ih, Rh (QSS-SIR)
Y3 = np.array(
    [Nh - Ih0, Ih0, 0],
    dtype=float
)


# ==================================================
# EPIDEMIOLOGICAL MODELS & THRESHOLDS
# ==================================================

def R0(u):
    nu = mu_v + u
    return np.sqrt(
        beta_hv * beta_vh * m * mu_v * sigma_v
        / (gamma_h * nu**2 * (sigma_v + nu))
    )


def u_star():
    return brentq(lambda u: R0(u) - 1, 0, 1) if R0(0) > 1 else 0.0


def seir_model(t, y, u):
    Sh, Eh, Ih, Rh, Sv, Ev, Iv = y

    lam_h = beta_hv * Iv / Nh
    lam_v = beta_vh * Ih / Nh

    return np.array([
        -lam_h * Sh,
        lam_h * Sh - sigma_h * Eh,
        sigma_h * Eh - gamma_h * Ih,
        gamma_h * Ih,
        Lambda_v - (lam_v + mu_v + u) * Sv,
        lam_v * Sv - (sigma_v + mu_v + u) * Ev,
        sigma_v * Ev - (mu_v + u) * Iv
    ])


def qss_model(t, y, u):
    S, I, R = y

    nu = mu_v + u
    inf = (
        beta_hv * beta_vh * sigma_v * m * mu_v
        / (nu**2 * (sigma_v + nu))
        * S * I / Nh
    )

    return np.array([
        -inf,
        inf - gamma_h * I,
        gamma_h * I
    ])


# ==================================================
# PIECEWISE FOGGING SOLVER
# ==================================================

def pieces(uf, pulsed):
    if not pulsed:
        return [(t_start, t_end, uf)]

    out = []
    for k in range(t_start, t_end, 14):
        for a, z, u in ((k, k + 2, 7 * uf), (k + 2, k + 14, 0.0)):
            if a < t_end:
                out.append((a, min(z, t_end), u))
    return out


def solve_piecewise(f, y0, uf, pulsed=False):
    ts, ys = [], []
    y = np.array(y0, dtype=float)

    for a, z, u in pieces(uf, pulsed):
        t = np.linspace(a, z, int(round((z - a) * 20)) + 1)
        sol = solve_ivp(
            f,
            (a, z),
            y,
            t_eval=t,
            args=(u,),
            rtol=1e-8,
            atol=1e-10
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        ts.append(sol.t)
        ys.append(sol.y)
        y = sol.y[:, -1]

    return np.concatenate(ts), np.hstack(ys)


def peak_stats(f, y0, uf, pulsed=False, row=2):
    t, y = solve_piecewise(f, y0, uf, pulsed)
    idx = y[row].argmax()
    return y[row, idx], t[idx]


# ==================================================
# CHECK 1: CONSERVATION & POSITIVITY
# ==================================================

def check1():
    print("\nCHECK 1: CONSERVATION, MOSQUITO BALANCE & NON-NEGATIVITY")

    cases = [
        (0.0, False),
        (0.02, False),
        (0.1, False),
        (0.02, True),
        (0.1, True),
    ]

    for uf, pulsed in cases:
        t, y = solve_piecewise(seir_model, Y7, uf, pulsed)

        err_h = np.abs(y[:4].sum(axis=0) - Nh).max()
        Nv = y[4:].sum(axis=0)
        exact = np.empty_like(t)
        start = m * Nh
        idx = 0

        for a, z, u in pieces(uf, pulsed):
            n = int(round((z - a) * 20)) + 1
            eq = Lambda_v / (mu_v + u)
            exact[idx:idx + n] = eq + (start - eq) * np.exp(-(mu_v + u) * (t[idx:idx + n] - a))
            start = exact[idx + n - 1]
            idx += n

        err_v = np.abs(Nv / exact - 1).max()

        print(
            f"uf={uf:<4} pulsed={str(pulsed):<5} "
            f"max|Nh error|={err_h:.1e}  "
            f"Nv rel error={err_v:.1e}  "
            f"min state={y.min():.1e}"
        )


# ==================================================
# CHECK 2: DFE, NGM R0 & THRESHOLD
# ==================================================

def check2():
    print("\nCHECK 2: DFE, NEXT-GENERATION MATRIX R0 & STABILITY")

    for uf in (0.0, 0.02, 0.05):
        dfe = [Nh, 0, 0, 0, Lambda_v / (mu_v + uf), 0, 0]
        rhs_err = np.abs(seir_model(0, dfe, uf)).max()

        F = np.zeros((4, 4))
        F[0, 3] = beta_hv
        F[2, 1] = beta_vh * dfe[4] / Nh

        nu = mu_v + uf
        V = np.array([
            [sigma_h, 0, 0, 0],
            [-sigma_h, gamma_h, 0, 0],
            [0, 0, sigma_v + nu, 0],
            [0, 0, -sigma_v, nu]
        ])

        ngm = max(abs(np.linalg.eigvals(F @ np.linalg.inv(V))))

        print(
            f"uf={uf:<4}: max|rhs at DFE|={rhs_err:.1e} | "
            f"R0 formula={R0(uf):.6f}  R0 matrix={ngm:.6f}"
        )

    us = u_star()
    print(f"R0(0)={R0(0):.4f}  uf*={us:.5f}  R0(uf*)={R0(us):.6f}")

    for uf in (us - 0.01, us + 0.01):
        nu = mu_v + uf
        F = np.zeros((4, 4))
        F[0, 3] = beta_hv
        F[2, 1] = beta_vh * m * mu_v / nu

        V = np.array([
            [sigma_h, 0, 0, 0],
            [-sigma_h, gamma_h, 0, 0],
            [0, 0, sigma_v + nu, 0],
            [0, 0, -sigma_v, nu]
        ])

        eig_max = np.linalg.eigvals(F - V).real.max()
        print(f"uf={uf:.4f}: largest Jacobian eigenvalue={eig_max:+.5f}")

    return us


# ==================================================
# SECTION 6: PEAKS, THRESHOLD SWEEP & FIGURES
# ==================================================

def section6(us):
    print("\nSECTION 6: PEAKS (uf, SEIR cont, SEIR pulsed, QSS cont, QSS pulsed)")

    ufs_report = (0.0, 0.01, 0.02, 0.03, us, 0.06, 0.1, 0.15)
    for uf in ufs_report:
        r = [
            peak_stats(seir_model, Y7, uf, False, 2),
            peak_stats(seir_model, Y7, uf, True, 2),
            peak_stats(qss_model, Y3, uf, False, 1),
            peak_stats(qss_model, Y3, uf, True, 1),
        ]
        summary = " | ".join(f"{val:.1f} day {day:.1f}" for val, day in r)
        print(f"uf={uf:.4f}  {summary}")

    grid = np.round(np.arange(0, 0.1501, 0.001), 3)
    peaks = {
        pulsed: np.array([peak_stats(seir_model, Y7, u, pulsed, 2)[0] for u in grid])
        for pulsed in (False, True)
    }

    print("\nMIN uf (grid 0.001) with h * Imax < C:")
    for h in H:
        for c in C_vals:
            row = []
            for pulsed in (False, True):
                ok = np.where(h * peaks[pulsed] < c)[0]
                row.append(f"{grid[ok[0]]:.3f}" if len(ok) else "none")
            print(
                f"h={h:<5} C={c:<3} Icrit={c / h:6.0f} "
                f"cont={row[0]:<5} pulsed={row[1]:<5} B0={h * peaks[False][0]:.0f}"
            )

    # Figure 1: Infection trajectories (SEIR-SEI vs QSS-SIR)
    plt.figure(figsize=(8, 4.5))
    for uf in (0.0, 0.02, 0.044):
        t, y = solve_piecewise(seir_model, Y7, uf)
        plt.plot(t, y[2], label=f"SEIR-SEI, u_f={uf}")

        t, y = solve_piecewise(qss_model, Y3, uf)
        plt.plot(t, y[1], "--", label=f"QSS-SIR, u_f={uf}")

    plt.yscale("log")
    plt.xlabel("Day")
    plt.ylabel("Infectious humans")
    plt.title("Infectious Humans: SEIR-SEI vs QSS-SIR")
    plt.legend(fontsize=8)
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig1_infections.png"), dpi=200)
    plt.close()

    # Figure 2: Peak infectious humans vs fogging rate
    plt.figure(figsize=(8, 4.5))
    plt.plot(grid, peaks[False], label="continuous")
    plt.plot(grid, peaks[True], label="pulsed")
    plt.axvline(us, color="grey", linestyle=":", label="u_f* (R0=1)")
    plt.yscale("log")
    plt.xlabel("u_f (per day)")
    plt.ylabel("Peak infectious humans")
    plt.title("Peak Infectious Humans vs Fogging Rate")
    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig2_peak_vs_uf.png"), dpi=200)
    plt.close()

    print("\nSection 6 graphs saved.")


# ==================================================
# MAIN PROGRAM
# ==================================================

if __name__ == "__main__":
    print("Starting Group 15 Dengue Model Verification...")

    check1()
    us = check2()
    section6(us)

    print("\nAll verification checks completed!")
    print("Output folder:", os.path.abspath(OUT))