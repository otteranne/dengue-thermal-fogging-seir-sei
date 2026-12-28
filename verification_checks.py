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

# Sh, Eh, Ih, Rh, Sv, Ev, Iv
y0 = np.array(
    [Nh - Ih0, 0, Ih0, 0, m * Nh, 0, 0],
    dtype=float
)


# ==================================================
# DENGUE SEIR-SEI MODEL
# ==================================================

def dengue_model(t, y, u):

    Sh, Eh, Ih, Rh, Sv, Ev, Iv = y

    lam_h = beta_hv * Iv / Nh
    lam_v = beta_vh * Ih / Nh

    return np.array([
        -lam_h * Sh,
        lam_h * Sh - sigma_h * Eh,
        sigma_h * Eh - gamma_h * Ih,
        gamma_h * Ih,
        Lambda_v - lam_v * Sv - (mu_v + u) * Sv,
        lam_v * Sv - (sigma_v + mu_v + u) * Ev,
        sigma_v * Ev - (mu_v + u) * Iv
    ])


# ==================================================
# FIXED-STEP RUNGE-KUTTA 4 METHOD
# ==================================================

def rk4(f, y0, t0, tf, dt, *args):

    n = int(round((tf - t0) / dt))

    t = t0
    y = y0.copy()

    ys = [y.copy()]

    for _ in range(n):

        k1 = f(t, y, *args)

        k2 = f(
            t + dt / 2,
            y + dt / 2 * k1,
            *args
        )

        k3 = f(
            t + dt / 2,
            y + dt / 2 * k2,
            *args
        )

        k4 = f(
            t + dt,
            y + dt * k3,
            *args
        )

        y = y + (dt / 6) * (
            k1 + 2*k2 + 2*k3 + k4
        )

        t += dt
        ys.append(y.copy())

    return np.array(ys)


# ==================================================
# CHECK 3: RK4 CONVERGENCE
# ==================================================

def check3(uf=0.05):

    ref_sol = solve_ivp(
        dengue_model,
        (t_start, t_end),
        y0,
        args=(uf,),
        method="DOP853",
        rtol=1e-12,
        atol=1e-10
    )

    if not ref_sol.success:
        raise RuntimeError(ref_sol.message)

    ref = ref_sol.y[:, -1]

    dts = np.array([4, 2, 1, 0.5, 0.25])

    errs = np.array([
        np.max(
            np.abs(
                rk4(
                    dengue_model,
                    y0,
                    t_start,
                    t_end,
                    dt,
                    uf
                )[-1] - ref
            )
        )
        for dt in dts
    ])

    order = np.polyfit(
        np.log(dts),
        np.log(errs),
        1
    )[0]

    print("\nCHECK 3: RK4 CONVERGENCE")
    print(f"u_f = {uf}")

    for dt, error in zip(dts, errs):

        print(
            f"dt = {dt:<5} "
            f"max error = {error:.3e}"
        )

    print(f"Observed order = {order:.2f}")
    print("Expected order approximately 4")

    # Compare RK4 with RK45

    tt = np.linspace(0, 180, 1801)

    ann = solve_ivp(
        dengue_model,
        (t_start, t_end),
        y0,
        args=(uf,),
        method="RK45",
        t_eval=tt,
        rtol=1e-8,
        atol=1e-10
    )

    if not ann.success:
        raise RuntimeError(ann.message)

    mine = rk4(
        dengue_model,
        y0,
        0,
        180,
        0.1,
        uf
    )

    rel = (
        np.max(np.abs(mine[:, 2] - ann.y[2]))
        / np.max(ann.y[2])
    )

    print(
        "RK4 vs RK45, I_h relative difference = "
        f"{rel:.3e}"
    )

    # Plot convergence

    plt.figure(figsize=(6, 4))

    plt.loglog(
        dts,
        errs,
        "o-",
        label="RK4 error"
    )

    plt.loglog(
        dts,
        errs[-1] * (dts / dts[-1])**4,
        "k--",
        label="Slope 4 reference"
    )

    plt.xlabel("Step size dt (days)")
    plt.ylabel("Maximum error at t = 180")

    plt.title(
        f"Check 3: RK4 Convergence (slope = {order:.2f})"
    )

    plt.legend()
    plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT, "check3_rk4_convergence.png"),
        dpi=200
    )

    plt.close()

    print("Check 3 graph saved.")


# ==================================================
# ANALYTICAL BASIC REPRODUCTION NUMBER
# ==================================================

def R0(u):

    return np.sqrt(
        beta_hv * beta_vh * m * mu_v * sigma_v
        /
        (
            gamma_h
            * (mu_v + u)**2
            * (sigma_v + mu_v + u)
        )
    )


# ==================================================
# CHECK 4: R0 AND FOGGING SWEEP
# ==================================================

def check4(
    hs=(0.03, 0.056),
    Cs=(50, 100, 250, 500)
):

    ufs = np.linspace(0, 0.15, 61)

    tt = np.linspace(0, 180, 1801)

    peak = []
    tpk = []

    for u in ufs:

        sol = solve_ivp(
            dengue_model,
            (t_start, t_end),
            y0,
            args=(u,),
            method="RK45",
            t_eval=tt,
            rtol=1e-8,
            atol=1e-10
        )

        if not sol.success:
            raise RuntimeError(sol.message)

        Ih = sol.y[2]

        peak.append(Ih.max())
        tpk.append(tt[Ih.argmax()])

    peak = np.array(peak)
    tpk = np.array(tpk)

    # Find R0 = 1 threshold

    ustar = brentq(
        lambda u: R0(u) - 1,
        0,
        0.3
    )

    print("\nCHECK 4: FOGGING SWEEP")

    print(f"R0(0) = {R0(0):.3f}")

    print(
        f"Analytical threshold u_f* = {ustar:.4f}"
    )

    print("\nu_f       Peak I_h       T_peak")

    for i in range(0, len(ufs), 6):

        print(
            f"{ufs[i]:.3f} "
            f"{peak[i]:12.2f} "
            f"{tpk[i]:10.2f}"
        )

    print("\nMinimum u_f keeping peak I_h < C/h:")

    for h in hs:

        row = []

        for C in Cs:

            ok = ufs[peak < C / h]

            if len(ok) > 0:

                row.append(
                    f"C={C}: {ok.min():.3f}"
                )

            else:

                row.append(
                    f"C={C}: none"
                )

        print(
            f"h={h}: " + " | ".join(row)
        )

    # Create plots

    fig, ax = plt.subplots(
        1,
        2,
        figsize=(11, 4.5)
    )

    ax[0].plot(
        ufs,
        peak,
        "o-",
        markersize=3,
        label="Peak I_h"
    )

    for h in hs:

        for C in Cs:

            ax[0].axhline(
                C / h,
                linestyle=":",
                linewidth=0.7,
                alpha=0.5
            )

    ax[0].axvline(
        ustar,
        color="red",
        linestyle="--",
        label=f"u_f* = {ustar:.3f}"
    )

    ax[0].set_yscale("log")

    ax[0].set_xlabel("u_f (day^-1)")
    ax[0].set_ylabel("Peak infectious humans")

    ax[0].set_title("Peak I_h vs u_f")
    ax[0].legend()

    outbreak = peak > Ih0 * 1.5

    ax[1].plot(
        ufs[outbreak],
        tpk[outbreak],
        "s-",
        markersize=3
    )

    ax[1].axvline(
        ustar,
        color="red",
        linestyle="--"
    )

    ax[1].set_xlabel("u_f (day^-1)")
    ax[1].set_ylabel("Time to peak (days)")

    ax[1].set_title("Time to peak")

    for a in ax:
        a.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUT, "check4_uf_sweep.png"),
        dpi=200
    )

    plt.close()

    print("\nCheck 4 graph saved.")


# ==================================================
# MAIN PROGRAM
# ==================================================

if __name__ == "__main__":

    print("Starting Dengue Model Verification...")

    check3()

    check4()

    print("\nAll verification checks completed!")

    print(
        "Output folder:",
        os.path.abspath(OUT)
    )