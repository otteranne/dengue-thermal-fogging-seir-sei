import numpy as np
from scipy.integrate import solve_ivp

# ==========================================
# 1. PARAMETERS & INITIAL CONDITIONS
# ==========================================
Nh = 137200
m = 2
b = 0.5
p_hv = 0.4
p_vh = 0.4
beta_hv = b * p_hv
beta_vh = b * p_vh
sigma_h = 0.2
gamma_h = 0.2
sigma_v = 0.1
mu_v = 1 / 14
Lambda_v = mu_v * m * Nh

t_start, t_end = 0, 180
t_eval = np.linspace(t_start, t_end, 1801)
Ih0 = 10
y0_full = [Nh - Ih0, 0, Ih0, 0, m * Nh, 0, 0]
y0_qss = [Nh - Ih0, Ih0, 0]

u_f = 0.05  # test case (also checks equilibrium shift)


# ==========================================
# 2. MODELS
# ==========================================
def seir_sei(t, y, u):
    Sh, Eh, Ih, Rh, Sv, Ev, Iv = y
    lh = beta_hv * Iv / Nh
    lv = beta_vh * Ih / Nh
    return [
        -lh * Sh,
        lh * Sh - sigma_h * Eh,
        sigma_h * Eh - gamma_h * Ih,
        gamma_h * Ih,
        Lambda_v - lv * Sv - (mu_v + u) * Sv,
        lv * Sv - (sigma_v + mu_v + u) * Ev,
        sigma_v * Ev - (mu_v + u) * Iv,
    ]


def beta_effective(u):
    return (beta_hv * beta_vh * sigma_v * m * mu_v) / (((mu_v + u) ** 2) * (sigma_v + mu_v + u))


def qss_sir(t, y, u):
    Sh, Ih, Rh = y
    inf = beta_effective(u) * Sh * Ih / Nh
    return [-inf, inf - gamma_h * Ih, gamma_h * Ih]


# ==========================================
# 3. RUN STANDARD & TIGHTER TOLERANCES
# ==========================================
sol_f_std = solve_ivp(lambda t, y: seir_sei(t, y, u_f), (t_start, t_end), y0_full,
                      method="RK45", t_eval=t_eval, rtol=1e-8, atol=1e-10)
sol_f_tight = solve_ivp(lambda t, y: seir_sei(t, y, u_f), (t_start, t_end), y0_full,
                        method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12)

sol_q_std = solve_ivp(lambda t, y: qss_sir(t, y, u_f), (t_start, t_end), y0_qss,
                      method="RK45", t_eval=t_eval, rtol=1e-8, atol=1e-10)
sol_q_tight = solve_ivp(lambda t, y: qss_sir(t, y, u_f), (t_start, t_end), y0_qss,
                        method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12)


# ==========================================
# 4. VERIFICATION CHECKS
# ==========================================
print(f"=== STEP 4 VERIFICATION REPORT (u_f = {u_f} day^-1) ===\n")

# Check 1: Human Population Conservation
nh_err_full = np.max(np.abs(np.sum(sol_f_std.y[:4], axis=0) - Nh))
nh_err_qss = np.max(np.abs(np.sum(sol_q_std.y[:3], axis=0) - Nh))
print("[Check 1] Max Human Population Error (|sum - Nh|):")
print(f"  7-ODE SEIR-SEI : {nh_err_full:.2e}  -> {'PASS' if nh_err_full < 1e-6 else 'FAIL'}")
print(f"  3-ODE QSS-SIR  : {nh_err_qss:.2e}  -> {'PASS' if nh_err_qss < 1e-6 else 'FAIL'}")

# Check 2: Non-negativity
min_full = np.min(sol_f_std.y)
min_qss = np.min(sol_q_std.y)
print("\n[Check 2] Minimum Compartment Value (must be >= 0):")
print(f"  7-ODE SEIR-SEI : {min_full:.2e}  -> {'PASS' if min_full >= -1e-10 else 'FAIL'}")
print(f"  3-ODE QSS-SIR  : {min_qss:.2e}  -> {'PASS' if min_qss >= -1e-10 else 'FAIL'}")

# Check 3: Mosquito Equilibrium (7-ODE only)
nv_end = np.sum(sol_f_std.y[4:, -1])
nv_theory = Lambda_v / (mu_v + u_f)
nv_err = abs(nv_end - nv_theory)
print("\n[Check 3] Mosquito Population Equilibrium (Day 180):")
print(f"  Simulated Nv(180)   : {nv_end:.2f}")
print(f"  Theoretical Nv*     : {nv_theory:.2f}")
print(f"  Absolute Difference : {nv_err:.2e}  -> {'PASS' if nv_err < 1.0 else 'FAIL'}")

# Check 4: Solver Tolerance Convergence (max |Ih_std - Ih_tight|)
tol_diff_full = np.max(np.abs(sol_f_std.y[2] - sol_f_tight.y[2]))
tol_diff_qss = np.max(np.abs(sol_q_std.y[1] - sol_q_tight.y[1]))
print("\n[Check 4] Tolerance Convergence (max |Ih_std - Ih_tight|):")
print(f"  7-ODE SEIR-SEI : {tol_diff_full:.2e}  -> {'PASS' if tol_diff_full < 1e-5 else 'FAIL'}")
print(f"  3-ODE QSS-SIR  : {tol_diff_qss:.2e}  -> {'PASS' if tol_diff_qss < 1e-5 else 'FAIL'}")