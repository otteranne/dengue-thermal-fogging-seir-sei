import numpy as np
from scipy.integrate import solve_ivp

# ==========================================
# 1. BASELINE PARAMETERS
# ==========================================
Nh = 137200
base_params = {
    "m": 2.0,
    "b": 0.5,
    "p_hv": 0.4,
    "p_vh": 0.4,
    "sigma_h": 0.2,
    "gamma_h": 0.2,
    "sigma_v": 0.1,
    "mu_v": 1 / 14,
}

t_start, t_end = 0, 180
t_eval = np.linspace(t_start, t_end, 1801)
Ih0 = 10


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================
def calc_R0(p, u_f=0.0):
    beta_hv = p["b"] * p["p_hv"]
    beta_vh = p["b"] * p["p_vh"]
    num = beta_hv * beta_vh * p["sigma_v"] * p["m"] * p["mu_v"]
    den = p["gamma_h"] * ((p["mu_v"] + u_f) ** 2) * (p["sigma_v"] + p["mu_v"] + u_f)
    return np.sqrt(num / den)


def run_seir_sei(p, u_f=0.0):
    Lambda_v = p["mu_v"] * p["m"] * Nh
    beta_hv = p["b"] * p["p_hv"]
    beta_vh = p["b"] * p["p_vh"]
    y_init = [Nh - Ih0, 0, Ih0, 0, p["m"] * Nh, 0, 0]

    def rhs(t, y):
        Sh, Eh, Ih, Rh, Sv, Ev, Iv = y
        lh = beta_hv * Iv / Nh
        lv = beta_vh * Ih / Nh
        return [
            -lh * Sh,
            lh * Sh - p["sigma_h"] * Eh,
            p["sigma_h"] * Eh - p["gamma_h"] * Ih,
            p["gamma_h"] * Ih,
            Lambda_v - lv * Sv - (p["mu_v"] + u_f) * Sv,
            lv * Sv - (p["sigma_v"] + p["mu_v"] + u_f) * Ev,
            p["sigma_v"] * Ev - (p["mu_v"] + u_f) * Iv,
        ]

    sol = solve_ivp(rhs, (t_start, t_end), y_init,
                    method="RK45", t_eval=t_eval, rtol=1e-8, atol=1e-10)
    return sol.t, sol.y[2]


# ==========================================
# 3. OAT SENSITIVITY WITH % CHANGE IN I_h,max (u_f = 0)
# ==========================================
_, ih_base = run_seir_sei(base_params, u_f=0.0)
base_max = np.max(ih_base)

print(f"=== 1. OAT SENSITIVITY (±20% at u_f = 0.00 | Baseline I_h,max = {base_max:.2f}) ===")
print(f"{'Param':<8} | {'-20% R0':<8} | {'+20% R0':<8} | {'-20% Max Ih':<11} | {'-20% %Chg':<10} | {'+20% Max Ih':<11} | {'+20% %Chg'}")
print("-" * 82)

for key in ["b", "m", "p_hv", "p_vh", "mu_v", "sigma_v", "gamma_h"]:
    p_low = base_params.copy()
    p_high = base_params.copy()
    p_low[key] *= 0.8
    p_high[key] *= 1.2

    r0_low, r0_high = calc_R0(p_low), calc_R0(p_high)
    _, ih_low = run_seir_sei(p_low, u_f=0.0)
    _, ih_high = run_seir_sei(p_high, u_f=0.0)

    max_low, max_high = np.max(ih_low), np.max(ih_high)
    pct_low = ((max_low - base_max) / base_max) * 100
    pct_high = ((max_high - base_max) / base_max) * 100

    print(f"{key:<8} | {r0_low:<8.4f} | {r0_high:<8.4f} | {max_low:<11.2f} | {pct_low:+9.2f}% | {max_high:<11.2f} | {pct_high:+9.2f}%")


# ==========================================
# 4. PHASE 1 HOSPITAL BED-CAPACITY CHECK
# ==========================================
h_values = [0.03, 0.056, 1.0]
capacities = [50, 100, 250, 500]
u_grid = np.linspace(0.0, 0.08, 161)  # 0.0005 step resolution

# Precompute max Ih for each u_f so it runs fast
max_ih_grid = np.array([np.max(run_seir_sei(base_params, u_f=u)[1]) for u in u_grid])

print("\n=== 2. MINIMUM u_f FOR BED CAPACITY (Phase 1 Scenarios) ===")
print(f"{'h':<6} | {'C':<5} | {'I_crit = C/h':<13} | {'Min u_f (day^-1)':<17} | {'Peak Beds B_max'}")
print("-" * 64)

for h in h_values:
    for C in capacities:
        I_crit = C / h
        valid_idx = np.where(h * max_ih_grid < C)[0]
        if len(valid_idx) > 0:
            idx = valid_idx[0]
            print(f"{h:<6.3f} | {C:<5} | {I_crit:<13.1f} | {u_grid[idx]:<17.4f} | {h * max_ih_grid[idx]:.2f}")
        else:
            print(f"{h:<6.3f} | {C:<5} | {I_crit:<13.1f} | > 0.08            | N/A")



import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

Nh = 137200
p = {
    "m": 2.0, "b": 0.5, "p_hv": 0.4, "p_vh": 0.4,
    "sigma_h": 0.2, "gamma_h": 0.2, "sigma_v": 0.1, "mu_v": 1 / 14,
}
Ih0 = 10
t_start, t_end = 0, 180
t_eval = np.linspace(t_start, t_end, 1801)

def run_delayed(u_f=0.05, t_delay=0.0):
    Lambda_v = p["mu_v"] * p["m"] * Nh
    beta_hv = p["b"] * p["p_hv"]
    beta_vh = p["b"] * p["p_vh"]
    y_init = [Nh - Ih0, 0, Ih0, 0, p["m"] * Nh, 0, 0]

    def rhs(t, y, u):
        Sh, Eh, Ih, Rh, Sv, Ev, Iv = y
        lh = beta_hv * Iv / Nh
        lv = beta_vh * Ih / Nh
        return [
            -lh * Sh,
            lh * Sh - p["sigma_h"] * Eh,
            p["sigma_h"] * Eh - p["gamma_h"] * Ih,
            p["gamma_h"] * Ih,
            Lambda_v - lv * Sv - (p["mu_v"] + u) * Sv,
            lv * Sv - (p["sigma_v"] + p["mu_v"] + u) * Ev,
            p["sigma_v"] * Ev - (p["mu_v"] + u) * Iv,
        ]

    if 0 < t_delay < t_end:
        t1 = np.linspace(t_start, t_delay, max(2, int(t_delay * 10) + 1))
        sol1 = solve_ivp(lambda t, y: rhs(t, y, 0.0), (t_start, t_delay), y_init,
                         method="RK45", t_eval=t1, rtol=1e-8, atol=1e-10)
        t2 = np.linspace(t_delay, t_end, max(2, int((t_end - t_delay) * 10) + 1))
        sol2 = solve_ivp(lambda t, y: rhs(t, y, u_f), (t_delay, t_end), sol1.y[:, -1],
                         method="RK45", t_eval=t2, rtol=1e-8, atol=1e-10)
        return np.concatenate([sol1.t, sol2.t[1:]]), np.concatenate([sol1.y[2], sol2.y[2, 1:]])
    else:
        u_const = u_f if t_delay == 0 else 0.0
        sol = solve_ivp(lambda t, y: rhs(t, y, u_const), (t_start, t_end), y_init,
                        method="RK45", t_eval=t_eval, rtol=1e-8, atol=1e-10)
        return sol.t, sol.y[2]

plt.figure(figsize=(10, 5.5))
for d in [0, 14, 30, 60]:
    t_arr, ih_arr = run_delayed(u_f=0.05, t_delay=d)
    plt.plot(t_arr, ih_arr, label=f"Start Day {d}")

plt.xlabel("Time (days)")
plt.ylabel("Infectious humans (Ih)")
plt.title("Delayed-Start Continuous Fogging (u_f = 0.05 day^-1)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("delayed_start_fogging.png", dpi=300)
plt.show()