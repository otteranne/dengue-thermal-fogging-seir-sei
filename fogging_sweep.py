import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# ==========================================
# 1. MODEL PARAMETERS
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

t_start = 0
t_end = 180

# Fogging rates to compare (per day)
u_f_values = [0.0, 0.02, 0.04, 0.05, 0.08]

# ==========================================
# 2. INITIAL CONDITIONS
# ==========================================
Ih0 = 10
y0 = [Nh - Ih0, 0, Ih0, 0, m * Nh, 0, 0]


# ==========================================
# 3. MODEL & HELPER FUNCTIONS
# ==========================================
def dengue_model(t, y, u):
    Sh, Eh, Ih, Rh, Sv, Ev, Iv = y
    lambda_h = beta_hv * Iv / Nh
    lambda_v = beta_vh * Ih / Nh

    dSh = -lambda_h * Sh
    dEh = lambda_h * Sh - sigma_h * Eh
    dIh = sigma_h * Eh - gamma_h * Ih
    dRh = gamma_h * Ih

    dSv = Lambda_v - lambda_v * Sv - (mu_v + u) * Sv
    dEv = lambda_v * Sv - (sigma_v + mu_v + u) * Ev
    dIv = sigma_v * Ev - (mu_v + u) * Iv

    return [dSh, dEh, dIh, dRh, dSv, dEv, dIv]


def get_switching_times(t_start, t_end, cycle=14.0, on_duration=2.0):
    times = [float(t_start), float(t_end)]
    k = 0
    while True:
        t_on = cycle * k
        t_off = cycle * k + on_duration
        if t_on > t_end:
            break
        if t_start < t_on < t_end:
            times.append(t_on)
        if t_start < t_off < t_end:
            times.append(t_off)
        k += 1
    return sorted(set(times))


def solve_continuous(u_f):
    t_eval = np.linspace(t_start, t_end, 1801)
    sol = solve_ivp(
        lambda t, y: dengue_model(t, y, u_f),
        (t_start, t_end),
        y0,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y[2]  # return t, Ih


def solve_pulsed(u_f):
    knots = get_switching_times(t_start, t_end, cycle=14.0, on_duration=2.0)
    t_list, ih_list = [], []
    y_curr = np.array(y0, dtype=float)

    for i in range(len(knots) - 1):
        t0, t1 = knots[i], knots[i + 1]
        u_seg = 7.0 * u_f if (t0 % 14.0) < 2.0 else 0.0
        n_pts = max(2, int(np.ceil((t1 - t0) * 10)) + 1)
        t_seg = np.linspace(t0, t1, n_pts)

        sol_seg = solve_ivp(
            lambda t, y, u_val=u_seg: dengue_model(t, y, u_val),
            (t0, t1),
            y_curr,
            method="RK45",
            t_eval=t_seg,
            rtol=1e-8,
            atol=1e-10
        )
        if not sol_seg.success:
            raise RuntimeError(sol_seg.message)

        if i == 0:
            t_list.append(sol_seg.t)
            ih_list.append(sol_seg.y[2])
        else:
            t_list.append(sol_seg.t[1:])
            ih_list.append(sol_seg.y[2, 1:])

        y_curr = sol_seg.y[:, -1]

    return np.concatenate(t_list), np.concatenate(ih_list)


# ==========================================
# 4. RUN SWEEP & PRINT TABLE
# ==========================================
print(f"{'u_f':<6} | {'Cont Max Ih':<12} | {'Cont Peak d':<11} | {'Cont End Ih':<11} | {'Pulsed Max Ih':<13} | {'Pulsed Peak d':<13} | {'Pulsed End Ih':<13}")
print("-" * 92)

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for u_f in u_f_values:
    t_c, Ih_c = solve_continuous(u_f)
    t_p, Ih_p = solve_pulsed(u_f)

    c_max, c_peak, c_end = np.max(Ih_c), t_c[np.argmax(Ih_c)], Ih_c[-1]
    p_max, p_peak, p_end = np.max(Ih_p), t_p[np.argmax(Ih_p)], Ih_p[-1]

    print(f"{u_f:<6.2f} | {c_max:<12.2f} | {c_peak:<11.1f} | {c_end:<11.2f} | {p_max:<13.2f} | {p_peak:<13.1f} | {p_end:<13.2f}")

    axes[0].plot(t_c, Ih_c, label=f"u_f = {u_f:.2f}")
    axes[1].plot(t_p, Ih_p, label=f"avg u_f = {u_f:.2f}")

axes[0].set_title("Continuous Fogging")
axes[0].set_xlabel("Time (days)")
axes[0].set_ylabel("Infectious humans (Ih)")
axes[0].legend()
axes[0].grid(True)

axes[1].set_title("Pulsed Fogging (2d ON / 12d OFF, Piecewise)")
axes[1].set_xlabel("Time (days)")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()