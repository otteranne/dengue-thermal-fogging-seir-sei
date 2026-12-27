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
mu_v = 1 / 14  # exact 1/14 so Lambda_v = 19,600

# Mosquito recruitment rate
Lambda_v = mu_v * m * Nh

# Simulation settings
t_start = 0
t_end = 180

# 0.0 = no fogging baseline, 0.05 = fogging mortality rate (per day)
u_f = 0.05


# ==========================================
# 2. INITIAL CONDITIONS
# ==========================================

Ih0 = 10

Sh0 = Nh - Ih0
Eh0 = 0
Rh0 = 0

Sv0 = m * Nh
Ev0 = 0
Iv0 = 0

# State order: [Sh, Eh, Ih, Rh, Sv, Ev, Iv]
y0 = [Sh0, Eh0, Ih0, Rh0, Sv0, Ev0, Iv0]


# ==========================================
# 3. SEIR-SEI DIFFERENTIAL EQUATIONS
# ==========================================

def dengue_model(t, y, u):
    Sh, Eh, Ih, Rh, Sv, Ev, Iv = y

    # Forces of infection
    lambda_h = beta_hv * Iv / Nh
    lambda_v = beta_vh * Ih / Nh

    # Human population equations
    dSh = -lambda_h * Sh
    dEh = lambda_h * Sh - sigma_h * Eh
    dIh = sigma_h * Eh - gamma_h * Ih
    dRh = gamma_h * Ih

    # Mosquito population equations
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


# ==========================================
# 4. SOLVE THE ODE SYSTEM
# ==========================================

# --- Continuous fogging (constant u = u_f) ---
t_eval_cont = np.linspace(t_start, t_end, 1801)
sol_cont = solve_ivp(
    lambda t, y: dengue_model(t, y, u_f),
    (t_start, t_end),
    y0,
    method="RK45",
    t_eval=t_eval_cont,
    rtol=1e-8,
    atol=1e-10
)
if not sol_cont.success:
    raise RuntimeError(sol_cont.message)

t_c = sol_cont.t
Sh_c, Eh_c, Ih_c, Rh_c, Sv_c, Ev_c, Iv_c = sol_cont.y

# --- Pulsed fogging (piecewise across each 2-day ON / 12-day OFF switch) ---
knots = get_switching_times(t_start, t_end, cycle=14.0, on_duration=2.0)
t_pulsed_list, y_pulsed_list = [], []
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

    # Avoid duplicating the boundary time point when stitching segments
    if i == 0:
        t_pulsed_list.append(sol_seg.t)
        y_pulsed_list.append(sol_seg.y)
    else:
        t_pulsed_list.append(sol_seg.t[1:])
        y_pulsed_list.append(sol_seg.y[:, 1:])

    y_curr = sol_seg.y[:, -1]

t_p = np.concatenate(t_pulsed_list)
Sh_p, Eh_p, Ih_p, Rh_p, Sv_p, Ev_p, Iv_p = np.hstack(y_pulsed_list)


# ==========================================
# 5. OUTPUT CHECKS
# ==========================================

print(f"=== PIECEWISE RESULTS (u_f = {u_f} day^-1) ===")
print("Initial human population:   ", Sh0 + Eh0 + Ih0 + Rh0)
print("Initial mosquito population:", Sv0 + Ev0 + Iv0)
print("Pulsed switching segments:  ", len(knots) - 1)

print("\n--- Continuous Fogging ---")
print("Final human population:", Sh_c[-1] + Eh_c[-1] + Ih_c[-1] + Rh_c[-1])
print("Max infectious humans: ", np.max(Ih_c))
print("Peak time (days):      ", t_c[np.argmax(Ih_c)])
print("Final Ih (Day 180):    ", Ih_c[-1])

print("\n--- Pulsed Fogging (2d ON, 12d OFF, piecewise) ---")
print("Final human population:", Sh_p[-1] + Eh_p[-1] + Ih_p[-1] + Rh_p[-1])
print("Max infectious humans: ", np.max(Ih_p))
print("Peak time (days):      ", t_p[np.argmax(Ih_p)])
print("Final Ih (Day 180):    ", Ih_p[-1])


# ==========================================
# 6. PLOT: CONTINUOUS VS PULSED (INFECTIOUS HUMANS)
# ==========================================

plt.figure(figsize=(10, 6))
plt.plot(t_c, Ih_c, label=f"Continuous (u_f = {u_f})")
plt.plot(t_p, Ih_p, "--", label=f"Pulsed 2d ON / 12d OFF (avg u_f = {u_f})")
plt.xlabel("Time (days)")
plt.ylabel("Infectious humans (Ih)")
plt.title("Infectious Humans: Continuous vs Pulsed Fogging (Piecewise)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# ==========================================
# 7. PLOT: MOSQUITO COMPARTMENTS (CONTINUOUS)
# ==========================================

plt.figure(figsize=(10, 6))
plt.plot(t_c, Sv_c, label="Susceptible (Sv)")
plt.plot(t_c, Ev_c, label="Exposed (Ev)")
plt.plot(t_c, Iv_c, label="Infectious (Iv)")
plt.xlabel("Time (days)")
plt.ylabel("Number of mosquitoes")
plt.title("Mosquito SEI Dynamics (Continuous Fogging)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()