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
t_eval = np.linspace(t_start, t_end, 1801)

# Initial conditions
Ih0 = 10
y0_full = [Nh - Ih0, 0, Ih0, 0, m * Nh, 0, 0]
y0_qss = [Nh - Ih0, Ih0, 0]


# ==========================================
# 2. FULL 7-ODE SEIR-SEI MODEL
# ==========================================
def seir_sei(t, y, u_f):
    Sh, Eh, Ih, Rh, Sv, Ev, Iv = y
    lambda_h = beta_hv * Iv / Nh
    lambda_v = beta_vh * Ih / Nh

    return [
        -lambda_h * Sh,
        lambda_h * Sh - sigma_h * Eh,
        sigma_h * Eh - gamma_h * Ih,
        gamma_h * Ih,
        Lambda_v - lambda_v * Sv - (mu_v + u_f) * Sv,
        lambda_v * Sv - (sigma_v + mu_v + u_f) * Ev,
        sigma_v * Ev - (mu_v + u_f) * Iv,
    ]


# ==========================================
# 3. REDUCED 3-ODE QSS-SIR MODEL
# ==========================================
def beta_effective(u_f):
    num = beta_hv * beta_vh * sigma_v * m * mu_v
    den = ((mu_v + u_f) ** 2) * (sigma_v + mu_v + u_f)
    return num / den


def qss_sir(t, y, u_f):
    Sh, Ih, Rh = y
    beta_eff = beta_effective(u_f)
    inf_rate = beta_eff * Sh * Ih / Nh

    return [
        -inf_rate,
        inf_rate - gamma_h * Ih,
        gamma_h * Ih,
    ]


# ==========================================
# 4. COMPARE FOR u_f = 0.00, 0.02, 0.05
# ==========================================
test_rates = [0.00, 0.02, 0.05]

print(f"{'u_f':<6} | {'7-ODE End Ih':<13} | {'QSS End Ih':<11} | {'7-ODE Max Ih':<13} | {'QSS Max Ih':<11}")
print("-" * 66)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

for ax, u_f in zip(axes, test_rates):
    sol_full = solve_ivp(
        lambda t, y: seir_sei(t, y, u_f),
        (t_start, t_end),
        y0_full,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10
    )
    sol_qss = solve_ivp(
        lambda t, y: qss_sir(t, y, u_f),
        (t_start, t_end),
        y0_qss,
        method="RK45",
        t_eval=t_eval,
        rtol=1e-8,
        atol=1e-10
    )

    Ih_full = sol_full.y[2]
    Ih_qss = sol_qss.y[1]

    print(f"{u_f:<6.2f} | {Ih_full[-1]:<13.2f} | {Ih_qss[-1]:<11.2f} | {np.max(Ih_full):<13.2f} | {np.max(Ih_qss):<11.2f}")

    ax.plot(t_eval, Ih_full, label="7-ODE SEIR-SEI")
    ax.plot(t_eval, Ih_qss, "--", label="3-ODE QSS-SIR")
    ax.set_title(f"u_f = {u_f:.2f} day^-1")
    ax.set_xlabel("Time (days)")
    ax.set_ylabel("Infectious humans (Ih)")
    ax.legend()
    ax.grid(True)

plt.tight_layout()
plt.show()