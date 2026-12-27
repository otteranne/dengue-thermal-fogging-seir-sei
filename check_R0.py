import numpy as np

# Model parameters
m = 2
beta_hv = 0.5 * 0.4
beta_vh = 0.5 * 0.4
gamma_h = 0.2
sigma_v = 0.1
mu_v = 1 / 14

def R0_func(u_f):
    num = beta_hv * beta_vh * sigma_v * m * mu_v
    den = gamma_h * ((mu_v + u_f) ** 2) * (sigma_v + mu_v + u_f)
    return np.sqrt(num / den)

# Five tested fogging rates + your simulated Day-180 continuous Ih
rates = [0.00, 0.02, 0.04, 0.05, 0.08]
cont_end_Ih = [5767.24, 186.87, 5.85, 1.17, 0.01]

print(f"{'u_f (day^-1)':<14} | {'R0(u_f)':<10} | {'Status':<10} | {'Cont End Ih (Day 180)'}")
print("-" * 68)
for u_f, end_ih in zip(rates, cont_end_Ih):
    r0 = R0_func(u_f)
    status = "R0 > 1" if r0 > 1 else "R0 < 1"
    print(f"{u_f:<14.2f} | {r0:<10.4f} | {status:<10} | {end_ih:.2f}")