import numpy as np

# Model parameters
m = 2
beta_hv = 0.5 * 0.4
beta_vh = 0.5 * 0.4
gamma_h = 0.2
sigma_v = 0.1
mu_v = 1 / 14

def beta_effective(u_f):
    num = beta_hv * beta_vh * sigma_v * m * mu_v
    den = ((mu_v + u_f) ** 2) * (sigma_v + mu_v + u_f)
    return num / den

def R0_full(u_f):
    return np.sqrt(beta_effective(u_f) / gamma_h)

rates = [0.00, 0.02, 0.04, 0.05, 0.08]

print(f"{'u_f':<6} | {'R0_full':<9} | {'R0_full^2':<10} | {'beta_eff/gamma_h':<16} | {'Diff'}")
print("-" * 62)
for u_f in rates:
    r0 = R0_full(u_f)
    r0_sq = r0 ** 2
    r0_qss = beta_effective(u_f) / gamma_h
    diff = abs(r0_sq - r0_qss)
    print(f"{u_f:<6.2f} | {r0:<9.4f} | {r0_sq:<10.4f} | {r0_qss:<16.4f} | {diff:.2e}")