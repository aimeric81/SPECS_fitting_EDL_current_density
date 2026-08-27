### Fitting the EDL current density from SPECS simulation and return C_EDL and R_EDL ###

# library definition
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
import sys

sys.stdout.reconfigure(encoding='utf-8')

filename = "SPECS_data.txt" # select the .txt file containing the SPECS data: time, current

delta_psi = -0.02 # potential step

# selecting the SPECS relaxation corresponding to the bias potential of the EIS simulation
line_min = 26309 
line_max = 26666

time_column = 0 # time
current_column = 2 # EDL current density
# column 1: potential
# column 3: Faradaic current density

time_factor = 1 # if time already in s
current_factor = 1 # if current density already in A m⁻²

# guesses
REDL_guess = 150e-4 # Ω m²   
CEDL_guess = 20e-2 # F m⁻²      

# boundaries
REDL_min = 1.5e-4
REDL_max = 1000e-4

CEDL_min = 0.1e-2
CEDL_max = 3000e-2

data = np.loadtxt(filename) # read the data
selected_data = data[line_min - 1:line_max]

time = selected_data[:, time_column] * time_factor
current = selected_data[:, current_column] * current_factor

t0 = time[0]
t = time - t0 # substracting the initial time so that the relaxation is independent of the acquisition time

# fit with j_EDL(t) = (delta_psi/R_EDL) * exp(-t/tau_EDL) with tau_EDL=R_EDL*C_EDL 
def j_EDL(t, REDL, CEDL):
    tau = REDL * CEDL
    return (delta_psi/REDL*np.exp(-t / tau))

def residuals(log_parameters): # residual fonction to be minimized
    log_REDL, log_CEDL = log_parameters
    REDL = 10**log_REDL
    CEDL = 10**log_CEDL
    current_fit = j_EDL(t,REDL,CEDL)
    return current_fit - current

x0 = np.array([np.log10(REDL_guess), np.log10(CEDL_guess)]) # initial vector

lower_bounds = np.array([np.log10(REDL_min),np.log10(CEDL_min)])
upper_bounds = np.array([np.log10(REDL_max),np.log10(CEDL_max)])

result = least_squares(residuals,x0,bounds=(lower_bounds, upper_bounds),xtol=1e-14,ftol=1e-14,gtol=1e-14,max_nfev=100_000)

# actual fitting parameters obtained from the fit
REDL_fit = 10**result.x[0] 
CEDL_fit = 10**result.x[1]

tau_fit = REDL_fit*CEDL_fit # tau=RC
A_fit = delta_psi/REDL_fit # pre-exponential factor

current_fit = j_EDL(t,REDL_fit,CEDL_fit) # fitting function to plot

# evaluating the R²
SS_res = np.sum((current - current_fit)**2)
SS_tot = np.sum((current - np.mean(current))**2)
R_squared = 1 - SS_res/SS_tot

# convert: Ω m² --> Ω cm²
REDL_fit_cm2 = REDL_fit * 1e4
# F m⁻² --> µF cm⁻²
CEDL_fit_uF_cm2 = CEDL_fit * 1e2

print(f"Initial time: "f"t0 = {t0:.3g} s")

print(f"Δψ = "f"{delta_psi:.3g} V")

print(f"R_EDL = "f"{REDL_fit:.3e} Ω m²")

print(f"R_EDL = "f"{REDL_fit_cm2:.3g} Ω cm²")

print(f"C_EDL = "f"{CEDL_fit:.3e} F m⁻²")

print(f"C_EDL = "f"{CEDL_fit_uF_cm2:.3g} µF cm⁻²")

print(f"τ_EDL = "f"{tau_fit:.3e} s")

print(f"R² = "f"{R_squared:.5f}")