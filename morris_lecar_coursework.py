# Morris-Lecar coursework (case 1: applied current I)

# Setup
# Needs the course package: pip install git+https://github.com/DRAGGON-Lab/pySEMTM0009.git

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.signal import find_peaks

ROOT = Path.cwd()
from semtm0009 import (simulate, find_equilibria, numerical_jacobian,
                       continue_equilibrium, continue_periodic_orbit,
                       configure_figure_output, d_purple, d_green, d_orange, d_red)

render_figure = configure_figure_output("files", ROOT / "figures")  # saves to figures/

GREY, LIGHT = "#7a7a7a", "#c2c2c2"
plt.rcParams.update({"font.size": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "legend.frameon": False, "legend.fontsize": 8, "axes.titlesize": 9})


def panel_label(ax, text):
    ax.text(-0.13, 1.04, text, transform=ax.transAxes, fontweight="bold", fontsize=10)


# The model
# Reduced model (eq 9 in the paper), M = M_inf(V) so the state is [V, N].
# Units mV, ms, uA/cm^2. lam_N = 1/15 per ms.
# V2 = +15, the fig 9 caption says -15 but I think that's a typo

# fig 9 parameters
PARAMS = dict(C=20.0, g_L=2.0, g_Ca=4.0, g_K=8.0,
              E_L=-50.0, E_Ca=100.0, E_K=-70.0,
              V1=10.0, V2=15.0, V3=-1.0, V4=14.5,
              lam_N=1/15, lam_M=1.0, I=0.0)
PARAMS_FIG11 = {**PARAMS, "V1": -1.0, "V3": 10.0}  # fig 11 parameters


def m_inf(V, p):
    # Ca gate at steady state
    return 0.5 * (1 + np.tanh((V - p["V1"]) / p["V2"]))


def n_inf(V, p):
    # K gate at steady state
    return 0.5 * (1 + np.tanh((V - p["V3"]) / p["V4"]))


def lam_n(V, p):
    # K gate rate (1/ms)
    return p["lam_N"] * np.cosh((V - p["V3"]) / (2 * p["V4"]))


def lam_m(V, p):
    # Ca gate rate, only used in the full model
    return p["lam_M"] * np.cosh((V - p["V1"]) / (2 * p["V2"]))


def morris_lecar(t, state, params):
    V, N = np.asarray(state, dtype=float)
    p = params
    I_L = p["g_L"] * (V - p["E_L"])
    I_Ca = p["g_Ca"] * m_inf(V, p) * (V - p["E_Ca"])  # M = M_inf(V)
    I_K = p["g_K"] * N * (V - p["E_K"])
    dV_dt = (p["I"] - I_L - I_Ca - I_K) / p["C"]
    dN_dt = lam_n(V, p) * (n_inf(V, p) - N)
    return np.array([dV_dt, dN_dt])


def morris_lecar_full(t, state, params):
    # full model with M as well (eq 1)
    V, M, N = np.asarray(state, dtype=float)
    p = params
    I_ion = (p["g_L"] * (V - p["E_L"]) + p["g_Ca"] * M * (V - p["E_Ca"])
             + p["g_K"] * N * (V - p["E_K"]))
    return np.array([(p["I"] - I_ion) / p["C"],
                     lam_m(V, p) * (m_inf(V, p) - M),
                     lam_n(V, p) * (n_inf(V, p) - N)])


# Phase plane and nullclines

def state_grid_visible(v_bounds, n_bounds, nv=21, nn=21):
    V = np.linspace(*v_bounds, nv); N = np.linspace(*n_bounds, nn)
    return np.meshgrid(V, N)


def vector_field_visible(model, params, VV, NN):
    dV = np.empty_like(VV); dN = np.empty_like(NN)
    for index in np.ndindex(VV.shape):
        dV[index], dN[index] = model(0.0, [VV[index], NN[index]], params)
    return dV, dN


def draw_direction_field(axis, XX, YY, dX, dY, x_span, y_span, arrow_length=0.032, **style):
    dx_display = dX / x_span
    dy_display = dY / y_span
    norm = np.maximum(np.hypot(dx_display, dy_display), 1e-12)
    axis.quiver(XX, YY, arrow_length * x_span * dx_display / norm,
                arrow_length * y_span * dy_display / norm,
                angles="xy", scale_units="xy", scale=1, **style)


def n_nullcline(V, params):
    return n_inf(V, params)


def v_nullcline(V, params):
    # dV/dt = 0 solved for N
    p = params
    numerator = p["I"] - p["g_L"] * (V - p["E_L"]) - p["g_Ca"] * m_inf(V, p) * (V - p["E_Ca"])
    return numerator / (p["g_K"] * (V - p["E_K"]))


GUESSES = [[V, N] for V in np.linspace(-60, 40, 11) for N in np.linspace(0, 1, 6)]
rest = find_equilibria(morris_lecar, GUESSES, PARAMS)[0]
REST = rest.state  # rest at I = 0
print("rest at I = 0:", REST, rest.classification)

# Jacobian
# Done by hand, checked against numerical_jacobian

def analytical_jacobian_visible(state, params):
    V, N = state
    p = params
    m = m_inf(V, p)
    dm = 0.5 / p["V2"] / np.cosh((V - p["V1"]) / p["V2"]) ** 2  # dm_inf/dV
    dn = 0.5 / p["V4"] / np.cosh((V - p["V3"]) / p["V4"]) ** 2  # dn_inf/dV
    dlam = p["lam_N"] * np.sinh((V - p["V3"]) / (2 * p["V4"])) / (2 * p["V4"])
    j11 = -(p["g_L"] + p["g_Ca"] * (dm * (V - p["E_Ca"]) + m) + p["g_K"] * N) / p["C"]
    j12 = -p["g_K"] * (V - p["E_K"]) / p["C"]
    j21 = lam_n(V, p) * dn + dlam * (n_inf(V, p) - N)
    j22 = -lam_n(V, p)
    return np.array([[j11, j12], [j21, j22]])


for I in (0, 150, 300, 500):
    q = {**PARAMS, "I": I}
    for eq in find_equilibria(morris_lecar, GUESSES, q):
        err = np.abs(analytical_jacobian_visible(eq.state, q) - numerical_jacobian(morris_lecar, eq.state, q)).max()
        print(f"I={I}: V*={eq.state[0]:.2f} mV, {eq.classification}, "
              f"eigenvalues {np.round(eq.eigenvalues, 4)}, Jacobian error {err:.1e}")

# Equilibrium branch
# At an equilibrium N = N_inf(V) so I = I_ss(V), used as a check

def I_ss(V, params):
    p = params
    return (p["g_L"] * (V - p["E_L"]) + p["g_Ca"] * m_inf(V, p) * (V - p["E_Ca"])
            + p["g_K"] * n_inf(V, p) * (V - p["E_K"]))


def equilibrium_branch(params, start, bounds, step=0.5):
    branch = continue_equilibrium(morris_lecar, start, "I", params,
                                  initial_parameter_step=step, arclength_step=abs(step),
                                  max_points=5000, parameter_bounds=bounds)
    ok = branch.converged
    return branch.parameters[ok], branch.states[ok], branch.eigenvalues[ok], branch.stable[ok]


def hopf_points(I_b, V_b, eig_b, params):
    # sign change in the max real part, then brentq on trace(J)
    re = eig_b.real.max(axis=1)
    out = []
    for k in np.nonzero(np.sign(re[:-1]) != np.sign(re[1:]))[0]:
        if np.abs(eig_b[k].imag).max() > 0:
            tr = lambda v: np.trace(analytical_jacobian_visible([v, n_inf(v, params)],
                                                                {**params, "I": I_ss(v, params)}))
            v = brentq(tr, V_b[k], V_b[k + 1])
            J = analytical_jacobian_visible([v, n_inf(v, params)], {**params, "I": I_ss(v, params)})
            omega = np.sqrt(np.linalg.det(J))
            out.append(dict(I=I_ss(v, params), V=v, omega=omega, period=2 * np.pi / omega))
    return out


def fold_points(I_b, V_b):
    # where I turns back
    k = np.nonzero(np.sign(np.diff(I_b)[:-1]) != np.sign(np.diff(I_b)[1:]))[0] + 1
    return [dict(I=I_b[i], V=V_b[i]) for i in k]


I9, X9, eig9, stab9 = equilibrium_branch(PARAMS, REST, (-10, 620))
V9 = X9[:, 0]
print("largest |I - I_ss(V)| along the branch:", np.abs(I9 - I_ss(V9, PARAMS)).max())
hopf9 = hopf_points(I9, V9, eig9, PARAMS)
print("Hopf points:", hopf9, " folds:", fold_points(I9, V9))

# Limit cycles
# Brute force scan and continue_periodic_orbit.
# Starting the cycle at a peak didn't work so I start it where V crosses its mean

def brute_force_scan(params, currents, x0, t_end=3000.0, t_keep=2000.0):
    # min V, max V and period after the transient
    times = np.linspace(0, t_end, int(t_end / 0.05) + 1)
    late = times >= t_keep
    rows = []
    for I in currents:
        V = simulate(morris_lecar, x0, (0, t_end), {**params, "I": I}, t_eval=times).y[0, late]
        peaks, _ = find_peaks(V, prominence=2)  # oscillations here are small
        period = np.diff(times[late][peaks]).mean() if len(peaks) > 2 else np.nan
        rows.append((I, V.min(), V.max(), period))
    return np.array(rows)


def seed_cycle(params, x0, t_end=3000.0):
    # cut one cycle out of a long run
    times = np.linspace(0, t_end, int(t_end * 100) + 1)
    sol = simulate(morris_lecar, x0, (0, t_end), params, t_eval=times)
    V = sol.y[0]
    late = times > 0.75 * t_end
    mean = V[late].mean()
    up = np.nonzero(late[:-1] & (V[:-1] < mean) & (V[1:] >= mean))[0]
    one_cycle = slice(up[-2], up[-1] + 1)
    return sol.y[:, one_cycle], times[one_cycle] - times[up[-2]]


def cycle_branch(params, seed_I, x0, values, t_end=3000.0):
    orbit, orbit_t = seed_cycle({**params, "I": seed_I}, x0, t_end)
    br = continue_periodic_orbit(morris_lecar, orbit, orbit_t, "I", params, parameter_values=values)
    ok = br.converged & (br.periods > 1.0)  # drop zero period ones
    return dict(I=br.parameters[ok], T=br.periods[ok], Vmin=br.minima[ok, 0], Vmax=br.maxima[ok, 0],
                stable=br.stable[ok])


def join(*pieces):
    I_all = np.concatenate([p["I"] for p in pieces])
    order = np.argsort(I_all)
    return {k: np.concatenate([p[k] for p in pieces])[order] for k in pieces[0]}


# loses the branch near the Hopf points so restart there with small steps
cyc9 = join(
    cycle_branch(PARAMS, 380.0, (-20, 0.3), np.arange(380, 292.5, -1.0)),
    cycle_branch(PARAMS, 292.0, (-20, 0.3), np.arange(292, 289.6, -0.005), t_end=6000.0),
    cycle_branch(PARAMS, 380.0, (-20, 0.3), np.arange(380.5, 440, 0.5)),
    cycle_branch(PARAMS, 440.0, (-20, 0.3), np.r_[np.arange(440, 464, 0.5), np.arange(464, 466, 0.02)]),
)
print("cycles found from I =", cyc9["I"].min(), "to", cyc9["I"].max(), "| all stable:", cyc9["stable"].all())
amp9 = cyc9["Vmax"] - cyc9["Vmin"]
print("frequency range (Hz):", 1000 / cyc9["T"].max(), "to", 1000 / cyc9["T"].min())
print("largest peak-to-peak (mV):", amp9.max())
print("closest cycle to HB1: I =", cyc9["I"].min(), "amplitude", amp9[0])

scan9 = brute_force_scan(PARAMS, np.arange(250, 501, 10.0), REST)

# Figure 1: gating curves, tau_N and I_ss

V = np.linspace(-80, 60, 1000)
fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.6), layout="constrained")
ax = axs[0]
ax.plot(V, m_inf(V, PARAMS), color=d_orange)
ax.plot(V, n_inf(V, PARAMS), color=d_purple)
ax.plot(V, m_inf(V, {**PARAMS, "V2": -15.0}), color=d_orange, ls=":", lw=1)
ax.set(xlabel="$V$ (mV)", ylabel="fraction of channels open", ylim=(-0.02, 1.05))
panel_label(ax, "(a)")
ax = axs[1]
ax.plot(V, 1 / lam_n(V, PARAMS), color=d_purple)
ax.axvline(PARAMS["V3"], color=LIGHT, lw=0.8, ls="--")
ax.text(PARAMS["V3"] + 2, 2, r"$V_3$", color=GREY)
ax.set(xlabel="$V$ (mV)", ylabel=r"$\tau_N(V)=1/\lambda_N(V)$ (ms)", ylim=(0, 16))
panel_label(ax, "(b)")
ax = axs[2]
Vi = np.linspace(-70, 60, 800)
ax.plot(Vi, I_ss(Vi, PARAMS), color="k", label="Fig. 9")
ax.plot(Vi, I_ss(Vi, PARAMS_FIG11), color="k", ls="--", label="Fig. 11")
ax.axhline(0, color=LIGHT, lw=0.6)
ax.set(xlabel="$V$ (mV)", ylabel=r"$I_{\rm ss}(V)$ ($\mu$A cm$^{-2}$)", ylim=(-100, 700))
ax.legend(loc="upper left", handlelength=1.5)
panel_label(ax, "(c)")
render_figure(fig, "fig1_ingredients")

# Figure 2: full model with slower calcium

fig, ax = plt.subplots(figsize=(6.3, 2.5), layout="constrained")
t = np.linspace(0, 250, 5001)
s2 = simulate(morris_lecar, REST, (0, 250), {**PARAMS, "I": 300}, t_eval=t)
ax.plot(t, s2.y[0], color="k", lw=1.6, label="reduced $(V,N)$, $M=M_\\infty(V)$")
for lm, col, ls in ((1.0, d_green, "-"), (0.1, d_orange, "--"), (0.02, d_purple, "-.")):
    s3 = simulate(morris_lecar_full, [REST[0], m_inf(REST[0], PARAMS), REST[1]], (0, 250),
                  {**PARAMS, "I": 300, "lam_M": lm}, t_eval=t)
    ax.plot(t, s3.y[0], color=col, ls=ls, lw=1.0, label=fr"full $(V,M,N)$, $\bar\lambda_M={lm}$ ms$^{{-1}}$")
ax.set(xlabel="time (ms)", ylabel="$V$ (mV)", ylim=(-55, 85))
ax.legend(loc="upper right", ncol=2, columnspacing=0.8, handlelength=1.5)
render_figure(fig, "fig2_fast_calcium")

# Figure 3: time series (same start, only I changes)

show = [150, 280, 300, 400, 470]
t = np.linspace(0, 300, 6001)
fig, axs = plt.subplots(len(show), 1, figsize=(6.3, 5.4), sharex=True, layout="constrained")
for ax, I in zip(axs, show):
    q = {**PARAMS, "I": I}
    s = simulate(morris_lecar, REST, (0, 300), q, t_eval=t)
    ax.plot(t, s.y[0], color=d_purple, lw=1.1)
    ax2 = ax.twinx()
    ax2.plot(t, s.y[1], color=d_orange, lw=0.9, ls="--")
    ax2.set_ylim(0, 1); ax2.spines["right"].set_visible(True)
    ax2.set_ylabel("$N$", color=d_orange, rotation=0, labelpad=6)
    ax2.tick_params(axis="y", colors=d_orange)
    ax.set_ylim(-55, 60); ax.set_ylabel("$V$ (mV)")
    eq = find_equilibria(morris_lecar, GUESSES, q)[0]
    ax.text(0.995, 0.88, fr"$I={I}$ $\mu$A cm$^{{-2}}$  ({eq.classification} at $V^*={eq.state[0]:.1f}$ mV)",
            transform=ax.transAxes, ha="right", fontsize=8)
axs[-1].set_xlabel("time (ms)")
render_figure(fig, "fig3_timeseries")

# Figure 4: phase planes

fig, axs = plt.subplots(1, 3, figsize=(6.3, 2.9), sharey=True, layout="constrained")
xlim, ylim = (-60, 65), (0, 1)
VV, NN = state_grid_visible(xlim, ylim)
Vn = np.linspace(*xlim, 600)
for ax, I, letter in zip(axs, (150, 300, 470), "abc"):  # same currents as fig 3
    q = {**PARAMS, "I": I}
    dV, dN = vector_field_visible(morris_lecar, q, VV, NN)
    draw_direction_field(ax, VV, NN, dV, dN, np.ptp(xlim), np.ptp(ylim), color="grey", alpha=.35,
                         width=0.003, headwidth=4, headlength=4)
    ax.plot(Vn, v_nullcline(Vn, q), color=d_purple, lw=1.5, label=r"$\dot V=0$")
    ax.plot(Vn, n_nullcline(Vn, q), color=d_orange, lw=1.5, label=r"$\dot N=0$")
    s = simulate(morris_lecar, REST, (0, 600), q, t_eval=np.linspace(0, 600, 12001))
    ax.plot(s.y[0], s.y[1], color=d_red, lw=0.9, label="after a step from the $I=0$ rest state")
    eq = find_equilibria(morris_lecar, GUESSES, q)[0]
    ax.plot(*eq.state, "o", ms=6, mfc=d_green if eq.stable else "white", mec=d_green, mew=1.4, zorder=5)
    if I == 300:  # limit cycle: start near the equilibrium and keep the end
        s = simulate(morris_lecar, eq.state + [0.5, 0], (0, 3000), q, t_eval=np.linspace(0, 3000, 60001))
        late = s.t > 2700
        ax.plot(s.y[0][late], s.y[1][late], color=d_green, lw=2.2, zorder=4, label="limit cycle")
    ax.set(xlim=xlim, ylim=ylim, xlabel="$V$ (mV)")
    ax.set_title(fr"({letter}) $I={I}$ $\mu$A cm$^{{-2}}$" + "\n" + eq.classification, loc="left")
axs[0].set_ylabel("$N$ (fraction of K$^+$ channels open)")
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, loc="outside lower center", ncol=4)
render_figure(fig, "fig4_phase_planes")

# Figure 5: bifurcation diagram

fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0), layout="constrained")
ax = axs[0]
ax.plot(np.where(stab9, I9, np.nan), V9, "-", color="k", label="stable equilibrium")
ax.plot(np.where(~stab9, I9, np.nan), V9, "--", color="k", label="unstable equilibrium")
ax.plot(cyc9["I"], cyc9["Vmax"], "-", color=d_green, label="limit cycle (min, max $V$)")
ax.plot(cyc9["I"], cyc9["Vmin"], "-", color=d_green)
osc = np.isfinite(scan9[:, 3])
ax.plot(scan9[osc, 0], scan9[osc, 1], "o", color=d_orange, ms=2.5, zorder=1, label="long simulations")
ax.plot(scan9[osc, 0], scan9[osc, 2], "o", color=d_orange, ms=2.5, zorder=1)
for k, hp in enumerate(hopf9):
    ax.axvline(hp["I"], color="grey", ls=":")
    ax.text(hp["I"], 42, f"HB$_{k + 1}$", ha="center", va="bottom", color=GREY,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set(xlim=(0, 550), ylim=(-55, 48), xlabel=r"applied current $I$ ($\mu$A cm$^{-2}$)", ylabel="$V$ (mV)",
       title="Bifurcation diagram")
fig.legend(loc="outside lower center", ncol=4, columnspacing=1.2)
panel_label(ax, "(a)")

ax = axs[1]  # max real part of the eigenvalues
ax.plot(I9, eig9.real.max(axis=1), color="k")
ax.axhline(0, color="black", ls=":", lw=1)
ax.set(xlim=(0, 550), ylim=(-0.2, 0.05), xlabel=r"applied current $I$ ($\mu$A cm$^{-2}$)",
       ylabel="max Re(eigenvalue) (ms$^{-1}$)", title="Stability of the equilibrium")
panel_label(ax, "(b)")
render_figure(fig, "fig5_bifurcation")

# Figure 6: Fig. 11 parameters (Class I) vs Fig. 9 (Class II)

P11 = PARAMS_FIG11
rest11 = find_equilibria(morris_lecar, GUESSES, P11)[0].state
I11, X11, eig11, stab11 = equilibrium_branch(P11, rest11, (-20, 140))
V11 = X11[:, 0]
I11_low, X11_low, _, _ = equilibrium_branch(P11, rest11, (-20, 140), step=-0.5)  # rest state for I < 0
folds11 = fold_points(I11, V11)
hopf11 = hopf_points(I11, V11, eig11, P11)
cyc11 = join(
    cycle_branch(P11, 50.0, (-40, 0.0), np.r_[np.arange(50, 36, -0.25), np.arange(36, 33.5, -0.02)]),
    cycle_branch(P11, 50.0, (-40, 0.0), np.r_[np.arange(50.5, 95, 0.5), np.arange(95, 98, 0.01)]),
)
print("Fig. 11 set: folds", folds11, "Hopf", hopf11)
print("cycles from I =", cyc11["I"].min(), "(period", cyc11["T"][0], "ms) to", cyc11["I"].max())

check11 = brute_force_scan(P11, [30, 33, 33.4, 33.6, 34, 35, 37, 40, 60, 90, 120], rest11, t_end=8000, t_keep=4000)
check9 = brute_force_scan(PARAMS, [280, 285, 292, 320, 400, 460, 470], REST, t_end=5000, t_keep=3000)
sn = [f for f in folds11 if f["I"] > 0][0]
near = np.isfinite(check11[:, 3]) & (check11[:, 0] < 41)
print("spike height (mV):", check11[near][0, 2] - check11[near][0, 1])

fig, axs = plt.subplots(1, 2, figsize=(6.3, 3.0), layout="constrained")
ax = axs[0]
ax.plot(np.where(stab11, I11, np.nan), V11, "-", color="k", label="stable")
ax.plot(I11_low, X11_low[:, 0], "-", color="k")
ax.plot(np.where(~stab11, I11, np.nan), V11, "--", color="k", label="unstable")
ax.plot(cyc11["I"], cyc11["Vmax"], "-", color=d_green, label="limit cycle")
ax.plot(cyc11["I"], cyc11["Vmin"], "-", color=d_green)
for x, name in ((sn["I"], "SNIC"), (hopf11[0]["I"], "Hopf")):
    ax.axvline(x, color="grey", ls=":")
    ax.text(x, -82, name, ha="center", va="bottom", color=GREY, bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.set(xlim=(-20, 140), ylim=(-85, 35), xlabel=r"applied current $I$ ($\mu$A cm$^{-2}$)", ylabel="$V$ (mV)",
       title="Fig. 11 parameters")
fig.legend(*ax.get_legend_handles_labels(), loc="outside lower left", ncol=3)
panel_label(ax, "(a)")

ax = axs[1]  # f-I curves for both sets
for scan, cyc, colour, label in ((check11, cyc11, d_purple, "Fig. 11 set"), (check9, cyc9, d_orange, "Fig. 9 set")):
    firing_rate = np.where(np.isfinite(scan[:, 3]), 1000.0 / scan[:, 3], 0.0)
    ax.plot(cyc["I"], 1000 / cyc["T"], "-", color=colour, label=label)
    ax.plot(scan[:, 0], firing_rate, "o", color=colour)
ax.set(xlabel=r"applied current $I$ ($\mu$A cm$^{-2}$)", ylabel="firing rate (Hz)",
       xlim=(0, 500), ylim=(0, 45), title="$f$–$I$ curves")
ax.legend(loc="lower right")
panel_label(ax, "(b)")
render_figure(fig, "fig6_class1_vs_class2")

# Checks
# Hopf points again with numerical_jacobian instead of my Jacobian

def max_real_numerical(v):
    J = numerical_jacobian(morris_lecar, np.array([v, n_inf(v, PARAMS)]), {**PARAMS, "I": I_ss(v, PARAMS)})
    return np.linalg.eigvals(J).real.max()


hopf_num = [I_ss(brentq(max_real_numerical, a, b), PARAMS) for a, b in [(-5, 2), (5, 15)]]
print("largest change in the Hopf points:", max(abs(h["I"] - x) for h, x in zip(hopf9, hopf_num)))