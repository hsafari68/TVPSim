"""Plots for slab conversion, kinetics and parameter estimation."""
import numpy as np
import matplotlib.pyplot as plt
from .calibration_figure import (
    CalibrationFigureStyle, CalibrationPlotCurve, calibration_plot_statistics,
    load_calibration_plot_data, plot_calibration_figure, save_calibration_figure,
)
from .model import observation_weights

COLORS = ["#17365D", "#159A9C", "#C88732", "#8662A5", "#BB4D55", "#64813B"]


def _apply_style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.labelsize": 11, "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .8, "lines.linewidth": 1.8,
                         "xtick.direction": "out", "ytick.direction": "out",
                         "legend.frameon": False, "legend.fontsize": 9,
                         "figure.dpi": 130, "savefig.dpi": 300,
                         "axes.prop_cycle": plt.cycler(color=COLORS), "figure.facecolor": "white"})


def _clean(ax):
    ax.grid(axis="y", color="#D9DEE5", lw=.5, alpha=.7)
    ax.set_axisbelow(True)


def plot_fit(data, simulation, *, title="1D FTIR calibration", label="Model", curve=None):
    _apply_style()
    fig, axes = plt.subplots(2, 1, figsize=(7.1, 5.4), sharex=True,
                             gridspec_kw={"height_ratios": [3.1, 1]}, layout="constrained")
    t, y, p = data.times_s, data.conversion*100, simulation.observed_conversion*100
    plotted=simulation if curve is None else curve
    axes[0].plot(plotted.times_s, plotted.observed_conversion*100, label=label, color=COLORS[0])
    axes[0].scatter(t, y, label="Measured FTIR", s=23, color=COLORS[1], edgecolor="white", linewidth=.5, zorder=3)
    if data.sigma_conversion is not None:
        axes[0].errorbar(t, y, yerr=100*data.sigma_conversion, fmt="none", color=COLORS[1], lw=.8)
    axes[0].set(ylabel="C=C conversion (%)", title=title)
    axes[0].legend(loc="lower right")
    rms = np.sqrt(np.mean((p-y)**2))
    axes[0].text(.03, .93, f"RMSE = {rms:.3f} percentage points", transform=axes[0].transAxes,
                 va="top", fontsize=9, color=COLORS[0])
    axes[1].axhline(0, color="#788593", lw=.8)
    axes[1].plot(t, p-y, "o-", markersize=3, color=COLORS[2], lw=1)
    axes[1].set(xlabel="Time (s)", ylabel="Residual (pp)")
    for ax in axes:
        _clean(ax)
    return fig


def plot_history(fit):
    _apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    history = [step for step in fit.history
               if step["start"] > 0 and step.get("phase") != "final sensitivity"]
    readable = bool(history) and "rmse_percentage_points" in history[0]
    value_key = "rmse_percentage_points" if readable else "scaled_half_sse"
    best_key = "best_rmse_percentage_points" if readable else "best_scaled_half_sse"
    label = "Conversion RMSE (percentage points)" if readable else "Scaled least-squares cost"
    for start in sorted({h["start"] for h in history}):
        items = [h for h in history if h["start"] == start and h.get(value_key) is not None and h.get("failure") is None]
        axes[0].plot([h["evaluation"] for h in items], [h[value_key] for h in items],
                     ".", markersize=3, alpha=.4, label=f"Start {start}")
    good = [h for h in history if h.get(best_key) is not None]
    axes[0].plot([h["evaluation"] for h in good],[h[best_key] for h in good],color=COLORS[0],label="Best fit so far")
    axes[0].set(xlabel="Forward evaluation (including derivatives)",ylabel=label,title="Optimization progress")
    axes[0].legend(fontsize=8)
    axes[0].set_yscale("symlog",linthresh=.05 if readable else 1e-4)
    cost = [s.get(value_key,s["scaled_half_sse"]) for s in fit.starts]
    axes[1].bar([str(s["start"]) for s in fit.starts],cost,color=COLORS[1])
    axes[1].set(xlabel="Starting point",ylabel=label,title="Final error from each start")
    for ax in axes: _clean(ax)
    return fig


def plot_physics(simulation):
    _apply_style()
    r = simulation
    w = observation_weights(r.experiment)
    rate = r.rate_fields()
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.2), layout="constrained")
    axes[0,0].plot(r.times_s, r.state[:,:,2]@w, color=COLORS[1], label="Oxygen")
    axes[0,0].set(xlabel="Time (s)", ylabel=r"ATR oxygen (mol m$^{-3}$)", title="Oxygen depletion")
    twin = axes[0,0].twinx()
    twin.plot(r.times_s, r.state[:,:,3]@w, color=COLORS[2], label="Active radicals")
    twin.set_ylabel(r"Active radicals (mol m$^{-3}$)", color=COLORS[2])
    for key, label in [("oxygen_hazard",r"$k_z Z$"),("propagation_hazard",r"$k_p M$"),("termination_hazard",r"$2k_t R$")]:
        values=rate[key]@w
        axes[0,1].semilogy(r.times_s, np.where(values>0,values,np.nan), label=label)
    axes[0,1].set(xlabel="Time (s)", ylabel=r"Hazard per radical (s$^{-1}$)", title="Inhibition, propagation and termination")
    axes[0,1].set_ylim(1e-4,1e6)
    axes[0,1].legend(fontsize=9)
    axes[1,0].plot(r.times_s, r.state[:,:,4]@w-273.15, label="ATR region")
    axes[1,0].plot(r.times_s, r.state[:,:,4].max(axis=1)-273.15, "--", label="Slab maximum")
    axes[1,0].set(xlabel="Time (s)", ylabel="Temperature (°C)", title=f"Temperature ({r.experiment.thermal})")
    axes[1,0].legend(fontsize=8)
    indices = np.unique(np.linspace(0,len(r.times_s)-1,5).astype(int)[1:])
    for index in indices:
        axes[1,1].plot(r.z_m*1e3,r.conversion[index]*100,label=f"{r.times_s[index]:g} s")
    axes[1,1].set(xlabel="Depth from illuminated surface (mm)", ylabel="Local conversion (%)", title="Spatial conversion")
    axes[1,1].legend(fontsize=8)
    for ax in axes.ravel():
        _clean(ax)
    return fig


