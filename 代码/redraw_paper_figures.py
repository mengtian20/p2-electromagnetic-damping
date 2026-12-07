"""Redraw the two paper figures whose terminology was revised.

Only plotting and labels are changed.  Curves are calculated from the same
accepted equations and CSV trajectories used by the paper.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ellipe, ellipk

from p2_core import g_dimensionless, g_eff_squared, cached_leggauss

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "数值结果"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["SimSun", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.unicode_minus": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "savefig.dpi": 200,
})
COLORS = {0.0: "C0", 0.5: "C2", 1.0: "C3"}
LABELS = {0.0: r"中心 $x_c=0$", 0.5: r"偏置 $x_c=0.5$", 1.0: r"偏置 $x_c=1$"}


def read_csv(name):
    with (OUT / name).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def close(a, b, tol=1e-10):
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=tol)


def hat_g(zeta, beta):
    zeta = np.asarray(zeta, dtype=float)
    m = 4.0 * beta / ((1.0 + beta) ** 2 + zeta * zeta)
    k = np.sqrt(m)
    return np.sqrt(beta) * ((2.0 / k - k) * ellipk(m) - (2.0 / k) * ellipe(m))


def g_finite(u, coil_offset, beta, eta):
    zeta = coil_offset - np.asarray(u, dtype=float)
    half = 0.5 * eta
    return (hat_g(zeta - half, beta) - hat_g(zeta + half, beta)) / (
        math.pi * beta * beta * eta
    )


def g_model(u, coil_offset, beta, eta):
    if beta == 0.0 and eta == 0.0:
        return g_dimensionless(u, coil_offset)
    return g_finite(u, coil_offset, beta, eta)


def geff(amplitude, coil_offset, beta, eta, order=2048):
    amplitude = np.asarray(amplitude, dtype=float)
    if beta == 0.0 and eta == 0.0:
        return g_eff_squared(amplitude, coil_offset, quadrature_order=order)
    nodes, weights = cached_leggauss(order)
    theta = np.pi * (nodes + 1.0)
    u = amplitude[..., None] * np.cos(theta)
    values = g_finite(u, coil_offset, beta, eta) ** 2 * np.sin(theta) ** 2
    return np.sum(values * np.pi * weights, axis=-1) / np.pi


def small_amplitude_limit(coil_offset, beta, eta):
    return float(np.asarray(g_model(0.0, coil_offset, beta, eta))) ** 2


def redraw_three_configurations():
    amplitudes = np.linspace(0.0, 3.0, 601)
    offsets = [0.0, 0.5, 1.0]
    averages = {xc: g_eff_squared(amplitudes, xc, 512) for xc in offsets}
    rows = read_csv("三构型对照.csv")

    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0))
    ax = axes[0, 0]
    for xc in offsets:
        ax.plot(amplitudes, averages[xc], color=COLORS[xc], label=LABELS[xc])
    ax.plot(0.9431977460, 0.1152945312, "o", color="C0", ms=4)
    ax.annotate("中心内部最优", (0.9431977460, 0.1152945312), xytext=(1.25, 0.14),
                arrowprops={"arrowstyle": "->", "lw": 0.8})
    ax.set(xlabel=r"振幅 $A/a$", ylabel=r"周期平均耦合 $\overline{g^2}$",
           title="(a) 三构型等效阻尼与小振幅极限", xlim=(0, 3), ylim=(0, 0.21))
    ax.legend(frameon=False, fontsize=9)

    ax = axes[0, 1]
    for xc in offsets:
        ax.plot(amplitudes, averages[xc], color=COLORS[xc], label=LABELS[xc])
        limit = float(np.asarray(g_dimensionless(0.0, xc))) ** 2
        ax.axhline(limit, color=COLORS[xc], ls="--", lw=0.8, alpha=0.7)
    ax.text(1.55, 0.195, "小振幅极限", fontsize=9)
    ax.set(xlabel=r"振幅 $A/a$", ylabel=r"$2\zeta_0+2\zeta_e\overline{g^2}$",
           title=r"(b) 包络速率（$\zeta_e=0.5,\ \zeta_0=0$）",
           xlim=(0, 3), ylim=(0, 0.21))

    for panel, column, ylabel, title in [
        (axes[1, 0], "A_full_peak", r"振幅 $A/a$", "(c) 完整峰值与慢变包络"),
        (axes[1, 1], "local_rate", r"局部速率 $-\mathrm{d}\ln A/\mathrm{d}\tau$", "(d) 局部速率及其小振幅极限"),
    ]:
        for xc in offsets:
            selected = [r for r in rows if close(r["coil_offset"], xc)
                        and close(r["zeta0"], 0.0) and close(r["A0"], 0.5)]
            tau = np.array([float(r["tau_peak"]) for r in selected])
            if column == "A_full_peak":
                full = np.array([float(r[column]) for r in selected])
                averaged = np.array([float(r["A_cycle_averaged"]) for r in selected])
                panel.plot(tau, full, color=COLORS[xc], lw=1.2, label=LABELS[xc])
                panel.plot(tau, averaged, color=COLORS[xc], ls="--", lw=0.9)
            else:
                valid = [r for r in selected if r[column]]
                tau = np.array([float(r["tau_peak"]) for r in valid])
                rate = np.array([float(r[column]) for r in valid])
                panel.plot(tau, rate, color=COLORS[xc], lw=1.2, label=LABELS[xc])
                limit = float(np.asarray(g_dimensionless(0.0, xc))) ** 2 * 0.5
                panel.axhline(limit, color=COLORS[xc], ls="--", lw=0.8)
        panel.set(xlabel=r"无量纲时间 $\tau$", ylabel=ylabel, title=title,
                  xlim=(0, 200))
    axes[1, 0].set_ylim(0, 0.55)
    axes[1, 1].set_ylim(0, 0.16)
    axes[1, 1].text(105, 0.145, "虚线：小振幅极限", fontsize=9)
    axes[1, 0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "10_三构型等效阻尼对照.png", bbox_inches="tight")
    plt.close(fig)


def redraw_finite_magnet():
    models = [(0.0, 0.0), (0.1, 0.05), (0.5, 0.5), (0.9, 0.05)]
    model_labels = ["点偶极子", r"$(\beta,\eta)=(0.1,0.05)$",
                    r"$(\beta,\eta)=(0.5,0.5)$", r"$(\beta,\eta)=(0.9,0.05)$"]
    colors = ["C0", "C1", "C2", "C3"]
    amplitudes = np.logspace(math.log10(0.01), math.log10(3.0), 81)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.55))
    ax = axes[0]
    for (beta, eta), label, color in zip(models, model_labels, colors):
        values = geff(amplitudes, 0.0, beta, eta)
        ax.plot(amplitudes, values, color=color, lw=1.3, label=label)
    ax.set(xlabel=r"振幅 $A/a$", ylabel=r"中心周期平均耦合 $\overline{g^2}$",
           title="(a) 有限磁体耦合与小振幅极限", xlim=(0, 3))
    ax.legend(frameon=False, fontsize=7.5)

    betas = [0.1, 0.25, 0.5, 0.75, 0.9]
    etas = [0.05, 0.25, 0.5]
    styles = {0.05: "-", 0.25: "--", 0.5: "-."}
    markers = {0.05: "o", 0.25: "s", 0.5: "^"}
    eta_colors = {0.05: "C0", 0.25: "C1", 0.5: "C2"}
    ax = axes[1]
    for eta in etas:
        ax.plot(betas, np.zeros(len(betas)), styles[eta], marker=markers[eta],
                color=eta_colors[eta], ms=4, label=rf"$\eta={eta}$")
    ax.text(0.47, 0.035, "所有几何的中心极限均为零", ha="center", fontsize=8.5)
    ax.set(xlabel=r"磁体半径比 $\beta=b/a$", ylabel=r"$A\to0$ 时的 $\overline{g^2}$",
           title="(b) 中心小振幅极限（均为零）", ylim=(-0.01, 0.09))
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    for eta in etas:
        for xc, ls in [(0.5, "-"), (1.0, "--")]:
            values = [small_amplitude_limit(xc, beta, eta) for beta in betas]
            ax.plot(betas, values, ls, marker=markers[eta], ms=3.5,
                    color=eta_colors[eta])
    ax.set(xlabel=r"磁体半径比 $\beta=b/a$", ylabel=r"$A\to0$ 时的 $\overline{g^2}$",
           title="(c) 偏置小振幅极限")
    eta_handles = [plt.Line2D([0], [0], color=eta_colors[eta], marker=markers[eta],
                              lw=1.2, label=rf"$\eta={eta}$") for eta in etas]
    eta_legend = ax.legend(handles=eta_handles, frameon=False, fontsize=7.5,
                           loc="upper left", title="磁体长度比", title_fontsize=7.5)
    ax.add_artist(eta_legend)
    offset_handles = [plt.Line2D([0], [0], color="0.25", ls=ls, lw=1.2,
                                 label=rf"$x_c={xc}$")
                      for xc, ls in [(0.5, "-"), (1.0, "--")]]
    ax.legend(handles=offset_handles, frameon=False, fontsize=7.5,
              loc="lower right", title="线圈位置", title_fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT / "14_有限磁体耦合与小振幅极限.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    redraw_three_configurations()
    redraw_finite_magnet()
    print("Updated figures 2 and 6 with small-amplitude-limit terminology.")
