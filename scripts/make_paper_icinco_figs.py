#!/usr/bin/env python3
"""Regenerate the combined ICINCO paper figures from the selected real runs.

Outputs (written to ``template_icinco/figs/``):
  - ``real_selected_velocity_smoothed.{pdf,png}``  (3 rows x 2 cols)
  - ``selected_trajectories_clean.{pdf,png}``      (1 row x 3 cols)
  - ``attached_velocity_{method}.{pdf,png}``        (per-controller, 2 rows)

The per-controller ``attached_velocity_{method}`` panels (linear over
angular) are the velocity figures included in the paper. Their axes are
auto-scaled and no command-bound dashes are drawn.

Most display traces are lightly smoothed; the TS panel is drawn directly
from the exported ``previews/ts_velocity_.csv`` command log with no
smoothing. The peak/effort numbers in the paper tables are still computed
from the raw commands elsewhere.

Usage:
  python3 scripts/make_paper_icinco_figs.py
"""
from __future__ import annotations

import csv
import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator, MultipleLocator  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "template_icinco", "figs")

IMG_W, IMG_H = 640.0, 480.0
# Proper controller names used as the in-plot panel titles (replacing the
# internal method keys ibvs_classic / qmm_mpc / ts_lmi_d).
DISPLAY_NAME = {
    "ibvs_classic": "Classical IBVS",
    "qmm_mpc": "UD\u2013TP MPC, R = 2",
    "ts_lmi_d": "TS\u2013PDC",
}
SMOOTH_WIN = 5  # default centered moving-average window for the display traces
# Heavier display smoothing for the noisier MPC run (kept off the raw
# command peaks reported in the tables, which are computed elsewhere).
SMOOTH_WIN_BY_METHOD = {"ibvs_classic": 5, "qmm_mpc": 31}
# Attached velocity panels drawn directly from an exported command log instead
# of the raw recorder run; these are plotted with no display smoothing.
ATTACHED_VELOCITY_SOURCE = {"ts_lmi_d": "previews/ts_velocity_.csv"}
# Per-method y-axis tick spacing (numeric scale, not an axis limit):
# (linear [m/s] tick step, angular [rad/s] tick step). None = matplotlib default.
# 0.02 rather than 0.025 on the linear axis: "0.025"/"-0.025" are the widest
# tick labels in the whole figure and cost the plot area a character of width
# on both sides of zero for no extra information.
YTICK_STEP_BY_METHOD = {
    "qmm_mpc": (0.02, 0.05),
}
# Per-method y-axis limits for the attached panels. Empty -> auto-scale (full
# scale) for every method.
YLIM_BY_METHOD: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {}
# Explicit y-ticks for the attached panels. Empty -> default tick placement.
YTICKS_BY_METHOD: Dict[str, Tuple[List[float], List[float]]] = {}

# (method label, csv path, linear ylim | None=auto, angular ylim | None=auto)
RUNS: List[Tuple[str, str, Optional[Tuple[float, float]], Optional[Tuple[float, float]]]] = [
    ("ibvs_classic", "runs/recorder_ibvs_classic_20260602_144836_completed.csv", (-0.1, 0.1), None),
    ("qmm_mpc",      "runs/recorder_qmm_mpc_20260602_145546.csv",                 (-0.1, 0.1), None),
    ("ts_lmi_d",     "recorder_ts_lmi_d_20260602_142243.csv",                     None,        None),
]

# ---------------------------------------------------------------------------
# Typography of the per-controller velocity panels (paper Figure 3).
#
# The three panels are included side by side at ``width=0.31\textwidth``. The
# ICINCO class gives \textwidth = 449.59116 TeX pt and a TeX point is 1/72.27
# in, so the printed width of one panel is 0.31 * 449.59116 / 72.27 = 1.929 in.
# The canvas used to be 8.0 x 6.0 in, i.e. LaTeX shrank it by 1.929 / 8.0 =
# 0.241 and every font with it: the 8 pt legend printed at 1.9 pt and the 10 pt
# tick labels at 2.4 pt. Increasing the export DPI cannot fix that, because the
# problem is the physical type size after insertion.
#
# Drawing the panel on a canvas of exactly the printed width makes the scale
# factor 1.0, so the point sizes below are the point sizes that reach the page.
# If the fraction is changed in the .tex, change PANEL_FRACTION to match.
#
# Three panels plus two \hfill gaps have to fit one \textwidth. At 0.31 each
# they used 0.93 of it and threw the remaining 0.07 (about 0.44 in) away as
# white space between the panels. 0.325 each leaves a 0.025 gutter, which is
# still a visible separation but hands the rest of that slack to the plots.
PANEL_FRACTION = 0.325             # must match width=<frac>\textwidth in the .tex
TEXTWIDTH_PT = 449.59116           # \the\textwidth of the ICINCO template
TEX_PT_PER_IN = 72.27              # a TeX point is 1/72.27 in
PANEL_W_IN = PANEL_FRACTION * TEXTWIDTH_PT / TEX_PT_PER_IN   # 2.022 in
# Landscape axes read as "wide": at 2.35 in the two stacked axes were nearly
# square, so the curves looked compressed horizontally however much width the
# canvas had. Shortening the canvas widens the aspect of each axes box.
PANEL_H_IN = 2.02                  # two stacked axes; the .tex no longer caps height

PANEL_FS_TICK = 8.0                # printed size of the scale numbers
PANEL_FS_LEGEND = 8.0              # printed size of the legend
PANEL_FS_LABEL = 9.0               # printed size of the axis labels
PANEL_FS_TITLE = 9.5               # printed size of the panel title
PANEL_LW = 1.1                     # trace width at scale 1.0
# Top padding added to the auto-scaled y range. The legend no longer sits
# inside the axes, so this only has to keep the trace off the top spine
# instead of clearing a legend box (which cost 30% of the plot height).
PANEL_YPAD = 0.06


def panel_rc() -> Dict[str, object]:
    """rcParams shared by the per-controller velocity panels.

    ``pdf.fonttype = 42`` emits TrueType instead of Type 3 glyphs, so the
    vector PDF carries properly embedded, subsettable fonts.
    """
    return {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": PANEL_FS_TICK,
        "axes.titlesize": PANEL_FS_TITLE,
        "axes.labelsize": PANEL_FS_LABEL,
        "xtick.labelsize": PANEL_FS_TICK,
        "ytick.labelsize": PANEL_FS_TICK,
        "legend.fontsize": PANEL_FS_LEGEND,
        "axes.linewidth": 0.7,
        "grid.linewidth": 0.45,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 1.5,
        # The y tick numbers and the y label are the only things standing
        # between the left spine and the page edge, and on a 2 in panel they
        # cost about a fifth of the width. Tight pads give that back to the
        # data area.
        "ytick.major.pad": 1.0,
        "axes.titlepad": 3.0,
        "axes.labelpad": 1.0,
    }


def panel_legend(fig, ax) -> None:
    """One shared, frameless legend strip under the panel title.

    Both axes plot the same three components, so a legend inside each of them
    was drawn twice and forced 30% of extra head space into both plots just to
    avoid overlapping a trace. Hoisting a single legend to the figure margin
    gives that height back to the data.
    """
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 0.945), fontsize=PANEL_FS_LEGEND,
               frameon=False, handlelength=1.4, handletextpad=0.4,
               columnspacing=1.2, borderaxespad=0.0)


def resolve(path: str) -> str:
    """Find a run CSV whether it lives in the repo root or in runs/."""
    cands = [
        os.path.join(ROOT, path),
        os.path.join(ROOT, "runs", os.path.basename(path)),
        os.path.join(ROOT, os.path.basename(path)),
    ]
    for c in cands:
        if os.path.isfile(c):
            return c
    raise FileNotFoundError(f"Could not locate run CSV for '{path}'")


def ff(x) -> float:
    try:
        if x is None or x == "":
            return float("nan")
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def load(path: str) -> Dict[str, np.ndarray]:
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols: Dict[str, np.ndarray] = {}
    if not rows:
        return cols
    for key in rows[0].keys():
        cols[key] = np.array([ff(r.get(key)) for r in rows], dtype=float)
    t = cols.get("t")
    if t is not None and np.isfinite(t).any():
        cols["t"] = t - t[np.isfinite(t)][0]
    return cols


def smooth(y: np.ndarray, w: int = SMOOTH_WIN) -> np.ndarray:
    """NaN-aware centered moving average."""
    y = np.asarray(y, dtype=float)
    if w <= 1 or y.size == 0:
        return y
    kernel = np.ones(w)
    valid = np.isfinite(y).astype(float)
    filled = np.where(np.isfinite(y), y, 0.0)
    num = np.convolve(filled, kernel, mode="same")
    den = np.convolve(valid, kernel, mode="same")
    return np.where(den > 0, num / den, np.nan)


def autolim(arrays: List[np.ndarray], margin: float = 0.08, floor: float = 0.04) -> Tuple[float, float]:
    vals = np.concatenate([np.asarray(a, dtype=float) for a in arrays])
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return -floor, floor
    lo, hi = float(np.min(vals)), float(np.max(vals))
    if hi - lo < floor:
        c = 0.5 * (lo + hi)
        lo, hi = c - 0.5 * floor, c + 0.5 * floor
    pad = margin * (hi - lo)
    return lo - pad, hi + pad


def make_velocity_figure(data: List[Tuple[str, Dict[str, np.ndarray], Optional[Tuple[float, float]], Optional[Tuple[float, float]]]]) -> None:
    n = len(data)
    fig, axs = plt.subplots(n, 2, figsize=(9.6, 3.0 * n), sharex="row")
    if n == 1:
        axs = np.array([axs])
    lin_keys = (("v_x", "C0"), ("v_y", "C1"), ("v_z", "C2"))
    ang_keys = (("w_x", "C0"), ("w_y", "C1"), ("w_z", "C2"))

    for i, (method, cols, lin_ylim, ang_ylim) in enumerate(data):
        t = cols.get("t", np.array([]))

        ax_lin = axs[i, 0]
        lin_series = [smooth(cols.get(k, np.full_like(t, np.nan))) for k, _ in lin_keys]
        for (k, color), y in zip(lin_keys, lin_series):
            ax_lin.plot(t, y, color=color, label=k, linewidth=1.3)
        ylim = lin_ylim if lin_ylim is not None else autolim(lin_series)
        ax_lin.set_ylim(*ylim)
        ax_lin.set_ylabel("linear [m/s]")
        ax_lin.set_title(DISPLAY_NAME.get(method, method))
        ax_lin.grid(True, alpha=0.3)
        ax_lin.legend(ncol=3, fontsize=8, loc="best")

        ax_ang = axs[i, 1]
        ang_series = [smooth(cols.get(k, np.full_like(t, np.nan))) for k, _ in ang_keys]
        for (k, color), y in zip(ang_keys, ang_series):
            ax_ang.plot(t, y, color=color, label=k, linewidth=1.3)
        ylim_a = ang_ylim if ang_ylim is not None else autolim(ang_series)
        ax_ang.set_ylim(*ylim_a)
        ax_ang.set_ylabel("angular [rad/s]")
        ax_ang.set_title(DISPLAY_NAME.get(method, method))
        ax_ang.grid(True, alpha=0.3)
        ax_ang.legend(ncol=3, fontsize=8, loc="best")

    for j in range(2):
        axs[-1, j].set_xlabel("time [s]")

    fig.suptitle("Recorded camera velocity commands — selected real runs")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    os.makedirs(OUTD, exist_ok=True)
    fig.savefig(os.path.join(OUTD, "real_selected_velocity_smoothed.pdf"))
    fig.savefig(os.path.join(OUTD, "real_selected_velocity_smoothed.png"), dpi=160)
    plt.close(fig)


def make_trajectory_figure(data: List[Tuple[str, Dict[str, np.ndarray], Optional[Tuple[float, float]], Optional[Tuple[float, float]]]]) -> None:
    n = len(data)
    fig, axs = plt.subplots(1, n, figsize=(4.0 * n, 4.4), sharex=True, sharey=True)
    if n == 1:
        axs = np.array([axs])
    colors = ["C0", "C1", "C2", "C3"]

    for ax, (method, cols, _ll, _al) in zip(axs, data):
        for j in range(4):
            u = cols.get(f"u{j}")
            v = cols.get(f"v{j}")
            if u is None or v is None:
                continue
            m = np.isfinite(u) & np.isfinite(v)
            ax.plot(u[m], v[m], color=colors[j], label=f"p{j}", linewidth=1.4)
            ud = cols.get(f"u{j}_des")
            vd = cols.get(f"v{j}_des")
            if ud is not None and vd is not None and np.isfinite(ud).any() and np.isfinite(vd).any():
                ax.scatter([ud[np.isfinite(ud)][-1]], [vd[np.isfinite(vd)][-1]],
                           marker="x", s=80, color="k", zorder=5)
        ax.set_xlim(0, IMG_W)
        ax.set_ylim(IMG_H, 0)
        ax.set_title(DISPLAY_NAME.get(method, method))
        ax.set_xlabel("u [px]")
        ax.grid(True, alpha=0.3)
    axs[0].set_ylabel("v [px]")
    axs[0].legend(ncol=2, fontsize=8, loc="upper right")

    fig.suptitle("Image-plane feature trajectories — selected real runs")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(OUTD, exist_ok=True)
    fig.savefig(os.path.join(OUTD, "selected_trajectories_clean.pdf"))
    fig.savefig(os.path.join(OUTD, "selected_trajectories_clean.png"), dpi=160)
    plt.close(fig)


def make_attached_trajectory_panels(data: List[Tuple[str, Dict[str, np.ndarray], Optional[Tuple[float, float]], Optional[Tuple[float, float]]]]) -> None:
    """Per-controller image-plane feature trajectory panels used in the paper
    as ``attached_trajectory_{method}.pdf``. Black crosses mark the desired
    target corners; the panel title is the proper controller name."""
    colors = ["C0", "C1", "C2", "C3"]
    os.makedirs(OUTD, exist_ok=True)
    for method, cols, _ll, _al in data:
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        for j in range(4):
            u = cols.get(f"u{j}")
            v = cols.get(f"v{j}")
            if u is None or v is None:
                continue
            m = np.isfinite(u) & np.isfinite(v)
            ax.plot(u[m], v[m], color=colors[j], label=f"p{j}", linewidth=1.4)
            ud = cols.get(f"u{j}_des")
            vd = cols.get(f"v{j}_des")
            if ud is not None and vd is not None and np.isfinite(ud).any() and np.isfinite(vd).any():
                ax.scatter([ud[np.isfinite(ud)][-1]], [vd[np.isfinite(vd)][-1]],
                           marker="x", s=80, color="k", zorder=5)
        ax.set_xlim(0, IMG_W)
        ax.set_ylim(IMG_H, 0)
        ax.set_xlabel("u [px]")
        ax.set_ylabel("v [px]")
        ax.set_title(DISPLAY_NAME.get(method, method))
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(OUTD, f"attached_trajectory_{method}.pdf"))
        fig.savefig(os.path.join(OUTD, f"attached_trajectory_{method}.png"), dpi=160)
        plt.close(fig)


def make_attached_velocity_panels(data: List[Tuple[str, Dict[str, np.ndarray], Optional[Tuple[float, float]], Optional[Tuple[float, float]]]]) -> None:
    """Per-controller stacked velocity panels (linear over angular) used in the
    paper as ``attached_velocity_{method}.pdf``. Axes are auto-scaled and no
    command-bound dashes are drawn."""
    # (csv key, colour, legend label)
    lin_keys = (("v_x", "C0", r"$v_x$"), ("v_y", "C1", r"$v_y$"), ("v_z", "C2", r"$v_z$"))
    ang_keys = (("w_x", "C0", r"$\omega_x$"), ("w_y", "C1", r"$\omega_y$"), ("w_z", "C2", r"$\omega_z$"))
    os.makedirs(OUTD, exist_ok=True)
    for method, cols, _lin_ylim, _ang_ylim in data:
        source = ATTACHED_VELOCITY_SOURCE.get(method)
        if source is not None:
            cols = load(resolve(source))
            win = 1
        else:
            win = SMOOTH_WIN_BY_METHOD.get(method, SMOOTH_WIN)
        t = cols.get("t", np.array([]))
        ytick_step = YTICK_STEP_BY_METHOD.get(method)
        ylim_over = YLIM_BY_METHOD.get(method)
        yticks_over = YTICKS_BY_METHOD.get(method)
        with plt.rc_context(panel_rc()):
            fig, (ax_lin, ax_ang) = plt.subplots(
                2, 1, figsize=(PANEL_W_IN, PANEL_H_IN), sharex=True,
                layout="constrained")
            # constrained_layout (rather than tight_layout) keeps the title,
            # the axis labels and the tick numbers from being clipped now that
            # they take up a real fraction of this small canvas. The top rect
            # reserves the strip holding the title and the shared legend.
            fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, hspace=0.03,
                                        rect=(0, 0, 1, 0.88))

            lin_series = [smooth(cols.get(k, np.full_like(t, np.nan)), win) for k, _, _ in lin_keys]
            for (k, color, lab), y in zip(lin_keys, lin_series):
                ax_lin.plot(t, y, color=color, label=lab, linewidth=PANEL_LW)
            lo, hi = ylim_over[0] if ylim_over is not None else autolim(lin_series)
            ax_lin.set_ylim(lo, hi + PANEL_YPAD * (hi - lo))
            if yticks_over is not None:
                ax_lin.set_yticks(yticks_over[0])
            if ytick_step is not None:
                ax_lin.yaxis.set_major_locator(MultipleLocator(ytick_step[0]))
            # Symbols rather than "linear [m/s]" / "angular [rad/s]": the words
            # are wider than the 1.93 in panel can spare and crowded the
            # neighbouring panel in the three-up figure.
            ax_lin.set_ylabel(r"$v$ [m/s]")
            ax_lin.grid(True, alpha=0.3)

            ang_series = [smooth(cols.get(k, np.full_like(t, np.nan)), win) for k, _, _ in ang_keys]
            for (k, color, lab), y in zip(ang_keys, ang_series):
                ax_ang.plot(t, y, color=color, label=lab, linewidth=PANEL_LW)
            lo, hi = ylim_over[1] if ylim_over is not None else autolim(ang_series)
            ax_ang.set_ylim(lo, hi + PANEL_YPAD * (hi - lo))
            if yticks_over is not None:
                ax_ang.set_yticks(yticks_over[1])
            if ytick_step is not None:
                ax_ang.yaxis.set_major_locator(MultipleLocator(ytick_step[1]))
            ax_ang.set_ylabel(r"$\omega$ [rad/s]")
            ax_ang.set_xlabel("time [s]")
            ax_ang.grid(True, alpha=0.3)

            for ax in (ax_lin, ax_ang):
                # Fewer, rounder numbers: at 8 pt the old default tick density
                # crowded this narrow panel, and the shorter canvas leaves less
                # vertical room between y ticks than before.
                if ytick_step is None and yticks_over is None:
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
                # Suppress the shared "1e-2" offset box, which would print far
                # below the 8 pt floor.
                ax.ticklabel_format(axis="y", style="plain", useOffset=False)

            fig.suptitle(DISPLAY_NAME.get(method, method), fontsize=PANEL_FS_TITLE)
            # Legend labels are identical in both axes; draw the strip once.
            panel_legend(fig, ax_lin)
            fig.savefig(os.path.join(OUTD, f"attached_velocity_{method}.pdf"))
            fig.savefig(os.path.join(OUTD, f"attached_velocity_{method}.png"), dpi=300)
            plt.close(fig)


def main() -> int:
    data = []
    for method, path, lin_ylim, ang_ylim in RUNS:
        cols = load(resolve(path))
        data.append((method, cols, lin_ylim, ang_ylim))
    make_velocity_figure(data)
    make_attached_velocity_panels(data)
    make_trajectory_figure(data)
    make_attached_trajectory_panels(data)
    print(f"wrote figures to {OUTD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
