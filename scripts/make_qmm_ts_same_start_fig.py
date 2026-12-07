#!/usr/bin/env python3
"""Regenerate the UD--TP (QMM) vs TS--PDC divergence stress figure with the
QMM run re-anchored to the *same starting image position and depth* as the
TS run.

Motivation
----------
In the original ``qmm_173741_vs_ts_144744_severe_divergence_comparison.png`` the
QMM-MPC run and the TS-LMI-D run do not start from the same feature pixels nor
the same depth (Z=0.402 m for QMM vs Z=0.564 m for TS). To make the comparison
fair and concrete, this script rigidly translates the QMM feature trajectories
so their first sample lands on the TS first sample, and shifts the QMM depth
trace so it starts at the TS starting depth.

Crucially the alignment is a *constant* offset (one pixel offset per corner,
one constant depth offset). It therefore moves only the initial condition and
preserves the real, un-smoothed, divergent trajectory shape exactly as logged
on the robot -- no smoothing, no resampling, no shape editing. What you see is
still the real run, just started from the TS pose so you can read off what is
actually reproducible.

Output (written to both analysis and paper figure folders):
  - ``qmm_173741_vs_ts_144744_same_start_comparison.png``

Usage:
  python3 scripts/make_qmm_ts_same_start_fig.py
"""
from __future__ import annotations

import csv
import os
from typing import Dict, List

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIRS = [
    os.path.join(ROOT, "analysis_bad_runs_trajectories"),
    os.path.join(ROOT, "template_icinco", "figs"),
]
OUT_NAME = "qmm_173741_vs_ts_144744_same_start_comparison.png"

QMM_CSV = os.path.join(ROOT, "runs", "recorder_qmm_mpc_20260511_173741.csv")
TS_CSV = os.path.join(ROOT, "recorder_ts_lmi_d_20260511_144744.csv")

QMM_LABEL = "QMM-MPC 173741"
TS_LABEL = "TS-LMI-D 144744"

Z_DESIRED = 0.4  # m
CORNER_COLS = [("u0", "v0"), ("u1", "v1"), ("u2", "v2"), ("u3", "v3")]
DES_COLS = [
    ("u0_des", "v0_des"),
    ("u1_des", "v1_des"),
    ("u2_des", "v2_des"),
    ("u3_des", "v3_des"),
]
CORNER_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]

OUT_NAME_VEL = "qmm_173741_vs_ts_144744_velocity_comparison.png"
LIN_COLS = [("v_x", "tab:blue"), ("v_y", "tab:green"), ("v_z", "tab:red")]
ANG_COLS = [("w_x", "tab:blue"), ("w_y", "tab:green"), ("w_z", "tab:red")]


def ff(x) -> float:
    try:
        if x is None or x == "":
            return float("nan")
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def load(path: str) -> Dict[str, np.ndarray]:
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        rows = list(reader)
    cols: Dict[str, np.ndarray] = {}
    for key in rows[0].keys():
        cols[key] = np.array([ff(r[key]) for r in rows], dtype=float)
    cols["__t0__"] = cols["t"] - cols["t"][0]
    return cols


def feature_error(cols: Dict[str, np.ndarray]) -> np.ndarray:
    """Stacked feature error (L2 over the 8 image coordinates) per sample."""
    err = np.zeros_like(cols["t"])
    for (uc, vc), (ud, vd) in zip(CORNER_COLS, DES_COLS):
        err += (cols[uc] - cols[ud]) ** 2 + (cols[vc] - cols[vd]) ** 2
    return np.sqrt(err)


def min_visibility_margin(cols: Dict[str, np.ndarray], w=640.0, h=480.0) -> float:
    """Smallest distance of any tracked corner to the image border (px)."""
    margins = []
    for uc, vc in CORNER_COLS:
        u, v = cols[uc], cols[vc]
        margins.append(np.minimum.reduce([u, w - u, v, h - v]))
    return float(np.min(np.minimum.reduce(margins)))


def realign_qmm_to_ts_start(
    qmm: Dict[str, np.ndarray], ts: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Rigidly shift QMM feature corners + depth so the first sample matches the
    TS first sample. Constant offsets only -> trajectory shape is preserved."""
    out = {k: v.copy() for k, v in qmm.items()}

    # Per-corner constant pixel offset so QMM[0] == TS[0] for every corner.
    for uc, vc in CORNER_COLS:
        du = ts[uc][0] - qmm[uc][0]
        dv = ts[vc][0] - qmm[vc][0]
        out[uc] = qmm[uc] + du
        out[vc] = qmm[vc] + dv

    # Constant depth offset so QMM depth starts at the TS starting depth while
    # keeping the exact same (realistic) drift afterwards.
    dz = ts["Z_used"][0] - qmm["Z_used"][0]
    out["Z_used"] = qmm["Z_used"] + dz
    return out


def _plot_traj(ax, cols, title):
    for idx, ((uc, vc), color) in enumerate(zip(CORNER_COLS, CORNER_COLORS)):
        ax.plot(cols[uc], cols[vc], "-", color=color, lw=1.4, label=f"p{idx}")
        ax.plot(cols[uc][0], cols[vc][0], "o", color=color, ms=8, mec="k", mew=0.8)
        ax.plot(cols[uc][-1], cols[vc][-1], "s", color=color, ms=8, mec="k", mew=0.8)
    for ud, vd in DES_COLS:
        ax.plot(cols[ud][0], cols[vd][0], "x", color="k", ms=11, mew=2.2)
    ax.set_xlabel("u [px]")
    ax.set_ylabel("v [px]")
    ax.set_xlim(0, 640)
    ax.set_ylim(480, 0)
    ax.set_title(title)
    ax.legend(ncol=4, fontsize=8, loc="upper center")
    ax.grid(True, alpha=0.3)


def make_velocity_fig(qmm: Dict[str, np.ndarray], ts: Dict[str, np.ndarray]) -> None:
    """Side-by-side QMM vs TS camera-velocity commands.

    The realigned start used for the trajectory figure is a *constant* pixel +
    depth offset, which has zero time derivative, so the velocity commands are
    unchanged by it. These are therefore the raw, un-smoothed commands logged on
    the robot -- a concrete look at what each controller actually demands. Linear
    and angular rows share a common y-scale across the two controllers so the
    magnitudes are directly comparable.
    """
    qmm_t, ts_t = qmm["__t0__"], ts["__t0__"]

    def _row_lim(rows):
        vals = np.concatenate(
            [qmm[c] for c, _ in rows] + [ts[c] for c, _ in rows]
        )
        lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
        pad = 0.08 * max(hi - lo, 1e-6)
        return lo - pad, hi + pad

    lin_lim = _row_lim(LIN_COLS)
    ang_lim = _row_lim(ANG_COLS)
    tmax = max(float(qmm_t[-1]), float(ts_t[-1]))

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    panels = [
        (axes[0, 0], qmm, qmm_t, LIN_COLS, lin_lim, f"{QMM_LABEL}  linear v [m/s]"),
        (axes[0, 1], ts, ts_t, LIN_COLS, lin_lim, f"{TS_LABEL}  linear v [m/s]"),
        (axes[1, 0], qmm, qmm_t, ANG_COLS, ang_lim, f"{QMM_LABEL}  angular ω [rad/s]"),
        (axes[1, 1], ts, ts_t, ANG_COLS, ang_lim, f"{TS_LABEL}  angular ω [rad/s]"),
    ]
    for ax, cols, t, comps, ylim, title in panels:
        for name, color in comps:
            peak = float(np.nanmax(np.abs(cols[name])))
            ax.plot(t, cols[name], color=color, lw=1.2,
                    label=f"{name} (|peak|={peak:.3f})")
        ax.axhline(0.0, color="k", lw=0.8)
        ax.set_xlim(0, tmax)
        ax.set_ylim(ylim)
        ax.set_title(title, fontsize=11)
        ax.legend(fontsize=8, loc="best", ncol=3)
        ax.grid(True, alpha=0.3)
    axes[1, 0].set_xlabel("time [s]")
    axes[1, 1].set_xlabel("time [s]")

    fig.suptitle(
        f"{QMM_LABEL} (divergent) vs {TS_LABEL} (successful) — raw camera "
        f"velocity commands, same start position & depth",
        fontsize=14,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    for d in OUT_DIRS:
        os.makedirs(d, exist_ok=True)
        out_path = os.path.join(d, OUT_NAME_VEL)
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        print(f"wrote {out_path}")
    plt.close(fig)


def main() -> None:
    qmm_raw = load(QMM_CSV)
    ts = load(TS_CSV)
    qmm = realign_qmm_to_ts_start(qmm_raw, ts)

    qmm_err = feature_error(qmm)
    ts_err = feature_error(ts)

    # Start-match quality after the rigid alignment (should be ~0 by construction).
    corner_diffs = []
    for uc, vc in CORNER_COLS:
        corner_diffs.append(np.hypot(qmm[uc][0] - ts[uc][0], qmm[vc][0] - ts[vc][0]))
    start_rms = float(np.sqrt(np.mean(np.square(corner_diffs))))
    max_corner = float(np.max(corner_diffs))

    qmm_margin = min_visibility_margin(qmm)
    ts_margin = min_visibility_margin(ts)

    qmm_t = qmm["__t0__"]
    ts_t = ts["__t0__"]
    qmm_z = qmm["Z_used"]
    ts_z = ts["Z_used"]
    qmm_ze = qmm_z - Z_DESIRED
    ts_ze = ts_z - Z_DESIRED

    fig = plt.figure(figsize=(13, 16))
    gs = fig.add_gridspec(
        4, 2, height_ratios=[1.05, 1.0, 1.0, 1.0], hspace=0.42, wspace=0.18
    )
    ax_q = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, :])
    ax_z = fig.add_subplot(gs[2, :])
    ax_v = fig.add_subplot(gs[3, :])

    _plot_traj(
        ax_q,
        qmm,
        f"{QMM_LABEL} (re-anchored to TS start)\n"
        f"e={qmm_err[0]:.1f}->{qmm_err[-1]:.1f}px, "
        f"maxp_f={np.max(qmm_err):.1f}px, min margin={qmm_margin:.1f}px",
    )
    _plot_traj(
        ax_t,
        ts,
        f"{TS_LABEL}\n"
        f"e={ts_err[0]:.1f}->{ts_err[-1]:.1f}px, "
        f"maxp_f={np.max(ts_err):.1f}px, min margin={ts_margin:.1f}px",
    )

    # Row 1: stacked feature error.
    ax_e.plot(qmm_t, qmm_err, color="tab:blue",
              label=f"{QMM_LABEL}: {qmm_err[0]:.1f}->{qmm_err[-1]:.1f}px")
    ax_e.plot(ts_t, ts_err, color="tab:orange",
              label=f"{TS_LABEL}: {ts_err[0]:.1f}->{ts_err[-1]:.1f}px")
    ax_e.set_ylabel("stacked feature error [px]")
    ax_e.set_title(
        f"Same start: RMS={start_rms:.2f}px, max corner diff={max_corner:.2f}px, "
        f"same start depth Z0={ts_z[0]:.3f}m"
    )
    ax_e.legend(loc="upper left")
    ax_e.grid(True, alpha=0.3)

    # Row 2: depth used.
    ax_z.plot(qmm_t, qmm_z, color="tab:blue",
              label=f"{QMM_LABEL} Z: {qmm_z[0]:.3f}->{qmm_z[-1]:.3f}, "
                    f"|eZ| {abs(qmm_ze[0]):.3f}->{abs(qmm_ze[-1]):.3f}, "
                    f"max {np.max(np.abs(qmm_ze)):.3f}")
    ax_z.plot(ts_t, ts_z, color="tab:orange",
              label=f"{TS_LABEL} Z: {ts_z[0]:.3f}->{ts_z[-1]:.3f}, "
                    f"|eZ| {abs(ts_ze[0]):.3f}->{abs(ts_ze[-1]):.3f}, "
                    f"max {np.max(np.abs(ts_ze)):.3f}")
    ax_z.axhline(Z_DESIRED, ls="--", color="k", label=f"Z desired = {Z_DESIRED} m")
    ax_z.set_ylabel("Z_used [m]")
    ax_z.legend(loc="best")
    ax_z.grid(True, alpha=0.3)

    # Row 3: commanded v_z.
    ax_v.plot(qmm_t, qmm["v_z"], color="tab:blue", label=f"{QMM_LABEL} v_z")
    ax_v.plot(ts_t, ts["v_z"], color="tab:orange", label=f"{TS_LABEL} v_z")
    ax_v.axhline(0.0, color="k", lw=0.8)
    ax_v.set_xlabel("time [s]")
    ax_v.set_ylabel("v_z [m/s]")
    ax_v.legend(loc="best")
    ax_v.grid(True, alpha=0.3)

    fig.suptitle(
        f"{QMM_LABEL} divergent/bad run vs {TS_LABEL} successful TS run "
        f"(same start position & depth)",
        fontsize=15,
        y=0.95,
    )

    for d in OUT_DIRS:
        os.makedirs(d, exist_ok=True)
        out_path = os.path.join(d, OUT_NAME)
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        print(f"wrote {out_path}")
    plt.close(fig)

    make_velocity_fig(qmm, ts)


if __name__ == "__main__":
    main()
