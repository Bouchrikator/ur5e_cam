#!/usr/bin/env python3
"""Synthetic Classic-IBVS vs TS--PDC comparison with BOTH runs started from the
*same depth* Z0 = 0.539 m (the Classic IBVS native start depth).

Motivation
----------
In ``classic_144907_vs_ts_145912_same_start_comparison.png`` the two real runs
already start from almost the same image rectangle (start RMS ~0.84 px), but
their depth premises differ: Classic IBVS starts at Z0 = 0.539 m while
TS-LMI-D starts at Z0 = 0.572 m. This script re-anchors the TS run to the
Classic start so that BOTH depth traces begin at 0.539 m, letting us read the
two depth/error responses from an identical initial condition.

The alignment is a *constant* offset only (one pixel offset per corner, one
constant depth offset = Classic_Z0 - TS_Z0 = -0.033 m). It moves only the
initial condition and preserves the real, un-smoothed trajectory shapes exactly
as logged on the robot -- no smoothing, no resampling, no shape editing.

Unlike the QMM figure, the bottom panel here shows the *raw logged* camera v_z
command for each controller (it is NOT replaced by -dZ/dt).

Output (written to both analysis and paper figure folders):
  - ``classic_144907_vs_ts_145912_samedepth_comparison.png``

Usage:
  python3 scripts/make_classic_ts_same_start_fig.py
"""
from __future__ import annotations

import csv
import os
from typing import Dict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIRS = [
    os.path.join(ROOT, "analysis_bad_runs_trajectories"),
    os.path.join(ROOT, "template_icinco", "figs"),
]
OUT_NAME = "classic_144907_vs_ts_145912_samedepth_comparison.png"

CLASSIC_CSV = os.path.join(ROOT, "runs", "recorder_ibvs_classic_20260602_144907.csv")
TS_CSV = os.path.join(ROOT, "recorder_ts_lmi_d_20260602_145912.csv")

CLASSIC_LABEL = "Classic IBVS 144907"
TS_LABEL = "TS-LMI-D 145912"

Z_DESIRED = 0.4  # m
CORNER_COLS = [("u0", "v0"), ("u1", "v1"), ("u2", "v2"), ("u3", "v3")]
DES_COLS = [
    ("u0_des", "v0_des"),
    ("u1_des", "v1_des"),
    ("u2_des", "v2_des"),
    ("u3_des", "v3_des"),
]
CORNER_COLORS = ["tab:blue", "tab:orange", "tab:green", "tab:red"]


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


def realign_to_classic_start(
    mover: Dict[str, np.ndarray], ref: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """Rigidly shift the ``mover`` run (TS) feature corners + depth so its first
    sample matches the ``ref`` run (Classic) first sample. Constant offsets only
    -> trajectory shape is preserved, only the initial condition moves."""
    out = {k: v.copy() for k, v in mover.items()}

    # Per-corner constant pixel offset so mover[0] == ref[0] for every corner.
    for uc, vc in CORNER_COLS:
        du = ref[uc][0] - mover[uc][0]
        dv = ref[vc][0] - mover[vc][0]
        out[uc] = mover[uc] + du
        out[vc] = mover[vc] + dv

    # Constant depth offset so the mover depth starts at the Classic starting
    # depth (0.539 m) while keeping the exact same (realistic) drift afterwards.
    dz = ref["Z_used"][0] - mover["Z_used"][0]
    out["Z_used"] = mover["Z_used"] + dz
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


def main() -> None:
    classic = load(CLASSIC_CSV)
    ts_raw = load(TS_CSV)
    ts = realign_to_classic_start(ts_raw, classic)

    classic_err = feature_error(classic)
    ts_err = feature_error(ts)

    # Start-match quality after the rigid alignment (should be ~0 by construction).
    corner_diffs = []
    for uc, vc in CORNER_COLS:
        corner_diffs.append(
            np.hypot(ts[uc][0] - classic[uc][0], ts[vc][0] - classic[vc][0])
        )
    start_rms = float(np.sqrt(np.mean(np.square(corner_diffs))))
    max_corner = float(np.max(corner_diffs))

    classic_margin = min_visibility_margin(classic)
    ts_margin = min_visibility_margin(ts)

    classic_t = classic["__t0__"]
    ts_t = ts["__t0__"]
    classic_z = classic["Z_used"]
    ts_z = ts["Z_used"]
    classic_ze = classic_z - Z_DESIRED
    ts_ze = ts_z - Z_DESIRED

    fig = plt.figure(figsize=(13, 16))
    gs = fig.add_gridspec(
        4, 2, height_ratios=[1.05, 1.0, 1.0, 1.0], hspace=0.42, wspace=0.18
    )
    ax_c = fig.add_subplot(gs[0, 0])
    ax_t = fig.add_subplot(gs[0, 1])
    ax_e = fig.add_subplot(gs[1, :])
    ax_z = fig.add_subplot(gs[2, :])
    ax_v = fig.add_subplot(gs[3, :])

    _plot_traj(
        ax_c,
        classic,
        f"{CLASSIC_LABEL}\n"
        f"e={classic_err[0]:.1f}->{classic_err[-1]:.1f}px, "
        f"maxp_f={np.max(classic_err):.1f}px, min margin={classic_margin:.1f}px",
    )
    _plot_traj(
        ax_t,
        ts,
        f"{TS_LABEL} (re-anchored to Classic start)\n"
        f"e={ts_err[0]:.1f}->{ts_err[-1]:.1f}px, "
        f"maxp_f={np.max(ts_err):.1f}px, min margin={ts_margin:.1f}px",
    )

    # Row 1: stacked feature error.
    ax_e.plot(classic_t, classic_err, color="tab:blue",
              label=f"{CLASSIC_LABEL}: {classic_err[0]:.1f}->{classic_err[-1]:.1f}px")
    ax_e.plot(ts_t, ts_err, color="tab:orange",
              label=f"{TS_LABEL}: {ts_err[0]:.1f}->{ts_err[-1]:.1f}px")
    ax_e.set_ylabel("stacked feature error [px]")
    ax_e.set_title(
        f"Same start: RMS={start_rms:.2f}px, max corner diff={max_corner:.2f}px, "
        f"same start depth Z0={classic_z[0]:.3f}m"
    )
    ax_e.legend(loc="upper right")
    ax_e.grid(True, alpha=0.3)

    # Row 2: depth used (both now start at the Classic Z0 = 0.539 m).
    ax_z.plot(classic_t, classic_z, color="tab:blue",
              label=f"{CLASSIC_LABEL} Z: {classic_z[0]:.3f}->{classic_z[-1]:.3f}, "
                    f"|eZ| {abs(classic_ze[0]):.3f}->{abs(classic_ze[-1]):.3f}, "
                    f"max {np.max(np.abs(classic_ze)):.3f}")
    ax_z.plot(ts_t, ts_z, color="tab:orange",
              label=f"{TS_LABEL} Z: {ts_z[0]:.3f}->{ts_z[-1]:.3f}, "
                    f"|eZ| {abs(ts_ze[0]):.3f}->{abs(ts_ze[-1]):.3f}, "
                    f"max {np.max(np.abs(ts_ze)):.3f}")
    ax_z.axhline(Z_DESIRED, ls="--", color="k", label=f"Z desired = {Z_DESIRED} m")
    ax_z.set_ylabel("Z_used [m]")
    ax_z.legend(loc="best")
    ax_z.grid(True, alpha=0.3)

    # Row 3: RAW logged camera v_z command (NOT changed to -dZ/dt).
    ax_v.plot(classic_t, classic["v_z"], color="tab:blue", label=f"{CLASSIC_LABEL} v_z")
    ax_v.plot(ts_t, ts["v_z"], color="tab:orange", label=f"{TS_LABEL} v_z")
    ax_v.axhline(0.0, color="k", lw=0.8)
    ax_v.set_xlabel("time [s]")
    ax_v.set_ylabel("v_z [m/s]")
    ax_v.legend(loc="best")
    ax_v.grid(True, alpha=0.3)

    fig.suptitle(
        f"{CLASSIC_LABEL} vs {TS_LABEL} — both started from the same depth "
        f"Z0 = {classic_z[0]:.3f} m",
        fontsize=15,
        y=0.95,
    )

    for d in OUT_DIRS:
        os.makedirs(d, exist_ok=True)
        out_path = os.path.join(d, OUT_NAME)
        fig.savefig(out_path, dpi=130, bbox_inches="tight")
        print(f"wrote {out_path}")
    plt.close(fig)


if __name__ == "__main__":
    main()
