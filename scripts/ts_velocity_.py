#!/usr/bin/env python3
"""TS-PDC velocity panel for the ICINCO paper (Fig. 3, TS column).

Loads the exported TS-PDC command log ``previews/ts_velocity_.csv`` and
renders the linear/angular camera-velocity panel used in the paper as
``attached_velocity_ts_lmi_d.{pdf,png}``. The commands are plotted exactly
as recorded, with no display smoothing.

Usage:
  python3 scripts/ts_velocity_.py
"""
from __future__ import annotations

import csv
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

# Share the panel geometry and typography with the other velocity panels so
# this figure keeps matching its two neighbours in Figure 3.
from make_paper_icinco_figs import (  # noqa: E402
    PANEL_H_IN,
    PANEL_LW,
    PANEL_W_IN,
    PANEL_YPAD,
    PANEL_FS_TITLE,
    panel_legend,
    panel_rc,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_CSV = os.path.join(ROOT, "previews", "ts_velocity_.csv")
OUTD = os.path.join(ROOT, "template_icinco", "figs")


def ff(x) -> float:
    try:
        if x is None or x == "":
            return float("nan")
        v = float(x)
        return v if math.isfinite(v) else float("nan")
    except Exception:
        return float("nan")


def load(path: str):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))

    cols = {}
    if not rows:
        return cols

    for key in rows[0].keys():
        cols[key] = np.array([ff(r.get(key)) for r in rows], dtype=float)

    t = cols.get("t")
    if t is not None and np.isfinite(t).any():
        cols["t"] = t - t[np.isfinite(t)][0]

    return cols


def autolim(arrays, margin: float = 0.08, floor: float = 0.04):
    """Auto y-limits with a small margin, matching the paper's other panels."""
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


def main() -> int:
    cols = load(DATA_CSV)
    t = cols.get("t", np.array([]))

    if t.size == 0:
        raise RuntimeError(f"No valid time column found in {DATA_CSV}")

    vx = cols.get("v_x", np.full_like(t, np.nan))
    vy = cols.get("v_y", np.full_like(t, np.nan))
    vz = cols.get("v_z", np.full_like(t, np.nan))

    wx = cols.get("w_x", np.full_like(t, np.nan))
    wy = cols.get("w_y", np.full_like(t, np.nan))
    wz = cols.get("w_z", np.full_like(t, np.nan))

    os.makedirs(OUTD, exist_ok=True)

    with plt.rc_context(panel_rc()):
        fig, (ax_lin, ax_ang) = plt.subplots(
            2, 1, figsize=(PANEL_W_IN, PANEL_H_IN), sharex=True,
            layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01, hspace=0.03,
                                    rect=(0, 0, 1, 0.88))

        ax_lin.plot(t, vx, color="C0", label=r"$v_x$", linewidth=PANEL_LW)
        ax_lin.plot(t, vy, color="C1", label=r"$v_y$", linewidth=PANEL_LW)
        ax_lin.plot(t, vz, color="C2", label=r"$v_z$", linewidth=PANEL_LW)
        lo, hi = autolim([vx, vy, vz])
        ax_lin.set_ylim(lo, hi + PANEL_YPAD * (hi - lo))
        ax_lin.set_ylabel(r"$v$ [m/s]")
        ax_lin.grid(True, alpha=0.3)

        ax_ang.plot(t, wx, color="C0", label=r"$\omega_x$", linewidth=PANEL_LW)
        ax_ang.plot(t, wy, color="C1", label=r"$\omega_y$", linewidth=PANEL_LW)
        ax_ang.plot(t, wz, color="C2", label=r"$\omega_z$", linewidth=PANEL_LW)
        lo, hi = autolim([wx, wy, wz])
        ax_ang.set_ylim(lo, hi + PANEL_YPAD * (hi - lo))
        ax_ang.set_ylabel(r"$\omega$ [rad/s]")
        ax_ang.set_xlabel("time [s]")
        ax_ang.grid(True, alpha=0.3)

        for ax in (ax_lin, ax_ang):
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)

        fig.suptitle("TS\u2013PDC", fontsize=PANEL_FS_TITLE)
        panel_legend(fig, ax_lin)

        pdf = os.path.join(OUTD, "attached_velocity_ts_lmi_d.pdf")
        png = os.path.join(OUTD, "attached_velocity_ts_lmi_d.png")

        fig.savefig(pdf)
        fig.savefig(png, dpi=300)
        plt.close(fig)

    print(f"wrote {pdf}")
    print(f"wrote {png}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())