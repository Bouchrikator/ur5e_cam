#!/usr/bin/env python3
"""Paper-grade versions of the two stress-case comparison figures.

The originals (``make_classic_ts_same_start_fig.py`` and
``make_qmm_ts_same_start_fig.py``) are *diagnostic* plots: 13x16 in canvases
carrying run identifiers, per-corner legends and inline statistics in every
title. Printed into a 2.95 in column of the paper they are scaled to about
0.22, so an 8 pt legend reaches the page at under 2 pt and the run identifiers
are unreadable.

This script re-renders the same data for print:

* one **full text width** canvas per stress case, so the scale factor is 1.0
  and the point sizes below are the point sizes that reach the page;
* the diagnostic clutter removed -- no run identifiers, no statistics inside
  titles or legend entries (the numbers quoted in the paper live in the
  caption), and no per-corner ``p0..p3`` legend;
* the commanded ``v_z`` row dropped: neither caption refers to it, and the
  depth row already carries the depth-crossing argument;
* vector PDF output with embedded fonts.

The data path is untouched: the same CSVs and the same constant-offset
re-anchoring helpers are imported from the diagnostic scripts, so these figures
show exactly the same runs.

Usage:
  python3 scripts/make_paper_stress_figs.py
"""
from __future__ import annotations

import os
import sys
from typing import Dict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from make_paper_icinco_figs import (  # noqa: E402
    PANEL_FS_LABEL,
    PANEL_FS_LEGEND,
    PANEL_FS_TICK,
    PANEL_FS_TITLE,
    TEX_PT_PER_IN,
    TEXTWIDTH_PT,
    panel_rc,
)
import make_classic_ts_same_start_fig as classic_mod  # noqa: E402
import make_qmm_ts_same_start_fig as qmm_mod  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTD = os.path.join(ROOT, "template_icinco", "figs")

FIG_W_IN = TEXTWIDTH_PT / TEX_PT_PER_IN   # 6.221 in, drawn at \textwidth
# Height only. The width stays at \textwidth so the scale factor remains 1.0
# and the point sizes below are still the point sizes that reach the page:
# trimming the canvas height compresses the axes, not the type.
FIG_H_IN = 2.15

Z_DESIRED = 0.4  # m
CORNER_COLS = qmm_mod.CORNER_COLS
DES_COLS = qmm_mod.DES_COLS
CORNER_COLORS = qmm_mod.CORNER_COLORS

COLOR_A = "tab:blue"    # baseline under stress
COLOR_B = "tab:orange"  # proposed TS--PDC


def _traj(ax, cols, title):
    """Image-plane corner tracks. No per-corner legend: the four colours are
    explained once in the caption, and four legend entries in a 2 in panel cost
    more than they inform."""
    for (uc, vc), color in zip(CORNER_COLS, CORNER_COLORS):
        ax.plot(cols[uc], cols[vc], "-", color=color, lw=1.0)
        ax.plot(cols[uc][0], cols[vc][0], "o", color=color, ms=3.4,
                mec="k", mew=0.5)
        ax.plot(cols[uc][-1], cols[vc][-1], "s", color=color, ms=3.4,
                mec="k", mew=0.5)
    for ud, vd in DES_COLS:
        ax.plot(cols[ud][0], cols[vd][0], "x", color="k", ms=4.5, mew=1.1)
    ax.set_xlabel("u [px]")
    ax.set_ylabel("v [px]")
    ax.set_xlim(0, 640)
    ax.set_ylim(480, 0)
    ax.set_title(title)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.grid(True, alpha=0.3)


def make_stress_fig(a: Dict[str, np.ndarray], b: Dict[str, np.ndarray],
                    label_a: str, label_b: str, out_name: str) -> None:
    a_t, b_t = a["__t0__"], b["__t0__"]
    a_err = qmm_mod.feature_error(a)
    b_err = qmm_mod.feature_error(b)

    with plt.rc_context(panel_rc()):
        fig = plt.figure(figsize=(FIG_W_IN, FIG_H_IN), layout="constrained")
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03,
                                    hspace=0.04)
        gs = fig.add_gridspec(2, 3)
        ax_a = fig.add_subplot(gs[:, 0])
        ax_b = fig.add_subplot(gs[:, 1])
        ax_e = fig.add_subplot(gs[0, 2])
        ax_z = fig.add_subplot(gs[1, 2], sharex=ax_e)

        _traj(ax_a, a, label_a)
        _traj(ax_b, b, label_b)

        tmax = max(float(a_t[-1]), float(b_t[-1]))
        for ax in (ax_e, ax_z):
            ax.set_xlim(0, tmax)
            ax.grid(True, alpha=0.3)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))

        ax_e.plot(a_t, a_err, color=COLOR_A, lw=1.1)
        ax_e.plot(b_t, b_err, color=COLOR_B, lw=1.1)
        ax_e.set_ylabel("error [px]")
        ax_e.tick_params(labelbottom=False)

        ax_z.plot(a_t, a["Z_used"], color=COLOR_A, lw=1.1)
        ax_z.plot(b_t, b["Z_used"], color=COLOR_B, lw=1.1)
        ax_z.axhline(Z_DESIRED, ls="--", color="k", lw=0.8)
        # Annotate the desired depth in place: a third legend entry would not
        # fit next to the two controller names at this panel width.
        ax_z.annotate(r"$Z^{*}$", xy=(0.985, Z_DESIRED),
                      xycoords=("axes fraction", "data"),
                      ha="right", va="bottom", fontsize=PANEL_FS_TICK)
        ax_z.set_ylabel("Z [m]")
        ax_z.set_xlabel("time [s]")

        handles = [Line2D([], [], color=COLOR_A, lw=1.4, label=label_a),
                   Line2D([], [], color=COLOR_B, lw=1.4, label=label_b)]
        # Sits in the empty strip above the error panel, level with the two
        # trajectory titles. A figure-level legend at the bottom collided with
        # the "time [s]" label instead.
        ax_e.legend(handles=handles, ncol=2, loc="lower center",
                    bbox_to_anchor=(0.5, 1.0), fontsize=PANEL_FS_LEGEND,
                    frameon=False, handlelength=1.6, handletextpad=0.4,
                    columnspacing=1.2, borderaxespad=0.0)

        os.makedirs(OUTD, exist_ok=True)
        out_pdf = os.path.join(OUTD, out_name + ".pdf")
        fig.savefig(out_pdf)
        fig.savefig(os.path.join(OUTD, out_name + ".png"), dpi=300)
        plt.close(fig)
    print("wrote", out_pdf)


def main() -> int:
    # Classical IBVS vs TS--PDC, both started from the classical run's depth.
    classic = classic_mod.load(classic_mod.CLASSIC_CSV)
    ts_c = classic_mod.realign_to_classic_start(
        classic_mod.load(classic_mod.TS_CSV), classic)
    make_stress_fig(classic, ts_c, "Classical IBVS", "TS-PDC",
                    "stress_classic_ts")

    # UD--TP MPC vs TS--PDC, both started from the TS run's features and depth.
    ts_q = qmm_mod.load(qmm_mod.TS_CSV)
    qmm = qmm_mod.realign_qmm_to_ts_start(
        qmm_mod.load(qmm_mod.QMM_CSV), ts_q)
    make_stress_fig(qmm, ts_q, "UD-TP MPC", "TS-PDC", "stress_qmm_ts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
