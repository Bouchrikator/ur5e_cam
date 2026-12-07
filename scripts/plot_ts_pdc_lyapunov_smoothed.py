#!/usr/bin/env python3
"""Regenerate template_icinco/figs/ts_pdc_lyapunov_smoothed.{pdf,png}.

Produces a smoothed Lyapunov V(k) and Delta V(k) figure for the
proposed TS--PDC run, with the legend placed so it does not overlap
the Delta V = 0 reference line.

The canvas is the width of one template column, so the figure is placed at
scale 1.0 and the point sizes below are the point sizes that reach the page.
It used to be drawn 7.0 in wide and then squeezed into a 2.95 in column, which
scaled every glyph to 40% (a 10 pt label printed at 4 pt) and left the short,
wide plot floating in unused column space.
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_paper_icinco_figs import (  # noqa: E402
    PANEL_FS_LABEL,
    PANEL_FS_TICK,
    PANEL_FS_TITLE,
    panel_rc,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV  = os.path.join(ROOT, "recorder_ts_lmi_d_20260602_142243.csv")
OUTD = os.path.join(ROOT, "template_icinco", "figs")
TMAX = 31.0  # seconds (full duration of the selected TS run)

COLUMNWIDTH_PT = 213.41443   # \the\columnwidth of the ICINCO template
TEX_PT_PER_IN = 72.27
FIG_W_IN = COLUMNWIDTH_PT / TEX_PT_PER_IN   # 2.953 in, drawn at \linewidth
# Taller than the old 7.0x3.6 aspect: at column width that shape printed only
# about 104 pt high and left the rest of the column blank.
FIG_H_IN = 2.05

# Both traces are plotted in scaled units. The raw tick labels ("0.035",
# "-0.00025") are the widest objects in the figure and pushed the axes box into
# the middle of the canvas; factoring the decade out moves that width back into
# the plotting area.
V_SCALE = 1e2
DV_SCALE = 1e4

def ema(x, alpha=0.05):
    y = np.empty_like(x, dtype=float)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1.0 - alpha) * y[i-1]
    return y

def main():
    df = pd.read_csv(CSV)
    t = df["t"].to_numpy()
    t = t - t[0]
    V = df["V"].to_numpy()
    dV = df["dV"].to_numpy()
    mask = t <= TMAX
    t, V, dV = t[mask], V[mask], dV[mask]

    Vs = ema(V, alpha=0.05) * V_SCALE
    dVs = ema(dV, alpha=0.02) * DV_SCALE

    with plt.rc_context(panel_rc()):
        fig, ax1 = plt.subplots(figsize=(FIG_W_IN, FIG_H_IN),
                                layout="constrained")
        fig.get_layout_engine().set(w_pad=0.01, h_pad=0.01)
        ax2 = ax1.twinx()

        l1, = ax1.plot(t, Vs, color="C0", lw=1.6, label="$V(k)$")
        l2, = ax2.plot(t, dVs, color="C3", lw=1.2, label=r"$\Delta V(k)$")
        ax2.axhline(0.0, color="C3", ls=":", lw=0.9)

        ax1.set_xlabel("time [s]")
        ax1.set_ylabel(r"$V(k)\ [\times 10^{-2}]$")
        ax2.set_ylabel(r"$\Delta V(k)\ [\times 10^{-4}]$")
        ax1.set_title("Proposed TS-PDC Lyapunov trajectory",
                      fontsize=PANEL_FS_TITLE)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim(t[0], t[-1])
        for ax in (ax1, ax2):
            ax.tick_params(labelsize=PANEL_FS_TICK)
            ax.yaxis.label.set_size(PANEL_FS_LABEL)

        # Combined legend, centre-right: the only part of the axes both traces
        # have already left by mid-run.
        handles = [l1, l2]
        labels  = [h.get_label() for h in handles]
        ax1.legend(handles, labels, loc="center right",
                   fontsize=PANEL_FS_TICK, framealpha=0.95,
                   handlelength=1.4, handletextpad=0.4, borderpad=0.4)

        os.makedirs(OUTD, exist_ok=True)
        fig.savefig(os.path.join(OUTD, "ts_pdc_lyapunov_smoothed.pdf"))
        fig.savefig(os.path.join(OUTD, "ts_pdc_lyapunov_smoothed.png"), dpi=300)
        plt.close(fig)
    print("wrote", OUTD)

if __name__ == "__main__":
    main()
