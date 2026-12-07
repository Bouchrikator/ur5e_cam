#!/usr/bin/env python3
"""Analyze real-robot IBVS recorder CSVs and generate comparison metrics/plots.

The recorder CSVs are produced by `ur5e_ibvs::DataRecorder` in the classic
IBVS, TS-PDC-LMI and QMM-MPC nodes. This script computes the paper metrics:

  - success rate
  - final max_j ||e_j||_2 in pixels
  - time-to-convergence
  - error AUC
  - control effort
  - saturation percentage
  - minimum visibility margin
  - mean/max online solve time

It also writes plots for error, image trajectories, velocity, visibility,
Lyapunov and solver timing when those signals are available.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


def finite_float(value, default=float("nan")) -> float:
    try:
        if value is None or value == "":
            return default
        v = float(value)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def finite(values: Iterable[float]) -> List[float]:
    return [v for v in values if math.isfinite(v)]


def trapz(times: List[float], values: List[float]) -> float:
    total = 0.0
    for i in range(1, len(times)):
        t0, t1 = times[i - 1], times[i]
        y0, y1 = values[i - 1], values[i]
        if not (math.isfinite(t0) and math.isfinite(t1) and math.isfinite(y0) and math.isfinite(y1)):
            continue
        dt = max(0.0, t1 - t0)
        total += 0.5 * (y0 + y1) * dt
    return total


def pct(condition: List[bool]) -> float:
    if not condition:
        return float("nan")
    return 100.0 * sum(1 for x in condition if x) / len(condition)


def mean(values: List[float]) -> float:
    vals = finite(values)
    return sum(vals) / len(vals) if vals else float("nan")


def stdev(values: List[float]) -> float:
    vals = finite(values)
    if len(vals) < 2:
        return 0.0 if len(vals) == 1 else float("nan")
    m = mean(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def max_finite(values: List[float]) -> float:
    vals = finite(values)
    return max(vals) if vals else float("nan")


def min_finite(values: List[float]) -> float:
    vals = finite(values)
    return min(vals) if vals else float("nan")


def last_finite(values: List[float]) -> float:
    for v in reversed(values):
        if math.isfinite(v):
            return v
    return float("nan")


def safe_name(path: Path) -> str:
    return path.stem.replace(" ", "_").replace("/", "_")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def compute_row_signals(
    rows: List[Dict[str, str]],
    image_width: float,
    image_height: float,
    u_min_vis: float,
    u_max_vis: float,
    v_min_vis: float,
    v_max_vis: float,
    lin_cap: float,
    ang_cap: float,
) -> Dict[str, List[float]]:
    signals: Dict[str, List[float]] = {
        "t": [],
        "err_px_norm": [],
        "max_point_err_px": [],
        "visibility_margin_px": [],
        "control_norm": [],
        "linear_norm": [],
        "angular_norm": [],
        "control_norm_sq": [],
        "linear_norm_sq": [],
        "angular_norm_sq": [],
        "saturated": [],
        "V": [],
        "dV": [],
        "Z_used": [],
        "solver_time_ms": [],
        "solver_feasible": [],
    }
    for i in range(4):
        signals[f"u{i}"] = []
        signals[f"v{i}"] = []
        signals[f"u{i}_des"] = []
        signals[f"v{i}_des"] = []

    for row in rows:
        t = finite_float(row.get("t"))
        signals["t"].append(t)
        signals["V"].append(finite_float(row.get("V")))
        signals["dV"].append(finite_float(row.get("dV")))
        signals["Z_used"].append(finite_float(row.get("Z_used")))
        signals["solver_time_ms"].append(finite_float(row.get("solver_time_ms")))
        signals["solver_feasible"].append(finite_float(row.get("solver_feasible")))

        sum_err_sq = 0.0
        max_e = float("nan")
        margins: List[float] = []
        valid_points = 0
        for j in range(4):
            u = finite_float(row.get(f"u{j}"))
            v = finite_float(row.get(f"v{j}"))
            ud = finite_float(row.get(f"u{j}_des"))
            vd = finite_float(row.get(f"v{j}_des"))
            signals[f"u{j}"].append(u)
            signals[f"v{j}"].append(v)
            signals[f"u{j}_des"].append(ud)
            signals[f"v{j}_des"].append(vd)

            if all(math.isfinite(x) for x in (u, v, ud, vd)):
                e = math.hypot(u - ud, v - vd)
                sum_err_sq += e * e
                max_e = e if not math.isfinite(max_e) else max(max_e, e)
                valid_points += 1
                margins.append(min(u - u_min_vis, u_max_vis - u,
                                   v - v_min_vis, v_max_vis - v,
                                   u, image_width - u,
                                   v, image_height - v))

        signals["err_px_norm"].append(math.sqrt(sum_err_sq) if valid_points else float("nan"))
        signals["max_point_err_px"].append(max_e)
        signals["visibility_margin_px"].append(min(margins) if margins else float("nan"))

        vx = finite_float(row.get("v_x"), 0.0)
        vy = finite_float(row.get("v_y"), 0.0)
        vz = finite_float(row.get("v_z"), 0.0)
        wx = finite_float(row.get("w_x"), 0.0)
        wy = finite_float(row.get("w_y"), 0.0)
        wz = finite_float(row.get("w_z"), 0.0)
        lin_norm_sq = vx * vx + vy * vy + vz * vz
        ang_norm_sq = wx * wx + wy * wy + wz * wz
        control_norm_sq = lin_norm_sq + ang_norm_sq
        signals["linear_norm_sq"].append(lin_norm_sq)
        signals["angular_norm_sq"].append(ang_norm_sq)
        signals["control_norm_sq"].append(control_norm_sq)
        signals["linear_norm"].append(math.sqrt(lin_norm_sq))
        signals["angular_norm"].append(math.sqrt(ang_norm_sq))
        signals["control_norm"].append(math.sqrt(control_norm_sq))

        lin_sat = lin_cap > 0.0 and max(abs(vx), abs(vy), abs(vz)) >= 0.98 * lin_cap
        ang_sat = ang_cap > 0.0 and max(abs(wx), abs(wy), abs(wz)) >= 0.98 * ang_cap
        signals["saturated"].append(1.0 if (lin_sat or ang_sat) else 0.0)

    return signals


def analyze_one(
    path: Path,
    args: argparse.Namespace,
) -> Tuple[Dict[str, object], Dict[str, List[float]]]:
    rows = read_csv(path)
    signals = compute_row_signals(
        rows,
        image_width=args.image_width,
        image_height=args.image_height,
        u_min_vis=args.u_min_vis,
        u_max_vis=args.u_max_vis,
        v_min_vis=args.v_min_vis,
        v_max_vis=args.v_max_vis,
        lin_cap=args.lin_cap,
        ang_cap=args.ang_cap,
    )

    times = signals["t"]
    max_point = signals["max_point_err_px"]
    err_norm = signals["err_px_norm"]

    t0 = next((t for t in times if math.isfinite(t)), 0.0)
    ttc = float("nan")
    for t, e in zip(times, max_point):
        if math.isfinite(t) and math.isfinite(e) and e < args.threshold_px:
            ttc = t - t0
            break

    success = 1 if math.isfinite(ttc) else 0
    converged_flags = [finite_float(r.get("converged"), 0.0) for r in rows]
    if any(v >= 0.5 for v in converged_flags):
        success = 1

    solve_times = finite(signals["solver_time_ms"])
    # Classic/TS have no online SDP. If the column is empty/nan, report zero.
    mean_solve = mean(solve_times) if solve_times else 0.0
    max_solve = max(solve_times) if solve_times else 0.0

    summary: Dict[str, object] = {
        "csv": str(path),
        "method": args.method or (rows[0].get("mode", path.stem) if rows else path.stem),
        "samples": len(rows),
        "duration_s": (last_finite(times) - t0) if times else float("nan"),
        "success": success,
        "final_max_point_error_px": last_finite(max_point),
        "final_error_norm_px": last_finite(err_norm),
        "time_to_convergence_s": ttc,
        "error_auc_px_s": trapz(times, err_norm),
        "control_effort": trapz(times, signals["control_norm_sq"]),
        "linear_effort": trapz(times, signals["linear_norm_sq"]),
        "angular_effort": trapz(times, signals["angular_norm_sq"]),
        "peak_linear_velocity": max_finite(signals["linear_norm"]),
        "peak_angular_velocity": max_finite(signals["angular_norm"]),
        "saturation_percent": pct([bool(v) for v in signals["saturated"]]),
        "min_visibility_margin_px": min_finite(signals["visibility_margin_px"]),
        "mean_solve_time_ms": mean_solve,
        "max_solve_time_ms": max_solve,
        "solver_failure_count": sum(1 for v in signals["solver_feasible"] if math.isfinite(v) and v < 0.5),
        "lyapunov_decrease_percent": pct([v < 0.0 for v in signals["dV"] if math.isfinite(v)]),
    }
    return summary, signals


def write_summary(out_dir: Path, summaries: List[Dict[str, object]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "method", "csv", "samples", "duration_s", "success",
        "final_max_point_error_px", "final_error_norm_px", "time_to_convergence_s",
        "error_auc_px_s", "control_effort", "linear_effort", "angular_effort",
        "peak_linear_velocity", "peak_angular_velocity", "saturation_percent",
        "min_visibility_margin_px", "mean_solve_time_ms", "max_solve_time_ms",
        "solver_failure_count", "lyapunov_decrease_percent",
    ]
    with (out_dir / "metrics_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in summaries:
            writer.writerow({k: s.get(k, "") for k in fields})
    with (out_dir / "metrics_summary.json").open("w") as f:
        json.dump(summaries, f, indent=2)


def fmt(v) -> str:
    if isinstance(v, (int, bool)):
        return str(v)
    if isinstance(v, float):
        return "nan" if not math.isfinite(v) else f"{v:.4g}"
    return str(v)


def print_summary(summaries: List[Dict[str, object]]) -> None:
    columns = [
        ("method", "method"),
        ("success", "succ"),
        ("final_max_point_error_px", "final max px"),
        ("time_to_convergence_s", "ttc s"),
        ("error_auc_px_s", "AUC"),
        ("control_effort", "effort"),
        ("saturation_percent", "sat %"),
        ("min_visibility_margin_px", "vis margin"),
        ("mean_solve_time_ms", "mean solve"),
        ("max_solve_time_ms", "max solve"),
    ]
    widths = [max(len(title), 10) for _, title in columns]
    for s in summaries:
        for i, (key, _) in enumerate(columns):
            widths[i] = max(widths[i], len(fmt(s.get(key, ""))))
    print("  ".join(title.ljust(widths[i]) for i, (_, title) in enumerate(columns)))
    print("  ".join("-" * w for w in widths))
    for s in summaries:
        print("  ".join(fmt(s.get(key, "")).ljust(widths[i]) for i, (key, _) in enumerate(columns)))
    if summaries:
        rate = 100.0 * sum(int(s.get("success", 0)) for s in summaries) / len(summaries)
        print(f"\nSuccess rate over {len(summaries)} run(s): {rate:.1f}%")


def try_import_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as exc:
        print(f"[warn] matplotlib unavailable, skipping plots: {exc}")
        return None


def plot_one(path: Path, out_dir: Path, summary: Dict[str, object], signals: Dict[str, List[float]], args) -> None:
    plt = try_import_matplotlib()
    if plt is None:
        return
    name = safe_name(path)
    method = str(summary.get("method", name))
    out_dir.mkdir(parents=True, exist_ok=True)
    t = signals["t"]

    # Error plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, signals["err_px_norm"], label=r"$||e||_2$ px")
    ax.plot(t, signals["max_point_err_px"], label=r"$\max_j ||e_j||_2$ px")
    ax.axhline(args.threshold_px, color="k", linestyle="--", linewidth=1, label=f"threshold {args.threshold_px:g}px")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("error [px]")
    ax.set_title(f"Feature error — {method}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_error.png", dpi=160)
    plt.close(fig)

    # Velocity plot
    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for key in ("v_x", "v_y", "v_z"):
        vals = [finite_float(r.get(key), float("nan")) for r in read_csv(path)]
        axs[0].plot(t, vals, label=key)
    axs[0].axhline(args.lin_cap, color="k", linestyle="--", linewidth=0.8)
    axs[0].axhline(-args.lin_cap, color="k", linestyle="--", linewidth=0.8)
    axs[0].set_ylabel("linear [m/s]")
    axs[0].grid(True, alpha=0.3)
    axs[0].legend(ncol=3)
    for key in ("w_x", "w_y", "w_z"):
        vals = [finite_float(r.get(key), float("nan")) for r in read_csv(path)]
        axs[1].plot(t, vals, label=key)
    axs[1].axhline(args.ang_cap, color="k", linestyle="--", linewidth=0.8)
    axs[1].axhline(-args.ang_cap, color="k", linestyle="--", linewidth=0.8)
    axs[1].set_xlabel("time [s]")
    axs[1].set_ylabel("angular [rad/s]")
    axs[1].grid(True, alpha=0.3)
    axs[1].legend(ncol=3)
    fig.suptitle(f"Camera velocity — {method}")
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_velocity.png", dpi=160)
    plt.close(fig)

    # Image trajectory plot
    fig, ax = plt.subplots(figsize=(6, 5))
    for j in range(4):
        ax.plot(signals[f"u{j}"], signals[f"v{j}"], label=f"p{j}")
        ud = last_finite(signals[f"u{j}_des"])
        vd = last_finite(signals[f"v{j}_des"])
        if math.isfinite(ud) and math.isfinite(vd):
            ax.scatter([ud], [vd], marker="x", s=80, color="k")
    ax.set_xlim(0, args.image_width)
    ax.set_ylim(args.image_height, 0)
    ax.set_xlabel("u [px]")
    ax.set_ylabel("v [px]")
    ax.set_title(f"Image feature trajectories — {method}")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_trajectory.png", dpi=160)
    plt.close(fig)

    # Visibility margin plot
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(t, signals["visibility_margin_px"], label="min visibility margin")
    ax.axhline(0.0, color="r", linestyle="--", linewidth=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("margin [px]")
    ax.set_title(f"Visibility margin — {method}")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}_visibility.png", dpi=160)
    plt.close(fig)

    # Lyapunov plot, if present
    if finite(signals["V"]):
        fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        axs[0].plot(t, signals["V"], label="V")
        axs[0].set_ylabel("V")
        axs[0].grid(True, alpha=0.3)
        axs[0].legend()
        if finite(signals["dV"]):
            axs[1].plot(t, signals["dV"], label="dV / ΔV")
            axs[1].axhline(0.0, color="k", linestyle="--", linewidth=0.8)
            axs[1].legend()
        else:
            axs[1].text(0.5, 0.5, "dV not logged", transform=axs[1].transAxes,
                        ha="center", va="center", alpha=0.7)
        axs[1].set_xlabel("time [s]")
        axs[1].set_ylabel("dV")
        axs[1].grid(True, alpha=0.3)
        fig.suptitle(f"Lyapunov signal — {method}")
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}_lyapunov.png", dpi=160)
        plt.close(fig)

    # Solver timing plot, if present
    if finite(signals["solver_time_ms"]):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(t, signals["solver_time_ms"], label="solve time")
        ax.axhline(33.0, color="r", linestyle="--", linewidth=1, label="33 ms camera period")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("solve time [ms]")
        ax.set_title(f"Online solve time — {method}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}_solve_time.png", dpi=160)
        plt.close(fig)


def plot_comparison(out_dir: Path, analyses: List[Tuple[Path, Dict[str, object], Dict[str, List[float]]]], args) -> None:
    if len(analyses) < 2:
        return
    plt = try_import_matplotlib()
    if plt is None:
        return

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for path, summary, signals in analyses:
        ax.plot(signals["t"], signals["max_point_err_px"], label=str(summary.get("method", path.stem)))
    ax.axhline(args.threshold_px, color="k", linestyle="--", linewidth=1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel(r"$\max_j ||e_j||_2$ [px]")
    ax.set_title("Controller comparison — max point error")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_error.png", dpi=160)
    plt.close(fig)

    metrics = [
        ("final_max_point_error_px", "final max px"),
        ("time_to_convergence_s", "ttc s"),
        ("error_auc_px_s", "error AUC"),
        ("control_effort", "effort"),
        ("saturation_percent", "sat %"),
        ("min_visibility_margin_px", "vis margin"),
        ("mean_solve_time_ms", "mean solve ms"),
    ]
    labels = [str(s.get("method", p.stem)) for p, s, _ in analyses]
    fig, axs = plt.subplots(len(metrics), 1, figsize=(9, 2.2 * len(metrics)))
    if len(metrics) == 1:
        axs = [axs]
    for ax, (key, ylabel) in zip(axs, metrics):
        vals = [float(s.get(key, float("nan"))) for _, s, _ in analyses]
        ax.bar(labels, vals)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Controller comparison metrics")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison_metrics.png", dpi=160)
    plt.close(fig)


def aggregate_trials(summaries: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    groups: Dict[str, List[Dict[str, object]]] = {}
    for s in summaries:
        groups.setdefault(str(s.get("method", "unknown")), []).append(s)
    keys = [
        "success", "final_max_point_error_px", "time_to_convergence_s",
        "error_auc_px_s", "control_effort", "saturation_percent",
        "min_visibility_margin_px", "mean_solve_time_ms", "max_solve_time_ms",
    ]
    out: Dict[str, Dict[str, float]] = {}
    for method, runs in groups.items():
        out[method] = {"n": float(len(runs))}
        for key in keys:
            vals = [float(r.get(key, float("nan"))) for r in runs]
            if key == "success":
                out[method]["success_rate_percent"] = 100.0 * mean(vals)
            else:
                out[method][f"{key}_mean"] = mean(vals)
                out[method][f"{key}_std"] = stdev(vals)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="+", type=Path, help="Recorder CSV(s) to analyze")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory for summary and plots")
    parser.add_argument("--method", default="", help="Override method name for one input file")
    parser.add_argument("--threshold-px", type=float, default=3.0, help="Convergence threshold on max per-point pixel error")
    parser.add_argument("--image-width", type=float, default=640.0)
    parser.add_argument("--image-height", type=float, default=480.0)
    parser.add_argument("--u-min-vis", type=float, default=0.0)
    parser.add_argument("--u-max-vis", type=float, default=640.0)
    parser.add_argument("--v-min-vis", type=float, default=0.0)
    parser.add_argument("--v-max-vis", type=float, default=480.0)
    parser.add_argument("--lin-cap", type=float, default=0.02)
    parser.add_argument("--ang-cap", type=float, default=0.05)
    parser.add_argument("--no-plots", action="store_true", help="Only write metrics CSV/JSON")
    args = parser.parse_args()

    csv_paths = [p.resolve() for p in args.csv]
    for p in csv_paths:
      if not p.exists():
          raise FileNotFoundError(p)

    out_dir = args.out_dir or (csv_paths[0].parent / "metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    analyses: List[Tuple[Path, Dict[str, object], Dict[str, List[float]]]] = []
    summaries: List[Dict[str, object]] = []
    for p in csv_paths:
        summary, signals = analyze_one(p, args)
        summaries.append(summary)
        analyses.append((p, summary, signals))
        if not args.no_plots:
            plot_one(p, out_dir, summary, signals, args)

    write_summary(out_dir, summaries)
    aggregate = aggregate_trials(summaries)
    with (out_dir / "metrics_aggregate.json").open("w") as f:
        json.dump(aggregate, f, indent=2)
    if not args.no_plots:
        plot_comparison(out_dir, analyses, args)

    print_summary(summaries)
    print(f"\nWrote metrics to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
