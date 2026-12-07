#!/usr/bin/env python3
"""Offline IBVS recorder diagnostics.

This script does not prove a physical hand-eye/extrinsic error.  It gives a
quick away-from-robot check from recorder CSVs:

* did the visual error generally move toward the desired image features?
* did the controller spend the run saturated or infeasible?
* did the target leave/approach the image visibility boundary?

Use it to decide whether an old run looks like "the model commanded descent,
but the executed image motion did not follow" before asking for a new robot run.
"""

from __future__ import annotations

import argparse
import csv
import glob
import math
import os
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple


POINT_COLS = [
	("u0", "v0", "u0_des", "v0_des"),
	("u1", "v1", "u1_des", "v1_des"),
	("u2", "v2", "u2_des", "v2_des"),
	("u3", "v3", "u3_des", "v3_des"),
]


def fnum(value: str) -> float:
	try:
		return float(value)
	except Exception:
		return float("nan")


def finite(value: float) -> bool:
	return math.isfinite(value)


def norm(values: Iterable[float]) -> float:
	vals = list(values)
	if not vals or not all(finite(v) for v in vals):
		return float("nan")
	return math.sqrt(sum(v * v for v in vals))


def load_rows(path: str) -> List[Dict[str, str]]:
	with open(path, newline="") as fh:
		return list(csv.DictReader(fh))


def centroid_error(row: Dict[str, str]) -> Optional[Tuple[float, float]]:
	eu = []
	ev = []
	for u, v, ud, vd in POINT_COLS:
		uu, vv, uud, vvd = map(fnum, (row.get(u, "nan"), row.get(v, "nan"), row.get(ud, "nan"), row.get(vd, "nan")))
		if not all(map(finite, (uu, vv, uud, vvd))):
			return None
		eu.append(uu - uud)
		ev.append(vv - vvd)
	return mean(eu), mean(ev)


def max_point_error(row: Dict[str, str]) -> float:
	errors = []
	for u, v, ud, vd in POINT_COLS:
		uu, vv, uud, vvd = map(fnum, (row.get(u, "nan"), row.get(v, "nan"), row.get(ud, "nan"), row.get(vd, "nan")))
		if all(map(finite, (uu, vv, uud, vvd))):
			errors.append(math.hypot(uu - uud, vv - vvd))
	return max(errors) if errors else float("nan")


def visibility_margin(row: Dict[str, str], umin: float, umax: float, vmin: float, vmax: float) -> float:
	margins = []
	for u, v, _, _ in POINT_COLS:
		uu, vv = fnum(row.get(u, "nan")), fnum(row.get(v, "nan"))
		if finite(uu) and finite(vv):
			margins.extend((uu - umin, umax - uu, vv - vmin, vmax - vv))
	return min(margins) if margins else float("nan")


def summarize(path: str, lag: int, umin: float, umax: float, vmin: float, vmax: float) -> Dict[str, float | str | int]:
	rows = load_rows(path)
	valid = [r for r in rows if finite(fnum(r.get("t", "nan"))) and finite(fnum(r.get("err_norm", "nan")))]
	if not valid:
		raise ValueError(f"no valid rows in {path}")

	times = [fnum(r["t"]) for r in valid]
	errs = [fnum(r["err_norm"]) for r in valid]
	point_errs = [max_point_error(r) for r in valid]
	point_errs = [e for e in point_errs if finite(e)]
	margins = [visibility_margin(r, umin, umax, vmin, vmax) for r in valid]
	margins = [m for m in margins if finite(m)]

	derr = [b - a for a, b in zip(errs, errs[1:]) if finite(a) and finite(b)]
	err_decrease_frac = sum(1 for d in derr if d < 0) / len(derr) if derr else float("nan")

	toward = []
	for i in range(0, max(0, len(valid) - lag)):
		e0 = centroid_error(valid[i])
		e1 = centroid_error(valid[i + lag])
		if e0 is None or e1 is None:
			continue
		e0_norm2 = e0[0] * e0[0] + e0[1] * e0[1]
		if e0_norm2 <= 1e-9:
			continue
		de = (e1[0] - e0[0], e1[1] - e0[1])
		# Negative dot means centroid error moved toward zero.
		toward.append(e0[0] * de[0] + e0[1] * de[1] < 0)

	speeds = []
	for r in valid:
		speeds.append(norm(fnum(r.get(k, "nan")) for k in ("v_x", "v_y", "v_z", "w_x", "w_y", "w_z")))
	speeds = [s for s in speeds if finite(s)]

	solver_times = [fnum(r.get("solver_time_ms", "nan")) for r in valid]
	solver_times = [s for s in solver_times if finite(s)]
	feasible = [fnum(r.get("solver_feasible", "nan")) for r in valid]
	feasible = [s for s in feasible if finite(s)]

	return {
		"file": path,
		"mode": valid[0].get("mode", ""),
		"samples": len(valid),
		"duration_s": times[-1] - times[0] if len(times) > 1 else 0.0,
		"err0": errs[0],
		"err_end": errs[-1],
		"err_min": min(errs),
		"step_err_decrease_frac": err_decrease_frac,
		"centroid_toward_frac": sum(toward) / len(toward) if toward else float("nan"),
		"max_point_err_end_px": point_errs[-1] if point_errs else float("nan"),
		"min_visibility_margin_px": min(margins) if margins else float("nan"),
		"mean_cmd_norm": mean(speeds) if speeds else float("nan"),
		"max_cmd_norm": max(speeds) if speeds else float("nan"),
		"mean_solver_ms": mean(solver_times) if solver_times else float("nan"),
		"feasible_frac": mean(feasible) if feasible else float("nan"),
	}


def fmt(value: float | str | int) -> str:
	if isinstance(value, float):
		if not finite(value):
			return "nan"
		return f"{value:.3f}"
	return str(value)


def expand_inputs(paths: List[str], latest: bool) -> List[str]:
	if paths:
		expanded: List[str] = []
		for p in paths:
			matches = sorted(glob.glob(p))
			expanded.extend(matches if matches else [p])
		return expanded
	if not latest:
		raise SystemExit("pass recorder CSV files or use --latest")
	patterns = [
		"runs/recorder_qmm_mpc_*.csv",
		"runs/recorder_ibvs_classic_*.csv",
		"runs/recorder_ts_lmi_d_*.csv",
	]
	selected = []
	for pattern in patterns:
		matches = sorted(glob.glob(pattern), key=os.path.getmtime)
		if matches:
			selected.append(matches[-1])
	return selected


def main() -> int:
	parser = argparse.ArgumentParser(description=__doc__)
	parser.add_argument("csv", nargs="*", help="Recorder CSV files or globs")
	parser.add_argument("--latest", action="store_true", help="Analyze latest qmm/classic/ts recorder files under runs/")
	parser.add_argument("--lag", type=int, default=3, help="Samples ahead for centroid direction test")
	parser.add_argument("--umin", type=float, default=20.0)
	parser.add_argument("--umax", type=float, default=620.0)
	parser.add_argument("--vmin", type=float, default=20.0)
	parser.add_argument("--vmax", type=float, default=460.0)
	args = parser.parse_args()

	paths = expand_inputs(args.csv, args.latest)
	if not paths:
		raise SystemExit("no CSV files matched")

	keys = [
		"file", "mode", "samples", "duration_s", "err0", "err_end", "err_min",
		"step_err_decrease_frac", "centroid_toward_frac", "max_point_err_end_px",
		"min_visibility_margin_px", "mean_cmd_norm", "max_cmd_norm",
		"mean_solver_ms", "feasible_frac",
	]
	print(",".join(keys))
	for path in paths:
		summary = summarize(path, args.lag, args.umin, args.umax, args.vmin, args.vmax)
		summary["file"] = str(Path(path))
		print(",".join(fmt(summary[k]) for k in keys))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
