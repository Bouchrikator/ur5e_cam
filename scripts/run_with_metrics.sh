#!/usr/bin/env bash
# Wrapper that runs a roslaunch IBVS launch file with auto recording and
# auto post-run metric / plot generation.
#
# Usage:
#   bash scripts/run_with_metrics.sh <method_tag> <roslaunch args...>
#
# Examples (these mirror the user's three one-liners):
#   bash scripts/run_with_metrics.sh ibvs_classic \
#     ur5e_ibvs ur5e_real_ibvs_demo_servo.launch \
#     lambda:=0.9 max_linear_vel:=0.40 max_angular_vel:=0.80
#
#   bash scripts/run_with_metrics.sh ts_lmi_d \
#     ur5e_ibvs ur5e_real_ts_ibvs_lmi_discrete_servo.launch \
#     gain_scale:=10.0 max_linear_vel:=0.40 max_angular_vel:=0.80
#
#   bash scripts/run_with_metrics.sh qmm_mpc \
#     ur5e_ibvs ur5e_real_qmm_ibvs_mpc_ud_servo.launch \
#     max_linear_vel:=0.035 max_depth_vel:=0.060 max_angular_vel:=0.040

set -u

if [[ $# -lt 3 ]]; then
  echo "usage: $0 <method_tag> <pkg> <launch_file> [roslaunch args...]" >&2
  exit 64
fi

METHOD_TAG="$1"; shift

# Resolve workspace root (the dir that contains scripts/)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

RUNS_DIR="$WS_DIR/runs"
mkdir -p "$RUNS_DIR"

# Make sure the workspace overlay is sourced so roslaunch can find the
# in-tree ur5e_ibvs launch files.
if [[ -f "$WS_DIR/devel/setup.bash" ]]; then
  # shellcheck disable=SC1091
  source "$WS_DIR/devel/setup.bash"
fi

TS="$(date +%Y%m%d_%H%M%S)"
CSV_PATH="$RUNS_DIR/recorder_${METHOD_TAG}_${TS}.csv"
OUT_DIR="$RUNS_DIR/metrics_${METHOD_TAG}_${TS}"

# Use the same velocity caps in the analyzer plots/metrics that were used by
# the launch file. Without this, saturation % and dashed velocity bounds are
# computed with analyzer defaults instead of the actual experiment values.
ANALYZER_LIN_CAP=""
ANALYZER_ANG_CAP=""
for arg in "$@"; do
  case "$arg" in
    max_linear_vel:=*)  ANALYZER_LIN_CAP="${arg#max_linear_vel:=}" ;;
    max_lateral_vel:=*) ANALYZER_LIN_CAP="${arg#max_lateral_vel:=}" ;;
    max_angular_vel:=*) ANALYZER_ANG_CAP="${arg#max_angular_vel:=}" ;;
  esac
done
ANALYZER_ARGS=(--out-dir "$OUT_DIR" --method "$METHOD_TAG")
if [[ -n "$ANALYZER_LIN_CAP" ]]; then
  ANALYZER_ARGS+=(--lin-cap "$ANALYZER_LIN_CAP")
fi
if [[ -n "$ANALYZER_ANG_CAP" ]]; then
  ANALYZER_ARGS+=(--ang-cap "$ANALYZER_ANG_CAP")
fi

echo "[run_with_metrics] method      = $METHOD_TAG"
echo "[run_with_metrics] csv         = $CSV_PATH"
echo "[run_with_metrics] metrics dir = $OUT_DIR"
if [[ -n "$ANALYZER_LIN_CAP" || -n "$ANALYZER_ANG_CAP" ]]; then
  echo "[run_with_metrics] analyzer caps: lin=${ANALYZER_LIN_CAP:-default} ang=${ANALYZER_ANG_CAP:-default}"
fi
echo "[run_with_metrics] launch      = roslaunch $* record_data:=true record_csv:=$CSV_PATH"
echo

# Forward all remaining args to roslaunch and force record_csv to our path.
roslaunch "$@" record_data:=true record_csv:="$CSV_PATH"
RC=$?

echo
echo "[run_with_metrics] roslaunch exited with code $RC"

if [[ ! -s "$CSV_PATH" ]]; then
  echo "[run_with_metrics] no CSV produced at $CSV_PATH (was the controller able to start?)" >&2
  exit "$RC"
fi

echo "[run_with_metrics] running analyzer..."
python3 "$SCRIPT_DIR/analyze_ibvs_metrics.py" "$CSV_PATH" "${ANALYZER_ARGS[@]}"
ARC=$?

echo
echo "[run_with_metrics] DONE"
echo "  csv     : $CSV_PATH"
echo "  metrics : $OUT_DIR"
exit "$ARC"
