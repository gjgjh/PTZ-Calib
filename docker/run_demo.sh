#!/bin/bash
# Headless PTZ-Calib demo: runs the commands of run_ptzba_*.sh / run_reloc_*.sh on the
# released Synthetic and WorldCup14 subsets and evaluates them with scripts/eval_*.py.
#
# Usage: docker/run_demo.sh [synthetic|worldcup14|all]   (default: all)
# Env:   DATA_DIR   dataset root containing synthetic/ and worldcup14/ (default /data)
#        OUTPUT_DIR where results are written (default: a new temporary directory)
set -u
WHICH="${1:-all}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/install/bin"
DATA_DIR="${DATA_DIR:-/data}"
OUTPUT_DIR="${OUTPUT_DIR:-$(mktemp -d)}"
mkdir -p "$OUTPUT_DIR"
fail=0

if [ ! -d "$DATA_DIR" ]; then
  echo "[demo] dataset not found at $DATA_DIR (mount it with -v <data>:/data:ro)"
  echo "[demo] RESULT: FAIL"
  exit 1
fi
echo "[demo] data: $DATA_DIR  output: $OUTPUT_DIR"

run() {  # run a command, count failures
  echo "[demo] \$ $*"
  "$@" || { echo "[demo] command failed ($?)"; fail=$((fail + 1)); }
}

if [ "$WHICH" = all ] || [ "$WHICH" = synthetic ]; then
  S="$DATA_DIR/synthetic"
  for d in "$S"/offline/scene_*; do
    sc="$(basename "$d")"
    echo "[demo] ===== synthetic $sc: PTZ-BA (offline) ====="
    run "$BIN/run_ptz_ba" -i "$S/offline/$sc" -f "$S/offline_matches/$sc" -a "$S/offline/$sc/$sc.json" \
        -o "$OUTPUT_DIR/synthetic-offline"
    run python3 "$ROOT/scripts/eval_synthetic.py" --pred "$OUTPUT_DIR/synthetic-offline/$sc.json" --gt "$S/gt/$sc.json"
    echo "[demo] ===== synthetic $sc: PTZ-Reloc (online) ====="
    run "$BIN/run_ptz_reloc" --ref_images "$S/offline/$sc" --ref_features "$S/offline_matches/$sc" \
        --ref_params "$OUTPUT_DIR/synthetic-offline/$sc.json" --test_images "$S/online/$sc" \
        --test_features "$S/online_matches/$sc" --output "$OUTPUT_DIR/synthetic-online"
    run python3 "$ROOT/scripts/eval_synthetic.py" --pred "$OUTPUT_DIR/synthetic-online/$sc.json" --gt "$S/gt/$sc.json"
  done
  for st in offline online; do
    echo "[demo] ===== synthetic: $st stage over all scenes ====="
    run python3 "$ROOT/docker/eval_synthetic_all.py" --gt_dir "$S/gt" --label "synthetic-$st" \
        "$OUTPUT_DIR/synthetic-$st"/scene_*.json
  done
fi

if [ "$WHICH" = all ] || [ "$WHICH" = worldcup14 ]; then
  W="$DATA_DIR/worldcup14"
  for ref in GER_ARG GER_POR NED_ARG USA_GER; do
    echo "[demo] ===== worldcup14 $ref: PTZ-BA (offline) ====="
    run "$BIN/run_ptz_ba" -i "$W/offline/$ref" -f "$W/offline_matches/$ref" -a "$W/offline/$ref/$ref.json" \
        -o "$OUTPUT_DIR/worldcup14-offline"
  done
  # test sequence -> reference panorama, as in run_reloc_worldcup14.sh
  for pair in ESP_CHI:GER_ARG FRA_GER:GER_ARG SUI_FRA:GER_POR ARG_SUI:NED_ARG BRA_CRO:NED_ARG \
              URU_ENG:NED_ARG CRO_MEX:USA_GER; do
    t="${pair%%:*}"; ref="${pair##*:}"
    echo "[demo] ===== worldcup14 $t (ref $ref): PTZ-Reloc (online) ====="
    run "$BIN/run_ptz_reloc" --ref_images "$W/offline/$ref" --ref_features "$W/offline_matches/$ref" \
        --ref_params "$OUTPUT_DIR/worldcup14-offline/$ref.json" --test_images "$W/online/$t" \
        --test_features "$W/online_matches/$t" --output "$OUTPUT_DIR/worldcup14-online"
  done
  preds=()
  for t in ARG_SUI BRA_CRO CRO_MEX ESP_CHI FRA_GER SUI_FRA URU_ENG; do
    preds+=("$OUTPUT_DIR/worldcup14-online/$t.json")
  done
  echo "[demo] ===== worldcup14: IoU over all test sequences ====="
  run python3 "$ROOT/docker/eval_worldcup_all.py" --gt_dir "$W/gt/test" "${preds[@]}"
fi

if [ "$fail" -eq 0 ]; then
  echo "[demo] RESULT: PASS"
else
  echo "[demo] $fail step(s) failed"
  echo "[demo] RESULT: FAIL"
  exit 1
fi
