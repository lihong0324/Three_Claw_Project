#!/usr/bin/env bash
# ============================================================
# 兩個流程在「控制變因全部相同」的條件下各跑一次（8 個物體）
#
# 固定的控制變因（兩邊一模一樣）：
#   場景    scan2cad/configs/scenes/sam6d_<物體>_cam562.json（同一個檔案）
#           物體單獨在標籤板中央 (0.47, -0.012)、沒有雜物；桌子、標籤板、燈光、手臂 home_q、腕部相機都相同
#   相機    流程一：場景相機 cam562（8 個物體同一台、同一個位置）
#           原本流程：腕部相機；掃描角度由 scans/<物體>.json 規劃（seed 1，參數 8 個物體相同）
#   標定    scan2cad/configs/calibration/shared.json（一份，兩邊、8 個物體共用；不在每次掃描重新標定）
#   種子    掃描 1、TRELLIS 42（IoU < 0.85 才依序 43、44）、N5K3 0、網格取樣 7、腕部相機雜訊 7、
#           夾取規劃 0、SAM-6D numpy/torch 42 + PEM rd_seed 1 + CAD 取樣 trimesh seed 0；cuDNN deterministic、不 autotune
#   接觸點  objects/、contact_regions/ 放在 $OUT 底下，不會蓋掉以前的結果
#
# 用法（Three_Claw_Project 根目錄）：
#   compare/run_controlled.sh                    # 全部 8 個、兩個流程 -> runs/ctrl/
#   OBJS="baseball mug" compare/run_controlled.sh
#   FLOWS=sam6d compare/run_controlled.sh        # 只跑流程一（scan2cad | sam6d）
#   OUT=runs/ctrl_rep2 compare/run_controlled.sh # 重複一次（看殘餘的 GPU / PhysX 不確定性）
# ============================================================
set -euo pipefail
cd "$(dirname "$0")/.."

S_PY=${S_PY:-~/miniconda3/envs/scan2cad/bin/python}
S_PY=${S_PY/#\~/$HOME}
OUT=${OUT:-runs/ctrl}
OBJS=${OBJS:-banana baseball cookie_box mug mustard_bottle power_drill rubiks_cube soup_can}
FLOWS=${FLOWS:-scan2cad sam6d}
CALIB=scan2cad/configs/calibration/shared.json
mkdir -p "$OUT/logs"
OUT_ABS=$(realpath "$OUT")

for o in $OBJS; do
  scene=scan2cad/configs/scenes/sam6d_${o}_cam562.json
  scan=scan2cad/configs/scans/multi_$o.json
  [[ $o == cookie_box ]] && scan=scan2cad/configs/scans/full8v2_cookie_box.json
  for f in $FLOWS; do
    log=$OUT/logs/${f}_$o.log
    if [[ -e $OUT/${f}_$o ]]; then echo "跳過 $f $o：$OUT/${f}_$o 已存在"; continue; fi
    echo "=== $f $o（$log）"
    t0=$(date +%s)
    if [[ $f == scan2cad ]]; then
      RUN=$OUT/${f}_$o OBJ=${o}_scan SCENE=$scene SCAN=$scan CALIB=$CALIB DATA=$OUT NO_VIDEO=${NO_VIDEO:-1} \
        ./run_full_pipeline.sh > "$log" 2>&1 || echo "  失敗（看 $log）"
    else
      THREE_CLAW_DATA=$OUT_ABS "$S_PY" grasp/sam6d_grasp.py "$o" --run "$OUT/${f}_$o" --scene "$scene" --calib "$CALIB" \
        > "$log" 2>&1 || echo "  失敗（看 $log）"
    fi
    echo "  $(( $(date +%s) - t0 )) s"
  done
done
