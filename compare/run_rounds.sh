#!/usr/bin/env bash
# ============================================================
# 最終報告：兩個流程 × 8 個物體 × N 輪（預設 5），全部用目前的程式碼重新跑
#   每一輪 = compare/run_controlled.sh（控制變因、種子都相同）-> runs/final_r<i>/
#   每一輪跑完接著 compare_flows.py --ctrl；最後對 runs/final_r* 全部輪次跑 aggregate_rounds.py（統計）和 repeatability.py（跟第 1 輪比）
#
# 用法（Three_Claw_Project 根目錄）：
#   compare/run_rounds.sh                 # runs/final_r1 .. runs/final_r5
#   ROUNDS="4 5" compare/run_rounds.sh    # 只補跑某幾輪（已存在的物體會跳過）
#   ROUNDS="6 7 8" compare/run_rounds.sh  # 加跑幾輪；統計會包含 runs/final_r* 全部輪次
# ============================================================
set -uo pipefail
cd "$(dirname "$0")/.."
S_PY=${S_PY:-$HOME/miniconda3/envs/scan2cad/bin/python}
ROUNDS=${ROUNDS:-1 2 3 4 5}
for i in $ROUNDS; do
  echo "##### 第 $i 輪 $(date +%H:%M)"
  OUT=runs/final_r$i compare/run_controlled.sh
  "$S_PY" compare/compare_flows.py --ctrl runs/final_r$i > runs/final_r$i/compare_flows.log 2>&1 || echo "  compare_flows 失敗"
done
all=$(ls -d runs/final_r[0-9]*/ | sed "s:/$::" | sort -V)          # 所有已跑的輪次（含之前跑的）
"$S_PY" compare/aggregate_rounds.py $all || echo "aggregate_rounds 失敗"
"$S_PY" compare/repeatability.py $all --out final_5rounds || echo "repeatability 失敗"
echo "##### 全部完成 $(date +%H:%M)"
