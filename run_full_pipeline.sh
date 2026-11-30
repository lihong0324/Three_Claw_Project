#!/usr/bin/env bash
# ============================================================
# 一行跑完 full_pipeline.mp4 的整個流程（棒球）：
#   1 scan      scan2cad：AprilTag 標定 -> 偵測 -> visual hull -> TRELLIS -> 對齊 -> CAD -> process.mp4
#   2 contacts  CAD -> 2048 點點雲 -> 接觸區域生成（N5K3）
#   3 grasp     ADAPT 挑候選 / 夾法 + IK -> 同一個模擬世界裡夾取（Isaac Sim）
#   4 video     process.mp4 + 點雲 / 接觸點卡片 + 夾取錄影 -> full_pipeline.mp4
#
# 用法（Three_Claw_Project 根目錄）：
#   ./run_full_pipeline.sh                         # 全部，輸出 runs/baseball/full_pipeline.mp4
#   RUN=runs/baseball2 ./run_full_pipeline.sh      # 換輸出資料夾（scan 階段要新的資料夾）
#   ./run_full_pipeline.sh --from contacts         # 從某一步接著跑（scan | contacts | grasp | video）
#   CALIB=runs/<舊的>/calib/calibration.json ./run_full_pipeline.sh   # 沿用標定（省約 1.5 分鐘）
#   DATA=runs/try RUN=runs/try/baseball ./run_full_pipeline.sh         # objects/、contact_regions/ 也放進 runs/try，不動根目錄那份
#   NO_VIDEO=1 ./run_full_pipeline.sh              # 不做影片（process.mp4、full_pipeline.mp4）：只要 CAD / 接觸點 / 夾取結果
#
# 環境（可用環境變數覆蓋）：
#   S_PY   scan2cad 環境（cv2 / ultralytics / trimesh / PIL）：scan2cad 的 brain、register、video，以及夾取和影片
#   P_PY   three_finger_grasp 環境（torch + pointnet2_cuda + PyTorch3D）：接觸點生成
#   Isaac Sim、TRELLIS 的路徑在 scan2cad/.env
# ============================================================
set -euo pipefail
cd "$(dirname "$0")"

S_PY=${S_PY:-~/miniconda3/envs/scan2cad/bin/python}
P_PY=${P_PY:-~/miniconda3/envs/three_finger_grasp/bin/python}
S_PY=${S_PY/#\~/$HOME}
P_PY=${P_PY/#\~/$HOME}
RUN=${RUN:-runs/baseball}
OBJ=${OBJ:-baseball_scan}
SCENE=${SCENE:-scan2cad/configs/scenes/multi_baseball.json}
SCAN=${SCAN:-scan2cad/configs/scans/multi_baseball.json}   # SAM3；multi_baseball_yoloe.json = YOLOE-26 + SAM2.1
CALIB=${CALIB:-}
NO_VIDEO=${NO_VIDEO:-0}            # 1 = 跳過 process.mp4 和第 4 步（影片只給人看，夾取用不到）
DATA=${DATA:-.}                    # objects/、contact_regions/ 放哪（grasp/*.py 讀 THREE_CLAW_DATA）
mkdir -p "$DATA"
export THREE_CLAW_DATA=$(realpath "$DATA")

FROM=scan
if [[ "${1:-}" == "--from" ]]; then FROM=${2:?"--from 要接 scan | contacts | grasp | video"}; fi
STEPS=(scan contacts grasp video)
start=-1
for i in "${!STEPS[@]}"; do [[ "${STEPS[$i]}" == "$FROM" ]] && start=$i; done
(( start >= 0 )) || { echo "--from 只能是 ${STEPS[*]}"; exit 1; }
want() { for i in "${!STEPS[@]}"; do [[ "${STEPS[$i]}" == "$1" ]] && (( i >= start )) && return 0; done; return 1; }

mkdir -p "$(dirname "$RUN")"
RUN_ABS=$(realpath -m "$RUN")
t0=$(date +%s)

if want scan; then
  echo "=== 1/4 scan2cad 掃描 -> CAD（$RUN）"
  extra=()
  [[ -n "$CALIB" ]] && extra+=(--calibration "$CALIB")
  [[ "$NO_VIDEO" == 1 ]] && extra+=(--no-video)
  "$S_PY" scan2cad/scripts/run.py --scene "$SCENE" --scan "$SCAN" --out "$RUN_ABS" "${extra[@]}"
fi
if want contacts; then
  echo "=== 2/4 點雲 + 接觸區域（$DATA/objects/$OBJ、$DATA/contact_regions/multi_contact/$OBJ）"
  "$P_PY" grasp/prepare_contacts.py "$OBJ" --scan2cad "$RUN_ABS"
fi
if want grasp; then
  echo "=== 3/4 ADAPT 夾取（$RUN/grasp）"
  "$S_PY" grasp/scan2cad_grasp.py "$OBJ" --run "$RUN_ABS" --scene "$SCENE"   # 跟掃描同一個模擬世界
fi
if want video; then
  if [[ "$NO_VIDEO" == 1 ]]; then
    echo "=== 4/4 合成影片：NO_VIDEO=1，跳過"
  else
    echo "=== 4/4 合成影片"
    "$S_PY" grasp/scan2cad_grasp_video.py "$OBJ" --run "$RUN_ABS"
  fi
fi
if [[ "$NO_VIDEO" == 1 ]]; then
  echo "完成（$(( $(date +%s) - t0 )) s）：$RUN/cad、$RUN/grasp/result.json（沒有影片）"
else
  echo "完成（$(( $(date +%s) - t0 )) s）：$RUN/full_pipeline.mp4"
fi
