# Three_Claw_Project

FR3 三爪手臂：**腕部相機掃描 → 公尺尺度 CAD → 接觸區域生成 → ADAPT 三指夾取**，全程在同一個 Isaac Sim 世界裡，
最後合成一支完整影片 `full_pipeline.mp4`（1920×1080、15 fps）。

這個專案只收了產生 `fr3-scan2cad/runs/baseball_full/full_pipeline.mp4` 這條流程用到的程式，來源是三個專案：

| 來源 | 在這裡 | 負責 |
|---|---|---|
| `~/Desktop/fr3-scan2cad` | `scan2cad/` | 標定、偵測、visual hull、TRELLIS、對齊成 CAD、掃描影片 `process.mp4`；Isaac Sim 硬體替身（含夾取模式） |
| `~/Desktop/Three_jaw_clamp/three_finger_grasp` | `three_finger_grasp/` | 點雲取樣 `convert_ply_to_npz.py`、接觸區域生成 `infer_contacts.py`（diffusion + retrieval） |
| `~/Desktop/Three_jaw_clamp/python/point_cloud` | `grasp/` | CAD → 點雲 / 接觸點的串接、三指夾取規劃（ADAPT）、模擬器夾取、完整影片合成 |
| `~/Desktop/Three_jaw_clamp/v2_frankaFR3_3Fingers.usdz` | `assets/robot/` | FR3 + 三爪夾爪的 USD |

## 流程

```
scan2cad/scripts/run.py                         (Isaac Sim + scan2cad 環境 + TRELLIS 環境)
  sim/sim_server.py      Isaac Sim 只當硬體：關節、腕部相機、錄影機
  scan2cad/scanner.py    1 AprilTag 標定 -> 2 俯視偵測（YOLOE-26 + SAM2.1）-> 3 visual hull（4 張照片）
  generate/trellis_run.py  4 TRELLIS v1：同 4 張照片 -> mesh
  scan2cad/register.py   5 mesh 對齊 visual hull -> 6 CAD（mm STL、板座標 STL）、位姿
  scan2cad/video.py      7 process.mp4
        │  runs/<run>/cad/object_cad_mm.stl、cad/object_board_frame.stl、calib/calibration.json
        ▼
grasp/prepare_contacts.py                        (three_finger_grasp 環境)
  asset_to_object_ply.py               CAD -> 物體座標 PLY（刪掉 TRELLIS 的內殼 / 看不到的面、把面翻正）
  three_finger_grasp/convert_ply_to_npz.py   -> 2048 點點雲（含法向量）
  three_finger_grasp/infer_contacts.py       -> N5K3：5 組候選、每組最多 3 區
        │  objects/<名稱>/、contact_regions/multi_contact/<名稱>/
        ▼
grasp/scan2cad_grasp.py                          (scan2cad 環境 + Isaac Sim)
  npz_grasp_planner.py   ADAPT：照 seed 順序，第一組「>= 2 區、不放寬就有可達夾法」的候選
  scan2cad/kinematics.py FR3 DH + DLS IK：高處點、接近、下降、抬起都要解得出來
  sim/sim_server.py --grasp --resume <run>   同一個世界（物體停在掃描結束的位置）張開、接近、下降、接觸偵測閉合、抬起 15 cm
        │  runs/<run>/grasp/（rec/ 錄影、plan.json、result.json）
        ▼
grasp/scan2cad_grasp_video.py                    (scan2cad 環境)
  process.mp4 + 8 CAD -> 點雲卡片 + 9 接觸區域 / ADAPT 卡片 + 10 夾取錄影 + 11 結果  ->  runs/<run>/full_pipeline.mp4
```

夾取端只用掃描自己估的東西（AprilTag 標定、CAD、位姿）；模擬真值（`sim_private/`）只在事後判斷有沒有抬起來、影片裡顯示高度變化。

## 目錄

```
run_full_pipeline.sh            一行跑完四步（可 --from 某一步接著跑）
assets/robot/                   v2_frankaFR3_3Fingers.usdz
scan2cad/                       fr3-scan2cad 的子集
  .env / .env.example           Isaac Sim、TRELLIS、Python 環境、機器人 USD 的路徑
  scripts/run.py                掃描主流程（scan -> trellis -> register -> video；沒有 evaluate）
  scripts/fetch_assets.py       從 NVIDIA 公開資產伺服器下載場景用到的物件（新機器才需要）
  scan2cad/                     scanner / detect / vision / kinematics / register / video
  sim/sim_server.py             Isaac Sim 硬體替身（掃描 + --grasp 夾取模式）
  generate/                     TRELLIS v1 推論
  common/                       RPC 協定、.env 讀取
  configs/scenes/multi_baseball.json        模擬世界（棒球 + 罐頭 + 杯子；brain 禁止讀）
  configs/scans/multi_baseball_yoloe.json   掃描設定（= baseball_full 用的 inputs_config/scan.json）
  configs/scenes/multi_<物品>.json、full8_cookie_box.json   八個 YCB 物品的模擬世界（full8v2 用的）
  configs/scans/multi_<物品>.json、full8v2_cookie_box.json  八個物品的掃描設定（SAM3 偵測）
  configs/calibration/<物品>.json   八個物品各自的標定（CALIB= 沿用，省掉每個約 2 分鐘的標定）
  configs/gripper_poses.json    三指張開 / 閉合關節角
  assets/                       AprilTag 貼圖、木紋
  weights/                      yoloe-26l-seg.pt、sam2.1_b.pt、mobileclip2_b.ts（YOLOE 文字編碼）、sam3.pt（SAM3，八物品設定用）
three_finger_grasp/             接觸點程式（只留推論用到的）
  scripts/                      convert_ply_to_npz.py、infer_contacts.py
  src/                          preprocessing / contact_prior / contact_regions
  third_party/contact_gen/      diffusion 網路、retrieval、pointnet2 CUDA 原始碼
  assets/                       contact_prior_k3.pkl、pointnet2_ssg_wo_normals.pth、memory_bank_train.pt（見 ASSET_MANIFEST.md）
  configs/contact_model.json
grasp/                          Three_jaw_clamp 的串接 / 規劃 / 夾取 / 影片
  prepare_contacts.py           CAD -> 點雲 -> 接觸區域（原 new_object_pipeline.py 只留 --scan2cad 的 prepare + contacts）
  asset_to_object_ply.py        mesh -> 物體座標 PLY（拿掉 USD 讀寫）
  npz_grasp_planner.py          三指夾取規劃（純 numpy）+ finger_curl_model.npz（整根手指捲入模型）
  scan2cad_grasp.py             ADAPT + IK + 模擬器夾取
  scan2cad_grasp_video.py       完整影片
（執行後產生）runs/<run>/、objects/<名稱>/、contact_regions/multi_contact/<名稱>/
test/                           完整流程測試的輸出（DATA=test）
```

## 環境

| 環境 | 用在 | 需要 |
|---|---|---|
| Isaac Sim 6.0.1（`~/isaacsim6.0.1/python.sh`） | `sim/sim_server.py`（掃描、夾取） | Isaac 物件資產（`ISAAC_ASSET_ROOTS`，或 `scripts/fetch_assets.py` 下載） |
| `scan2cad`（Python 3.11） | brain、register、video、`scan2cad_grasp*.py` | `scan2cad/pyproject.toml`：torch 2.6、ultralytics 8.4.202、opencv、trimesh、fast-simplification、Pillow、scipy |
| `trellis` + `~/trellis` | `generate/trellis_run.py` | TRELLIS v1 原始碼與權重（`TRELLIS_ROOT` 底下的 `TRELLIS/`、`cache/`、`trellis_weights.json`） |
| `three_finger_grasp`（Python 3.10） | `prepare_contacts.py` | CUDA PyTorch、PyTorch3D、`pointnet2_cuda`（`third_party/contact_gen/pointnet_lib` 編譯）、trimesh、scipy、scikit-learn、einops |

其他：`ffmpeg` / `ffprobe`、字型 `/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc`（影片中文字）。

本機已經有這四個環境；換機器時：
1. `cp scan2cad/.env.example scan2cad/.env`，填入 Isaac、TRELLIS、Python 路徑；`ROBOT_USD`、`GRIPPER_POSES` 指向本專案裡的檔案（要絕對路徑或 `~/`）。
2. scan2cad 環境：`cd scan2cad && python3.11 -m venv .venv && .venv/bin/pip install -e .`（或用 conda），`BRAIN_PYTHON` 指過去。
3. three_finger_grasp 環境：先裝 CUDA 版 PyTorch / PyTorch3D，再 `pip install -e three_finger_grasp` 和
   `pip install three_finger_grasp/third_party/contact_gen/pointnet_lib`。
4. 物件資產：`scan2cad/.venv/bin/pip install -e scan2cad[assets] && scan2cad/.venv/bin/python scan2cad/scripts/fetch_assets.py`，
   再把 `scan2cad/.asset_cache/Assets/Isaac/6.0` 加進 `ISAAC_ASSET_ROOTS`。

## 執行

```bash
cd ~/Desktop/Three_Claw_Project
./run_full_pipeline.sh                                  # -> runs/baseball/full_pipeline.mp4
./run_full_pipeline.sh --from contacts                  # 掃描已經跑過，從接觸點開始
RUN=runs/baseball2 CALIB=runs/baseball/calib/calibration.json ./run_full_pipeline.sh   # 新的 run、沿用標定
DATA=test RUN=test/runs/baseball ./run_full_pipeline.sh  # 測試：所有輸出（runs、objects、contact_regions）都放 test/
```

八個 YCB 物品（banana、baseball、cookie_box、mug、mustard_bottle、power_drill、rubiks_cube、soup_can），
SAM3 偵測、沿用標定、不做影片（每個約 4~5 分鐘；cookie_box 的場景是 `full8_cookie_box.json`、掃描設定是 `full8v2_cookie_box.json`）：

```bash
o=banana
DATA=test/full8 RUN=test/full8/runs/$o OBJ=${o}_scan NO_VIDEO=1 \
  SCENE=$PWD/scan2cad/configs/scenes/multi_$o.json SCAN=$PWD/scan2cad/configs/scans/multi_$o.json \
  CALIB=scan2cad/configs/calibration/$o.json ./run_full_pipeline.sh
```

環境變數：`RUN`（輸出資料夾，預設 `runs/baseball`）、`OBJ`（物體名稱，預設 `baseball_scan`）、`SCENE`、`SCAN`、`CALIB`、
`DATA`（`objects/`、`contact_regions/` 放哪，預設專案根目錄；`grasp/*.py` 讀的是 `THREE_CLAW_DATA`）、
`S_PY`（scan2cad Python）、`P_PY`（three_finger_grasp Python）、
`NO_VIDEO=1`（不做 `process.mp4` 和第 4 步 `full_pipeline.mp4`：影片只給人看，夾取用不到；完整版約省 117 s、沿用標定約省 62 s）。

分開跑（Three_Claw_Project 根目錄）：

```bash
S=~/miniconda3/envs/scan2cad/bin/python
P=~/miniconda3/envs/three_finger_grasp/bin/python
$S scan2cad/scripts/run.py --scene scan2cad/configs/scenes/multi_baseball.json \
   --scan scan2cad/configs/scans/multi_baseball_yoloe.json --out runs/baseball     # 加 --gui 看 Isaac 視窗；--no-video 不做 process.mp4
$P grasp/prepare_contacts.py baseball_scan --scan2cad runs/baseball
$S grasp/scan2cad_grasp.py baseball_scan --run runs/baseball                       # --plan-only 只規劃、不開模擬器
$S grasp/scan2cad_grasp_video.py baseball_scan --run runs/baseball                 # --short：精簡版
```

注意：
- `scan` 階段要新的輸出資料夾；`scan2cad_grasp.py` 遇到 `<run>/grasp/rec` 已存在會停（換 `--out` 或先移走）。
- `prepare_contacts.py` 同一個 run 的輸出已存在就跳過（`--force` 重做）；同名物體換了 run 會自動重做。
- 掃描時 `scanner.py` 的 audit hook 不准讀 `sim_private/`、`configs/scenes/`、錄影檔（brain 只能用 RGB + 關節角）。

## 輸出（`runs/<run>/`）

```
process.mp4               掃描影片（1–7）
calib/calibration.json    內參、手眼、base_T_board
locate/ views/ inputs/    偵測、visual hull、TRELLIS 輸入照片
trellis/                  TRELLIS 原始 mesh
cad/                      object_cad_mm.stl、object_board_frame.stl、pose_and_scale.json、visual hull
grasp/plan.json / plan.png   ADAPT 挑的候選、夾法、關節角
grasp/rec/                夾取錄影畫格
grasp/result.json         抬起高度、成功與否（模擬真值，只用來判斷）
full_pipeline.mp4         完整影片
```

## 驗證（2026-11-23，用 `runs/baseball_full` 的掃描結果）

- `prepare_contacts.py`：`points_2048.npz` 和 5 組 `candidate_*.npz` 跟 Three_jaw_clamp 裡的 `baseball_scan` 逐位元相同。
- `scan2cad_grasp.py --plan-only`：同樣挑候選 2 的第 2 個夾法（spread、A_1/B_1 −60/60°、2 區），`plan.json` 一致。
- `scan2cad_grasp_video.py`：1990 格、132.7 s，跟原本的 `full_pipeline.mp4` 一樣；抽查畫格只有卡片 8 的「來源」路徑文字不同（run 資料夾名稱）。
- 掃描（Isaac + TRELLIS）和模擬器夾取沒有重新跑：程式跟 fr3-scan2cad 目前的版本相同，只改了 `run.py`（拿掉 evaluate、預設值）和 `.env` 的路徑。

## 跟原專案的差異

- `scan2cad/scripts/run.py`：拿掉 evaluate / verify video 階段（`eval/` 沒收進來）；預設場景 / 掃描設定改成棒球；預設輸出到 `../runs/`。
- `scan2cad/.env`：`ROBOT_USD` → `assets/robot/v2_frankaFR3_3Fingers.usdz`、`GRIPPER_POSES` → `scan2cad/configs/gripper_poses.json`。
- `grasp/scan2cad_grasp.py`、`scan2cad_grasp_video.py`：專案根目錄改成 `Three_Claw_Project`，`--repo` 預設本專案的 `scan2cad/`，
  `ISAAC_PYTHON` 改讀 `scan2cad/.env`。
- `grasp/prepare_contacts.py`：原 `new_object_pipeline.py` 只留 `--scan2cad` 的 prepare + contacts（不寫 USD、不算碰撞近似、
  不產生 K5、沒有 place / check / scene / trials）。
- `three_finger_grasp/`：沒收 tests、docs、inputs、visualization、`pointnet_lib/build`；scan2cad 沒收
  `tools/`、`tests/`、`docs/`；物件設定只收棒球（YOLOE）和八個 YCB 物品（SAM3，含 `weights/sam3.pt`）。
