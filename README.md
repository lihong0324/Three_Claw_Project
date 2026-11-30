# Three_Claw_Project

在 Isaac Sim 裡，FR3 手臂（裝三指夾爪）找出桌上物體的位置和形狀，再把它夾起來。
專案裡有兩個流程，差在「物體的 CAD 和位置從哪裡來」，後面的接觸點和夾取完全一樣：

| | 原本流程（scan2cad） | 流程一（SAM-6D） |
|---|---|---|
| 事先知道 | 只知道物體的名稱 | 物體的 CAD |
| 相機 | 腕部相機，只有 RGB，手臂移動拍 4 個角度 | 固定在旁邊的 RGB-D 相機，拍 1 張 |
| CAD 和位置 | 從照片生成 CAD（TRELLIS）再對齊 | SAM-6D 估計已知 CAD 的 6D 位姿 |
| 接觸點、夾取 | N5K3 → ADAPT | 同左 |
| 指令 | `./run_full_pipeline.sh` | `grasp/sam6d_grasp.py <物體>` |

兩個流程都只能用自己拍到的影像和關節角度，不能讀模擬器裡物體的真實位置。
真實位置只在最後拿來判斷有沒有夾起來、CAD 準不準。
兩邊的比較結果見 [`compare/report.md`](compare/report.md)。

## 原本流程：一共四步

```
1 掃描   手臂用腕部相機拍物體 → 算出物體的形狀和位置 → 生成 CAD
2 接觸點 CAD → 點雲 → 模型生成「手指可以放哪裡」
3 夾取   挑一組夾得到的手指位置 → 手臂移過去、合爪、抬起 15 cm
4 影片   把前三步的畫面合成 full_pipeline.mp4
```

| 步驟 | 細節 | 程式 |
|---|---|---|
| 1 掃描 | AprilTag 標定相機 → 用文字找出物體（SAM3）→ 從 4 個角度拍照、算出物體外殼 → TRELLIS 用這 4 張照片生成 3D 模型 → 對齊到外殼，得到真實尺寸的 CAD | `scan2cad/` |
| 2 接觸點 | CAD 取樣成 2048 個點 → 生成 5 組候選，每組最多 3 個接觸區域 | `three_finger_touch_point/`、`grasp/prepare_contacts.py` |
| 3 夾取 | 依序檢查 5 組候選，用第一組「手指放得到、手臂也到得了」的，在同一個模擬世界裡夾起來 | `grasp/scan2cad_grasp.py` |
| 4 影片 | 掃描影片 + 點雲和接觸點畫面 + 夾取錄影 | `grasp/scan2cad_grasp_video.py` |

最後輸出一支記錄整個過程的影片 `full_pipeline.mp4`。

## 安裝

連同 SAM-6D 的子專案 `FR3_pipeline/` 一起下載：

```bash
git clone --recursive http://miislab-gitlab.synology.me:32769/itri/three_claw_project.git
cd three_claw_project
```

已經 clone 過、但沒有加 `--recursive` 的話，在專案資料夾裡補跑 `git submodule update --init`。
兩個 repo 都在[實驗室 GitLab](http://miislab-gitlab.synology.me:32769)，是私人的，要先有 `itri/three_claw_project` 和 `itri/fr3_pipeline` 的存取權。
要在實驗室網路或 VPN 裡；git 問密碼時，填有 `read_repository` 權限的 token。

需要：Linux、NVIDIA 顯卡（實測 RTX 3060 12 GB，驅動 580）。

要做影片的話，另外裝 `ffmpeg` 和中文字型 `fonts-noto-cjk`（`sudo apt install ffmpeg fonts-noto-cjk`）：
- 沒有 `ffmpeg`：原本流程要加 `NO_VIDEO=1`。不加的話，掃描完做 `process.mp4` 那一步會失敗，整個流程停在那裡，不會接著做接觸點和夾取。流程一的影片是另外執行的，不影響夾取。
- 沒有中文字型：影片照樣做得出來，只是畫面上的中文會顯示不出來。

**1. 四個執行環境**

先建好三個 conda 環境，再進到各個環境（`conda activate <名稱>`），照下表「怎麼裝」那一欄裝套件：

```bash
conda create -n scan2cad python=3.11
conda create -n three_finger_grasp python=3.10
conda create -n trellis python=3.10
```

| 環境 | 用來跑 | 怎麼裝 | 實測版本 |
|---|---|---|---|
| Isaac Sim 6.0.1 | 模擬器（掃描、夾取） | 照 NVIDIA 官方說明安裝 | 6.0.1 |
| `scan2cad`（Python 3.11） | 掃描、夾取規劃、影片 | `pip install -e scan2cad`（版本已寫在 `scan2cad/pyproject.toml`） | torch 2.6.0+cu124、ultralytics 8.4.202 |
| `three_finger_grasp`（Python 3.10） | 接觸點生成 | 先裝 CUDA 版 PyTorch 和對應的 PyTorch3D，再 `pip install -e three_finger_touch_point` 和 `pip install three_finger_touch_point/third_party/contact_gen/pointnet_lib` | torch 2.9.0+cu130、PyTorch3D 0.7.9 |
| `trellis`（Python 3.10） | 生成 3D 模型 | 見下面第 3 步 | torch 2.4.0+cu121、xformers 0.0.27.post2、spconv-cu120 2.3.6、kaolin 0.18.0 |

conda 環境的名稱和位置照上表（`~/miniconda3/envs/<名稱>`）。不一樣的話，執行時用環境變數指定：
`S_PY` = `scan2cad` 環境的 python，`P_PY` = `three_finger_grasp` 環境的 python，例如
`S_PY=~/anaconda3/envs/scan2cad/bin/python P_PY=~/anaconda3/envs/tfg/bin/python ./run_full_pipeline.sh`。
`trellis` 環境和 Isaac Sim 的位置寫在 `scan2cad/.env`（第 4 步）。

**2. 模型權重**

repo 裡沒有附權重，要自己放到下面這些位置：

| 檔案 | 用途 | 去哪裡拿 |
|---|---|---|
| `scan2cad/weights/sam3.pt` | 偵測物體 | Hugging Face 的 `facebook/sam3`（要先申請存取權，見下面） |
| `three_finger_touch_point/assets/checkpoints/contact_prior_k3.pkl` | 接觸點生成 | Hugging Face 的 `lihong0324/three-claw-contact-model`，用 `scripts/fetch_weights.sh` 下載（見下面） |
| `three_finger_touch_point/assets/checkpoints/pointnet2_ssg_wo_normals.pth` | 接觸點生成 | 同上 |
| `three_finger_touch_point/assets/memory_banks/memory_bank_train.pt` | 接觸點生成 | 同上 |

**SAM3**：先在 Hugging Face 的 [`facebook/sam3`](https://huggingface.co/facebook/sam3) 頁面申請存取權，通過後在專案資料夾裡執行：

```bash
conda activate scan2cad
hf auth login                                                     # 貼上 Hugging Face 的 token
hf download facebook/sam3 sam3.pt --local-dir scan2cad/weights    # 3.4 GB
```

**接觸點**：三個權重放在 Hugging Face 的 [`lihong0324/three-claw-contact-model`](https://huggingface.co/lihong0324/three-claw-contact-model)。在專案資料夾裡執行：

```bash
bash scripts/fetch_weights.sh
```

腳本會把三個檔案放到正確位置並核對 SHA256，已經下載好的檔案會跳過。只需要 `curl`，不用另外裝套件。

這個 Hugging Face repo 目前是私人的，要先用有權限的帳號登入（`hf auth login`，或設環境變數 `HF_TOKEN`），腳本會自動用登入的 token。

Hugging Face 下載不到的話，實驗室成員可以改從實驗室 GitLab 下載（`itri/three_finger_grasp` 專案 Package Registry 的 `contact-model-assets 1.0.0`）：

1. 登入[實驗室 GitLab](http://miislab-gitlab.synology.me:32769)，到 User Settings → Access Tokens 建一個 token，權限勾 `read_api`。
2. 在專案資料夾裡執行（要在實驗室網路或 VPN 裡）。token 用 `read` 輸入，畫面不會顯示，也不會留在指令歷史裡：
   ```bash
   read -rsp 'GitLab token: ' GITLAB_TOKEN; echo; export GITLAB_TOKEN
   bash scripts/fetch_weights.sh
   unset GITLAB_TOKEN
   ```

有設 `GITLAB_TOKEN` 時，腳本會先試 Hugging Face，下載不到再改用 GitLab。兩邊都失敗的話，會分別印出原因。
GitLab 出現 403 或 404 的話，表示你的帳號沒有 `itri/three_finger_grasp` 的權限（至少要 Reporter），請專案負責人把你加進去。
都拿不到的話，跟專案成員拿這三個檔案，放好後再跑一次腳本，它會幫你核對 SHA256。
檔案清單和 SHA256 也寫在 [`ASSET_MANIFEST.md`](three_finger_touch_point/ASSET_MANIFEST.md)。

拿不到 SAM3 的話，棒球可以改用 YOLOE 偵測，執行時加上 `SCAN=scan2cad/configs/scans/multi_baseball_yoloe.json`。
它用的三個權重是 ultralytics 公開的，不用申請，用 `scan2cad` 環境下載到 `scan2cad/weights/`：

```bash
cd scan2cad/weights && python -c "from ultralytics.utils.downloads import attempt_download_asset as d; [d(n) for n in ('yoloe-26l-seg.pt', 'sam2.1_b.pt', 'mobileclip2_b.ts')]" && cd -
```

**3. TRELLIS（只有原本流程需要）**

TRELLIS 是離線執行的，不會上網下載任何東西，所以要先把程式和權重放好。`.env` 的 `TRELLIS_ROOT`（預設 `~/trellis`，也就是家目錄底下的 `trellis/`，不在專案資料夾裡）底下要有：

```
~/trellis/
  TRELLIS/                         TRELLIS v1 原始碼
  cache/huggingface/models--microsoft--TRELLIS-image-large/   TRELLIS 權重
  cache/torch/hub/facebookresearch_dinov2_main/               DINOv2 程式
  cache/torch/hub/checkpoints/dinov2_vitl14_reg4_pretrain.pth DINOv2 權重
  trellis_weights.json             指出用哪一份 TRELLIS 權重
```

照下面做（用 `trellis` 環境，先照 TRELLIS 官方說明把套件裝好）：

```bash
mkdir -p ~/trellis && cd ~/trellis
git clone --recursive https://github.com/microsoft/TRELLIS.git     # 實測 commit 193e050
conda activate trellis
# TRELLIS 權重
HF_HUB_CACHE=~/trellis/cache/huggingface hf download microsoft/TRELLIS-image-large   # 舊版 huggingface_hub 用 huggingface-cli download
# DINOv2（下載到 cache/torch/hub/）
TORCH_HOME=~/trellis/cache/torch python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14_reg')"
# trellis_weights.json
python - <<'EOF'
import json, pathlib
root = pathlib.Path.home() / "trellis"
snap = next((root / "cache/huggingface/models--microsoft--TRELLIS-image-large/snapshots").iterdir())
(root / "trellis_weights.json").write_text(json.dumps(
    {"repo": "microsoft/TRELLIS-image-large", "snapshot": str(snap), "revision": snap.name}, indent=1))
EOF
cd -
```

放在別的位置也可以，把 `.env` 的 `TRELLIS_ROOT` 改成那個資料夾。

**4. 路徑設定**

```bash
cp scan2cad/.env.example scan2cad/.env
```

打開 `scan2cad/.env`，把前四項改成你電腦上的路徑（用絕對路徑或 `~/` 開頭）：
- `ISAAC_PYTHON`：Isaac Sim 的 `python.sh`
- `TRELLIS_PYTHON`、`TRELLIS_ROOT`：`trellis` 環境的 python、第 3 步的資料夾
- `BRAIN_PYTHON`：`scan2cad` 環境的 python

後面三項（手臂模型、夾爪姿勢表、場景物件）預設用專案裡的檔案，不用改，保持註解掉就好。

**5. 場景物件**

場景用到的香蕉、杯子等 3D 模型要從 NVIDIA 下載（用 `scan2cad` 環境）：

```bash
conda activate scan2cad
pip install -e "scan2cad[assets]"
python scan2cad/scripts/fetch_assets.py
```

檔案會下載到 `scan2cad/.asset_cache/Assets/Isaac/6.0`，程式預設就從這裡找，`.env` 不用改。
已經有 Isaac 6.0 的素材資料夾的話，可以不下載，改在 `.env` 把 `ISAAC_ASSET_ROOTS` 指到那裡。

**6. SAM-6D（只有流程一需要）**

SAM-6D 的程式在另一個專案 [FR3_pipeline](http://miislab-gitlab.synology.me:32769/itri/fr3_pipeline)（同一個團隊開發，原始 repo 在 GitHub 的 `Alice921029/FR3_pipeline`）。
它是本專案的 git submodule，`git clone --recursive` 已經把它放在 `FR3_pipeline/`，版本也固定好了。安裝：

```bash
cd FR3_pipeline && bash Setup_SAM6D.sh && cd ..   # 需要 conda、git、gcc-11/g++-11、make、nvidia-smi
```

`Setup_SAM6D.sh` 會建立自己的 conda 環境（Python 3.9、CUDA 11.8），裝到 `~/.local/share/sam6d_pipeline`，並下載權重和 Blender。
8 個物體的 CAD（有貼圖）就在 `FR3_pipeline/samples/<物體>/cad/`，不用另外準備。

## 執行原本流程

在專案資料夾裡執行：

```bash
./run_full_pipeline.sh                          # 夾棒球，約 5.5 分鐘 → runs/baseball/full_pipeline.mp4
```

常用選項（寫在指令前面，`--from` 寫在後面）：

| 選項 | 作用 |
|---|---|
| `RUN=runs/baseball2` | 換輸出資料夾。每次掃描都要用新的資料夾 |
| `CALIB=scan2cad/configs/calibration/baseball.json` | 沿用做好的相機標定，省約 1.5 分鐘 |
| `NO_VIDEO=1` | 不做影片，只要 CAD 和夾取結果，省 1~2 分鐘 |
| `--from contacts` | 前面的步驟已經跑過，從這一步接著跑（可填 `scan`、`contacts`、`grasp`、`video`） |

例如沿用標定、不做影片：

```bash
RUN=runs/baseball2 CALIB=scan2cad/configs/calibration/baseball.json NO_VIDEO=1 ./run_full_pipeline.sh
```

**換其他物品**：可以換成 banana、mug、mustard_bottle、power_drill、rubiks_cube、soup_can。

```bash
o=banana
RUN=runs/$o OBJ=${o}_scan \
  SCENE=scan2cad/configs/scenes/multi_$o.json SCAN=scan2cad/configs/scans/multi_$o.json \
  CALIB=scan2cad/configs/calibration/$o.json ./run_full_pipeline.sh
```

cookie_box 的設定檔名稱不一樣：場景用 `full8_cookie_box.json`，掃描設定用 `full8v2_cookie_box.json`。

## 輸出

結果在 `runs/<資料夾>/` 底下：

| 檔案 | 內容 |
|---|---|
| `full_pipeline.mp4` | 完整影片 |
| `process.mp4` | 掃描那一段的影片 |
| `cad/object_cad_mm.stl` | 掃出來的 CAD（單位 mm，原點在物體底部中心） |
| `cad/pose_and_scale.json` | 物體的位置和尺寸，以及對齊好壞（輪廓 IoU，越接近 1 越好） |
| `calib/calibration.json` | 相機標定，下次可以用 `CALIB=` 沿用 |
| `grasp/plan.json` | 用了哪組候選、手指怎麼放、手臂的關節角 |
| `grasp/result.json` | 有沒有夾起來、抬了多高 |

接觸點的結果在專案根目錄：
- `objects/<物體>/`：點雲
- `contact_regions/multi_contact/<物體>/`：5 組候選

## 原本流程實測（棒球）

| | 時間 | 輪廓 IoU | 結果 |
|---|---|---|---|
| 預設（SAM3，含標定） | 323 秒 | 0.980 | 抬起 14.4 cm |
| YOLOE，含標定 | 354 秒 | 0.981 | 抬起 14.5 cm |
| YOLOE，沿用標定 | 266 秒 | 0.981 | 抬起 14.6 cm |

## 流程一：已知 CAD + 場景 RGB-D（SAM-6D）

場景跟原本流程一樣（木紋桌、4 個 AprilTag），多了一台固定的 RGB-D 相機，物體放在標籤板中央。

| 步驟 | 細節 |
|---|---|
| 1 擷取 | 場景相機拍 1 張 RGB 和深度（1280×960，縮成 640×480 給 SAM-6D）。相機位置不讀模擬器：用畫面裡的 AprilTag 算出相機到標籤板，再接上標定檔裡的標籤板到手臂基座 |
| 2 位姿 | `FR3_pipeline/Run_SAM6D.sh`：分割 → 位姿 → 用深度檢查位姿合不合理。得到 CAD 在相機座標的位姿，再換到手臂基座座標 |
| 3 接觸點 | 擺好位姿的 CAD → `grasp/prepare_contacts.py`，跟原本流程第 2 步相同 |
| 4 夾取 | 跟原本流程第 3 步相同的挑選方法（ADAPT），抬起 15 cm 後保持 3 秒 |
| 5 影片 | `grasp/sam6d_video.py`（另外執行） |

在專案資料夾裡執行（用 `scan2cad` 環境的 Python）：

```bash
S=~/miniconda3/envs/scan2cad/bin/python
$S grasp/sam6d_grasp.py baseball                    # 約 1.5 分鐘 → runs/sam6d_baseball/
$S grasp/sam6d_video.py --run runs/sam6d_baseball   # → runs/sam6d_baseball/sam6d_pipeline.mp4
```

物體可以是 banana、baseball、cookie_box、mug、mustard_bottle、power_drill、rubiks_cube、soup_can。

| 選項 | 作用 |
|---|---|
| `--run runs/xxx` | 換輸出資料夾（預設 `runs/sam6d_<物體>`）。已經夾過的資料夾不能再用 |
| `--scene ...` | 場景設定檔，預設 `scan2cad/configs/scenes/sam6d_<物體>_cam562.json`（相機離標籤板中心 0.562 m） |
| `--calib ...` | 標定檔，預設 `scan2cad/configs/calibration/<物體>.json`；兩個流程比較時用共用的 `shared.json` |
| `--capture-only` | 只拍照、算相機位置，不跑 SAM-6D 和夾取（用來檢查場景相機） |
| `--gui` | 開 Isaac Sim 視窗 |

結果在 `runs/sam6d_<物體>/` 底下：

| 檔案 | 內容 |
|---|---|
| `result.json` | 有沒有夾起來、抬了多高、各步驟秒數、CAD 跟真實位置差多少 |
| `cad/object_base_frame.stl` | 擺好位姿的 CAD（手臂基座座標，單位 m） |
| `sam6d/result/pose.json` | SAM-6D 的位姿和分數 |
| `sam6d/result/report.html` | SAM-6D 的報告（分割、位姿疊圖、檢查結果） |
| `calib/scene_camera.json` | 算出來的場景相機位置 |
| `grasp_plan.png` | 用了哪組接觸區域、手指怎麼放 |

實測（8 個物體各跑 5 次）：SAM-6D 位姿約 20–25 秒，整個流程含 Isaac Sim 啟動 74–118 秒。
CAD 跟真實表面平均差 0.6–1.0 mm，夾起來 30/40 次；電鑽 5 次都沒夾起來。詳細數字見 [`compare/report.md`](compare/report.md)。

## 兩個流程的比較

兩邊用同一個場景檔、同一份標定、同一組隨機種子，跑完再用模擬器的真實位置評分：

```bash
compare/run_controlled.sh                   # 8 個物體 × 兩個流程跑一輪 → runs/ctrl/（約 1 小時）
ROUNDS="1 2 3 4 5" compare/run_rounds.sh    # 跑 5 輪並統計 → runs/final_r1 … r5、compare/final_summary.md
~/miniconda3/envs/scan2cad/bin/python compare/make_page.py   # 產生比較網頁 compare/site/index.html
```

| 檔案 | 內容 |
|---|---|
| `compare/report.md` | 比較報告 |
| `compare/final_summary.md` | 5 輪統計：每個物體的夾取次數、誤差、時間 |
| `compare/final_5rounds.md` | 每一輪跟第 1 輪逐段比較（重跑是否一致） |

## 常見問題

- **`... exists; choose a new --out`**：掃描要用新的輸出資料夾，換一個 `RUN=`。
- **夾取步驟停下來，說 `grasp/rec` 已存在**：這個資料夾已經夾過一次了。把 `grasp/` 移走，再用 `--from grasp` 重跑。
- **提醒輪廓 IoU < 0.85**：CAD 的形狀可能不準，接觸點和夾取也會跟著偏。
- **流程一說 `SAM-6D 沒有通過`**：打開 `sam6d/result/report.html` 可以看是哪一步沒過（分割沒抓到整個物體，或位姿跟深度對不上）。

## 資料夾

```
run_full_pipeline.sh      一行指令跑完原本流程的四步
scripts/fetch_weights.sh  下載接觸點權重（Hugging Face，下載不到改用實驗室 GitLab）
assets/robot/             手臂和三指夾爪的模型
scan2cad/                 原本流程第 1 步：掃描 → CAD（含模擬器程式、設定檔、權重）
three_finger_touch_point/ 接觸點生成模型（兩個流程共用）
grasp/                    串接、夾取規劃、模擬器夾取、影片（sam6d_*.py 是流程一）
compare/                  兩個流程的比較：執行腳本、統計、報告、網頁
FR3_pipeline/             SAM-6D（git submodule，另一個 repo）
```
