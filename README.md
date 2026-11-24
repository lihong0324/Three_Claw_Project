# Three_Claw_Project

在 Isaac Sim 裡，FR3 手臂（裝三指夾爪）會自己完成四件事：**掃描桌上的物體、建出 CAD、找出能夾的位置、把它夾起來**。
最後輸出一支記錄整個過程的影片 `full_pipeline.mp4`。

## 一共四步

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

手臂只能用自己拍到的照片和關節角度，不能讀模擬器裡物體的真實位置。
真實位置只在最後拿來判斷有沒有夾起來。

## 安裝

需要：Linux、NVIDIA 顯卡（實測 RTX 3060 12 GB）、`ffmpeg`、中文字型 `fonts-noto-cjk`。

**1. 四個執行環境**

| 環境 | 用來跑 | 怎麼裝 |
|---|---|---|
| Isaac Sim 6.0.1 | 模擬器（掃描、夾取） | 照 NVIDIA 官方說明安裝 |
| `scan2cad`（Python 3.11） | 掃描、夾取規劃、影片 | `pip install -e scan2cad` |
| `three_finger_grasp`（Python 3.10） | 接觸點生成 | 先裝 CUDA 版 PyTorch 和 PyTorch3D，再 `pip install -e three_finger_touch_point` 和 `pip install three_finger_touch_point/third_party/contact_gen/pointnet_lib` |
| `trellis` | 生成 3D 模型 | 照 TRELLIS v1 官方說明安裝（含權重） |

**2. 模型權重**

把權重放到下面這些位置。GitHub 版沒有附權重。

```
scan2cad/weights/sam3.pt                        偵測物體（從 Hugging Face 申請下載）
three_finger_touch_point/assets/checkpoints/contact_prior_k3.pkl
three_finger_touch_point/assets/checkpoints/pointnet2_ssg_wo_normals.pth
three_finger_touch_point/assets/memory_banks/memory_bank_train.pt
```

拿不到 SAM3 的話，棒球可以改用 YOLOE 偵測：準備 `scan2cad/weights/` 底下的
`yoloe-26l-seg.pt`、`sam2.1_b.pt`、`mobileclip2_b.ts`，執行時加上
`SCAN=scan2cad/configs/scans/multi_baseball_yoloe.json`。

**3. 路徑設定**

```bash
cp scan2cad/.env.example scan2cad/.env
```

打開 `scan2cad/.env`，把下面幾項改成你電腦上的路徑（用絕對路徑或 `~/` 開頭）：
- Isaac Sim、TRELLIS 和各個 Python 環境
- 本專案裡的 `assets/robot/v2_frankaFR3_3Fingers.usdz`
- 本專案裡的 `scan2cad/configs/gripper_poses.json`

**4. 場景物件**

場景用到的香蕉、杯子等 3D 模型要從 NVIDIA 下載：

```bash
pip install -e "scan2cad[assets]"
python scan2cad/scripts/fetch_assets.py
```

檔案會下載到 `scan2cad/.asset_cache/Assets/Isaac/6.0`。把這個路徑填進 `.env` 的 `ISAAC_ASSET_ROOTS`。

## 執行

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

## 實測（棒球）

| | 時間 | 輪廓 IoU | 結果 |
|---|---|---|---|
| 預設（SAM3，含標定） | 323 秒 | 0.980 | 抬起 14.4 cm |
| YOLOE，含標定 | 354 秒 | 0.981 | 抬起 14.5 cm |
| YOLOE，沿用標定 | 266 秒 | 0.981 | 抬起 14.6 cm |

## 常見問題

- **`Address already in use`**：上一次的模擬器還沒關（它會佔用 port 6200、6201）。等它結束或把它關掉再跑。
- **`... exists; choose a new --out`**：掃描要用新的輸出資料夾，換一個 `RUN=`。
- **夾取步驟停下來，說 `grasp/rec` 已存在**：這個資料夾已經夾過一次了。把 `grasp/` 移走，再用 `--from grasp` 重跑。
- **提醒輪廓 IoU < 0.85**：CAD 的形狀可能不準，接觸點和夾取也會跟著偏。

## 資料夾

```
run_full_pipeline.sh      一行指令跑完四步
assets/robot/             手臂和三指夾爪的模型
scan2cad/                 第 1 步：掃描 → CAD（含模擬器程式、設定檔、權重）
three_finger_touch_point/ 第 2 步：接觸點生成模型
grasp/                    第 2~4 步：串接、夾取規劃、模擬器夾取、影片
```
