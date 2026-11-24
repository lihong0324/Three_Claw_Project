# ============================================================
# 接觸區域點雲 (npz) -> 三指夾爪夾取規劃（純 numpy，不需要 Isaac Sim）
#
# 輸入：模型輸出的 *_contact_regions.npz（points / normals / contact_scores /
#       region_ids_per_point ...，欄位見 load_contact_npz()）
# 輸出：依分數排序的夾取候選（接近方向、三爪模式、手腕滾轉、三指接觸點）
#
# 為什麼是純 numpy：同一份規劃可以離線跑（python python/point_cloud/npz_grasp_planner.py ...，
#   以及 tests/test_npz_grasp_planner.py），也會被 Isaac Sim 腳本
#   （fr3_npz_grasp_test.py、fr3_npz_contact_pick.py）用 exec 載入，兩邊算出來的結果一樣。
#
# 座標約定：
#   - 規劃用的點雲 P 一律是「世界方向、相對物體原點」(m)，z 朝上（桌面在下）。
#   - 接近方向 a = 夾爪往物體前進的方向（TCP 的 z 軸）；a=(0,0,-1) 是由上往下。
#   - 三指閉合平面用 (e1, e2) 表示，e1 x e2 = -a。由上往下時 (e1, e2) 剛好是世界 (x, y)，
#     跟 fr3_grasp_points_test.py 的 2D 計算（_rot90 = 逆時針轉 90 度）完全一致，
#     fr3_contact_point_pick.py 實際量到的指墊側向位置可以直接沿用。
#
# 夾取模型（跟 fr3_grasp_points_test.py 相同的「指墊最先碰到的點」，推廣到任意接近方向）：
#   - 取「接觸平面」（沿 a 離物體最前緣 depth 處、厚度 ±SLICE_HALF_THICKNESS）的點當輪廓
#   - 指型：A/B 爪的 scissor 關節 (A_1_Joint / B_1_Joint) 可以連續轉，閉合方向與指墊側向位置
#     查 SPREAD_TABLE（在 Isaac 實測校正）。三種規劃指型：
#       symmetric = A_1 -30 / B_1 +30（三指間隔 120 度）、parallel = A_1 -90 / B_1 +90（A/B 併排對 C）、
#       spread    = A、B 各自任意角度（區域方法會讓 A、B 各自轉到對準自己的區域，見 _spread_targets）
#   - 每一指只看指墊寬度內的點，沿閉合方向最先碰到的那一小片 = 接觸片 (patch)
#
# 評分（加權和，見 WEIGHTS）：
#   + 接觸片的 contact score（模型預測，平滑過）平均值與最小值
#   + 接觸片落在 npz 候選區域 (region) 的區域數：區域只是候選，由規劃挑選、分配給手指
#   - 接觸片在邊/角上（法向量不一致，指墊容易滑）
#   - 閉合方向偏離接觸面法向量（摩擦錐用掉多少）
#   - 三指接觸中心跟物體重心的水平偏差（抬起時物體會轉）
#   - 手腕滾轉、接近方向傾斜、從手臂對面接近
# 硬性限制：不能由下往上接近、手指/手掌不能撞桌、指墊行程夠、兩指對一指寬度上限、
#   每一指都在摩擦錐內、接觸點不能太貼桌面、物體不能頂到手掌、（spread）三指推的方向要能互相抵銷、
#   （symmetric / spread）三個推力的作用線要差不多交在一點（力偶臂，見 TORQUE_MAX_ARM）。
#
# 方法 (mode，舊名稱仍可用，見 MODE_ALIASES)：
#   npz_region     區域優先（舊 region）     npz_region_raw  照區域夾取（舊 direct）
#   npz_score      分數優先（舊 npz）        no_npz          不看 npz，只看幾何（舊 geometry）
#   （fr3_npz_contact_pick.py 另有 mesh_topdown = 舊 contact_point，不用 npz、用 mesh 由上往下夾）
#
# 已知限制：手掌用圓盤近似；不檢查桌面以外的障礙物（旁邊的物體），也不檢查手臂 IK
#   可不可達——那部分由 fr3_npz_contact_pick.py 處理（Lula IK、手臂碰撞球 vs 旁邊物體、RMPflow）。
#   沒有做真正的力封閉 (force-closure) 最佳化，摩擦錐 + 重心偏差是近似。
#
# 離線用法：
#   python python/point_cloud/npz_grasp_planner.py contact_regions/cubemedium_contact_regions.npz \
#       --box 0.08 0.08 0.08 --base -0.566 -0.073 -0.195 --plot /tmp/plan.png
# ============================================================

import os

import numpy as np

FINGERS = ("C", "A", "B")

# ---- 點雲處理 ----
SCORE_SIGMA = 0.005               # contact score 平滑的高斯 sigma (m)：單點分數有雜訊，指墊是一片
SCORE_RADIUS = 0.012              # 平滑時只看這個半徑內的點 (m)
REGION_MIN_FRACTION = 0.3         # 接觸片裡至少這個比例的點屬於某個 region，才算「這一指落在該區域」
FACING_COS = 0.5                  # 接觸片裡法向量跟「指墊推的方向」夾角 < 60 度的點，才算指墊真的壓到的面
                                  #   （指墊壓在側面靠邊的地方時，接觸片會混進另一個面的點，
                                  #    不濾掉的話平均法向量變成 45 度，會被誤判成斜推 / 在邊上）

# ---- 接觸平面 / 指墊 ----
SLICE_HALF_THICKNESS = 0.006      # 接觸平面上下各取多厚的點當輪廓 (m)，同 fr3_grasp_points_test.py
PAD_HALF_WIDTH = 0.006            # 指墊中線左右各看多寬 (m)，同 GPT_PAD_HALF_WIDTH
CLEARANCE_GRID = 0.0015           # 算物體外緣時，投影後的點雲按這個格子去重 (m)（只為了快，外緣最多差這麼多）
PATCH_TOL = 0.0015                # 沿閉合方向離「最先碰到的點」這麼近的點都算接觸片 (m)
DEPTHS = (0.008, 0.014, 0.020, 0.028, 0.036, 0.044)   # 接觸平面離物體最前緣的深度候選 (m)

# ---- 搜尋範圍 ----
TILTS_DEG = (0.0, 30.0, 45.0, 60.0, 90.0)   # 接近方向跟「正下方」的夾角；90 = 水平側向夾取
AZIMUTH_STEP_DEG = 30.0           # 傾斜接近時，水平方位每隔幾度取一個（另外會加上對準物體側面的方位）
ROLL_STEP_DEG = 10.0              # 手腕滾轉（C 指方位）每隔幾度取一個
SYM_CENTER_RING = 0.006           # 三指對稱：夾爪中心除了輪廓中心，再試周圍一圈這麼遠的 6 個點 (m)
PAR_LATERAL_OFFSETS = (-0.010, -0.005, 0.0, 0.005, 0.010)   # 兩指對一指：沿側向平移的候選 (m)
REGION_TARGETED = True            # "region" / "direct"：另外做三區域定向搜尋（接觸平面通過三個區域、三指各對準一個區域，
                                  #   A/B 用 spread 各自轉到對準的角度，見 _spread_targets），一般格點很少剛好讓三指各落在一個區域
REGION_SAMPLE_POINTS = 6          # 定向搜尋每個區域取幾個點（決定接觸平面；組合數 = 這個數的三次方）
REGION_FIT_MAX_POINTS = 16        # 定向搜尋：A/B 對準區域時，每個區域在接觸平面上最多看幾個點（太多就等距抽；
                                  #   48 跟 16 結果差不多，慢一倍）
REGION_C_ANCHORS = 6              # 定向搜尋：C 的指墊中線要通過 C 那個區域裡的點，最多試幾個（含目標點本身）
MAX_APPROACH_UP = 0.05            # 接近方向 a 的 z 分量上限（> 0 = 由下往上，不允許）
FACE_CLUSTER_COS = 0.95           # 點雲法向量分群的門檻（找物體的平面，接近方向對準側面）
FACE_MIN_FRACTION = 0.05          # 一群法向量至少佔這個比例的點才算一個面

# ---- 物理 / 安全 ----
FRICTION = 0.5                    # 摩擦係數；Isaac Sim 腳本會改用物體實際綁的物理材質
FRICTION_SAFETY = 0.8             # 規劃時摩擦係數先打這個折扣（PhysX 接觸會抖、指墊是剛體，不要用滿摩擦錐）
FRICTION_MARGIN_DEG = 3.0         # 閉合方向至少要在摩擦錐內這麼多度
# 桌面限制：所有物體同一組。原本 16 / 8 / 4 mm，矮物體另用放寬值；平放的香蕉只有 3.6 cm 高，能夾的高度只剩
# 桌面上 18~22 mm 一條，照原本的值所有姿態都被 finger_table 擋掉。現在統一用放寬值（Isaac 實測香蕉、棒球都夾得起來）
MIN_CONTACT_HEIGHT = 0.012        # 接觸點至少要在桌面上方這麼高 (m)
TABLE_CLEARANCE = 0.004           # 手指、手掌最低點至少離桌面多高 (m)
FINGER_DROP_MARGIN = 0.002        # 合爪時指尖還會再往下掉一點 (m)
MAX_COM_Z_OFF = 0.06             # 三指接觸點的平均高度離重心高度最多多少 (m)：高的物體（cookie_box 22.6 cm）夾在頂端
                                  #   一抬就繞著指尖轉、倒下；逼它夾低一點（從頂端夾不到就改從側面）
PALM_CLEARANCE = 0.010            # 物體最前緣到手掌至少留多少 (m)，同 PALM_CLEARANCE
MAX_PARALLEL_WIDTH = None         # 兩指對一指的夾取寬度上限 (m)；None = 不設上限，只受全開行程限制（stroke：指墊要在物體外緣外 OPEN_MARGIN）
OPEN_MARGIN = 0.005               # 張開時指墊至少要在物體外緣外面這麼多 (m)
SQUEEZE_MAX_UP_DEG = 15.0         # 接觸面朝上最多幾度（指尖往下壓）：球這種上下都在變窄的物體，接觸點在最寬處以上時
                                  #   夾越緊越把物體往下擠；Isaac 實測棒球夾在赤道，加壓時指尖被反推、接觸點滑到赤道上方
                                  #   1~2 cm，一抬就從三指中間掉下去。評分另外有 "cradle"：接觸面朝下（從下面托住）加分
SQUEEZE_ALL_UP_DEG = 10.0         # 三指的接觸面都朝上超過這麼多度也不行（沒有一指從下面托住，整個往下擠出去）：
                                  #   棒球三指各朝上 12~15 度的 spread 三區夾法 Isaac 0/3，指尖都沒夾到；
                                  #   成功的夾法至少有一指朝上 < 10 度或朝下

# ---- 夾爪幾何（預設值是在 0918demo.usd 裡量的；Isaac Sim 腳本執行時會換成當下實測值）----
DEFAULT_GRIPPER = {
    "lateral": {"C": -0.0009, "A": -0.0171, "B": 0.0189},   # 兩指對一指時指墊中線的側向位置 (m)
    "symmetric_deg": {"C": 0.0, "A": 120.0, "B": -120.0},   # 三指對稱時各指相對 C 的方位
    "open_radius": 0.060,         # 全開時指墊離夾爪中心軸多遠 (m)（三指取最小）
    "min_radius": 0.008,          # 全閉時指墊離中心軸多近 (m)：比這更細的地方夾不到
    "pad_depth": 0.0,             # 指墊接觸點在 TCP 前方多遠 (m)（沿接近方向；TCP 就定在指墊接觸點，
                                  #   預先合爪後量到 A/B 張開約 -5 mm、其他約 +3 mm，見 fr3_setup.py 的 TCP_OFFSET_FROM_HAND）
    "tip_extra": 0.006,           # 指尖最前緣比指墊接觸點再往前多少 (m)
    "contact_back": 0.0,          # 接觸點從指尖往指根移多少 (m)：> 0 = 手再往前伸這麼多、用手指比較中間的地方夾
                                  #   （規劃時 pad_depth 減掉、tip_extra 加上這個值；手掌、桌面、手指捲入檢查都跟著算）
    "palm_offset": 0.075,         # 手掌最前緣在 TCP 後方多遠 (m)
    "palm_radius": 0.055,         # 手掌（三爪底座）半徑 (m)
}

# ---- A/B 爪橫向張開（scissor 關節 A_1_Joint / B_1_Joint，-90 ~ +90 度連續可動）----
# 不只「三指對稱」(A_1 = -30) 跟「兩指對一指」(A_1 = -90) 兩種：A、B 各自轉到任何角度，閉合方向跟著轉。
# 每一列 = (關節角 度, 該指閉合方向相對 C 指閉合方向 度, 指墊線離夾爪中心軸的側向距離 m, 全開時指墊離中心軸 m)，
#   側向距離沿「該指閉合方向逆時針轉 90 度」量。ycb_table_demo.usd 夾爪全開實測（每 10 度一筆，中間線性內插）；
#   閉合方向剛好 = 90 - A_1 / -90 - B_1。C 指不會轉：側向 -0.9 mm、全開 62.2 mm。
SPREAD_TABLE = {
    "A": ((-90, 180.0, 0.0171, 0.0612), (-80, 170.0, 0.0167, 0.0663), (-70, 160.0, 0.0155, 0.0713),
          (-60, 150.0, 0.0134, 0.0760), (-50, 140.0, 0.0105, 0.0803), (-40, 130.0, 0.0069, 0.0840),
          (-30, 120.0, 0.0028, 0.0870), (-20, 110.0, -0.0019, 0.0893), (-10, 100.0, -0.0068, 0.0907),
          (0, 90.0, -0.0119, 0.0912), (10, 80.0, -0.0171, 0.0908), (20, 70.0, -0.0220, 0.0896),
          (30, 60.0, -0.0267, 0.0875), (40, 50.0, -0.0310, 0.0846), (50, 40.0, -0.0347, 0.0810),
          (60, 30.0, -0.0377, 0.0769), (70, 20.0, -0.0400, 0.0722), (80, 10.0, -0.0414, 0.0673),
          (90, 0.0, -0.0419, 0.0622)),
    "B": ((90, -180.0, -0.0189, 0.0612), (80, -170.0, -0.0185, 0.0663), (70, -160.0, -0.0173, 0.0713),
          (60, -150.0, -0.0152, 0.0760), (50, -140.0, -0.0123, 0.0803), (40, -130.0, -0.0087, 0.0840),
          (30, -120.0, -0.0046, 0.0870), (20, -110.0, 0.0001, 0.0893), (10, -100.0, 0.0050, 0.0907),
          (0, -90.0, 0.0101, 0.0912), (-10, -80.0, 0.0153, 0.0908), (-20, -70.0, 0.0202, 0.0896),
          (-30, -60.0, 0.0249, 0.0875), (-40, -50.0, 0.0292, 0.0846), (-50, -40.0, 0.0329, 0.0810),
          (-60, -30.0, 0.0359, 0.0768), (-70, -20.0, 0.0382, 0.0722), (-80, -10.0, 0.0396, 0.0673),
          (-90, 0.0, 0.0401, 0.0622)),
}
SPREAD_C = (0.0, -0.0009, 0.0622)       # C 指：(閉合方向 0 度, 側向 m, 全開 m)
SPREAD_RANGE_A = (-90.0, -10.0)         # 規劃用的 A_1 範圍（再往 0 度張，三指閉合方向就不夠對向、推不住物體）
SPREAD_RANGE_B = (10.0, 90.0)           # 規劃用的 B_1 範圍（跟 A 鏡像）
SPREAD_STEP_DEG = 2.5                   # 定向搜尋時 A_1 / B_1 每隔幾度試一次
SPREAD_THETA_STEP_DEG = 5.0             # 定向搜尋時 C 的閉合方向每隔幾度試一次
SPREAD_FIT_TOL = 0.003                  # 定向搜尋：指墊中線離目標點 / 區域裡的點最多差多少 (m)（指墊半寬 6 mm 內都碰得到）
SPREAD_TARGET_KEEP = 2                  # 定向搜尋：每組「三點 x 手指分配」裡，每一格 (A_1, B_1) 張開角度留幾個摩擦最好的姿態去完整評估
SPREAD_BIN_DEG = 20.0                   # 定向搜尋：A_1 / B_1 每這麼多度分一格，每格各留最好的（不然全部被同一種張開方式佔走，
                                        #   例如 A/B 併排 -90 / +90、對稱 -30 / +30 都要留得下來）
GENERIC_SPREAD_DEG = (-60.0,)           # 一般格點搜尋另外試的 A/B 對稱張開角度（A_1；B_1 = 鏡像）；
                                        #   三指對稱 (-30) / 兩指對一指 (-90) 本來就有，加越多越慢
BALANCE_MIN_WEIGHT = 0.2                # 三指閉合方向要能互相抵銷：C 出 1 份力時，A/B 要用 >= 這麼多份力就平衡
TORQUE_MAX_ARM = 0.004                  # 三指推力的力偶臂上限 (m)：三個推力的「力」抵銷了，作用線卻沒有交在同一點時，
                                        #   剩下一個繞接近方向的力偶（= 力偶臂 x 推力總和），物體會在指間轉掉。
                                        #   Isaac 實測：A/B 不對稱張開（棒球 A_1 -10 / B_1 +70、芥末瓶 -80 / +90）力偶臂 7~9 mm，
                                        #   每次都在手裡轉 35~145 度、滑掉或被推倒；成功的對稱 / 張開 / 兩指對一指都 <= 2.5 mm

# ---- 手指捲進去的路徑（curl 檢查，見 finger_curl()）----
# 指墊平移的模型只看「指墊最先碰到的點」，但實際手指是 link_2（根部）+ link_3（指尖）繞關節轉進去：
#   物體上半部比接觸平面寬（球、電鑽本體）時，link_2 末端會先撞到上半部、指尖碰不到，夾爪的力往下壓，
#   一抬起來物體就從手指中間擠出去。這裡用 Isaac 量的整根手指形狀（finger_curl_model.npz，
#   measure_finger_model.py 產生），模擬「下降 -> 預先合爪 -> 夾合」的路徑，看每一指最先碰到物體的是哪一節、
#   指尖碰到的位置離規劃的接觸點多遠。
CURL_CHECK = True                       # False = 不做（規劃器回到只看指墊的模型）
CURL_MODEL_FILE = "finger_curl_model.npz"   # 跟這個檔案放在同一個資料夾
CURL_PRESHAPE_MARGIN = 0.010            # 預先合爪停在物體外緣外面多遠 (m)，同 CP_PRESHAPE_MARGIN
CURL_PRESHAPE_MAX = 90.0                # 預先合爪最多合到幾 %，同 CP_PRESHAPE_MAX_PERCENT
CURL_SPEED = (0.7, 1.5)                 # 夾合時 link_2 / link_3 關節的速度比，同 PROXIMAL / DISTAL_SPEED_SCALE
CURL_STEP = 2.0                         # 模擬每步推進多少（% x 速度比）
CURL_HIT_MARGIN = 0.001                 # 物體點進到連桿凸包裡這麼深 (m) 才算碰到（點雲有雜訊）
CURL_CONTACT_TOL = 0.015                # 指尖實際碰到的位置離規劃的接觸點最多這麼遠 (m)
TOPK_MAX_PER_APPROACH = 3               # 前 top_k 個裡，同一個接近方向（差 TOPK_APPROACH_DEG 以內）最多幾個
TOPK_APPROACH_DEG = 20.0
TOPK_BACKUP = 2                         # 區域方法：前 top_k 個至少留幾個給區域數比較少的備案（有的話）。
                                        #   手臂可達性 / 重物規則是在規劃器外面檢查的，前 top_k 個全是同一類
                                        #   （同一個方向、或全是三區）又全部到不了時，後面能用的夾法就沒機會
CURL_MAX_CHECKS = 400                   # 挑候選時最多模擬幾個（太多都不行就停，用已經挑到的）

# ---- 評分權重 ----
#   "npz"      ：用模型的 contact score / region（要測的方法）
#   "geometry" ：完全不看模型輸出，只看幾何與安全（對照組，用來比較模型有沒有幫助）
# 方法名稱（舊名稱 region / direct / npz / geometry 仍然可以用，見 MODE_ALIASES）
WEIGHTS = {
    "npz_score": {"score": 1.0, "min_score": 0.5, "region": 0.3, "edge": 1.5, "friction": 0.3,
            "com": 0.5, "orient": 0.2, "tilt": 0.2, "side": 0.3, "cradle": 1.0},
    "no_npz": {"score": 0.0, "min_score": 0.0, "region": 0.0, "edge": 1.5, "friction": 0.3,
                 "com": 0.5, "orient": 0.2, "tilt": 0.2, "side": 0.3, "cradle": 1.0},
    # "npz_region"：以 npz 的候選區域 (region) 為準——候選依「手指落在幾個不同區域」排序
    #   （3 個 > 2 個 > 1 個；一個都沒有的不要），同樣區域數裡再比分數與安全性
    "npz_region": {"score": 0.5, "min_score": 0.0, "region": 1.0, "edge": 0.5, "friction": 0.3,
               "com": 0.3, "orient": 0.2, "tilt": 0.2, "side": 0.3, "cradle": 1.0},
    # "npz_region_raw"：直接用 npz 的接觸點（區域）夾——跟 "npz_region" 一樣讓手指盡量落在不同區域，但只擋
    #   DIRECT_REQUIRED_CHECKS 這幾條（碰不到 / 行程不夠 / 手掌撞桌 / 三指推不住）；會滑、會碰桌、太寬、太低都照夾，
    #   只在候選的 violations 記下「預期會出什麼問題」，用來看照 npz 夾起來的實際狀況
    "npz_region_raw": {"score": 0.5, "min_score": 0.0, "region": 1.0, "edge": 0.3, "friction": 0.2,
               "com": 0.3, "orient": 0.2, "tilt": 0.2, "side": 0.1, "cradle": 0.5},
}
DIRECT_REQUIRED_CHECKS = ("found", "stroke", "palm_table", "balance")
REGION_MODES = ("npz_region", "npz_region_raw")      # 依「手指落在幾個不同區域」排序的模式
MODE_ALIASES = {"region": "npz_region", "direct": "npz_region_raw", "npz": "npz_score", "geometry": "no_npz"}
MODE_LABELS = {
    "npz_region": "區域優先：手指落在 npz 候選區域，安全條件全部檢查",
    "npz_region_raw": "照區域夾取：手指落在 npz 候選區域，只擋碰不到 / 行程不夠 / 手掌撞桌",
    "npz_score": "分數優先：照模型的接觸分數挑，區域只當加分",
    "no_npz": "不看 npz：只看幾何與安全（對照組）",
}


def canonical_mode(mode):
    """舊方法名稱 -> 新名稱（region -> npz_region ...）；不認得的原樣回傳"""
    return MODE_ALIASES.get(mode, mode) if isinstance(mode, str) else mode

# 硬性限制的名稱（區域可行性報告用）
CHECK_NAMES = {
    "found": "指墊碰不到物體（閉合線上沒有輪廓）",
    "stroke": "指墊行程不夠（物體太細，或太寬張開時就壓到）",
    "width": "兩指對一指的寬度超過上限",
    "friction": "閉合方向超出摩擦錐（斜推會滑掉）",
    "height": "接觸點太貼桌面（指尖碰不到這麼低）",
    "finger_table": "手指會撞桌",
    "palm_table": "手掌會撞桌",
    "balance": "三指閉合方向不夠對向（推不住物體）",
    "torque": "三指推力的作用線沒有交在一點（力偶臂太大，夾緊時物體會在指間轉掉）",
    "com_z": "夾的高度離重心太遠（高的物體夾在頂端，一抬就繞著手指轉倒）",
    "squeeze": "接觸點在物體最寬處上方（指尖往下壓，夾緊時物體會被往下擠出去）",
    "com": "三指中心離重心太遠（重物抬起時會在指間轉、滑掉；max_com_off 有給才檢查）",
    "curl": "手指下降 / 捲進去時先撞到物體別處（根部指節先碰到，或指尖碰不到規劃的接觸點）",
}


# ------------------------------------------------------------
# 1. 讀檔、對齊物體尺寸
# ------------------------------------------------------------
def load_contact_npz(path):
    """讀模型輸出的接觸區域 npz，回傳 dict：
         points (n,3)、normals (n,3, 單位向量、朝外)、scores (n,) 0~1、
         region_ids (n,) int（-1 = 不屬於任何候選區域；region_valid_mask 為 False 的區域也當 -1）、
         num_regions、threshold、source"""
    d = np.load(path, allow_pickle=False)
    pts = np.asarray(d["points"], dtype=float)
    if "normals" not in d.files:
        raise ValueError(f"{path} 沒有 normals 欄位（目前的規劃需要點雲法向量）")
    nrm = np.asarray(d["normals"], dtype=float)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    scores = np.clip(np.asarray(d["contact_scores"], dtype=float), 0.0, 1.0)
    if "region_ids_per_point" in d.files:
        rid = np.asarray(d["region_ids_per_point"], dtype=int).copy()
    else:
        rid = np.full(len(pts), -1, dtype=int)
    num = int(rid.max()) + 1 if rid.size and rid.max() >= 0 else 0
    if "region_valid_mask" in d.files:
        valid = np.asarray(d["region_valid_mask"], dtype=bool)
        for r in range(min(num, len(valid))):
            if not valid[r]:
                rid[rid == r] = -1
    thr = float(d["applied_threshold"]) if "applied_threshold" in d.files else None
    return dict(points=pts, normals=nrm, scores=scores, region_ids=rid, num_regions=num,
                threshold=thr, source=str(path))


def fit_to_box(cloud, box_min, box_max):
    """npz 點雲（物體自身座標、軸對齊）的包圍盒各軸分別縮放到 [box_min, box_max]。
    尺寸以場景為準（目前場景的 Cube 跟模擬資料一樣是 8 cm 正方體，比例 1:1；
    換成別的尺寸的物體時才會真的縮放），分數 / 區域照 npz。法向量用縮放的反矩陣轉換（非等比縮放時才會垂直於新表面）。"""
    P = cloud["points"]
    lo, hi = P.min(axis=0), P.max(axis=0)
    box_min, box_max = np.asarray(box_min, dtype=float), np.asarray(box_max, dtype=float)
    scale = (box_max - box_min) / np.maximum(hi - lo, 1e-9)
    out = dict(cloud)
    out["points"] = (P - (lo + hi) / 2.0) * scale + (box_min + box_max) / 2.0
    n = cloud["normals"] / scale
    out["normals"] = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    out["fit_scale"] = scale
    return out


# ------------------------------------------------------------
# 2. 小工具
# ------------------------------------------------------------
def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _rot90(v):
    """平面向量逆時針轉 90 度（e1 -> e2）；可以吃 (..., 2) 的陣列"""
    v = np.asarray(v, dtype=float)
    return np.stack([-v[..., 1], v[..., 0]], axis=-1)


def plane_basis(a):
    """接近方向 a 的閉合平面基底 (e1, e2)，e1 x e2 = -a。由上往下時 = 世界 (x, y)；
    其他方向 e1 取水平（跟 a、z 都垂直），讓同一個滾轉角在不同接近方向下意思相近。"""
    a = _unit(a)
    if abs(a[2]) > 0.999:
        e1 = np.array([1.0, 0.0, 0.0]) if a[2] < 0 else np.array([-1.0, 0.0, 0.0])
        e1 = _unit(e1 - a * np.dot(e1, a))
    else:
        e1 = _unit(np.cross(a, [0.0, 0.0, 1.0]))
    e2 = np.cross(-a, e1)
    return e1, e2


def _min_rotation(a_from, a_to):
    """把 a_from 轉到 a_to 的最小旋轉矩陣（Rodrigues）"""
    a_from, a_to = _unit(a_from), _unit(a_to)
    v = np.cross(a_from, a_to)
    c = float(np.dot(a_from, a_to))
    if np.linalg.norm(v) < 1e-9:
        if c > 0:
            return np.eye(3)
        axis = _unit(np.cross(a_from, [1.0, 0.0, 0.0] if abs(a_from[0]) < 0.9 else [0.0, 1.0, 0.0]))
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * (1.0 / (1.0 + c))


def smooth_scores(P, S, sigma=None, radius=None):
    """每一點的分數換成鄰近點的高斯加權平均（分塊算，點很多時不會吃光記憶體）"""
    sigma = SCORE_SIGMA if sigma is None else sigma
    radius = SCORE_RADIUS if radius is None else radius
    n = len(P)
    out = np.empty(n)
    chunk = max(16, int(2.0e6 // max(n, 1)))
    r2 = radius * radius
    for i in range(0, n, chunk):
        d2 = ((P[i:i + chunk, None, :] - P[None, :, :]) ** 2).sum(-1)
        w = np.exp(-d2 / (2.0 * sigma * sigma)) * (d2 <= r2)
        out[i:i + chunk] = (w @ S) / np.maximum(w.sum(axis=1), 1e-12)
    return out


def face_directions(N, cos_thr=None, min_fraction=None):
    """把點雲法向量分群，回傳各個「平面」的平均朝外法向量（點數多的在前）。
    用來讓接近方向對準物體側面（正方體、盒子），不用靠方位角格點剛好對到。"""
    cos_thr = FACE_CLUSTER_COS if cos_thr is None else cos_thr
    min_fraction = FACE_MIN_FRACTION if min_fraction is None else min_fraction
    remaining = np.ones(len(N), dtype=bool)
    faces = []
    while remaining.sum() >= max(3, min_fraction * len(N)):
        idx = np.where(remaining)[0]
        # 用目前剩下的點裡「跟最多點同向」的那個當種子
        sample = idx[np.linspace(0, len(idx) - 1, min(len(idx), 256)).astype(int)]
        votes = ((N[sample] @ N[idx].T) >= cos_thr).sum(axis=1)
        seed = N[sample[int(np.argmax(votes))]]
        members = idx[(N[idx] @ seed) >= cos_thr]
        if len(members) < min_fraction * len(N):
            break
        faces.append((_unit(N[members].mean(axis=0)), len(members)))
        remaining[members] = False
    return [f for f, _ in sorted(faces, key=lambda t: -t[1])]


def approach_directions(N=None, tilts_deg=None, azimuth_step_deg=None):
    """接近方向候選（單位向量，指向物體）：正上方往下 + 各傾斜角 x 方位角；
    有法向量時，另外加上「對準每個側面」的方位。不會有由下往上的方向。
    （參數預設在呼叫時才讀模組常數，Isaac Sim 裡改 _npz["TILTS_DEG"] 之類的就會生效）"""
    tilts_deg = TILTS_DEG if tilts_deg is None else tilts_deg
    azimuth_step_deg = AZIMUTH_STEP_DEG if azimuth_step_deg is None else azimuth_step_deg
    azis = list(np.deg2rad(np.arange(0.0, 360.0, azimuth_step_deg)))
    if N is not None:
        for f in face_directions(N):
            if abs(f[2]) < 0.9:                       # 側面：接近方向 = 法向量反方向的水平方位
                azis.append(float(np.arctan2(-f[1], -f[0])))
    dirs = []
    for t in tilts_deg:
        t = np.deg2rad(t)
        if t < 1e-6:
            dirs.append(np.array([0.0, 0.0, -1.0]))
            continue
        for az in azis:
            dirs.append(np.array([np.sin(t) * np.cos(az), np.sin(t) * np.sin(az), -np.cos(t)]))
    out = []
    for d in dirs:
        d = _unit(d)
        if d[2] > MAX_APPROACH_UP:
            continue
        if all(np.dot(d, o) < np.cos(np.deg2rad(3.0)) for o in out):
            out.append(d)
    return out


# ------------------------------------------------------------
# 3. 規劃
# ------------------------------------------------------------
def prepare_cloud(cloud, com=None):
    """規劃前的預先計算（平滑分數、region one-hot、重心、尺寸）。
    cloud 的 points/normals 必須已經是「世界方向、相對物體原點」。"""
    P = np.asarray(cloud["points"], dtype=float)
    N = np.asarray(cloud["normals"], dtype=float)
    S = np.asarray(cloud["scores"], dtype=float)
    rid = np.asarray(cloud.get("region_ids", np.full(len(P), -1)), dtype=int)
    nreg = max(int(rid.max()) + 1 if rid.size else 0, 1)
    onehot = np.zeros((len(P), nreg))
    m = rid >= 0
    onehot[np.where(m)[0], rid[m]] = 1.0
    return dict(P=P, N=N, S=S, Ss=smooth_scores(P, S), region_ids=rid, onehot=onehot,
                com=P.mean(axis=0) if com is None else np.asarray(com, dtype=float),
                size=float(np.max(np.ptp(P, axis=0))))


def spread_lookup(finger, joint_deg, gripper=None):
    """A / B 爪在 scissor 關節角 joint_deg（度，可以是陣列）時的
    (閉合方向相對 C 的角度 rad, 側向距離 m, 全開半徑 m)，照 SPREAD_TABLE 線性內插"""
    table = np.array(((gripper or {}).get("spread_table") or SPREAD_TABLE)[finger], dtype=float)
    table = table[np.argsort(table[:, 0])]
    x = np.asarray(joint_deg, dtype=float)
    return (np.deg2rad(np.interp(x, table[:, 0], table[:, 1])), np.interp(x, table[:, 0], table[:, 2]),
            np.interp(x, table[:, 0], table[:, 3]))


def _spread_layout(thetas, spread, gripper):
    """A/B 張開角度任意（spread = (A_1 度 (R,), B_1 度 (R,))）：D、NL 是每一指自己的閉合方向 / 側向軸"""
    R = len(thetas)
    pa = np.broadcast_to(np.asarray(spread[0], dtype=float), (R,))
    pb = np.broadcast_to(np.asarray(spread[1], dtype=float), (R,))
    bA, lA, oA = spread_lookup("A", pa, gripper)
    bB, lB, oB = spread_lookup("B", pb, gripper)
    c_beta, c_lat, c_open = (gripper or {}).get("spread_c") or SPREAD_C
    beta = np.stack([np.full(R, np.deg2rad(c_beta)), bA, bB], axis=1)      # FINGERS = C, A, B
    ang = np.asarray(thetas, dtype=float)[:, None] + beta
    D = np.stack([np.cos(ang), np.sin(ang)], axis=-1)
    lat = np.stack([np.full(R, c_lat), lA, lB], axis=1)
    open_r = np.stack([np.full(R, c_open), oA, oB], axis=1)
    return D, _rot90(D), lat, open_r


def _finger_layout(mode, thetas, gripper, spread=None):
    """回傳閉合方向 D (R,3指,2)、側向軸 NL (R,3,2)、側向位置 lat (R,3)、全開半徑 open_r (R,3)；
    thetas 是 C 指的方位（對稱）或 C 的閉合方向（兩指對一指、任意張開），單位 rad"""
    R = len(thetas)
    if mode == "spread":
        return _spread_layout(thetas, spread, gripper)
    open_r = np.full((R, 3), float(gripper["open_radius"]))
    if mode == "symmetric":
        off = np.deg2rad([gripper["symmetric_deg"][f] for f in FINGERS])
        ang = thetas[:, None] + off[None, :]
        E = np.stack([np.cos(ang), np.sin(ang)], axis=-1)       # 手指所在方位
        return -E, _rot90(E), np.zeros((R, 3)), open_r
    U = np.stack([np.cos(thetas), np.sin(thetas)], axis=-1)      # C 的閉合方向
    D = np.stack([U, -U, -U], axis=1)
    NL = np.repeat(_rot90(U)[:, None, :], 3, axis=1)
    lat = np.repeat(np.array([[gripper["lateral"][f] for f in FINGERS]]), R, axis=0)
    return D, NL, lat, open_r


def _balanced(D, min_weight=None):
    """三指閉合方向能不能互相抵銷：C 出 1 份力，解 wA*D_A + wB*D_B = -D_C，wA、wB 都要 >= min_weight。
    D (R,3,2)。A、B 同方向（兩指對一指）時只要跟 C 相反就算平衡"""
    min_weight = BALANCE_MIN_WEIGHT if min_weight is None else min_weight
    dc, da, db = D[:, 0], D[:, 1], D[:, 2]
    det = da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]
    rhs = -dc
    safe = np.where(np.abs(det) < 1e-6, 1.0, det)
    wa = (rhs[:, 0] * db[:, 1] - rhs[:, 1] * db[:, 0]) / safe
    wb = (da[:, 0] * rhs[:, 1] - da[:, 1] * rhs[:, 0]) / safe
    general = (wa >= min_weight) & (wb >= min_weight)
    collinear = ((da * dc).sum(axis=1) < -0.98) & ((db * dc).sum(axis=1) < -0.98)
    return np.where(np.abs(det) < 1e-6, collinear, general | collinear)


def _torque_arm(D, C2):
    """三指推力在力平衡時剩下的力偶臂 (m)：D (R,3,2) 閉合方向、C2 (R,3,2) 接觸點（平面座標）。
    三個平面向量的力平衡 sum(w_i D_i) = 0 只有一個解（差一個倍數）：w = (D_x 那一列) x (D_y 那一列)；
    力抵銷以後的力偶 sum(w_i (C_i x D_i)) 跟參考點無關，除以推力總和 sum|w_i| = 力偶臂。
    兩指對一指（A/B 同方向、跟 C 相反）時力平衡的解有兩個自由度，總找得到力偶也是 0 的分配 -> 回傳 0"""
    w = np.cross(D[:, :, 0], D[:, :, 1])
    w = w * np.where(w.sum(axis=1) < 0, -1.0, 1.0)[:, None]
    tq = C2[:, :, 0] * D[:, :, 1] - C2[:, :, 1] * D[:, :, 0]
    total = np.abs(w).sum(axis=1)
    return np.where(total > 1e-6, np.abs((w * tq).sum(axis=1)) / np.maximum(total, 1e-12), 0.0)


def _first_touch_batch(Q, ref, D, NL, lat, half_width=None, tol=None):
    """「指墊最先碰到的點」的向量化版本（一次算所有滾轉角 x 三指）。
    Q (m,2) 輪廓點；ref (R,2) 參考中心；D/NL (R,F,2)；lat (R,F)。
    回傳 pmin (R,F)：接觸點相對 ref 沿閉合方向的位置（沒有點 = inf），patch (m,R*F) 接觸片遮罩"""
    half_width = PAD_HALF_WIDTH if half_width is None else half_width
    tol = PATCH_TOL if tol is None else tol
    R, F = D.shape[:2]
    Df, Nf = D.reshape(-1, 2), NL.reshape(-1, 2)
    QD = Q @ Df.T - np.einsum("rd,rfd->rf", ref, D).reshape(-1)
    QN = Q @ Nf.T - np.einsum("rd,rfd->rf", ref, NL).reshape(-1)
    mask = np.abs(QN - np.broadcast_to(lat, (R, F)).reshape(-1)) <= half_width
    pmin = np.where(mask, QD, np.inf).min(axis=0)
    patch = mask & (QD <= pmin + tol)
    return pmin.reshape(R, F), patch


def _evaluate(ctx, a, e1, e2, s_c, depth, idx, Q, Qc, mode, offset, thetas, gripper, table_z,
              base_rel, weights, friction, detail=False, required=None, spread=None, max_com_off=None):
    """在一個接觸平面上，對一組滾轉角評分。回傳 dict（陣列長度 = len(thetas)）。
    mode = "symmetric" / "parallel" / "spread"（A/B 張開角度 spread = (A_1 度, B_1 度)，可以每列不同）；
    offset：對稱 / 任意張開 = 夾爪中心相對輪廓中心的平移（(2,) 或每列 (R,2)），兩指對一指 = 側向平移（純量或每列 (R,)）"""
    g = gripper
    R = len(thetas)
    D, NL, lat, open_r = _finger_layout(mode, thetas, g, spread)
    lo, hi = Q.min(axis=0), Q.max(axis=0)
    c0 = (lo + hi) / 2.0
    if mode in ("symmetric", "spread"):
        ref = c0[None, :] + np.broadcast_to(np.asarray(offset, dtype=float), (R, 2))
    else:
        ref = c0[None, :] + np.broadcast_to(np.asarray(offset, dtype=float), (R,))[:, None] * NL[:, 0, :]

    pmin, patch = _first_touch_batch(Q, ref, D, NL, lat)
    pmin_c, _ = _first_touch_batch(Qc, ref, D, NL, lat)
    found = np.isfinite(pmin).all(axis=1) & np.isfinite(pmin_c).all(axis=1)

    # 夾爪中心：對稱 / 任意張開 = 參考中心；兩指對一指 = 沿閉合方向置中（C 跟 A/B 同時碰到，同 plan_contacts）
    if mode in ("symmetric", "spread"):
        center = ref.copy()
    else:
        p_c = np.where(found, pmin[:, 0], 0.0)
        p_ab = np.where(found, -(pmin[:, 1] + pmin[:, 2]) / 2.0, 0.0)
        shift = (p_c + p_ab) / 2.0
        center = ref + shift[:, None] * D[:, 0, :]
    to_center = np.einsum("rd,rfd->rf", center - ref, D)
    radius = -pmin + to_center                   # 接觸點離夾爪中心軸多遠（沿閉合方向）
    radius_c = -pmin_c + to_center               # 物體外緣（預先合爪要停在外面）

    B = np.stack([e1, e2], axis=0)               # 平面 -> 3D
    D3 = D @ B
    NL3 = NL @ B
    center3 = center @ B + a * s_c

    # 接觸片統計（3D 位置、法向量、分數、區域）：只用「面向指墊」的點（見 FACING_COS），
    # 全部都不面向指墊（真的壓在邊 / 角上）才用整片
    W = patch.T.astype(float)                    # (R*F, m)
    Ps, Ns = ctx["P"][idx], ctx["N"][idx]
    facing = ((Ns @ D3.reshape(-1, 3).T) <= -FACING_COS).T      # (R*F, m)
    Wf = W * facing
    cnt = W.sum(axis=1)
    cnt_f = Wf.sum(axis=1)
    Wu = np.where((cnt_f > 0)[:, None], Wf, W)
    safe = np.maximum(Wu.sum(axis=1), 1.0)[:, None]
    contact = (Wu @ Ps) / safe
    nsum = (Wu @ Ns) / safe
    score_f = (Wu @ ctx["Ss"][idx]) / safe[:, 0]
    reg_frac = (Wu @ ctx["onehot"][idx]) / safe
    normal = nsum / np.maximum(np.linalg.norm(nsum, axis=1), 1e-9)[:, None]

    contact = contact.reshape(R, 3, 3)
    normal = normal.reshape(R, 3, 3)
    edge = (1.0 - cnt_f / np.maximum(cnt, 1.0)).reshape(R, 3)  # 接觸片裡不面向指墊的比例（壓在邊上）
    score_f = score_f.reshape(R, 3)
    reg_frac = reg_frac.reshape(R, 3, -1)
    region = np.where(reg_frac.max(axis=2) >= REGION_MIN_FRACTION, reg_frac.argmax(axis=2), -1)

    cone = np.arctan(friction * FRICTION_SAFETY)
    fr_ang = np.arccos(np.clip(np.einsum("rfk,rfk->rf", D3, -normal), -1.0, 1.0))

    # ---- 硬性限制（名稱見 CHECK_NAMES）----
    width = radius[:, 0] + (radius[:, 1] + radius[:, 2]) / 2.0
    start = center3[:, None, :] - D3 * open_r[:, :, None] + NL3 * lat[:, :, None]
    lowest = np.minimum(start[:, :, 2], contact[:, :, 2]) + a[2] * g["tip_extra"]
    palm = center3 - a * (g["pad_depth"] + g["palm_offset"])
    palm_low = palm[:, 2] - g["palm_radius"] * np.sqrt(max(0.0, 1.0 - a[2] ** 2))
    found = found & (cnt.reshape(R, 3) > 0).all(axis=1)
    arm = (_torque_arm(D, np.nan_to_num(contact) @ B.T) if mode in ("symmetric", "spread")
           else np.zeros(R))
    checks = {
        "found": found,
        "stroke": (radius >= g["min_radius"]).all(axis=1) & (radius_c <= open_r - OPEN_MARGIN).all(axis=1),
        "width": (width <= MAX_PARALLEL_WIDTH if mode == "parallel" and MAX_PARALLEL_WIDTH is not None
                  else np.ones(R, dtype=bool)),
        "friction": (fr_ang <= cone - np.deg2rad(FRICTION_MARGIN_DEG)).all(axis=1),
        "height": (contact[:, :, 2] >= table_z + MIN_CONTACT_HEIGHT).all(axis=1),
        "finger_table": (lowest >= table_z + TABLE_CLEARANCE + FINGER_DROP_MARGIN).all(axis=1),
        "palm_table": palm_low >= table_z + TABLE_CLEARANCE,
        "balance": _balanced(D) if mode == "spread" else np.ones(R, dtype=bool),
        "squeeze": ((normal[:, :, 2] <= np.sin(np.deg2rad(SQUEEZE_MAX_UP_DEG))).all(axis=1)
                    & (normal[:, :, 2] <= np.sin(np.deg2rad(SQUEEZE_ALL_UP_DEG))).any(axis=1)),
        "torque": arm <= TORQUE_MAX_ARM,
    }
    com_off = np.linalg.norm(contact.mean(axis=1)[:, :2] - ctx["com"][:2], axis=1) / max(ctx["size"], 1e-6)
    checks["com_z"] = np.nan_to_num(np.abs(contact[:, :, 2].mean(axis=1) - ctx["com"][2]), nan=np.inf) <= MAX_COM_Z_OFF
    checks["com"] = (np.nan_to_num(com_off, nan=np.inf) <= max_com_off if max_com_off is not None
                     else np.ones(R, dtype=bool))
    ok = np.logical_and.reduce([checks[k] for k in (required or checks)])

    # ---- 評分 ----
    w = weights
    nreg = ctx["onehot"].shape[1]
    n_regions = (region[:, :, None] == np.arange(nreg)[None, None, :]).any(axis=1).sum(axis=1).astype(float)
    tilt = float(np.degrees(np.arccos(np.clip(-a[2], -1.0, 1.0))))
    if base_rel is not None and np.linalg.norm(np.asarray(base_rel)[:2]) > 1e-6:
        b = _unit([base_rel[0], base_rel[1], 0.0])
        u_ref = _min_rotation([0.0, 0.0, -1.0], a) @ (-b)     # C 指往外推（從手臂往物體）
        orient = np.arccos(np.clip(D3[:, 0, :] @ u_ref, -1.0, 1.0)) / np.pi
        h = np.array([-a[0], -a[1], 0.0])
        side = 0.0 if np.linalg.norm(h) < 1e-6 else (1.0 - float(_unit(h) @ b)) / 2.0 * np.sin(np.deg2rad(tilt))
    else:
        orient, side = np.zeros(R), 0.0
    terms = {
        "score": score_f.mean(axis=1),
        "min_score": score_f.min(axis=1),
        "region": n_regions / 3.0,
        "edge": -edge.mean(axis=1),
        "friction": -(fr_ang / cone).mean(axis=1),
        "com": -com_off,
        "orient": -orient,
        "tilt": -np.full(R, tilt / 90.0),
        "side": -np.full(R, side),
        "cradle": -normal[:, :, 2].mean(axis=1),     # 接觸面朝下 = 從下面托住（正）；朝上 = 往下壓（負）
    }
    total = sum(w.get(k, 0.0) * v for k, v in terms.items())
    out = dict(ok=ok, total=np.where(ok, total, -np.inf), terms=terms, checks=checks, region=region,
               n_regions=n_regions)
    if detail:
        out.update(center3=center3, contact=contact, normal=normal, D3=D3, NL3=NL3, lat=lat,
                   radius=radius, radius_c=radius_c, open_r=open_r, score_f=score_f, region=region, edge=edge,
                   fr_ang=fr_ang, width=width, tilt=tilt, n_regions=n_regions, torque_arm=arm,
                   contact_back=float(g.get("contact_back", 0.0)),
                   clearance=center3[:, None, :] - D3 * radius_c[:, :, None] + NL3 * lat[:, :, None],
                   violations=[k for k, v in checks.items() if not v[0]])
    return out


def region_triple_targets(ctx, approaches=None, samples=None, seed=0):
    """三個不同區域各取一點 -> 通過這三點的接觸平面（接近方向 = 平面法向量、朝下那一側）。
    每個區域取 samples 個點（離區域中心最近的一點 + 隨機幾點），讓指尖可以在區域範圍內微調位置。
    approaches 給的話只留跟其中某個方向差 10 度以內的平面（重算同一個候選用）。
    回傳 [(a, s_c, T, I)]，T (3,3) = 三個區域各一點，I = 這三點在點雲裡的 index"""
    import itertools
    samples = REGION_SAMPLE_POINTS if samples is None else samples
    P, rid = ctx["P"], ctx["region_ids"]
    regs = [r for r in range(ctx["onehot"].shape[1]) if (rid == r).any()]
    if len(regs) < 3:
        return []
    rng = np.random.default_rng(seed)
    pts = {}
    for r in regs:
        I = np.where(rid == r)[0]
        near = I[int(np.argmin(np.linalg.norm(P[I] - P[I].mean(axis=0), axis=1)))]
        rest = rng.choice(I, size=min(samples - 1, len(I)), replace=False) if samples > 1 else []
        pts[r] = np.array([near] + [i for i in rest if i != near])
    given = None if approaches is None else np.array([_unit(a) for a in approaches])
    out = []
    for tri in itertools.combinations(regs, 3):
        for I in itertools.product(*(pts[r] for r in tri)):
            I = np.array(I)
            T = P[I]
            n = np.cross(T[1] - T[0], T[2] - T[0])
            if np.linalg.norm(n) < 1e-9:
                continue
            a = _unit(n)
            a = a if a[2] <= 0 else -a
            if a[2] > MAX_APPROACH_UP:
                continue
            if given is not None and (given @ a).max() < np.cos(np.deg2rad(10.0)):
                continue
            s_c = float(np.mean(T @ a))
            if any(float(a @ b) > np.cos(np.deg2rad(2.0)) and abs(s_c - sb) < 0.002 for b, sb, *_ in out):
                continue
            out.append((a, s_c, T, I))
    return out


def _spread_targets(T2, N2, g, friction, regions=None):
    """三區域定向搜尋（A/B 張開角度任意）：三指各對準一個區域。
    對每一種手指分配（C 對哪一點、A / B 對另外兩個區域），掃 C 的閉合方向 θ 與 C 的接觸半徑 t
    （C 的指墊中線通過 C 區域裡的某一點，最多試 REGION_C_ANCHORS 個）-> 夾爪中心 c 跟著定下來；A、B 各自挑一個 scissor 角度，
    讓指墊中線通過自己那個區域裡的某一點（差 SPREAD_FIT_TOL 內、那一點在行程內、推的方向在那一點的摩擦錐內）。
    A 或 B 對不到自己的區域時，用另一指的鏡像角度（對稱張開），這樣只落兩區的夾法也會試。
    A_1 -30 / B_1 +30（三指對稱）、-90 / +90（A/B 併排、兩指對一指）都是這裡的特例。
    T2 / N2 (3,2)：三個目標點與朝外法向量（平面座標）；regions = 3 個 (點 (P,2), 法向量 (P,2))：
    每個目標點所在區域、在這個接觸平面上的點（None = 只對準目標點本身）。
    回傳 (θ (K,), 中心 (K,2), A_1 度 (K,), B_1 度 (K,))：每種分配、每一格張開角度（SPREAD_BIN_DEG）
    留 SPREAD_TARGET_KEEP 個「最差那一指的摩擦角最小」的"""
    import itertools
    c_beta, c_lat, c_open = g.get("spread_c") or SPREAD_C
    th = np.deg2rad(np.arange(0.0, 360.0, SPREAD_THETA_STEP_DEG))
    t_grid = np.linspace(g["min_radius"] + 0.002, c_open - OPEN_MARGIN - 0.002, 8)    # C 的接觸半徑
    angA = np.arange(SPREAD_RANGE_A[0], SPREAD_RANGE_A[1] + 1e-6, SPREAD_STEP_DEG)
    angB = np.arange(SPREAD_RANGE_B[0], SPREAD_RANGE_B[1] + 1e-6, SPREAD_STEP_DEG)
    nbin = int(np.ceil((SPREAD_RANGE_A[1] - SPREAD_RANGE_A[0]) / SPREAD_BIN_DEG))
    binA = np.minimum(((angA - SPREAD_RANGE_A[0]) // SPREAD_BIN_DEG).astype(int), nbin - 1)
    binB = np.minimum(((SPREAD_RANGE_B[1] - angB) // SPREAD_BIN_DEG).astype(int), nbin - 1)   # B 鏡像：+90 跟 A -90 同一格
    cos_cone = np.cos(np.arctan(friction * FRICTION_SAFETY) - np.deg2rad(FRICTION_MARGIN_DEG))
    DC = np.stack([np.cos(th), np.sin(th)], axis=-1)                      # (T,2)
    nT = len(th)
    if regions is None:
        regions = [(T2[i:i + 1], N2[i:i + 1]) for i in range(3)]

    def prep(pts, nrm, ang, bins, finger):
        """一指對一個區域、跟 C 放哪裡無關的部分：(θ, 角度, 點) 裡推的方向在那一點摩擦錐內的組合"""
        beta, lat, open_r = spread_lookup(finger, ang, g)
        D = np.stack([np.cos(th[:, None] + beta[None, :]), np.sin(th[:, None] + beta[None, :])], axis=-1)   # (T,S,2)
        NL = _rot90(D)
        cosf = np.einsum("tsd,pd->tsp", D, -nrm)                           # 推的方向 vs 那一點的法向量
        ti, si, pi = np.nonzero(cosf >= cos_cone)
        Dn, NLn, pp = D[ti, si], NL[ti, si], pts[pi]
        return dict(ang=ang, bins=bins, D=D, ti=ti, si=si, Dn=Dn, NLn=NLn, cos=cosf[ti, si, pi],
                    qNL=(pp * NLn).sum(axis=1) - lat[si], qD=(pp * Dn).sum(axis=1), rmax=open_r[si] - OPEN_MARGIN,
                    dNL=(DC[ti] * NLn).sum(axis=1), dD=(DC[ti] * Dn).sum(axis=1))

    def fit(f, base, okCa):
        """C 放在 base (T, 錨點, 2) + t·DC 時，每個 (θ, K = 錨點 x t)、每一格張開角度，挑讓這一指的指墊中線
        通過區域裡某一點（偏差最小）的 scissor 角度；只算 C 自己可行（okCa (T, 錨點)）的組合。
        回傳 (角度, 可行, 閉合方向, 摩擦 cos)，形狀 (T, K, nbin)"""
        nt = len(t_grid)
        out_a = np.zeros((nT, nK, nbin))
        good = np.zeros((nT, nK, nbin), dtype=bool)
        out_d = np.zeros((nT, nK, nbin, 2))
        out_f = np.zeros((nT, nK, nbin))
        ti = f["ti"]
        if len(ti) == 0:
            return out_a, good, out_d, out_f
        sn, sa = np.nonzero(okCa[ti])                                      # (點組合, C 錨點) 裡 C 推得住的
        if len(sn) == 0:
            return out_a, good, out_d, out_f
        bt = base[ti[sn], sa]                                              # (m, 2)
        bNL = (bt * f["NLn"][sn]).sum(axis=1)
        bD = (bt * f["Dn"][sn]).sum(axis=1)
        res = (f["qNL"][sn] - bNL)[:, None] - t_grid[None, :] * f["dNL"][sn][:, None]     # 指墊中線偏差 (m, t)
        rad = (bD - f["qD"][sn])[:, None] + t_grid[None, :] * f["dD"][sn][:, None]      # 接觸點離中心多遠
        ok = (np.abs(res) <= SPREAD_FIT_TOL) & (rad >= g["min_radius"]) & (rad <= f["rmax"][sn][:, None])
        mi, kt = np.nonzero(ok)
        if len(mi) == 0:
            return out_a, good, out_d, out_f
        n, k = sn[mi], sa[mi] * nt + kt
        si = f["si"][n]
        key = (ti[n] * nK + k) * nbin + f["bins"][si]
        order = np.lexsort((np.abs(res[mi, kt]), key))
        first = order[np.r_[True, key[order][1:] != key[order][:-1]]]     # 每個 (θ, K, 格) 偏差最小的那一個
        n, k, si = n[first], k[first], si[first]
        T_, B_ = ti[n], f["bins"][si]
        out_a[T_, k, B_] = f["ang"][si]
        good[T_, k, B_] = True
        out_d[T_, k, B_] = f["D"][T_, si]
        out_f[T_, k, B_] = f["cos"][n]
        return out_a, good, out_d, out_f

    def mirror(a_deg, finger):
        """另一指用鏡像角度（A_1 = -B_1）時的閉合方向 (T, t, nbin, 2)"""
        beta, _, _ = spread_lookup(finger, a_deg.ravel(), g)
        ang = np.broadcast_to(th[:, None, None], a_deg.shape).ravel() + beta
        return np.stack([np.cos(ang), np.sin(ang)], axis=-1).reshape(a_deg.shape + (2,))

    fitA = [prep(*regions[i], angA, binA, "A") for i in range(3)]
    fitB = [prep(*regions[i], angB, binB, "B") for i in range(3)]
    out_th, out_c, out_a, out_b = [], [], [], []
    for iC, iA, iB in itertools.permutations(range(3)):
        # C 的錨點：C 區域裡的幾個點（第一個 = 目標點本身）x 接觸半徑 -> 夾爪中心 c (T, K, 2)
        qC, nC = regions[iC]
        m = np.linspace(0, len(qC) - 1, min(len(qC), REGION_C_ANCHORS)).astype(int)
        qC, nC = qC[m], nC[m]
        ancK = np.repeat(np.arange(len(qC)), len(t_grid))                  # K = 錨點 x t（t 變化最快）
        tK = np.tile(t_grid, len(qC))
        nK = len(tK)
        base = qC[None, :, :] - c_lat * _rot90(DC)[:, None, :]              # (T, 錨點, 2)
        c = base[:, ancK] + tK[None, :, None] * DC[:, None, :]             # (T, K, 2)
        okCa = (DC @ -nC.T) >= cos_cone                                    # (T, 錨點)：C 推的方向在摩擦錐內
        frC = DC @ -nC[ancK].T                                             # (T, K)
        okC = okCa[:, ancK]
        if not okCa.any():
            continue
        aA, okA, DA, frA = fit(fitA[iA], base, okCa)
        aB, okB, DB, frB = fit(fitB[iB], base, okCa)
        if not okC.any() or not (okA.any() or okB.any()):
            continue
        # 候選：(A 格, B 格) 兩指都對準區域；A 對準 + B 鏡像；B 對準 + A 鏡像。每一種各自算一組 (T, t, ...) 陣列
        groups = [(np.broadcast_to(aA[:, :, :, None], (nT, nK, nbin, nbin)), np.broadcast_to(aB[:, :, None, :], (nT, nK, nbin, nbin)),
                   np.broadcast_to(DA[:, :, :, None], (nT, nK, nbin, nbin, 2)), np.broadcast_to(DB[:, :, None, :], (nT, nK, nbin, nbin, 2)),
                   okA[:, :, :, None] & okB[:, :, None, :], np.minimum(frA[:, :, :, None], frB[:, :, None, :])),
                  (aA[..., None], -aA[..., None], DA[:, :, :, None], mirror(-aA, "B")[:, :, :, None], okA[..., None], frA[..., None]),
                  (-aB[..., None], aB[..., None], mirror(-aB, "A")[:, :, :, None], DB[:, :, :, None], okB[..., None], frB[..., None])]
        for ga, gb, gda, gdb, gok, gfr in groups:
            G = gok.shape[2] * gok.shape[3]
            ga, gb = ga.reshape(nT, nK, G), gb.reshape(nT, nK, G)
            gda, gdb = gda.reshape(nT, nK, G, 2), gdb.reshape(nT, nK, G, 2)
            ok = gok.reshape(nT, nK, G) & okC[:, :, None]
            if not ok.any():
                continue
            ti, ki, gi = np.nonzero(ok)
            Dall = np.stack([DC[ti], gda[ti, ki, gi], gdb[ti, ki, gi]], axis=1)
            keep = _balanced(Dall)
            ti, ki, gi = ti[keep], ki[keep], gi[keep]
            if len(ti) == 0:
                continue
            fr = np.minimum(frC[ti, ki], gfr.reshape(nT, nK, G)[ti, ki, gi])
            order = np.lexsort((-fr, gi))                                  # 每一格張開角度裡摩擦最好的在前
            gs = gi[order]
            rank = np.arange(len(order)) - np.searchsorted(gs, gs)         # 在自己那一格裡排第幾
            sel = order[rank < SPREAD_TARGET_KEEP]
            ti, ki, gi = ti[sel], ki[sel], gi[sel]
            out_th.append(th[ti])
            out_c.append(c[ti, ki])
            out_a.append(ga[ti, ki, gi])
            out_b.append(gb[ti, ki, gi])
    if not out_th:
        return None
    return np.concatenate(out_th), np.concatenate(out_c), np.concatenate(out_a), np.concatenate(out_b)


_CURL_MODEL = {}


def curl_model():
    """finger_curl_model.npz（第一次用到才讀）；找不到回傳 None（curl 檢查就跳過）"""
    if "model" not in _CURL_MODEL:
        here = os.path.dirname(os.path.abspath(globals().get("__file__") or "."))
        path = os.path.join(here, CURL_MODEL_FILE)
        try:
            d = np.load(path)
            _CURL_MODEL["model"] = {k: d[k].astype(float) for k in d.files}
        except OSError:
            print(f"[npz 規劃] 找不到手指形狀模型 {path}，略過手指捲進去的檢查（curl）")
            _CURL_MODEL["model"] = None
    return _CURL_MODEL["model"]


def _grid_interp(M, arr, p2, p3):
    """arr (n2, n3, ...) 在 (p2, p3) 的雙線性內插；p2 / p3 可以是陣列 (n,)"""
    g2, g3 = M["p2"], M["p3"]
    x = np.clip((np.asarray(p2, dtype=float) - g2[0]) / (g2[1] - g2[0]), 0.0, len(g2) - 1.0)
    y = np.clip((np.asarray(p3, dtype=float) - g3[0]) / (g3[1] - g3[0]), 0.0, len(g3) - 1.0)
    i, j = np.minimum(x.astype(int), len(g2) - 2), np.minimum(y.astype(int), len(g3) - 2)
    tx, ty = x - i, y - j
    ext = (slice(None),) + (None,) * (arr.ndim - 2)
    tx, ty = tx[ext], ty[ext]
    return ((1 - tx) * (1 - ty) * arr[i, j] + tx * (1 - ty) * arr[i + 1, j]
            + (1 - tx) * ty * arr[i, j + 1] + tx * ty * arr[i + 1, j + 1])


def _inside(polys, pts, margin):
    """凸多邊形（逆時針）polys (n, K, 2) vs 點 pts (m, 2)：回傳 (n, m) 點有沒有進到多邊形裡 margin 以上"""
    v = polys
    e = np.roll(v, -1, axis=1) - v
    ln = np.maximum(np.linalg.norm(e, axis=2), 1e-12)
    cr = (e[:, :, None, 0] * (pts[None, None, :, 1] - v[:, :, None, 1])
          - e[:, :, None, 1] * (pts[None, None, :, 0] - v[:, :, None, 0])) / ln[:, :, None]
    degenerate = (ln < 1e-9)[:, :, None]
    return (degenerate | (cr >= margin)).all(axis=1)


def _below_top(polys, pts, margin):
    """下降時會不會撞到：點 (r, z) 的 r 落在多邊形範圍內，而且 z 比多邊形在這個 r 的最深處還淺
    （手指沿接近方向往前，物體點在 TCP 座標系裡就是從前方往後掃過來）。polys (K, 2)，回傳 (m,)"""
    v, w = polys, np.roll(polys, -1, axis=0)
    r, z = pts[:, 0], pts[:, 1]
    lo, hi = np.minimum(v[:, 0], w[:, 0]), np.maximum(v[:, 0], w[:, 0])
    span = (r[None, :] >= lo[:, None] + margin) & (r[None, :] <= hi[:, None] - margin)
    t = (r[None, :] - v[:, 0, None]) / np.where(np.abs(w[:, 0] - v[:, 0]) < 1e-12, 1e-12, w[:, 0] - v[:, 0])[:, None]
    zz = np.where(span, v[:, 1, None] + t * (w[:, 1] - v[:, 1])[:, None], -np.inf)
    return z <= zz.max(axis=0) - margin


def finger_curl(ctx, ev, a, row=0):
    """模擬一個候選（_evaluate(detail=True) 的第 row 列）的「下降 -> 預先合爪 -> 夾合」：
    回傳 {指: dict(ok, first, tip, tip_err, p0, why)}，或 None（沒有手指形狀模型）。
      first   = 最先碰到物體的是哪一節（"link_2" / "link_3" / "descend" = 下降時就撞到 / None = 都沒碰到）
      tip     = 指尖 (link_3) 最後有沒有碰到物體；tip_err = 指尖碰到的位置離規劃接觸點多遠 (m)"""
    M = curl_model()
    if M is None:
        return None
    P = ctx["P"]
    c, D3, NL3 = ev["center3"][row], ev["D3"][row], ev["NL3"][row]
    lat, rc, open_r, contact = ev["lat"][row], ev["radius_c"][row], ev["open_r"][row], ev["contact"][row]
    # 預先合爪：兩個關節同 %，指墊前緣（link_3 離中心軸最近的點）停在物體外緣外面 CURL_PRESHAPE_MARGIN
    pd = np.arange(0.0, CURL_PRESHAPE_MAX + 1e-9, 1.0)
    lead = _grid_interp(M, M["lead"], pd, pd)                   # (n, 2)：前緣離中心軸、在 TCP 前方多遠
    p0, pad_z = np.zeros(3), np.zeros(3)
    for f in range(3):
        shift = open_r[f] - M["open_r"]                            # A/B 轉過 scissor 後離中心軸比 C 遠
        okp = np.where(lead[:, 0] + shift <= rc[f] + CURL_PRESHAPE_MARGIN)[0]
        k = okp[0] if len(okp) else len(pd) - 1
        p0[f], pad_z[f] = pd[k], lead[k, 1]
    z_tcp = float(pad_z.mean())            # TCP 擺在「指墊前緣深度的平均 = 接觸平面」（同 _np_finish_preshape）
    rel = P - c
    n_steps = int(np.ceil((100.0 - p0.min()) / (CURL_SPEED[0] * CURL_STEP))) + 1
    k = np.arange(n_steps) * CURL_STEP
    link = M["seg_link"].astype(int)
    out = {}
    for f, name in enumerate(FINGERS):
        shift = open_r[f] - M["open_r"]
        r = -(rel @ D3[f]) - shift
        y = rel @ NL3[f] - lat[f]
        z = rel @ a + z_tcp - ev.get("contact_back", 0.0)   # 夾深一點 = 手再往前 contact_back
        near = (r > -0.04) & (r < 0.12) & (z > -0.07) & (z < 0.09) & (np.abs(y) < 0.03)
        r, y, z, Pn = r[near], y[near], z[near], P[near]
        p2 = np.minimum(100.0, p0[f] + CURL_SPEED[0] * k)
        p3 = np.minimum(100.0, p0[f] + CURL_SPEED[1] * k)
        polys = _grid_interp(M, M["polys"], p2, p3)              # (步, 段, K, 2)
        first_hit = {2: n_steps, 3: n_steps}
        hit_pts = {2: None, 3: None}
        descend = False
        for s in range(polys.shape[1]):
            band = (y >= M["seg_y"][s, 0] - CURL_HIT_MARGIN) & (y <= M["seg_y"][s, 1] + CURL_HIT_MARGIN)
            if not band.any():
                continue
            rz = np.stack([r[band], z[band]], axis=1)
            if _below_top(polys[0, s], rz, CURL_HIT_MARGIN).any():
                descend = True
            ins = _inside(polys[:, s], rz, CURL_HIT_MARGIN)
            hit = ins.any(axis=1)
            if hit.any():
                t = int(np.argmax(hit))
                if t < first_hit[link[s]]:
                    first_hit[link[s]] = t
                    hit_pts[link[s]] = Pn[band][ins[t]]
        res = dict(p0=float(p0[f]), first=None, tip=False, tip_err=np.inf, ok=False)
        if descend:
            res.update(first="descend", why="下降時手指就會撞到物體")
        elif first_hit[2] < first_hit[3]:
            # link_2 先碰到：根部停住，link_3 繼續往內捲到底，看指尖碰不碰得到
            t2 = first_hit[2]
            p3b = np.minimum(100.0, p3[t2] + CURL_SPEED[1] * np.arange(0.0, 100.0, CURL_STEP))
            pol3 = _grid_interp(M, M["polys"], np.full(len(p3b), p2[t2]), p3b)
            best = None
            for s in np.where(link == 3)[0]:
                band = (y >= M["seg_y"][s, 0] - CURL_HIT_MARGIN) & (y <= M["seg_y"][s, 1] + CURL_HIT_MARGIN)
                if not band.any():
                    continue
                ins = _inside(pol3[:, s], np.stack([r[band], z[band]], axis=1), CURL_HIT_MARGIN)
                hit = ins.any(axis=1)
                if hit.any() and (best is None or int(np.argmax(hit)) < best[0]):
                    best = (int(np.argmax(hit)), Pn[band][ins[int(np.argmax(hit))]])
            res["first"] = "link_2"
            if best is not None:
                res.update(tip=True, tip_err=float(np.linalg.norm(best[1].mean(axis=0) - contact[f])))
        elif first_hit[3] < n_steps:
            res.update(first="link_3", tip=True,
                       tip_err=float(np.linalg.norm(hit_pts[3].mean(axis=0) - contact[f])))
        res["ok"] = bool(res["tip"] and res["tip_err"] <= CURL_CONTACT_TOL)
        if not res["ok"] and "why" not in res:
            res["why"] = ("夾到底都沒碰到物體" if res["first"] is None
                          else "根部指節先碰到、指尖碰不到" if not res["tip"]
                          else f"指尖碰到的位置離規劃接觸點 {res['tip_err']*1000:.0f} mm")
        out[name] = res
    return out


def plan_grasps(cloud, gripper=None, table_z=None, base_rel=None, mode="npz_score", approaches=None,
                modes=("symmetric", "parallel", "spread"), top_k=8, friction=None, ctx=None, quiet=True,
                report=None, min_regions=None, max_tilt_deg=None, max_com_off=None):
    """回傳依分數排序的夾取候選 list（最多 top_k 個、彼此不重複）。
    cloud     : points/normals/scores/region_ids，世界方向、相對物體原點
    gripper   : 夾爪幾何（缺的欄位用 DEFAULT_GRIPPER）；gripper["by_mode"] = {指型: 該指型自己的幾何} 會蓋過
                共用的值（各指型實測的 pad_depth / open_radius 不一樣，例如 spread 43 mm、其他 51 mm）
    table_z   : 桌面高度（相對物體原點）；None = 點雲最低點
    base_rel  : 手臂基座位置（相對物體原點），用來偏好「C 從手臂那側往外推」、從手臂這側接近
    mode      : 方法，見 MODE_LABELS（"npz_region" / "npz_region_raw" / "npz_score" / "no_npz"；舊名稱也可以）
    approaches: 只試這些接近方向（None = approach_directions() 全部）
    modes     : 夾爪指型："symmetric"（三指 120 度）、"parallel"（A/B 併排對 C）、"spread"（A/B 任意張開角度，
                見 SPREAD_TABLE；一般格點只試 GENERIC_SPREAD_DEG，區域方法的定向搜尋會讓 A、B 各自轉到對準區域）
    report    : 給一個 dict 的話，會填入每個候選區域的可行性統計（見 format_region_report()）
    min_regions: 區域方法：三指至少要落在幾個不同區域（3 = 三指各一個區域）；None = 1
    max_tilt_deg: 接近方向傾斜（0 = 正上方）超過這個角度的不試（重物用）；None = 不限
    max_com_off: 三指中心離重心超過物體尺寸這個比例的不要（重物用，檢查名稱 "com"）；None = 不限
    每個候選的欄位見 _build_plan()。"""
    mode = canonical_mode(mode)
    friction = FRICTION if friction is None else friction
    gripper = dict(gripper or {})
    by_mode = gripper.pop("by_mode", None) or {}
    g = dict(DEFAULT_GRIPPER)
    g.update(gripper)
    g["lateral"] = dict(DEFAULT_GRIPPER["lateral"], **gripper.get("lateral", {}))
    gm = {}                                     # 每種指型實際用的夾爪幾何
    for m in set(modes) | {"spread"}:
        over = by_mode.get(m) or {}
        gm[m] = dict(g, **{k: v for k, v in over.items() if k != "lateral"})
        gm[m]["lateral"] = dict(g["lateral"], **over.get("lateral", {}))
        cb = float(gm[m].get("contact_back", 0.0))
        gm[m]["pad_depth"] = gm[m]["pad_depth"] - cb    # 接觸點在 TCP 後方 cb：TCP（指尖）再往前伸 cb
        gm[m]["tip_extra"] = gm[m]["tip_extra"] + cb    # 指尖比接觸點多伸出 cb
    region_mode = mode in REGION_MODES
    required = DIRECT_REQUIRED_CHECKS if mode == "npz_region_raw" else None
    weights = WEIGHTS[mode] if isinstance(mode, str) else mode
    ctx = ctx or prepare_cloud(cloud)
    nreg = ctx["onehot"].shape[1]
    has_region = ctx["onehot"].sum(axis=0) > 0
    reg_centers = (ctx["onehot"].T @ ctx["P"]) / np.maximum(ctx["onehot"].sum(axis=0), 1.0)[:, None]
    stats = {r: {"hit": 0, "ok": 0, "fail": {k: 0 for k in CHECK_NAMES}} for r in range(nreg) if has_region[r]}
    P = ctx["P"]
    if table_z is None:
        table_z = float(np.percentile(P[:, 2], 0.5))
    given_approaches = approaches
    if approaches is None:
        approaches = approach_directions(ctx["N"])

    def tilt_ok(a):
        return max_tilt_deg is None or np.degrees(np.arccos(np.clip(-_unit(a)[2], -1.0, 1.0))) <= max_tilt_deg + 1e-6

    approaches = [a for a in approaches if tilt_ok(a)]
    thetas = np.deg2rad(np.arange(0.0, 360.0, ROLL_STEP_DEG))
    depth_max = {m: gm[m]["pad_depth"] + gm[m]["palm_offset"] - PALM_CLEARANCE for m in gm}
    max_depth = max(depth_max[m] for m in modes) if modes else depth_max["spread"]
    ring = [np.zeros(2)] + [SYM_CENTER_RING * np.array([np.cos(t), np.sin(t)])
                            for t in np.deg2rad(np.arange(0.0, 360.0, 60.0))]

    rows = []          # (分數, 接觸平面 key, 深度, 指型, 平移, 滾轉, 落在幾個區域, (A_1, B_1) 或 None)
    slices = {}        # 接觸平面 key -> (a, e1, e2, s_c, idx, Q, Qc)

    def make_slice(key, a, s_c):
        e1, e2 = plane_basis(a)
        B = np.stack([e1, e2], axis=1)
        s = P @ a
        idx = np.where(np.abs(s - s_c) <= SLICE_HALF_THICKNESS)[0]
        if len(idx) < 8:
            return None
        Qc = P[s <= s_c + SLICE_HALF_THICKNESS] @ B
        # 物體外緣（預先合爪要停在外面）只看投影到平面上的輪廓：點雲投影後很多點重疊，
        #   按 CLEARANCE_GRID 的格子去重（每格留一點）可以少掉大半的點，外緣位置最多差一格
        _, keep = np.unique(np.floor(Qc / CLEARANCE_GRID).astype(np.int64), axis=0, return_index=True)
        slices[key] = (a, e1, e2, s_c, idx, P[idx] @ B, Qc[np.sort(keep)])
        return slices[key]

    def collect(key, depth, m, off, ths, spread=None):
        if depth > depth_max[m]:
            return
        a, e1, e2, s_c, idx, Q, Qc = slices[key]
        ev = _evaluate(ctx, a, e1, e2, s_c, depth, idx, Q, Qc, m, off, ths, gm[m],
                       table_z, base_rel, weights, friction, required=required, spread=spread,
                       max_com_off=max_com_off)
        off_rows = np.asarray(off, dtype=float)
        per_row = off_rows.ndim == 2 or (m == "parallel" and off_rows.ndim == 1)
        for r in np.where(ev["ok"])[0]:
            o = off_rows[r] if per_row else off
            sp = None if spread is None else (float(np.broadcast_to(spread[0], (len(ths),))[r]),
                                              float(np.broadcast_to(spread[1], (len(ths),))[r]))
            rows.append((float(ev["total"][r]), key, depth, m, o, float(ths[r]), int(ev["n_regions"][r]), sp))
        for rid, st in stats.items():
            hit = (ev["region"] == rid).any(axis=1)
            st["hit"] += int(hit.sum())
            st["ok"] += int((hit & ev["ok"]).sum())
            for k, v in ev["checks"].items():
                st["fail"][k] += int((hit & ~v).sum())

    for ai, a in enumerate(approaches):
        a = _unit(a)
        s = P @ a
        s_min = float(np.percentile(s, 0.5))
        extent = float(np.percentile(s, 99.5)) - s_min
        depths = list(DEPTHS)
        if region_mode:
            # 讓接觸平面剛好通過每個候選區域的中心（區域只有 1~2 cm，固定深度格點可能剛好錯過）
            depths += [round(float(c @ a) - s_min, 4) for r, c in enumerate(reg_centers) if has_region[r]]
        for depth in sorted(set(depths)):
            if depth <= 0.0 or depth > max_depth or depth > extent - SLICE_HALF_THICKNESS:
                continue
            if make_slice((ai, depth), a, s_min + depth) is None:
                continue
            # 同一個接觸平面上，各個平移 x 滾轉角合成一批評估（一次算 len(平移) x len(滾轉) 列，比逐一呼叫快很多）
            for m in modes:
                offs = ring if m in ("symmetric", "spread") else PAR_LATERAL_OFFSETS
                off_b = np.repeat(np.asarray(offs, dtype=float), len(thetas), axis=0)
                th_b = np.tile(thetas, len(offs))
                if m == "spread":
                    for deg in GENERIC_SPREAD_DEG:
                        collect((ai, depth), depth, m, off_b, th_b, spread=(deg, -deg))
                else:
                    collect((ai, depth), depth, m, off_b, th_b)

    n_targeted = 0
    if region_mode and REGION_TARGETED:
        # 三區域定向搜尋：接觸平面通過三個不同區域裡的點，三指的指墊中線各自通過自己那個區域裡的點，
        #   A / B 用 spread 各自轉到對準的角度（_spread_targets；三指對稱、兩指對一指都是它的特例）
        for ti, (a, s_c, T, I) in enumerate(region_triple_targets(ctx, given_approaches)):
            s_min = float(np.percentile(P @ a, 0.5))
            depth = s_c - s_min
            if depth <= 0.0 or depth > depth_max["spread"] or not tilt_ok(a):
                continue
            sl = make_slice(("t", ti), a, s_c)
            if sl is None or "spread" not in modes:
                continue
            n_targeted += 1
            _, e1, e2, _, idx, Q, _ = sl
            Bp = np.stack([e1, e2], axis=1)
            T2 = T @ Bp
            c0 = (Q.min(axis=0) + Q.max(axis=0)) / 2.0
            N2 = ctx["N"][I] @ Bp
            N2 = N2 / np.maximum(np.linalg.norm(N2, axis=1, keepdims=True), 1e-9)
            NQ = ctx["N"][idx] @ Bp
            NQ = NQ / np.maximum(np.linalg.norm(NQ, axis=1, keepdims=True), 1e-9)
            rid_q = ctx["region_ids"][idx]
            regions = []
            for k in range(3):
                m = np.where(rid_q == ctx["region_ids"][I[k]])[0]
                if len(m) > REGION_FIT_MAX_POINTS:
                    m = m[np.linspace(0, len(m) - 1, REGION_FIT_MAX_POINTS).astype(int)]
                regions.append((np.vstack([T2[k:k + 1], Q[m]]), np.vstack([N2[k:k + 1], NQ[m]])))
            got = _spread_targets(T2, N2, gm["spread"], friction, regions)
            if got is not None:
                th_s, c_s, a_s, b_s = got
                collect(("t", ti), depth, "spread", c_s - c0, th_s, spread=(a_s, b_s))
    if region_mode:
        # 先比落在幾個不同區域（多的優先），同樣區域數再比分數；完全沒用到區域的候選不要。
        # 區域數少一點的候選留在後面當備案（手臂移不過去時換下一個）；min_regions 設了就只留夠多區域的
        need = max(1, int(min_regions or 1))
        rows = [r for r in rows if r[6] >= need]
        rows.sort(key=lambda t: (-t[6], -t[0]))
    else:
        rows.sort(key=lambda t: -t[0])
    if report is not None:
        report.update(regions=stats, n_feasible=len(rows), centers=reg_centers, n_targeted=n_targeted,
                      min_regions=min_regions, best_n_regions=max((r[6] for r in rows), default=0),
                      n_by_layout={m: sum(r[3] == m for r in rows) for m in modes})

    picked, details = [], []
    curl_on = CURL_CHECK and curl_model() is not None
    n_curl, n_curl_fail = 0, 0
    best_n = rows[0][6] if rows else 0
    has_backup = region_mode and any(r[6] < best_n for r in rows)

    def similar_to_picked(row):
        _, key, depth, m, off, th, _, sp = row
        for _, p in picked:
            if p[3] != m or abs(p[2] - depth) >= 0.010:
                continue
            if np.dot(slices[p[1]][0], slices[key][0]) < np.cos(np.deg2rad(15.0)):
                continue
            if sp is not None and p[7] is not None and max(abs(sp[0] - p[7][0]), abs(sp[1] - p[7][1])) >= 15.0:
                continue
            period = 2.0 * np.pi / 3.0 if m == "symmetric" else 2.0 * np.pi
            dth = abs((th - p[5] + period / 2.0) % period - period / 2.0)
            if dth < np.deg2rad(25.0):
                return True
        return False

    def crowded(row):
        """多樣性：同一個接近方向已經佔太多名額、或最多區域的已經把備案的名額佔掉 -> 先跳過（名額沒滿再補）"""
        a = slices[row[1]][0]
        same = sum(np.dot(slices[p[1]][0], a) >= np.cos(np.deg2rad(TOPK_APPROACH_DEG)) for _, p in picked)
        if same >= TOPK_MAX_PER_APPROACH:
            return True
        return has_backup and row[6] == best_n and sum(p[6] == best_n for _, p in picked) >= top_k - TOPK_BACKUP

    def try_pick(i, row):
        """相似的跳過；通過手指捲進去模擬就收進 picked。回傳 False = 模擬次數用完"""
        nonlocal n_curl, n_curl_fail
        if similar_to_picked(row):
            return True
        _, key, depth, m, off, th, _, sp = row
        a, e1, e2, s_c, idx, Q, Qc = slices[key]
        spread = None if sp is None else (np.array([sp[0]]), np.array([sp[1]]))
        ev = _evaluate(ctx, a, e1, e2, s_c, depth, idx, Q, Qc, m, off, np.array([th]), gm[m],
                       table_z, base_rel, weights, friction, detail=True, required=required, spread=spread,
                       max_com_off=max_com_off)
        curl = None
        if curl_on:
            if n_curl >= CURL_MAX_CHECKS:
                return False
            n_curl += 1
            curl = finger_curl(ctx, ev, a)
            if curl is not None and not all(v["ok"] for v in curl.values()):
                n_curl_fail += 1
                if mode != "npz_region_raw":          # 照區域夾取：照樣夾，只記在 violations
                    return True
        picked.append((i, row))
        details.append((ev, curl))
        return True

    deferred = []
    for i, row in enumerate(rows):
        if len(picked) >= top_k:
            break
        if crowded(row):
            deferred.append((i, row))
        elif not try_pick(i, row):
            break
    for i, row in deferred:                    # 名額沒滿：被多樣性擋下來的照原本的順序補進來
        if len(picked) >= top_k or not try_pick(i, row):
            break
    order = sorted(range(len(picked)), key=lambda j: picked[j][0])   # 維持原本的排序（區域數多的在前）
    picked = [picked[j][1] for j in order]
    details = [details[j] for j in order]
    if report is not None:
        report.update(curl_checked=n_curl, curl_failed=n_curl_fail)

    plans = []
    for row, (ev, curl) in zip(picked, details):
        _, key, depth, m, off, th, _, sp = row
        a, e1, e2 = slices[key][:3]
        plan = _build_plan(ev, a, e1, e2, depth, m, th, weights, gm[m], table_z, sp)
        plan["curl"] = curl
        if curl is not None and not all(v["ok"] for v in curl.values()):
            plan["violations"].append("curl")
        plans.append(plan)
    if not quiet:
        print(f"[npz 規劃] 接近方向 {len(approaches)} 個、接觸平面 {len(slices)} 個"
              f"（其中三區域定向 {n_targeted} 個），可行候選 {len(rows)} 個，取前 {len(plans)} 個")
    return plans


def _build_plan(ev, a, e1, e2, depth, mode, theta, weights, gripper, table_z, spread=None):
    """把 _evaluate(detail=True) 的第 0 列整理成一個候選（全部是世界方向、相對物體原點）"""
    def per_finger(arr):
        return {f: arr[0, i] for i, f in enumerate(FINGERS)}
    tilt = ev["tilt"]
    azimuth = float(np.degrees(np.arctan2(a[1], a[0]))) if tilt > 1e-3 else 0.0
    plan = dict(
        mode=mode, approach=a, e1=e1, e2=e2, depth=float(depth), roll_deg=float(np.degrees(theta)),
        tilt_deg=float(tilt), azimuth_deg=azimuth,
        center=ev["center3"][0],
        contacts=per_finger(ev["contact"]), normals=per_finger(ev["normal"]),
        close_dirs=per_finger(ev["D3"]), lateral_dirs=per_finger(ev["NL3"]),
        lateral={f: float(ev["lat"][0, i]) for i, f in enumerate(FINGERS)},
        spread=None if spread is None else {"A_1_Joint": float(spread[0]), "B_1_Joint": float(spread[1])},
        radius={f: float(ev["radius"][0, i]) for i, f in enumerate(FINGERS)},
        clearance=per_finger(ev["clearance"]),
        scores={f: float(ev["score_f"][0, i]) for i, f in enumerate(FINGERS)},
        regions={f: int(ev["region"][0, i]) for i, f in enumerate(FINGERS)},
        edge={f: float(ev["edge"][0, i]) for i, f in enumerate(FINGERS)},
        friction_deg={f: float(np.degrees(ev["fr_ang"][0, i])) for i, f in enumerate(FINGERS)},
        width=float(ev["width"][0]),
        torque_arm=float(ev["torque_arm"][0]),
        n_regions=int(ev["n_regions"][0]),
        violations=list(ev["violations"]),
        score=float(ev["total"][0]),
        terms={k: float(v[0]) for k, v in ev["terms"].items()},
        weights=dict(weights), gripper=dict(gripper), table_z=float(table_z),
    )
    kind = "由上往下" if tilt < 1.0 else ("水平側向" if tilt > 89.0 else f"傾斜 {tilt:.0f} 度")
    if mode == "spread":
        name = f"A/B 張開（A_1 {spread[0]:+.0f} 度、B_1 {spread[1]:+.0f} 度）"
    else:
        name = "三指對稱（間隔 120 度）" if mode == "symmetric" else "兩指對一指（A/B 併排對 C）"
    plan["layout"] = name + f"，{kind}接近"
    return plan


# ------------------------------------------------------------
# 4. 報告
# ------------------------------------------------------------
def describe_cloud(cloud):
    """點雲 / 區域摘要（多行字串）"""
    P, S, rid = cloud["points"], cloud["scores"], cloud["region_ids"]
    lines = [f"點數 {len(P)}，範圍 x {np.ptp(P[:, 0])*1000:.1f} / y {np.ptp(P[:, 1])*1000:.1f} / "
             f"z {np.ptp(P[:, 2])*1000:.1f} mm，contact score {S.min():.2f}~{S.max():.2f}"
             + (f"，門檻 {cloud['threshold']:.2f} 以上 {int((S >= cloud['threshold']).sum())} 點"
                if cloud.get("threshold") is not None else "")]
    for r in range(cloud.get("num_regions", 0)):
        m = rid == r
        if not m.any():
            continue
        c = P[m].mean(axis=0)
        n = _unit(cloud["normals"][m].mean(axis=0))
        spread = 1.0 - float(np.linalg.norm(cloud["normals"][m].mean(axis=0)))
        lines.append(f"  區域 {r}: {int(m.sum())} 點，中心 ({c[0]*1000:+.0f}, {c[1]*1000:+.0f}, "
                     f"{c[2]*1000:+.0f}) mm，平均法向量 ({n[0]:+.2f}, {n[1]:+.2f}, {n[2]:+.2f})，"
                     f"平均分數 {S[m].mean():.2f}"
                     + ("，跨在邊/角上（法向量不一致）" if spread > 0.1 else ""))
    return "\n".join(lines)


def format_region_report(report, cloud=None):
    """plan_grasps(report=...) 的區域可行性統計 -> 多行字串：每個候選區域有多少姿態能讓手指
    落在那裡、其中多少個全部條件都過、沒過的話主要被哪一條擋掉"""
    lines = []
    for rid, st in report.get("regions", {}).items():
        head = f"  區域 {rid}"
        if cloud is not None:
            m = cloud["region_ids"] == rid
            c = cloud["points"][m].mean(axis=0)
            head += (f"（{int(m.sum())} 點，中心離桌面 {(c[2] - cloud['points'][:, 2].min())*1000:.0f} mm）")
        if st["hit"] == 0:
            lines.append(f"{head}：沒有任何夾取姿態能讓手指落在這裡（接觸片碰不到這個區域）")
            continue
        fails = sorted(((v, k) for k, v in st["fail"].items() if v > 0), reverse=True)
        why = "，".join(f"{CHECK_NAMES[k]} {v / st['hit'] * 100:.0f}%" for v, k in fails[:3])
        lines.append(f"{head}：手指落在這裡的姿態 {st['hit']} 個，可行 {st['ok']} 個"
                     + (f"；被擋掉的原因 {why}" if fails else ""))
    n = report.get("best_n_regions", 0)
    lines.append(f"  -> 可行候選最多同時用到 {n} 個區域" if n else "  -> 沒有任何可行候選用得到 npz 的區域")
    if report.get("curl_checked"):
        lines.append(f"  -> 手指捲進去的模擬：挑候選時模擬了 {report['curl_checked']} 個，"
                     f"{report['curl_failed']} 個不行（{CHECK_NAMES['curl']}）")
    return "\n".join(lines)


def format_plan(plan, rank=None, origin=None):
    """候選的多行說明；origin 給的話接觸點改印世界座標"""
    o = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    a = plan["approach"]
    head = f"#{rank} " if rank is not None else ""
    lines = [f"{head}{plan['layout']}，分數 {plan['score']:+.3f}",
             f"    接近方向 ({a[0]:+.2f}, {a[1]:+.2f}, {a[2]:+.2f})，方位 {plan['azimuth_deg']:+.0f} 度，"
             f"接觸平面深度 {plan['depth']*1000:.0f} mm，滾轉 {plan['roll_deg']:.0f} 度"
             + (f"，夾取寬度 {plan['width']*1000:.0f} mm" if plan["mode"] == "parallel"
                else f"，力偶臂 {plan.get('torque_arm', 0.0)*1000:.1f} mm")]
    for f in FINGERS:
        c = plan["contacts"][f] + o
        reg = plan["regions"][f]
        lines.append(f"    {f} 指: ({c[0]:+.4f}, {c[1]:+.4f}, {c[2]:+.4f})  score {plan['scores'][f]:.2f}"
                     f"  區域 {'-' if reg < 0 else reg}  邊緣 {plan['edge'][f]:.2f}"
                     f"  摩擦角 {plan['friction_deg'][f]:.0f} 度  離中心 {plan['radius'][f]*1000:.0f} mm")
    if plan.get("curl"):
        kind = {"link_3": "指尖先碰到", "link_2": "根部指節先碰到", "descend": "下降時就撞到", None: "都沒碰到"}
        lines.append("    手指捲進去: " + "，".join(
            f"{f} {kind[v['first']]}" + (f"、指尖離接觸點 {v['tip_err']*1000:.0f} mm" if v["tip"] else "、指尖碰不到")
            for f, v in plan["curl"].items()))
    if plan.get("violations"):
        lines.append("    預期問題: " + "、".join(CHECK_NAMES[k] for k in plan["violations"]))
    lines.append("    分項: " + "，".join(f"{k} {v:+.2f}" for k, v in plan["terms"].items()))
    return "\n".join(lines)


def plot_plans(cloud, plans, path, title=""):
    """離線檢查用：點雲（顏色 = 平滑後的 contact score）、候選區域、前幾名的接觸點與接近方向"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    P = cloud["points"] * 1000.0
    Ss = smooth_scores(cloud["points"], cloud["scores"])
    show = plans[:3]
    fig = plt.figure(figsize=(5.2 * max(len(show), 1), 5.4))
    finger_color = {"C": "#d62728", "A": "#2ca02c", "B": "#1f77b4"}
    for i, plan in enumerate(show or [None]):
        ax = fig.add_subplot(1, max(len(show), 1), i + 1, projection="3d")
        sc = ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=Ss, cmap="Purples", vmin=0, vmax=1, s=4, alpha=0.7)
        m = cloud["region_ids"] >= 0
        ax.scatter(P[m, 0], P[m, 1], P[m, 2], facecolors="none", edgecolors="#ff7f0e", s=14,
                   linewidths=0.6, label="npz region")
        if plan is not None:
            for f in FINGERS:
                c = plan["contacts"][f] * 1000.0
                d = plan["close_dirs"][f] * 25.0
                ax.scatter(*c, color=finger_color[f], s=70, edgecolors="white", linewidths=1.5,
                           label=f"finger {f}")
                ax.quiver(*(c - d), *d, color=finger_color[f], linewidth=2)
                ax.text(*(c - 1.6 * d), f, fontsize=9, color="black")
            ctr = plan["center"] * 1000.0
            av = plan["approach"] * 60.0
            ax.quiver(*(ctr - av), *av, color="black", linewidth=1.5, arrow_length_ratio=0.15)
            ax.set_title(f"#{i + 1} {plan['mode']} tilt {plan['tilt_deg']:.0f}° "
                         f"az {plan['azimuth_deg']:+.0f}°\nscore {plan['score']:+.2f}", fontsize=9)
        ax.set_xlabel("x (mm)")
        ax.set_ylabel("y (mm)")
        ax.set_zlabel("z (mm)")
        ax.set_box_aspect(np.ptp(P, axis=0) + 1e-6)
        if i == 0:
            ax.legend(loc="upper left", fontsize=7)
    fig.colorbar(sc, ax=fig.axes, shrink=0.6, label="smoothed contact score")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ------------------------------------------------------------
# 5. 命令列
# ------------------------------------------------------------
def _main():
    import argparse
    import time
    ap = argparse.ArgumentParser(description="接觸區域 npz -> 三指夾取候選（離線）")
    ap.add_argument("npz")
    ap.add_argument("--box", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="物體實際尺寸 (m)，點雲各軸縮放成這個大小（場景 Cube = 0.08 0.08 0.08）")
    ap.add_argument("--base", type=float, nargs=3, metavar=("X", "Y", "Z"),
                    help="手臂基座相對物體原點的位置 (m)（0918demo.usd 的 Cube = -0.566 -0.073 -0.195）")
    ap.add_argument("--mode", default="npz_score", choices=sorted(WEIGHTS) + sorted(MODE_ALIASES))
    ap.add_argument("--friction", type=float, default=FRICTION)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--plot", help="輸出圖檔路徑 (png)")
    args = ap.parse_args()

    cloud = load_contact_npz(args.npz)
    if args.box:
        half = np.asarray(args.box) / 2.0
        cloud = fit_to_box(cloud, -half, half)
    print(describe_cloud(cloud))
    t0 = time.time()
    report = {}
    plans = plan_grasps(cloud, base_rel=args.base, mode=args.mode, top_k=args.top,
                        friction=args.friction, quiet=False, report=report)
    print("[npz 規劃] 候選區域可行性：\n" + format_region_report(report, cloud))
    print(f"[npz 規劃] 耗時 {time.time() - t0:.2f} s")
    if not plans:
        print("[npz 規劃] 找不到可行的夾取（看看是不是夾爪幾何 / 摩擦係數太嚴格）")
    for i, p in enumerate(plans):
        print(format_plan(p, rank=i + 1))
    if args.plot:
        plot_plans(cloud, plans, args.plot, title=f"{args.npz}  mode={args.mode}")
        print(f"[npz 規劃] 圖存到 {args.plot}")


if __name__ == "__main__":
    _main()
