# ============================================================
# 流程一：已知 CAD + 場景 RGB-D -> SAM-6D 位姿 -> N5K3 接觸區域 -> ADAPT 夾取（同一個 Isaac 世界）
#
#   場景      scan2cad/configs/scenes/sam6d_<物體>_cam562.json：木紋桌、4 個 AprilTag、物體在標籤板中央、固定的場景 RGB-D 相機
#   1 輸入    sim_server scene_capture -> RGB、深度（mm）、內參 K；CAD = FR3_pipeline/samples/<物體>/cad（有貼圖）
#             場景相機外參：畫面裡的 AprilTag PnP（相機 -> 板）+ scan2cad 的標定 base_T_board（板 -> 基座）
#   2 SAM-6D  FR3_pipeline/Run_SAM6D.sh（分割 + 位姿 + RGB-D 一致性檢查）-> T_camera_cad -> 基座座標
#   6 N5K3    擺好位姿的 CAD -> prepare_contacts.py（three_finger_grasp 環境）-> 5 組接觸區域
#   7 ADAPT   scan2cad_grasp.py 的 adapt_pick（seed 順序、>= 2 區、IK 可達）
#   8 夾取    NP_JOINT_MOVE -> APPROACH -> PRESHAPE -> DESCEND -> CLOSE（接觸偵測閉合）-> LIFT 0.15 m
#   9 保持    抬起後保持 3 秒；事後用模擬真值算抬升高度、滑移（只用來判斷，不回饋）
#
# 用法（scan2cad 環境；Three_Claw_Project 根目錄）：
#   S=~/miniconda3/envs/scan2cad/bin/python
#   $S grasp/sam6d_grasp.py baseball                       # -> runs/sam6d_baseball/
#   $S grasp/sam6d_grasp.py baseball --capture-only        # 只擷取 RGB-D + 算相機外參（檢查場景相機）
#   $S grasp/sam6d_video.py --run runs/sam6d_baseball      # 影片
#
# 輸出 <run>/：sam6d/（SAM-6D 的輸入 job 與結果）、calib/scene_camera.json、cad/（基座座標的 CAD）、
#   grasp_plan.png、contacts_vis.npz、timeline.jsonl（影片用）、rec/（錄影）、result.json、sim_private/（模擬真值）
#
# 跟 scan2cad_grasp.py 的差異：物體位姿來自 SAM-6D（不是掃描），模擬器不 --resume（物體一開始就在場景設定的位置），
#   夾取分成影片裡的狀態名稱；PRESHAPE 只把 A_1/B_1 轉到夾法的剪刀角（不做 Three_jaw_clamp 的部分合爪），保持 3 秒。
# ============================================================

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))                 # Three_Claw_Project
DATA = os.path.abspath(os.path.expanduser(os.environ.get("THREE_CLAW_DATA", ROOT)))
SCAN2CAD = os.path.join(ROOT, "scan2cad")
FR3 = os.path.join(ROOT, "FR3_pipeline")
sys.path[:0] = [HERE, os.path.join(SCAN2CAD, "scan2cad"), SCAN2CAD]

import scan2cad_grasp as G  # noqa: E402  ADAPT / IK / 目標點 / 速度都跟 scan2cad 的夾取一樣

HOLD_SEC = 3.0
P_PY = os.path.expanduser(os.environ.get("P_PY", "~/miniconda3/envs/three_finger_grasp/bin/python"))
NAMES_ZH = {"banana": "香蕉", "baseball": "棒球", "cookie_box": "餅乾盒", "mug": "馬克杯", "mustard_bottle": "芥末瓶",
            "power_drill": "電鑽", "rubiks_cube": "魔術方塊", "soup_can": "湯罐"}
# 影片裡每個階段停留的秒數（計算時模擬暫停，影片用同一格畫面撐著）
HOLDS = {"1": 2.0, "2": 3.0, "6": 2.5, "7": 1.5, "result": 3.0}


def say(msg):
    print(f"[流程一] {msg}", flush=True)


def inv(T):
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R.T, -R.T @ t
    return out


def launch_sim(isaac_python, scene, out, port, gui):
    env = {k: v for k, v in os.environ.items()
           if k not in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL", "PYTHONPATH", "PYTHONHOME")}
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [isaac_python, os.path.join(SCAN2CAD, "sim", "sim_server.py"), "--scene", scene, "--out", out,
           "--port", str(port), "--grasp"] + (["--gui"] if gui else [])
    log_path = os.path.join(out, "sim.log")
    log = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(900):
        if "[sim] READY" in open(log_path, errors="ignore").read():
            return proc, log
        if proc.poll() is not None:
            sys.exit(f"[流程一] Isaac Sim 啟動失敗，看 {log_path}")
        time.sleep(1)
    sys.exit("[流程一] Isaac Sim 15 分鐘還沒 READY")


def board_layout(obj):
    """AprilTag 板的印刷規格（brain 本來就知道：標籤怎麼印、貼在哪）"""
    for name in (f"multi_{obj}.json", f"multi_{obj}_yoloe.json", "multi_baseball_yoloe.json"):
        p = os.path.join(SCAN2CAD, "configs", "scans", name)
        if os.path.isfile(p):
            return json.load(open(p))["board"]
    sys.exit("[流程一] 找不到標籤板設定")


SAM6D_SIZE = (640, 480)   # SAM-6D 的輸入解析度（跟 FR3_pipeline 的樣本一樣）


def detect_small_tags(rgb, board):
    """場景相機離標籤 ~1 m 又斜看，標籤很小：原尺寸和放大 2 倍各偵測一次（放寬多邊形 / 透視參數），
    取偵測到最多標籤的那次，角點換回原尺寸（scan2cad 的 vision.detect_tags 是給腕部相機近拍用的）"""
    import cv2
    p = cv2.aruco.DetectorParameters()
    p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    p.polygonalApproxAccuracyRate = 0.05
    p.minMarkerPerimeterRate = 0.01
    p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 3, 53, 4
    p.perspectiveRemovePixelPerCell = 8
    p.perspectiveRemoveIgnoredMarginPerCell = 0.2
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11), p)
    gray0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    best = []
    for s in (1.0, 2.0):
        gray = gray0 if s == 1.0 else cv2.resize(gray0, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        corners, ids, _ = det.detectMarkers(gray)
        if ids is None:
            continue
        found = [{"id": int(i), "corners": (c.reshape(4, 2).astype(np.float64) + 0.5) / s - 0.5}
                 for c, i in zip(corners, ids.ravel()) if str(int(i)) in board["centers_m"]]
        if len(found) > len(best):
            best = found
    return best


def scene_extrinsics(rgb, K, board, base_T_board):
    """場景相機外參：AprilTag PnP（camera_T_board）+ 標定的 base_T_board -> base_T_camera（OpenCV 軸）"""
    import vision as vis
    dets = detect_small_tags(rgb, board)
    T_cb, rmse = vis.pnp(board, K, np.zeros(5), dets)
    if T_cb is None:
        sys.exit(f"[流程一] 場景畫面只偵測到 {len(dets)} 個 AprilTag，算不出相機外參")
    return base_T_board @ inv(T_cb), sorted(d["id"] for d in dets), rmse, vis.draw_tags(rgb, dets)


def posed_cad(cad_path, units, T_base_cad):
    """CAD（輸入座標系）-> 基座座標的 mesh（m）"""
    import trimesh
    m = trimesh.load(cad_path, force="mesh", process=False)
    s = {"mm": 0.001, "cm": 0.01, "m": 1.0}[units]
    V = np.asarray(m.vertices, float) * s
    m.vertices = V @ T_base_cad[:3, :3].T + T_base_cad[:3, 3]
    return m


def evaluate(out, mesh_base, T_base_cam):
    """模擬真值（sim_private）只拿來評估：位姿 = 擺好的 CAD 表面到真值網格的距離；場景相機外參誤差"""
    from scipy.spatial import cKDTree
    gt = json.load(open(os.path.join(out, "sim_private", "ground_truth.json")))
    W = np.load(os.path.join(out, "sim_private", "object_mesh_world.npz"))   # 世界 = 基座（robot_base_world = 0）
    Vg = W["vertices"]
    end = np.asarray(gt["object_world_from_local_end"], float)   # 跟 object_mesh_world 用同一個 USD 變換
    cap = json.load(open(os.path.join(out, "sim_private", "scene_capture_object_pose.json")))
    w, x, y, z = cap["quat_wxyz"]
    Rc = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                   [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                   [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    Re = end[:3, :3] / np.linalg.norm(end[:3, :3], axis=0)                 # USD 變換含資產單位縮放，只取旋轉
    Vg0 = (Vg - end[:3, 3]) @ Re @ Rc.T + np.asarray(cap["pos"])            # 真值網格 -> 擷取 RGB-D 當下的位置
    Ve = np.asarray(mesh_base.sample(20000) if hasattr(mesh_base, "sample") else mesh_base.vertices)
    d = cKDTree(Vg0).query(Ve)[0]
    ev = {"surface_dist_mean_mm": float(d.mean() * 1000), "surface_dist_p95_mm": float(np.percentile(d, 95) * 1000),
          "bbox_center_err_mm": float(np.linalg.norm((Ve.min(0) + Ve.max(0)) / 2 - (Vg0.min(0) + Vg0.max(0)) / 2) * 1000),
          "note": "模擬真值只用來評估，流程本身沒有用到"}
    Tt = gt.get("scene_camera_T_world_opencv")
    if Tt is not None:
        Tt = np.asarray(Tt, float)
        dR = T_base_cam[:3, :3].T @ Tt[:3, :3]
        ev["scene_camera_pos_err_mm"] = float(np.linalg.norm(T_base_cam[:3, 3] - Tt[:3, 3]) * 1000)
        ev["scene_camera_rot_err_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
    return ev


def main():
    ap = argparse.ArgumentParser(description="流程一：已知 CAD + 場景 RGB-D -> SAM-6D -> N5K3 -> ADAPT 夾取")
    ap.add_argument("object", help="物體（FR3_pipeline/samples/<物體>/ 的 CAD、scan2cad/configs/scenes/sam6d_<物體>_cam562.json）")
    ap.add_argument("--run", default=None, help="輸出資料夾（預設 runs/sam6d_<物體>，要是新的）")
    ap.add_argument("--scene", default=None)
    ap.add_argument("--calib", default=None, help="scan2cad 的標定（base_T_board），預設 scan2cad/configs/calibration/<物體>.json")
    ap.add_argument("--name", default=None, help="接觸點的物體名稱（objects/<名稱>/），預設 <物體>_sam6d")
    ap.add_argument("--port", type=int, default=6202)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--capture-only", action="store_true", help="只擷取場景 RGB-D、算相機外參，不跑 SAM-6D / 夾取")
    args = ap.parse_args()
    obj = args.object
    name = args.name or f"{obj}_sam6d"
    out = os.path.abspath(args.run or os.path.join(ROOT, "runs", f"sam6d_{obj}"))
    scene = os.path.abspath(args.scene or os.path.join(SCAN2CAD, "configs", "scenes", f"sam6d_{obj}_cam562.json"))
    calib = args.calib or os.path.join(SCAN2CAD, "configs", "calibration", f"{obj}.json")
    sample = os.path.join(FR3, "samples", obj)
    for p in (scene, calib, os.path.join(sample, "job.json")):
        if not os.path.exists(p):
            sys.exit(f"[流程一] 找不到 {p}")
    if os.path.exists(os.path.join(out, "rec")):
        sys.exit(f"[流程一] {out} 已經有錄影，換 --run 或先移走")
    os.makedirs(out, exist_ok=True)

    from common import protocol
    from common import paths as s2c_paths
    import kinematics as kin
    isaac_python = s2c_paths.get("ISAAC_PYTHON", G.ISAAC_PYTHON)
    scene_cfg = json.load(open(scene))
    q_home = np.asarray(scene_cfg["robot"]["home_q"], float)
    B = np.asarray(json.load(open(calib))["base_T_board"], float)
    board = board_layout(obj)

    timeline = open(os.path.join(out, "timeline.jsonl"), "a")
    rec = {"object": obj, "name": name, "scene": scene, "calib": calib, "timings": [], "log": []}

    def mark(frame, **kw):
        if "log" in kw:
            rec["log"].append(kw["log"])
            say(kw["log"])
        if "timing" in kw:
            rec["timings"].append(list(kw["timing"]))
        timeline.write(json.dumps(dict(frame=frame, **kw), ensure_ascii=False) + "\n")
        timeline.flush()

    say(f"啟動 Isaac Sim：{os.path.relpath(scene, ROOT)}")
    proc, slog = launch_sim(isaac_python, scene, out, args.port, args.gui)
    conn = None
    try:
        conn = protocol.connect(args.port)

        def call(cmd, blob=None, **kw):
            protocol.send(conn, dict(cmd=cmd, **kw), blob)
            h, b = protocol.recv(conn)
            if not h.get("ok"):
                raise RuntimeError(f"{cmd}: {h.get('error')}")
            return (h, b) if b is not None else h

        def phase(ph, text=""):
            return call("annotate", text=text, phase=ph)["frame"]

        # ---- 1 SAM-6D 輸入：場景 RGB-D + 已知 CAD ----
        f = phase("1 SAM-6D 輸入")
        mark(f, phase="1 SAM-6D 輸入", log="fr3-scan2cad 掃描場景：木紋桌、4 個 AprilTag、物件在標籤板中央")
        import cv2
        import io
        h, blob = call("scene_capture")
        z = np.load(io.BytesIO(blob))
        rgb_full, depth_full = z["rgb"], z["depth_mm"]
        K_full = np.asarray(h["K"], float)
        # SAM-6D 的輸入縮成 640x480（RGB 面積平均、深度取最近鄰才不會混到前後景），內參跟著縮
        sx, sy = SAM6D_SIZE[0] / rgb_full.shape[1], SAM6D_SIZE[1] / rgb_full.shape[0]
        rgb = cv2.resize(rgb_full, SAM6D_SIZE, interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth_full, SAM6D_SIZE, interpolation=cv2.INTER_NEAREST)
        K = np.diag([sx, sy, 1.0]) @ K_full
        K[0, 2], K[1, 2] = (K_full[0, 2] + 0.5) * sx - 0.5, (K_full[1, 2] + 0.5) * sy - 0.5
        sdir = os.path.join(out, "sam6d")
        os.makedirs(os.path.join(sdir, "scene"), exist_ok=True)
        cv2.imwrite(os.path.join(sdir, "scene", "rgb.png"), rgb[..., ::-1])
        cv2.imwrite(os.path.join(sdir, "scene", "depth.png"), depth)
        json.dump({"cam_K": K.ravel().tolist(), "depth_scale": float(h["depth_unit_mm"])},
                  open(os.path.join(sdir, "scene", "camera.json"), "w"), indent=1)
        shutil.copytree(os.path.join(sample, "cad"), os.path.join(sdir, "cad"), dirs_exist_ok=True)
        job = json.load(open(os.path.join(sample, "job.json")))
        job["name"] = obj
        job["scene"] = {"rgb": "scene/rgb.png", "depth": "scene/depth.png", "camera": "scene/camera.json"}
        json.dump(job, open(os.path.join(sdir, "job.json"), "w"), indent=1)
        valid = float((depth > 0).mean())
        say(f"場景 RGB-D {rgb.shape[1]}x{rgb.shape[0]}，有效深度 {valid * 100:.0f}%，深度 {depth[depth > 0].min()}–{depth.max()} mm")

        T_base_cam, tag_ids, rmse, tag_vis = scene_extrinsics(rgb_full, K_full, board, B)   # 標籤用全解析度
        os.makedirs(os.path.join(out, "calib"), exist_ok=True)
        cv2.imwrite(os.path.join(out, "calib", "scene_tags.jpg"), tag_vis[..., ::-1])
        json.dump({"K": K_full.tolist(), "resolution": [rgb_full.shape[1], rgb_full.shape[0]], "K_sam6d": K.tolist(),
                   "T_base_camera_opencv_m": T_base_cam.tolist(), "tags": tag_ids, "pnp_rmse_px": rmse,
                   "base_T_board": B.tolist(), "base_T_board_source": os.path.relpath(calib, ROOT)},
                  open(os.path.join(out, "calib", "scene_camera.json"), "w"), indent=1)
        say(f"場景相機外參：AprilTag {tag_ids} PnP（重投影 {rmse:.2f} px）+ {os.path.relpath(calib, ROOT)} 的 base_T_board")
        mark(f, log="起點：已有物件 CAD 與場景 RGB-D，輸入 SAM-6D", hold_s=HOLDS["1"])
        if args.capture_only:
            return

        # ---- 2 SAM-6D：分割 + 位姿 ----
        f = phase("2 SAM-6D")
        mark(f, phase="2 SAM-6D")
        t0 = time.time()
        res_dir = os.path.join(sdir, "result")
        with open(os.path.join(out, "sam6d.log"), "w") as lg:
            r = subprocess.run(["bash", os.path.join(FR3, "Run_SAM6D.sh"), os.path.join(sdir, "job.json"),
                                "--output", res_dir], stdout=lg, stderr=subprocess.STDOUT)
        dt_sam = time.time() - t0
        status = json.load(open(os.path.join(res_dir, "run_status.json"))) if os.path.isfile(
            os.path.join(res_dir, "run_status.json")) else {}
        if r.returncode != 0 or not status.get("completed"):
            raise RuntimeError(f"SAM-6D 沒有通過（看 {res_dir}/report.html、{out}/sam6d.log）")
        pose = json.load(open(os.path.join(res_dir, "pose.json")))
        T_cam_cad = np.asarray(pose["T_camera_cad_m"], float)
        T_base_cad = T_base_cam @ T_cam_cad
        v = pose.get("validation", {})
        say(f"SAM-6D：score {pose.get('score', 0):.2f}，深度殘差 {v.get('median_depth_residual_mm', float('nan')):.1f} mm，"
            f"IoU {v.get('mask_iou_approx', float('nan')):.2f}（{dt_sam:.1f} s）")
        mark(f, panel="validation", timing=["SAM-6D 位姿", round(dt_sam, 1)],
             log=f"SAM-6D 位姿估計（分割 + 位姿）{dt_sam:.1f} s", hold_s=HOLDS["2"])

        # 擺好位姿的 CAD（基座座標）-> 物體座標 = 基座軸向、原點在底面中心（接觸點程式的慣例）
        mesh = posed_cad(os.path.join(sdir, job["cad"]["path"]), job["cad"].get("units", "mm"), T_base_cad)
        lo, hi = mesh.bounds
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
        os.makedirs(os.path.join(out, "cad"), exist_ok=True)
        mesh.export(os.path.join(out, "cad", "object_base_frame.stl"))
        m_obj = mesh.copy()
        m_obj.vertices = (np.asarray(mesh.vertices) - c) * 1000.0
        m_obj.export(os.path.join(out, "cad", "object_cad_mm.stl"))

        # ---- 6 N5K3：接觸區域 ----
        f = phase("6 N5K3 生成夾取點")
        mark(f, phase="6 N5K3 生成夾取點")
        t0 = time.time()
        r = subprocess.run([P_PY, os.path.join(HERE, "prepare_contacts.py"), name, "--scan2cad", out, "--force"],
                           capture_output=True, text=True, env=dict(os.environ, THREE_CLAW_DATA=DATA))
        open(os.path.join(out, "contacts.log"), "w").write(r.stdout + r.stderr)
        if r.returncode != 0:
            raise RuntimeError(f"prepare_contacts.py 失敗（看 {out}/contacts.log）")
        dt_c = time.time() - t0
        cdir = os.path.join(DATA, "contact_regions", "multi_contact", name)
        man = json.load(open(os.path.join(cdir, "manifest.json"), encoding="utf-8"))
        regions = [int(cd["num_regions"]) for cd in man["candidates"]]
        mark(f, timing=["N5K3", round(dt_c, 1)], panel="contacts",
             log=f"N5K3：一次生成 {len(regions)} 組接觸區域（每組最多 3 區，區域數 {regions}）：{dt_c:.1f} s",
             hold_s=HOLDS["6"])

        # ---- 7 ADAPT ----
        f = phase("7 ADAPT 夾取確認")
        mark(f, phase="7 ADAPT 夾取確認")
        info = json.load(open(os.path.join(DATA, "objects", name, "object.json"), encoding="utf-8"))
        off = np.asarray(info["prepare"]["scan2cad"]["cad_offset_m"], float)   # p_物體 = off + p_CAD
        origin, R_obj, height = c - off, np.eye(3), float(hi[2] - lo[2])
        top_z = origin[2] + height
        cands = [(int(cd["candidate_id"]), os.path.join(cdir, cd["file"]), int(cd["num_regions"])) for cd in man["candidates"]]
        t0 = time.time()
        sel, alog = G.adapt_pick(G.load_planner(), cands, origin, R_obj, B, top_z, G.Reach(kin), q_home)
        dt_a = time.time() - t0
        if sel is None:
            raise RuntimeError("ADAPT：五組候選都沒有可達的夾法")
        p = sel["plan"]
        spread = p.get("spread") or {}
        a1, b1 = (spread["A_1_Joint"], spread["B_1_Joint"]) if spread else G.SPREAD_DEFAULT[p["mode"]]
        G.plan_figure(sel, os.path.join(out, "grasp_plan.png"))
        cl = sel["cloud"]
        np.savez(os.path.join(out, "contacts_vis.npz"), points_base=np.asarray(cl["points"]) + origin,
                 normals_base=np.asarray(cl["normals"]), region_ids=np.asarray(cl["region_ids"]),
                 contacts_base=np.array([np.asarray(p["contacts"][k]) + origin for k in "ABC" if k in p["contacts"]]))
        mark(f, timing=["ADAPT", round(dt_a, 1)], candidate=sel["candidate"],
             log=f"ADAPT 第 {sel['candidate']} 組：{p['n_regions']} 個接觸區域，規劃夾法 + 檢查手臂可達性",
             hold_s=HOLDS["7"])
        rec.update(candidate=sel["candidate"], adapt_log=alog, mode=p["mode"], n_regions=int(p["n_regions"]),
                   plan_index=sel["plan_index"], n_plans=sel["n_plans"], spread_deg=[float(a1), float(b1)],
                   object_origin_base=origin.tolist(), object_height_m=height, T_base_cad=T_base_cad.tolist(),
                   T_base_camera=T_base_cam.tolist(), grasp=sel["grasp"].tolist(), pre=sel["pre"].tolist(),
                   travel=sel["travel"].tolist(), sam6d=dict(score=pose.get("score"), validation=v))

        # ---- 8 夾取執行 ----
        poses = json.load(open(os.path.join(SCAN2CAD, "configs", "gripper_poses.json")))
        opn = {k: val for k, val in poses["open"].items() if not k.endswith("_1_Joint")}
        cls = {k: val for k, val in poses["closed"].items() if not k.endswith("_1_Joint")}
        t_g = time.time()

        def state(s):
            ph = f"8 夾取執行：{s}"
            mark(phase(ph), phase=ph)
            return ph

        ph = state("NP_JOINT_MOVE")
        q = np.asarray(call("get_joints")["q"])
        call("fingers", targets=opn, duration=1.2, phase=ph)
        call("move", waypoints=[sel["q_travel"].tolist()], durations=G.durations([sel["q_travel"]], q), phase=ph)
        ph = state("APPROACH")
        pts = [sel["travel"] + (sel["pre"] - sel["travel"]) * (k + 1) / len(sel["to_pre"]) for k in range(len(sel["to_pre"]))]
        call("move", waypoints=[w.tolist() for w in sel["to_pre"]],
             durations=G.cart_durations(pts, sel["travel"], G.LIN_SPEED), phase=ph)
        ph = state("PRESHAPE")
        call("fingers", targets=dict(opn, A_1_Joint=float(np.radians(a1)), B_1_Joint=float(np.radians(b1))),
             duration=1.0, phase=ph)
        ph = state("DESCEND")
        pts = [sel["pre"] + (sel["grasp"] - sel["pre"]) * (k + 1) / len(sel["descend"]) for k in range(len(sel["descend"]))]
        call("move", waypoints=[w.tolist() for w in sel["descend"]],
             durations=G.cart_durations(pts, sel["pre"], G.DESCEND_SPEED), phase=ph)
        ph = state("CLOSE")
        g = call("grip", open=opn, close=cls, phase=ph)
        touched = [n for n, j in g["joints"].items() if j["state"] in ("contact", "held")]
        say(f"閉合 {g['seconds']:.1f} s，碰到物體的關節：{touched}")
        ph = state("LIFT")
        pts = [sel["grasp"] + np.array([0, 0, G.LIFT_HEIGHT]) * (k + 1) / len(sel["lift"]) for k in range(len(sel["lift"]))]
        call("move", waypoints=[w.tolist() for w in sel["lift"]],
             durations=G.cart_durations(pts, sel["grasp"], G.LIN_SPEED), phase=ph)
        ph = f"9 抬升並保持 {HOLD_SEC:.0f} 秒"
        f_hold0 = phase(ph)
        mark(f_hold0, phase=ph)
        call("idle", seconds=HOLD_SEC)
        f_hold1 = phase(ph)
        dt_g = time.time() - t_g
        rec["grip"] = g
        n_frames = call("shutdown")["frames"]
        conn.close()
        conn = None
        proc.wait(timeout=300)
    finally:
        if conn is not None:
            try:
                call("shutdown")
            except Exception:
                pass
        if proc.poll() is None:
            time.sleep(5)
            proc.kill()
        slog.close()
    if args.capture_only:
        timeline.close()
        say(f"擷取完成：{sdir}/scene/、{out}/calib/scene_camera.json")
        return

    # ---- 結果（模擬真值，只用來判斷）----
    track = {json.loads(s)["frame"]: json.loads(s)["object_xyz"] for s in open(os.path.join(out, "sim_private", "object_track.jsonl"))}
    fr = sorted(track)
    z = np.array([track[k][2] for k in fr])
    rise = float(z[-1] - z[: max(1, len(z) // 10)].mean())

    def z_at(frame):
        return track[min(fr, key=lambda k: abs(k - frame))][2]

    slip = max(0.0, float(z_at(f_hold0) - z_at(f_hold1)))      # 保持期間物體往下掉多少（手不動）
    ok = rise >= G.LIFT_MIN_RISE
    rec["timings"].append(["夾取", round(dt_g, 1)])
    total = sum(t for _, t in rec["timings"])
    rec["result"] = dict(success=bool(ok), rise_m=rise, hold_s=HOLD_SEC, slip_mm=slip * 1000, total_s=round(total, 1),
                         final_object_xyz=track[fr[-1]])
    rec["evaluation"] = evaluate(out, mesh, T_base_cam)
    final = (f"{'成功' if ok else '失敗'}：抬升 {rise * 1000:.0f} mm，保持 {HOLD_SEC:.1f} s，滑移 {slip * 1000:.1f} mm"
             f" ｜ 合計 {total:.1f} s")
    rec["log"].append(final)
    timeline.write(json.dumps(dict(frame=n_frames - 1, phase="結果", timing=["夾取", round(dt_g, 1)], log=final,
                                   hold_s=HOLDS["result"]), ensure_ascii=False) + "\n")
    timeline.close()
    json.dump(rec, open(os.path.join(out, "result.json"), "w"), indent=1, ensure_ascii=False)
    say(final)
    e = rec["evaluation"]
    say(f"評估（模擬真值）：CAD 表面到真值 平均 {e['surface_dist_mean_mm']:.1f} mm / 95% {e['surface_dist_p95_mm']:.1f} mm，"
        f"中心 {e['bbox_center_err_mm']:.1f} mm；場景相機外參 {e.get('scene_camera_pos_err_mm', float('nan')):.1f} mm / "
        f"{e.get('scene_camera_rot_err_deg', float('nan')):.2f}° -> {out}/result.json")


if __name__ == "__main__":
    main()
