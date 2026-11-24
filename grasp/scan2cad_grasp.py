# ============================================================
# fr3-scan2cad 掃描完之後的夾取：同一個模擬世界（物體停在掃描結束的位置），夾取端只用掃描結果
#
#   掃描（scan2cad）           -> runs/<run>/calib/calibration.json（base_T_board）、cad/object_board_frame.stl
#   接觸點（程式）      -> grasp/prepare_contacts.py <名稱> --scan2cad runs/<run>（contact_regions/multi_contact/<名稱>/）
#   這支                        -> ADAPT 挑候選 / 夾法（npz_grasp_planner）-> IK（scan2cad 的 FR3 DH + 三爪 TCP）
#                                 -> 模擬器（sim_server.py --grasp --resume <run>）張開、接近、下降、閉合、抬起
#
# 用法（scan2cad 環境：要 cv2 / trimesh；Three_Claw_Project 根目錄）：
#   S=~/miniconda3/envs/scan2cad/bin/python
#   $S grasp/scan2cad_grasp.py baseball_scan --run runs/baseball
# 輸出 <run>/grasp/：rec/（錄影畫格）、plan.json（挑到的候選 / 夾法 / 關節角）、result.json（事後用模擬真值判斷有沒有抬起來）
#
# 跟 fr3_npz_contact_pick.py 一樣的地方：ADAPT 的挑法（seed 順序、>= 2 區、不放寬就有夾法的第一組）、規劃參數、
#   TCP 姿態（C 指閉合方向對齊）、目標點（grasp / pre / travel）、接觸偵測閉合（在 sim_server 的 grip）、抬起 0.15 m。
# 簡化的地方：沒有 preshape（手指全開直接下降）、沒有量測後重新規劃 / 側向校正、沒有 RMPflow 避障、
#   IK 用 scan2cad 的 DLS（不是 Lula），只檢查可達與關節不跳。
# ============================================================

import argparse
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))                 # Three_Claw_Project
DATA = os.path.abspath(os.path.expanduser(os.environ.get("THREE_CLAW_DATA", ROOT)))   # objects/、contact_regions/ 放哪（預設專案根目錄）
SCAN2CAD = os.path.join(ROOT, "scan2cad")
ISAAC_PYTHON = os.path.expanduser("~/isaacsim6.0.1/python.sh")   # scan2cad/.env 的 ISAAC_PYTHON 優先

# ---- 規劃（同 fr3_npz_contact_pick.py / compare_strategies_offline.py）----
MIN_REGIONS = MIN_PLAN_REGIONS = 2
REGION_FALLBACK = (1, "no_npz")
TOP_K, LAYOUTS = 8, ("symmetric", "parallel", "spread")
CONTACT_BACKS = (0.015, 0.0)         # 接觸點從指尖往指根移多少 (m)：先試 15 mm（夾深一點、用手指中段），
                                     #   這組候選沒有可達夾法（矮的物體指尖會撞桌）才退回指尖
FRICTION = 0.9                       # sim_server --grasp 的指墊 / 物體材質
SPREAD_DEFAULT = {"symmetric": (-30.0, 30.0), "parallel": (-90.0, 90.0)}   # A_1 / B_1（度），plan 沒給 spread 時
D_C = np.array([0.70711, -0.70711])  # C 指閉合方向（plan 座標 = TCP 的 (x, -y)），從 USD 的 C_3 轉軸算的
# ---- 目標點 / 速度（同 fr3_npz_contact_pick.py、fr3_ik_auto_pick.py）----
PRE_GRASP_CLEARANCE, TRAVEL_LIFT, TRAVEL_ABOVE_TOP = 0.05, 0.12, 0.052
LIFT_HEIGHT = 0.15
LIN_SPEED, DESCEND_SPEED, JOINT_SPEED = 0.10, 0.03, np.radians(45.0)
HOLD_SEC = 2.0
LIFT_MIN_RISE = 0.08                 # 事後判斷：物體原點（底面中心）至少抬高這麼多才算成功；物體被撞倒時原點也會升高幾 cm（杯子倒下 2.8 cm），門檻不能太低
# ---- 三爪 TCP：fr3_link8 -> fr3_hand 繞 z 轉 -45°，TCP 在 fr3_hand +z 0.1514 m（fr3_setup.py TCP_OFFSET_FROM_HAND）----
c45, s45 = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
TOOL = np.array([[c45, -s45, 0, 0], [s45, c45, 0, 0], [0, 0, 1, 0.1514], [0, 0, 0, 1.0]])
JOINT_MARGIN = np.radians(3.0)
MAX_STEP_JUMP = np.radians(30.0)


def load_planner():
    ns = {"__name__": "npz_grasp_planner", "__file__": os.path.join(HERE, "npz_grasp_planner.py")}
    with open(ns["__file__"], encoding="utf-8") as fh:
        exec(compile(fh.read(), ns["__file__"], "exec"), ns)
    return ns


def say(msg):
    print(f"[夾取] {msg}", flush=True)


# ------------------------------------------------------------
# 掃描結果 -> 物體在基座座標的位姿
# ------------------------------------------------------------
def object_pose_from_scan(run, info):
    """物體座標（底面中心、z 朝上，跟接觸點 npz 一樣）在基座的 (原點, 旋轉)。只用掃描自己估的東西：
    base_T_board（AprilTag 標定）、板座標的 mesh（對齊後的 CAD，或 --hull 時的 visual hull mesh）；object_cad_mm.stl 的原點 = CAD 底面中心、軸 = 板座標軸"""
    import trimesh
    B = np.asarray(json.load(open(os.path.join(run, "calib", "calibration.json")))["base_T_board"], float)
    sc = info["prepare"]["scan2cad"]
    m = trimesh.load(sc.get("board_mesh") or os.path.join(run, "cad", "object_board_frame.stl"), force="mesh")
    lo, hi = m.bounds
    c_board = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    off = np.asarray(info["prepare"]["scan2cad"]["cad_offset_m"], float)      # p_物體 = off + p_CAD
    origin = (B @ np.r_[c_board - off, 1.0])[:3]
    return origin, B[:3, :3], float(hi[2] - lo[2]), B


# ------------------------------------------------------------
# ADAPT + IK
# ------------------------------------------------------------
def tcp_rotation(plan):
    """同 fr3_npz_contact_pick.py 的 _np_rot_for：TCP z = 接近方向，C 指閉合方向 = plan 的 C 閉合方向"""
    a, e1, e2 = plan["approach"], plan["e1"], plan["e2"]
    u = plan["close_dirs"]["C"]
    al = np.arctan2(u @ e2, u @ e1) - np.arctan2(D_C[1], D_C[0])
    E1 = np.cos(al) * e1 + np.sin(al) * e2
    E2 = -np.sin(al) * e1 + np.cos(al) * e2
    return np.column_stack([E1, -E2, a])


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


class Reach:
    def __init__(self, kin):
        self.kin = kin
        self.lim = kin.LIMITS + np.array([JOINT_MARGIN, -JOINT_MARGIN])

    def solve(self, T, seed):
        q = self.kin.ik_multi(T, [seed], tool=TOOL, limits=self.lim)
        if q is None:
            return None
        Tq = self.kin.fk_link8(q) @ TOOL
        if np.linalg.norm(Tq[:3, 3] - T[:3, 3]) > 2e-3:
            return None
        return q

    def line(self, R, p0, p1, seed, step=0.01):
        """直線上每 step 一個 IK 解（前一個當種子），關節跳太多就算不可行"""
        n = max(1, int(np.ceil(np.linalg.norm(p1 - p0) / step)))
        qs, q = [], seed
        for k in range(1, n + 1):
            qn = self.solve(pose(R, p0 + (p1 - p0) * k / n), q)
            if qn is None or np.abs(qn - q).max() > MAX_STEP_JUMP:
                return None
            qs.append(qn)
            q = qn
        return qs


def targets(plan, top_z):
    """同 _np_targets：(夾取點, 預抓取點, 高處移動點)，基座座標"""
    a, g = plan["approach"], plan["gripper"]
    grasp = plan["center_w"] - a * g["pad_depth"]
    pre = grasp - a * (plan["depth"] + g["tip_extra"] + PRE_GRASP_CLEARANCE)
    travel = np.array([pre[0], pre[1], max(pre[2] + TRAVEL_LIFT, top_z + TRAVEL_ABOVE_TOP)])
    return grasp, pre, travel


def feasible(plan, origin, top_z, reach, q_home):
    plan = dict(plan, center_w=np.asarray(plan["center"]) + origin)
    R = tcp_rotation(plan)
    grasp, pre, travel = targets(plan, top_z)
    q_travel = reach.solve(pose(R, travel), q_home)
    if q_travel is None:
        return None, "高處移動點 IK 無解"
    to_pre = reach.line(R, travel, pre, q_travel)
    if to_pre is None:
        return None, "移動到預抓取點的直線上 IK 無解 / 關節跳"
    descend = reach.line(R, pre, grasp, to_pre[-1], step=0.005)
    if descend is None:
        return None, "下降路徑 IK 無解 / 關節跳"
    lift = reach.line(R, grasp, grasp + [0, 0, LIFT_HEIGHT], descend[-1], step=0.02)
    if lift is None:
        return None, "抬起路徑 IK 無解"
    return dict(plan=plan, R=R, grasp=grasp, pre=pre, travel=travel, q_travel=q_travel,
                to_pre=to_pre, descend=descend, lift=lift), "ok"


def adapt_pick(npz, cands, origin, R_obj, B, top_z, reach, q_home):
    """ADAPT（policy first）：seed 順序，>= MIN_REGIONS 區、不放寬就有「可達」夾法的第一組；都沒有才放寬"""
    log = []

    def plan_one(path, relax, cb):
        pl = npz["load_contact_npz"](path)
        cloud = dict(pl, points=pl["points"] @ R_obj.T, normals=pl["normals"] @ R_obj.T)
        kw = dict(table_z=float(B[2, 3] - origin[2]), base_rel=-origin, mode="npz_region", modes=LAYOUTS,
                  top_k=TOP_K, min_regions=MIN_PLAN_REGIONS, friction=FRICTION, gripper={"contact_back": cb})
        if relax == "no_npz":
            kw.update(mode="no_npz", min_regions=None)
        elif relax is not None:
            kw["min_regions"] = int(relax)
        return npz["plan_grasps"](cloud, **kw), cloud

    def first_reachable(plans):
        for i, p in enumerate(plans):
            ex, why = feasible(p, origin, top_z, reach, q_home)
            if ex is not None:
                return i, ex
        return None, None

    def plan_reachable(path, relax):
        """CONTACT_BACKS 依序試（先夾深），回傳 (plans, cloud, i, ex, cb)；都不可達 ex = None"""
        for cb in CONTACT_BACKS:
            plans, cloud = plan_one(path, relax, cb)
            i, ex = first_reachable(plans)
            if ex:
                break
        return plans, cloud, i, ex, cb

    for k, path, nreg in cands:
        if nreg < MIN_REGIONS:
            log.append(f"候選 {k}：{nreg} 區，略過")
            continue
        plans, cloud, i, ex, cb = plan_reachable(path, None)
        log.append(f"候選 {k}：{nreg} 區，{len(plans)} 個夾法" + (f"，第 {i + 1} 個可達" if ex else "，都不可達" if plans else "")
                   + (f"（接觸點在指尖後 {cb * 1000:.0f} mm）" if ex else ""))
        say(log[-1])
        if ex:
            return dict(candidate=k, file=path, relax=None, plan_index=i, n_plans=len(plans), contact_back=cb,
                        cloud=cloud, **ex), log
    for relax in REGION_FALLBACK:
        best = None
        for k, path, nreg in cands:
            if nreg < MIN_REGIONS:
                continue
            plans, cloud, i, ex, cb = plan_reachable(path, relax)
            if ex and (best is None or (ex["plan"]["n_regions"], ex["plan"]["score"]) > best[0]):
                best = ((ex["plan"]["n_regions"], ex["plan"]["score"]),
                        dict(candidate=k, file=path, relax=relax, plan_index=i, n_plans=len(plans), contact_back=cb,
                             cloud=cloud, **ex))
        log.append(f"放寬 {relax}：" + ("找到" if best else "沒有"))
        say(log[-1])
        if best:
            return best[1], log
    return None, log


# ------------------------------------------------------------
# 模擬器（scan2cad 的 RPC）
# ------------------------------------------------------------
def launch_sim(repo, scene, run, out, port, gui, rec_eye, rec_look):
    env = {k: v for k, v in os.environ.items()
           if k not in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_SHLVL", "PYTHONPATH", "PYTHONHOME")}
    env["PYTHONUNBUFFERED"] = "1"
    cmd = [ISAAC_PYTHON, os.path.join(repo, "sim", "sim_server.py"), "--scene", scene, "--out", out,
           "--port", str(port), "--grasp", "--resume", run] + (["--gui"] if gui else [])
    if rec_eye is not None:
        cmd += ["--rec-eye", *map(str, rec_eye)]
    if rec_look is not None:
        cmd += ["--rec-look", *map(str, rec_look)]
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "sim.log"), "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    for _ in range(900):
        if "[sim] READY" in open(os.path.join(out, "sim.log"), errors="ignore").read():
            return proc, log
        if proc.poll() is not None:
            sys.exit(f"[夾取] Isaac Sim 啟動失敗，看 {out}/sim.log")
        time.sleep(1)
    sys.exit("[夾取] Isaac Sim 15 分鐘還沒 READY")


def durations(qs, q0):
    out, prev = [], q0
    for q in qs:
        out.append(max(0.3, float(np.abs(np.asarray(q) - prev).max() / JOINT_SPEED)))
        prev = np.asarray(q)
    return out


def cart_durations(ps, p0, speed):
    out, prev = [], p0
    for p in ps:
        out.append(max(0.15, float(np.linalg.norm(p - prev) / speed)))
        prev = p
    return out


def plan_figure(sel, path, size=720):
    """接觸點雲（顏色 = 區域，灰 = 不屬於任何區域）+ 三指接觸點與接近方向，給影片疊圖（斜上方正交投影）"""
    import cv2
    cl, p = sel["cloud"], sel["plan"]
    P, rid = cl["points"], cl["region_ids"]
    az, el = np.radians(-60.0), np.radians(30.0)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    m = (P.min(0) + P.max(0)) / 2
    f = size * 0.36 / np.linalg.norm(P - m, axis=1).max()

    def proj(X):
        Q = (np.atleast_2d(X) - m) @ Rz.T @ Rx.T
        return np.c_[size / 2 + Q[:, 0] * f, size / 2 - Q[:, 2] * f].astype(int), Q[:, 1]

    img = np.full((size, size, 3), 255, np.uint8)
    pal = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (148, 103, 189), (140, 86, 75)]
    uv, depth = proj(P)
    for i in np.argsort(-depth):
        col = (190, 190, 190) if rid[i] < 0 else pal[rid[i] % len(pal)]
        cv2.circle(img, tuple(uv[i]), 4 if rid[i] >= 0 else 3, col[::-1], -1, cv2.LINE_AA)
    ctr, a = np.asarray(p["center"]), np.asarray(p["approach"])
    (u0, u1), _ = proj(np.stack([ctr - a * 0.075, ctr - a * 0.02]))
    cv2.arrowedLine(img, tuple(u0), tuple(u1), (0, 0, 0), 4, cv2.LINE_AA, tipLength=0.25)
    for name, col in zip("CAB", ((220, 40, 40), (30, 90, 220), (20, 150, 60))):
        (u,), _ = proj(np.asarray(p["contacts"][name]))
        cv2.circle(img, tuple(u), 13, col[::-1], -1, cv2.LINE_AA)
        cv2.circle(img, tuple(u), 13, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, name, (u[0] + 16, u[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col[::-1], 3, cv2.LINE_AA)
    cv2.imwrite(path, img)


def main():
    ap = argparse.ArgumentParser(description="scan2cad 掃描後的 ADAPT 夾取（同一個模擬世界）")
    ap.add_argument("name", help="prepare_contacts.py 用的物體名稱（objects/<名稱>/、contact_regions/multi_contact/<名稱>/）")
    ap.add_argument("--run", required=True, help="scan2cad 的 run 資料夾（掃描 + register 跑完）")
    ap.add_argument("--repo", default=SCAN2CAD, help="scan2cad 程式（預設本專案的 scan2cad/）")
    ap.add_argument("--scene", default=None, help="模擬世界的設定（只交給模擬器；預設 <repo>/configs/scenes/multi_<prompt>.json）")
    ap.add_argument("--out", default=None, help="預設 <run>/grasp")
    ap.add_argument("--port", type=int, default=6201)
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--plan-only", action="store_true", help="只規劃，不開模擬器")
    ap.add_argument("--closeup", action="store_true", help="錄影機靠近物體（預設用掃描場景的錄影機位置）")
    ap.add_argument("--rec-eye", nargs=3, type=float, default=None)
    ap.add_argument("--rec-look", nargs=3, type=float, default=None)
    args = ap.parse_args()
    run = os.path.abspath(os.path.expanduser(args.run))
    out = os.path.abspath(args.out or os.path.join(run, "grasp"))
    sys.path[:0] = [os.path.join(args.repo, "scan2cad"), args.repo]
    import kinematics as kin                      # scan2cad：FR3 規格書 DH + DLS IK
    from common import protocol
    from common import paths as s2c_paths           # 讀 scan2cad/.env
    global ISAAC_PYTHON
    ISAAC_PYTHON = s2c_paths.get("ISAAC_PYTHON", ISAAC_PYTHON)

    info = json.load(open(os.path.join(DATA, "objects", args.name, "object.json"), encoding="utf-8"))
    if "scan2cad" not in info.get("prepare", {}):
        sys.exit("[夾取] 這個物體不是用 --scan2cad 準備的")
    scan_cfg = json.load(open(os.path.join(run, "inputs_config", "scan.json")))
    q_home = np.asarray(scan_cfg["home_q"], float)
    origin, R_obj, height, B = object_pose_from_scan(run, info)
    top_z = origin[2] + height
    say(f"掃描估的物體原點（基座座標）{np.round(origin, 4)}，高 {height * 1000:.1f} mm")

    man = json.load(open(os.path.join(DATA, "contact_regions", "multi_contact", args.name, "manifest.json"), encoding="utf-8"))
    cdir = os.path.join(DATA, "contact_regions", "multi_contact", args.name)
    cands = [(int(c["candidate_id"]), os.path.join(cdir, c["file"]), int(c["num_regions"])) for c in man["candidates"]]
    npz = load_planner()
    reach = Reach(kin)
    t0 = time.time()
    sel, log = adapt_pick(npz, cands, origin, R_obj, B, top_z, reach, q_home)
    if sel is None:
        sys.exit("[夾取] ADAPT：五組候選都沒有可達的夾法")
    p = sel["plan"]
    spread = p.get("spread") or {}
    a1, b1 = (spread["A_1_Joint"], spread["B_1_Joint"]) if spread else SPREAD_DEFAULT[p["mode"]]
    say(f"ADAPT 用候選 {sel['candidate']}（{os.path.basename(sel['file'])}）的第 {sel['plan_index'] + 1} 個夾法："
        f"{p['mode']}，三指落在 {p['n_regions']} 區，傾斜 {p['tilt_deg']:.0f}°，A_1/B_1 {a1:.0f}/{b1:.0f}°"
        f"，接觸點在指尖後 {sel['contact_back'] * 1000:.0f} mm（規劃 {time.time() - t0:.1f} s）")
    os.makedirs(out, exist_ok=True)
    plan_figure(sel, os.path.join(out, "plan.png"))
    rec = dict(candidate=sel["candidate"], file=os.path.relpath(sel["file"], DATA), relax=sel["relax"],
               plan_index=sel["plan_index"], n_plans=sel["n_plans"], contact_back_m=sel["contact_back"], adapt_log=log, mode=p["mode"],
               n_regions=int(p["n_regions"]), score=float(p["score"]), tilt_deg=float(p["tilt_deg"]),
               spread_deg=[float(a1), float(b1)], object_origin_base=origin.tolist(), object_height_m=height,
               tcp_R=sel["R"].tolist(), grasp=sel["grasp"].tolist(), pre=sel["pre"].tolist(), travel=sel["travel"].tolist(),
               contacts_base={f: (np.asarray(v) + origin).tolist() for f, v in p["contacts"].items()},
               q_travel=sel["q_travel"].tolist())
    json.dump(rec, open(os.path.join(out, "plan.json"), "w"), indent=1, ensure_ascii=False)
    if args.plan_only:
        return

    poses = json.load(open(os.path.join(args.repo, "configs", "gripper_poses.json")))
    opn = {k: v for k, v in poses["open"].items() if not k.endswith("_1_Joint")}
    cls = {k: v for k, v in poses["closed"].items() if not k.endswith("_1_Joint")}
    scene = args.scene or os.path.join(args.repo, "configs", "scenes", f"multi_{scan_cfg['prompt'].replace(' ', '_')}.json")
    if args.closeup:                                   # 靠近物體的鏡頭；預設 = 掃描場景的錄影機（跟掃描影片同一個畫面）
        args.rec_eye = args.rec_eye or (origin + [0.55, -0.60, 0.40]).tolist()
        args.rec_look = args.rec_look or (origin + [-0.05, 0.0, 0.05]).tolist()
    if os.path.exists(os.path.join(out, "rec")):
        sys.exit(f"[夾取] {out} 已經有錄影（sim_server 會接著寫），換 --out 或先移走")
    proc, slog = launch_sim(args.repo, scene, run, out, args.port, args.gui, args.rec_eye, args.rec_look)
    try:
        conn = protocol.connect(args.port)

        def call(cmd, blob=None, **kw):
            protocol.send(conn, dict(cmd=cmd, **kw), blob)
            h, _ = protocol.recv(conn)
            if not h.get("ok"):
                raise RuntimeError(f"{cmd}: {h.get('error')}")
            return h

        ph = "10 夾取 Grasp (ADAPT)"
        img = open(os.path.join(out, "plan.png"), "rb").read()
        call("annotate", img, text=f"ADAPT：候選 {sel['candidate']}（{p['n_regions']} 區）{p['mode']}，"
                                   f"接觸點 = contact 生成", phase=ph, hold_s=2.5)
        q = np.asarray(call("get_joints")["q"])
        call("annotate", text="張開三指（剪刀角照夾法）", phase=ph)
        call("fingers", targets=dict(opn, A_1_Joint=float(np.radians(a1)), B_1_Joint=float(np.radians(b1))),
             duration=1.5, phase=ph)
        call("annotate", text="移到物體上方", phase=ph)
        call("move", waypoints=[sel["q_travel"].tolist()], durations=durations([sel["q_travel"]], q), phase=ph)
        call("annotate", text="接近預抓取點", phase=ph)
        pts = [sel["travel"] + (sel["pre"] - sel["travel"]) * (k + 1) / len(sel["to_pre"]) for k in range(len(sel["to_pre"]))]
        call("move", waypoints=[w.tolist() for w in sel["to_pre"]],
             durations=cart_durations(pts, sel["travel"], LIN_SPEED), phase=ph)
        call("annotate", text="慢慢下降到夾取點", phase=ph)
        pts = [sel["pre"] + (sel["grasp"] - sel["pre"]) * (k + 1) / len(sel["descend"]) for k in range(len(sel["descend"]))]
        call("move", waypoints=[w.tolist() for w in sel["descend"]],
             durations=cart_durations(pts, sel["pre"], DESCEND_SPEED), phase=ph)
        call("annotate", text="閉合：手指被擋住就停、再慢慢夾緊", phase=ph)
        g = call("grip", open=opn, close=cls, phase=ph)
        touched = [n for n, j in g["joints"].items() if j["state"] in ("contact", "held")]
        say(f"閉合 {g['seconds']:.1f} s，碰到物體的關節：{touched}")
        call("annotate", text=f"抬起 {LIFT_HEIGHT * 100:.0f} cm", phase=ph)
        pts = [sel["grasp"] + np.array([0, 0, LIFT_HEIGHT]) * (k + 1) / len(sel["lift"]) for k in range(len(sel["lift"]))]
        call("move", waypoints=[w.tolist() for w in sel["lift"]], durations=cart_durations(pts, sel["grasp"], LIN_SPEED),
             phase=ph)
        call("annotate", text=f"保持 {HOLD_SEC:.0f} 秒", phase=ph)
        call("idle", seconds=HOLD_SEC)
        rec["grip"] = g
        call("shutdown")
        conn.close()
        proc.wait(timeout=300)
    finally:
        if proc.poll() is None:
            time.sleep(5)
            proc.kill()
        slog.close()

    # 事後（模擬真值，只用來判斷結果、不回饋給夾取）
    track = [json.loads(s) for s in open(os.path.join(out, "sim_private", "object_track.jsonl"))]
    z = np.array([t["object_xyz"][2] for t in track])
    rise = float(z[-1] - z[: max(1, len(z) // 10)].mean())
    ok = rise >= LIFT_MIN_RISE
    rec["result"] = dict(success=bool(ok), rise_m=rise, final_object_xyz=track[-1]["object_xyz"])
    json.dump(rec, open(os.path.join(out, "result.json"), "w"), indent=1, ensure_ascii=False)
    say(("成功" if ok else "失敗") + f"：物體最後比一開始高 {rise * 100:.1f} cm -> {out}/result.json")


if __name__ == "__main__":
    main()
