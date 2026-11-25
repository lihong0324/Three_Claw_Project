# ============================================================
# 兩個流程的比較（用已經跑完的結果，不重跑）
#
#   原本流程（scan2cad）  test/full8/runs/<物體>/   腕部相機多視角 RGB -> visual hull + TRELLIS 生成 CAD -> 對齊 -> N5K3 -> ADAPT 夾取
#   流程一（SAM-6D）     runs/sam6d_<物體>/         已知 CAD + 一張場景 RGB-D -> SAM-6D 位姿 -> N5K3 -> ADAPT 夾取（場景相機 0.94 m）
#                        runs/sam6d_<物體>_near/    同上，場景相機拉近到 0.57 m（sam6d_<物體>_near.json；results.json 的 "sam6d_near"）
#
# 指標（兩邊同一套，模擬真值只在這裡事後使用）：
#   位姿 / 形狀  擺好的 CAD（基座座標）跟真值網格的雙向表面距離：
#                估計 -> 真值（準確度：CAD 表面離真實表面多遠）、真值 -> 估計（完整度：真實表面有沒有被涵蓋）
#                這個指標不受對稱影響，也適用於形狀不是真值網格的生成 CAD
#                中心誤差（軸對齊包圍盒中心）、尺寸誤差（包圍盒三邊）
#   夾取        成功（物體原點抬高 >= 8 cm）、抬升高度、保持期間的滑移
#   時間        各步驟秒數（Isaac Sim 啟動不計入步驟）
#
# 用法（scan2cad 環境：trimesh / scipy）：
#   ~/miniconda3/envs/scan2cad/bin/python compare/compare_flows.py   -> compare/results.json、compare/report.md
#   ~/miniconda3/envs/scan2cad/bin/python compare/compare_flows.py --ctrl runs/ctrl
#       控制變因固定的版本（compare/run_controlled.sh：同一個場景檔、同一份標定、同一組種子）-> runs/ctrl/results.json
# ============================================================

import json
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
OBJECTS = ["banana", "baseball", "cookie_box", "mug", "mustard_bottle", "power_drill", "rubiks_cube", "soup_can"]
SCAN = os.path.join(ROOT, "test", "full8")
N_SAMPLES = 30000


def quat_R(w, x, y, z):
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def gt_mesh(run, at_capture):
    """真值網格（基座 = 世界座標）。流程一：換到擷取 RGB-D 當下的位置；原本流程：掃描結束時（夾取從這裡接著做）"""
    import trimesh
    W = np.load(os.path.join(run, "sim_private", "object_mesh_world.npz"))
    V = np.asarray(W["vertices"], float)
    if at_capture:
        gt = json.load(open(os.path.join(run, "sim_private", "ground_truth.json")))
        end = np.asarray(gt["object_world_from_local_end"], float)
        cap = json.load(open(os.path.join(run, "sim_private", "scene_capture_object_pose.json")))
        Re = end[:3, :3] / np.linalg.norm(end[:3, :3], axis=0)
        V = (V - end[:3, 3]) @ Re @ quat_R(*cap["quat_wxyz"]).T + np.asarray(cap["pos"])
    return trimesh.Trimesh(V, W["faces"], process=False)


def surface_metrics(est, gt):
    from scipy.spatial import cKDTree
    a = np.asarray(est.sample(N_SAMPLES, seed=0))   # 固定取樣：同一組結果每次算出一樣的數字
    b = np.asarray(gt.sample(N_SAMPLES, seed=1))
    d_ab = cKDTree(b).query(a)[0] * 1000
    d_ba = cKDTree(a).query(b)[0] * 1000
    ce, cg = (est.bounds[0] + est.bounds[1]) / 2, (gt.bounds[0] + gt.bounds[1]) / 2
    se, sg = est.bounds[1] - est.bounds[0], gt.bounds[1] - gt.bounds[0]
    return {"est_to_gt_mean_mm": float(d_ab.mean()), "est_to_gt_p95_mm": float(np.percentile(d_ab, 95)),
            "gt_to_est_mean_mm": float(d_ba.mean()), "gt_to_est_p95_mm": float(np.percentile(d_ba, 95)),
            "center_err_mm": float(np.linalg.norm(ce - cg) * 1000),
            "size_err_mm": [float(v) for v in (se - sg) * 1000], "gt_size_mm": [float(v) for v in sg * 1000]}


def hold_slip(gdir, hold_text_prefix):
    """保持期間（手不動）物體往下掉多少 mm：保持開始那格 -> 最後一格"""
    ev = [json.loads(s) for s in open(os.path.join(gdir, "rec", "events.jsonl"), encoding="utf-8") if s.strip()]
    f0 = next((e["frame"] for e in ev if (e.get("text") or "").startswith(hold_text_prefix)
               or (e.get("phase") or "").startswith(hold_text_prefix)), None)
    tr = [json.loads(s) for s in open(os.path.join(gdir, "sim_private", "object_track.jsonl"))]
    if f0 is None or not tr:
        return None
    z0 = min(tr, key=lambda t: abs(t["frame"] - f0))["object_xyz"][2]
    return max(0.0, (z0 - tr[-1]["object_xyz"][2]) * 1000)


def scan2cad_times(log):
    s = open(log, encoding="utf-8").read()
    t = {"scan": 0, "trellis": 0, "register": 0}
    for kind, sec in re.findall(r"=== (brain|trellis|register)[^\n]*exit \d+ in (\d+)s", s):
        t["scan" if kind == "brain" else kind] += int(sec)
    t["trellis_runs"] = len(re.findall(r"=== trellis[^\n]*exit \d+ in", s))
    m = re.search(r"完成：prepare, contacts（(\d+) s）", s)
    t["contacts"] = int(m.group(1)) if m else None
    m = re.search(r"（規劃 ([\d.]+) s）", s)
    t["adapt"] = float(m.group(1)) if m else None
    m = re.search(r"完成（(\d+) s）", s)
    t["total_wall"] = int(m.group(1)) if m else None
    return t


def flow_scan2cad(o, run=None, log=None):
    import trimesh
    run = run or os.path.join(SCAN, "runs", o)
    est = trimesh.load(os.path.join(run, "cad", "object_robot_base_frame.stl"), force="mesh")
    ps = json.load(open(os.path.join(run, "cad", "pose_and_scale.json")))
    res = json.load(open(os.path.join(run, "grasp", "result.json"), encoding="utf-8"))
    return {"pose": surface_metrics(est, gt_mesh(run, False)), "silhouette_iou": ps.get("silhouette_iou_mean"),
            "grasp": {"success": res["result"]["success"], "rise_mm": res["result"]["rise_m"] * 1000,
                      "slip_mm": hold_slip(os.path.join(run, "grasp"), "保持"), "hold_s": 2.0,
                      "candidate": res["candidate"], "mode": res["mode"], "n_regions": res["n_regions"],
                      "relax": res.get("relax")},
            "times": scan2cad_times(log or os.path.join(SCAN, "logs", f"{o}.log"))}


def flow_sam6d(o, suffix="", run=None):
    import trimesh
    run = run or os.path.join(ROOT, "runs", f"sam6d_{o}{suffix}")
    est = trimesh.load(os.path.join(run, "cad", "object_base_frame.stl"), force="mesh")
    pose = json.load(open(os.path.join(run, "sam6d", "result", "pose.json")))
    out = {"pose": surface_metrics(est, gt_mesh(run, True)), "sam6d_score": pose.get("score"),
           "sam6d_mask_iou": pose.get("validation", {}).get("mask_iou_approx")}
    rp = os.path.join(run, "result.json")
    if os.path.isfile(rp):
        r = json.load(open(rp, encoding="utf-8"))
        out["grasp"] = {"success": r["result"]["success"], "rise_mm": r["result"]["rise_m"] * 1000,
                        "slip_mm": r["result"]["slip_mm"], "hold_s": r["result"]["hold_s"], "candidate": r["candidate"],
                        "mode": r["mode"], "n_regions": r["n_regions"]}
        out["times"] = {k: v for k, v in r["timings"]}
        out["scene_camera_err"] = {k: r["evaluation"].get(k) for k in ("scene_camera_pos_err_mm", "scene_camera_rot_err_deg")}
    else:
        note = ("ADAPT：五組候選都沒有可達的夾法（SAM-6D 分割只抓到一格貼紙，位姿錯）" if (o, suffix, run) == ("rubiks_cube", "", None)
                else "沒有 result.json，流程沒有跑到夾取結束（見 timeline.jsonl）")
        out["grasp"] = {"success": False, "note": note}
        tl = [json.loads(s) for s in open(os.path.join(run, "timeline.jsonl"), encoding="utf-8") if s.strip()]
        out["times"] = {e["timing"][0]: e["timing"][1] for e in tl if e.get("timing")}
    return out


def sam6d_repeat(a, b):
    """同一個場景相機拍兩次、各跑一次 SAM-6D：輸入影像差多少、相機座標下的位姿差多少"""
    from PIL import Image
    out = {}
    for f in ("rgb", "depth"):
        x = np.asarray(Image.open(os.path.join(a, "sam6d", "scene", f"{f}.png")), float)
        y = np.asarray(Image.open(os.path.join(b, "sam6d", "scene", f"{f}.png")), float)
        out[f"{f}_mean_abs"], out[f"{f}_max_abs"] = float(np.abs(x - y).mean()), float(np.abs(x - y).max())
    pa, pb = (json.load(open(os.path.join(r, "sam6d", "result", "pose.json"))) for r in (a, b))
    Ra, Rb = np.asarray(pa["R"], float), np.asarray(pb["R"], float)
    out["dt_mm"] = float(np.linalg.norm(np.asarray(pa["t_mm"], float) - np.asarray(pb["t_mm"], float)))
    out["dR_deg"] = float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))
    return out


def fmt(v, d=1):
    return "–" if v is None else f"{v:.{d}f}"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctrl", default=None, help="compare/run_controlled.sh 的輸出（例如 runs/ctrl）：兩邊同場景、同標定、同種子；"
                    "結果寫到那個資料夾的 results.json / report_tables.md")
    args = ap.parse_args()
    if args.ctrl:
        C = os.path.abspath(args.ctrl)
        objs = [o for o in OBJECTS if os.path.isdir(os.path.join(C, f"scan2cad_{o}")) and os.path.isdir(os.path.join(C, f"sam6d_{o}"))]
        res = {o: {"scan2cad": flow_scan2cad(o, os.path.join(C, f"scan2cad_{o}"), os.path.join(C, "logs", f"scan2cad_{o}.log")),
                   "sam6d": flow_sam6d(o, run=os.path.join(C, f"sam6d_{o}"))} for o in objs}
        for o in objs:                      # 重跑一致性：之前 runs/sam6d_<物體>_cam562（同場景、同相機，只有標定檔不同）
            prev = os.path.join(ROOT, "runs", f"sam6d_{o}_cam562")
            if os.path.isdir(prev):
                res[o]["sam6d_prev"] = flow_sam6d(o, run=prev)
                res[o]["sam6d_repeat"] = sam6d_repeat(prev, os.path.join(C, f"sam6d_{o}"))
        dst = C
    else:
        res = {o: {"scan2cad": flow_scan2cad(o), "sam6d": flow_sam6d(o)} for o in OBJECTS}
        for o in OBJECTS:                      # 近鏡頭（有跑才加）
            if os.path.isdir(os.path.join(ROOT, "runs", f"sam6d_{o}_near")):
                res[o]["sam6d_near"] = flow_sam6d(o, "_near")
        if os.path.isdir(os.path.join(ROOT, "runs", "sam6d_rubiks_cube_near_v1")):   # 魔術方塊：相機再近 8 mm 的那一次
            res["rubiks_cube"]["sam6d_near_v1"] = flow_sam6d("rubiks_cube", "_near_v1")
        dst = HERE
    json.dump(res, open(os.path.join(dst, "results.json"), "w"), indent=1, ensure_ascii=False)
    L = []
    L.append("| 物體 | 原本：CAD→真值 平均 / 95% | 原本：真值→CAD 平均 / 95% | 原本：中心 | 流程一：CAD→真值 平均 / 95% | 流程一：真值→CAD 平均 / 95% | 流程一：中心 |")
    L.append("|---|---|---|---|---|---|---|")
    for o, r in res.items():
        a, b = r["scan2cad"]["pose"], r["sam6d"]["pose"]
        L.append(f"| {o} | {fmt(a['est_to_gt_mean_mm'])} / {fmt(a['est_to_gt_p95_mm'])} | {fmt(a['gt_to_est_mean_mm'])} / "
                 f"{fmt(a['gt_to_est_p95_mm'])} | {fmt(a['center_err_mm'])} | {fmt(b['est_to_gt_mean_mm'])} / "
                 f"{fmt(b['est_to_gt_p95_mm'])} | {fmt(b['gt_to_est_mean_mm'])} / {fmt(b['gt_to_est_p95_mm'])} | {fmt(b['center_err_mm'])} |")
    L.append("")
    L.append("| 物體 | 原本：夾取 | 原本：抬升 / 滑移 mm | 原本：ADAPT | 流程一：夾取 | 流程一：抬升 / 滑移 mm | 流程一：ADAPT |")
    L.append("|---|---|---|---|---|---|---|")
    for o, r in res.items():
        a, b = r["scan2cad"]["grasp"], r["sam6d"]["grasp"]

        def g(x):
            if "rise_mm" not in x:
                return "失敗", "–", "沒有可達夾法"
            return ("成功" if x["success"] else "失敗", f"{x['rise_mm']:.0f} / {fmt(x['slip_mm'])}",
                    f"第 {x['candidate']} 組 {x['mode']} {x['n_regions']} 區")
        L.append(f"| {o} | " + " | ".join(g(a)) + " | " + " | ".join(g(b)) + " |")
    L.append("")
    L.append("| 物體 | 原本：掃描 / TRELLIS / 對齊 / N5K3 / ADAPT（s） | 原本：整條（含 Isaac 啟動）| 流程一：SAM-6D / N5K3 / ADAPT / 夾取（s） |")
    L.append("|---|---|---|---|")
    for o, r in res.items():
        t, u = r["scan2cad"]["times"], r["sam6d"]["times"]
        tr = f"{t['trellis']}" + (f"（{t['trellis_runs']} 次）" if t["trellis_runs"] > 1 else "")
        L.append(f"| {o} | {t['scan']} / {tr} / {t['register']} / {t['contacts']} / {fmt(t['adapt'])} | {t['total_wall']} | "
                 + " / ".join(fmt(u.get(k)) for k in ("SAM-6D 位姿", "N5K3", "ADAPT", "夾取")) + " |")
    open(os.path.join(dst, "report_tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")   # report.md 的三張表
    print("\n".join(L))


if __name__ == "__main__":
    main()
