# ============================================================
# 重跑一致性：同樣的控制變因跑好幾輪（compare/run_controlled.sh 的 OUT=runs/ctrl、runs/ctrl_rep2、...），
# 逐段比較每一輪，看差異從哪一段開始出現。
#
#   原本流程（scan2cad）  拍照姿勢（關節角） -> 照片 -> 遮罩 -> visual hull -> TRELLIS（種子、IoU）-> 位姿 -> 接觸點 -> 夾取
#   流程一（SAM-6D）     場景 RGB / 深度 -> 位姿（相機座標）-> 接觸點 -> 夾取
#
# 跟第一輪（基準）比；「完全相同」= 數值差 0（影像逐像素、npz 逐元素）。
# 用法（scan2cad 環境：trimesh / scipy / PIL；先對每一輪跑過 compare_flows.py --ctrl <輪>）：
#   ~/miniconda3/envs/scan2cad/bin/python compare/repeatability.py runs/ctrl runs/ctrl_rep2 runs/ctrl_rep3
#   -> compare/repeatability.md、compare/repeatability.json
# ============================================================

import argparse
import json
import sys
import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OBJECTS = ["banana", "baseball", "cookie_box", "mug", "mustard_bottle", "power_drill", "rubiks_cube", "soup_can"]


def img(p):
    return np.asarray(Image.open(p)).astype(float)


def img_diff(a, b):
    """兩張影像：平均絕對差、不同像素比例（任一通道不同就算）"""
    x, y = img(a), img(b)
    if x.shape != y.shape:
        return {"mean": None, "frac": None}
    d = np.abs(x - y)
    return {"mean": float(d.mean()), "frac": float((d.reshape(d.shape[0], d.shape[1], -1).max(-1) > 0).mean())}


def mask_iou(a, b):
    x, y = img(a) > 127, img(b) > 127
    if x.shape != y.shape:
        return None
    u = (x | y).sum()
    return float((x & y).sum() / u) if u else 1.0


def same_npz(a, b):
    x, y = np.load(a), np.load(b)
    return set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files)


def rot_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(np.asarray(Ra).T @ np.asarray(Rb)) - 1) / 2, -1, 1))))


def contacts_same(r0, r, name):
    d0 = os.path.join(r0, "contact_regions", "multi_contact", name)
    d = os.path.join(r, "contact_regions", "multi_contact", name)
    f0 = sorted(f for f in os.listdir(d0) if f.endswith(".npz"))
    f = sorted(f for f in os.listdir(d) if f.endswith(".npz"))
    return f0 == f and all(same_npz(os.path.join(d0, x), os.path.join(d, x)) for x in f0)


def scan2cad_round(rd, o):
    run = os.path.join(rd, f"scan2cad_{o}")
    views = json.load(open(os.path.join(run, "views", "views.json")))["views"]
    ps = json.load(open(os.path.join(run, "cad", "pose_and_scale.json")))
    tr = json.load(open(os.path.join(run, "trellis_attempts.json")))
    g = json.load(open(os.path.join(run, "grasp", "result.json"), encoding="utf-8"))
    res = json.load(open(os.path.join(rd, "results.json"), encoding="utf-8"))[o]["scan2cad"]
    return {"run": run, "views": {v["id"]: np.asarray(v["q"], float) for v in views},
            "trellis": [(a["seed"], a["silhouette_iou"]) for a in tr["attempts"]], "kept_seed": tr["kept_seed"],
            "iou": ps["silhouette_iou_mean"], "T": np.asarray(ps["pose_robot_base"]["T"], float),
            "dims": np.asarray(ps["dimensions_m_oriented"], float),
            "err": res["pose"]["est_to_gt_mean_mm"], "center": res["pose"]["center_err_mm"],
            "success": g["result"]["success"], "rise": g["result"]["rise_m"] * 1000, "cand": g["candidate"], "mode": g["mode"]}


def sam6d_round(rd, o):
    run = os.path.join(rd, f"sam6d_{o}")
    p = json.load(open(os.path.join(run, "sam6d", "result", "pose.json")))
    r = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
    rj = os.path.join(rd, "results.json")
    if os.path.isfile(rj):
        res = json.load(open(rj, encoding="utf-8"))[o]["sam6d"]
    else:                                  # 只跑流程一的輪（沒有 compare_flows.py --ctrl 的 results.json）：同一套評估
        sys.path.insert(0, HERE)
        import compare_flows
        res = compare_flows.flow_sam6d(o, run=run)
    return {"run": run, "R": np.asarray(p["R"], float), "t": np.asarray(p["t_mm"], float), "score": p["score"],
            "err": res["pose"]["est_to_gt_mean_mm"], "success": r["result"]["success"], "rise": r["result"]["rise_m"] * 1000,
            "cand": r["candidate"], "mode": r["mode"]}


def compare_scan2cad(rounds, o):
    base = scan2cad_round(rounds[0], o)
    out = []
    for rd in rounds[1:]:
        r = scan2cad_round(rd, o)
        ids = [i for i in base["views"] if i in r["views"]]
        dq = max((float(np.abs(base["views"][i] - r["views"][i]).max()) for i in ids), default=None)
        photos = [img_diff(os.path.join(base["run"], "views", f"{i}_rgb.png"), os.path.join(r["run"], "views", f"{i}_rgb.png")) for i in ids]
        masks = [mask_iou(os.path.join(base["run"], "views", f"{i}_mask.png"), os.path.join(r["run"], "views", f"{i}_mask.png")) for i in ids]
        T0, T1 = base["T"], r["T"]
        out.append({
            "round": rd, "same_view_ids": sorted(base["views"]) == sorted(r["views"]),
            "view_q_max_diff_rad": dq,
            "photo_mean_abs": max(p["mean"] for p in photos) if photos else None,
            "photo_diff_frac": max(p["frac"] for p in photos) if photos else None,
            "mask_iou_min": min(m for m in masks if m is not None) if masks else None,
            "trellis_seeds": [s for s, _ in r["trellis"]], "trellis_seeds_base": [s for s, _ in base["trellis"]],
            "kept_seed": r["kept_seed"], "kept_seed_base": base["kept_seed"],
            "iou": r["iou"], "iou_base": base["iou"],
            "pose_dt_mm": float(np.linalg.norm(T0[:3, 3] - T1[:3, 3]) * 1000),
            "pose_dR_deg": rot_deg(T0[:3, :3] / np.linalg.norm(T0[:3, :3], axis=0), T1[:3, :3] / np.linalg.norm(T1[:3, :3], axis=0)),
            "dims_max_diff_mm": float(np.abs(base["dims"] - r["dims"]).max() * 1000),
            "err": r["err"], "err_base": base["err"], "center": r["center"], "center_base": base["center"],
            "contacts_identical": contacts_same(rounds[0], rd, f"{o}_scan"),
            "success": r["success"], "success_base": base["success"], "rise": r["rise"], "rise_base": base["rise"],
            "cand": r["cand"], "cand_base": base["cand"], "mode": r["mode"], "mode_base": base["mode"]})
    return out


def compare_sam6d(rounds, o):
    base = sam6d_round(rounds[0], o)
    out = []
    for rd in rounds[1:]:
        r = sam6d_round(rd, o)
        sd = lambda f: os.path.join(base["run"], "sam6d", "scene", f), lambda f: os.path.join(r["run"], "sam6d", "scene", f)
        out.append({
            "round": rd, "rgb": img_diff(sd[0]("rgb.png"), sd[1]("rgb.png")), "depth": img_diff(sd[0]("depth.png"), sd[1]("depth.png")),
            "pose_dt_mm": float(np.linalg.norm(base["t"] - r["t"])), "pose_dR_deg": rot_deg(base["R"], r["R"]),
            "score": r["score"], "score_base": base["score"], "err": r["err"], "err_base": base["err"],
            "contacts_identical": contacts_same(rounds[0], rd, f"{o}_sam6d"),
            "success": r["success"], "success_base": base["success"], "rise": r["rise"], "rise_base": base["rise"],
            "cand": r["cand"], "cand_base": base["cand"], "mode": r["mode"], "mode_base": base["mode"]})
    return out


def f(v, d=2):
    return "–" if v is None else f"{v:.{d}f}"


def yn(b):
    return "相同" if b else "**不同**"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rounds", nargs="+", help="第一個是基準，例如 runs/ctrl runs/ctrl_rep2 runs/ctrl_rep3")
    ap.add_argument("--out", default="repeatability", help="compare/<名稱>.md / .json")
    a = ap.parse_args()
    rounds = [os.path.abspath(r) for r in a.rounds]
    has = lambda flow, o: all(os.path.isdir(os.path.join(r, f"{flow}_{o}")) for r in rounds)   # 只跑一個流程的輪也可以
    res = {o: {"scan2cad": compare_scan2cad(rounds, o) if has("scan2cad", o) else [],
               "sam6d": compare_sam6d(rounds, o) if has("sam6d", o) else []} for o in OBJECTS}
    json.dump(res, open(os.path.join(HERE, a.out + ".json"), "w"), indent=1, ensure_ascii=False, default=float)

    names = [os.path.relpath(r, os.path.dirname(HERE)) for r in rounds]
    L = [f"基準：`{names[0]}`；比較：" + "、".join(f"`{n}`" for n in names[1:]), ""]
    L.append("### 原本流程（scan2cad）")
    L.append("")
    L.append("| 物體 | 輪 | 拍照姿勢 最大差 rad | 照片 不同像素 / 平均差 | 遮罩 IoU 最低 | TRELLIS 種子（保留） | 輪廓 IoU | 位姿差 mm / ° | 尺寸差 mm | 誤差 mm | 接觸點 | 夾取 | 抬升 mm | ADAPT |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for o, r in res.items():
        for x in r["scan2cad"]:
            n = os.path.relpath(x["round"], os.path.dirname(HERE))
            L.append(f"| {o} | {n} | {f(x['view_q_max_diff_rad'], 4)} | {f(x['photo_diff_frac'] * 100 if x['photo_diff_frac'] is not None else None, 1)}% / {f(x['photo_mean_abs'])} | "
                     f"{f(x['mask_iou_min'], 4)} | {x['trellis_seeds_base']}（{x['kept_seed_base']}）→ {x['trellis_seeds']}（{x['kept_seed']}） | "
                     f"{f(x['iou_base'], 3)} → {f(x['iou'], 3)} | {f(x['pose_dt_mm'])} / {f(x['pose_dR_deg'])} | {f(x['dims_max_diff_mm'])} | "
                     f"{f(x['err_base'], 1)} → {f(x['err'], 1)} | {yn(x['contacts_identical'])} | "
                     f"{'成功' if x['success_base'] else '失敗'} → {'成功' if x['success'] else '失敗'} | {x['rise_base']:.0f} → {x['rise']:.0f} | "
                     f"{x['cand_base']} {x['mode_base']} → {x['cand']} {x['mode']} |")
    L.append("")
    L.append("### 流程一（SAM-6D）")
    L.append("")
    L.append("| 物體 | 輪 | RGB 不同像素 / 平均差 | 深度 不同像素 | 位姿差 mm / °（相機座標） | score | 誤差 mm | 接觸點 | 夾取 | 抬升 mm | ADAPT |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for o, r in res.items():
        for x in r["sam6d"]:
            n = os.path.relpath(x["round"], os.path.dirname(HERE))
            L.append(f"| {o} | {n} | {f(x['rgb']['frac'] * 100, 1)}% / {f(x['rgb']['mean'])} | {f(x['depth']['frac'] * 100, 2)}% | "
                     f"{f(x['pose_dt_mm'])} / {f(x['pose_dR_deg'])} | {f(x['score_base'], 3)} → {f(x['score'], 3)} | {f(x['err_base'], 1)} → {f(x['err'], 1)} | "
                     f"{yn(x['contacts_identical'])} | {'成功' if x['success_base'] else '失敗'} → {'成功' if x['success'] else '失敗'} | "
                     f"{x['rise_base']:.0f} → {x['rise']:.0f} | {x['cand_base']} {x['mode_base']} → {x['cand']} {x['mode']} |")
    open(os.path.join(HERE, a.out + ".md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
