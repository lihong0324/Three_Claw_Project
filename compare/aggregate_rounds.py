# ============================================================
# 最終報告：把 N 輪（compare/run_rounds.sh -> runs/final_r1..r5）的結果整理成每個物體、每個流程的統計
#   夾取：N 輪成功幾次、每輪成敗
#   位姿 / 形狀：CAD→真值、真值→CAD 平均誤差、中心誤差 -> N 輪的平均、最小、最大
#   時間：各步驟 N 輪平均
# 用法（scan2cad 環境）：
#   ~/miniconda3/envs/scan2cad/bin/python compare/aggregate_rounds.py runs/final_r1 ... runs/final_r5
#   -> compare/final_summary.json、compare/final_summary.md
# ============================================================
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OBJECTS = ["banana", "baseball", "cookie_box", "mug", "mustard_bottle", "power_drill", "rubiks_cube", "soup_can"]
FLOWS = ["scan2cad", "sam6d"]
POSE = ["est_to_gt_mean_mm", "gt_to_est_mean_mm", "center_err_mm"]


def stat(v):
    v = [x for x in v if x is not None]
    return {"mean": float(np.mean(v)), "min": float(np.min(v)), "max": float(np.max(v)), "all": v} if v else None


def main():
    rounds = sys.argv[1:]
    R = [json.load(open(os.path.join(r, "results.json"), encoding="utf-8")) for r in rounds]
    out = {"rounds": rounds, "objects": {}}
    for o in OBJECTS:
        out["objects"][o] = {}
        for fl in FLOWS:
            ents = [r[o][fl] for r in R]
            succ = [bool(e["grasp"].get("success")) for e in ents]
            d = {"success": succ, "n_success": sum(succ),
                 "rise_mm": [e["grasp"].get("rise_mm") for e in ents]}
            for k in POSE:
                d[k] = stat([e["pose"][k] for e in ents])
            ts = [e["times"] for e in ents]
            d["times"] = {k: float(np.mean([t[k] for t in ts if t.get(k) is not None]))
                          for k in ts[0] if isinstance(ts[0][k], (int, float))}
            if fl == "scan2cad":
                d["trellis_runs"] = [t["trellis_runs"] for t in ts]
            out["objects"][o][fl] = d
    tot = {fl: [sum(out["objects"][o][fl]["success"][i] for o in OBJECTS) for i in range(len(R))] for fl in FLOWS}
    out["per_round_success"] = tot
    json.dump(out, open(os.path.join(HERE, "final_summary.json"), "w"), indent=1, ensure_ascii=False)

    n = len(R)
    L = [f"{n} 輪：" + "、".join(f"`{r}`" for r in rounds), ""]
    L.append(f"每輪成功數：原本流程 {tot['scan2cad']}（共 {sum(tot['scan2cad'])}/{8 * n}），"
             f"流程一 {tot['sam6d']}（共 {sum(tot['sam6d'])}/{8 * n}）")
    L.append("")
    L.append(f"| 物體 | 原本：成功 / {n} | 原本：CAD→真值 平均（最小–最大）mm | 原本：中心 mm | "
             f"流程一：成功 / {n} | 流程一：CAD→真值 平均（最小–最大）mm | 流程一：中心 mm |")
    L.append("|---|---|---|---|---|---|---|")

    def s(x):
        return f"{x['mean']:.2f}（{x['min']:.2f}–{x['max']:.2f}）"
    for o in OBJECTS:
        a, b = out["objects"][o]["scan2cad"], out["objects"][o]["sam6d"]
        dot = lambda d: "".join("✓" if x else "✕" for x in d["success"])
        L.append(f"| {o} | {a['n_success']} {dot(a)} | {s(a['est_to_gt_mean_mm'])} | {s(a['center_err_mm'])} | "
                 f"{b['n_success']} {dot(b)} | {s(b['est_to_gt_mean_mm'])} | {s(b['center_err_mm'])} |")
    open(os.path.join(HERE, "final_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    for o in OBJECTS:
        print(o, {fl: out["objects"][o][fl]["times"] for fl in FLOWS})


if __name__ == "__main__":
    main()
