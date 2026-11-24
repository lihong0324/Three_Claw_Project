# ============================================================
# 流程一（SAM-6D）的影片：sam6d_grasp.py 的錄影 + timeline.jsonl -> <run>/sam6d_pipeline.mp4（1920x1080、15 fps）
#
#   左    錄影機（rec/ext）
#   右上  目前階段；場景 RGB-D 相機（rec/scene，即時）
#   右下  2 之後：SAM-6D 位姿驗證（pose_overlay.png）；6 之後：N5K3 接觸區域投影到場景相機（擷取當下的畫面 + 接觸點）
#   下方  流程紀錄（每步完成時加一行）、步驟時間（本次執行，秒）與合計
#   計算的時候模擬是暫停的：影片用同一格畫面撐 timeline 的 hold_s 秒
#
# 用法（scan2cad 環境）：~/miniconda3/envs/scan2cad/bin/python grasp/sam6d_video.py --run runs/sam6d_baseball
# ============================================================

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "scan2cad", "scan2cad")]
FPS = 15
PAL = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (148, 103, 189), (140, 86, 75)]   # 區域顏色，同 plan.png
CYAN, GOLD, WHITE = (120, 200, 235), (240, 190, 70), (230, 230, 232)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()
    run = os.path.abspath(os.path.expanduser(args.run))
    import cv2
    import video as V                      # scan2cad 的 Writer / fit / 字型
    from PIL import Image, ImageDraw
    from sam6d_grasp import NAMES_ZH

    res = json.load(open(os.path.join(run, "result.json"), encoding="utf-8"))
    frames = [json.loads(s) for s in open(os.path.join(run, "rec", "frames.jsonl")) if s.strip()]
    tl = sorted((json.loads(s) for s in open(os.path.join(run, "timeline.jsonl"), encoding="utf-8") if s.strip()),
                key=lambda e: e["frame"])
    cam = json.load(open(os.path.join(run, "calib", "scene_camera.json")))
    # 接觸點投影畫在 SAM-6D 的輸入影像上（擷取當下的靜止畫面，跟原影片一樣），用 640x480 的內參
    K, T_bc = np.asarray(cam.get("K_sam6d", cam["K"])), np.asarray(cam["T_base_camera_opencv_m"])
    still = cv2.imread(os.path.join(run, "sam6d", "scene", "rgb.png"))[..., ::-1]
    cv_ = np.load(os.path.join(run, "contacts_vis.npz"))
    P, N, rid = cv_["points_base"], cv_["normals_base"], cv_["region_ids"]
    vis = ((T_bc[:3, 3] - P) * N).sum(1) > 0                       # 朝向場景相機的點
    keep = vis & (rid >= 0)
    Pc = (P[keep] - T_bc[:3, 3]) @ T_bc[:3, :3]
    uv = (Pc @ K.T)[:, :2] / Pc[:, 2:3]
    order = np.argsort(-Pc[:, 2])
    cols = [PAL[int(r) % len(PAL)] for r in rid[keep]]
    overlay = cv2.imread(os.path.join(run, "sam6d", "result", "pose_overlay.png"))[..., ::-1]
    title = f"流程一：已知 CAD + 場景 RGB-D → SAM-6D 位姿 → ADAPT 夾取 ｜ {NAMES_ZH.get(res['object'], res['object'])}"
    f_title, f_phase, f_lab, f_line, f_sum = V.font(26), V.font(26), V.font(19), V.font(19), V.font(24)
    cand = res.get("candidate", 1)

    def contacts_view():
        img = still.copy()
        for i in order:
            cv2.circle(img, (int(round(uv[i, 0])), int(round(uv[i, 1]))), 2, cols[i], -1, cv2.LINE_AA)
        return img

    contacts_img = contacts_view()

    st = {"phase": "", "panel": None, "log": [], "timings": []}

    def compose(fr):
        c = np.full((V.H, V.W, 3), V.BG, np.uint8)
        ext = cv2.imread(os.path.join(run, f"rec/ext/{fr['frame']:06d}.jpg"))[..., ::-1]
        c[58:778, 0:1280] = V.fit(ext, 1280, 720)
        scene = cv2.imread(os.path.join(run, f"rec/scene/{fr['frame']:06d}.jpg"))[..., ::-1]
        c[88:418, 1290:1910] = V.fit(scene, 620, 330, (10, 11, 13))
        lab2 = None
        if st["panel"] == "validation":
            c[460:780, 1290:1910] = V.fit(overlay, 620, 320, (10, 11, 13))
            lab2 = "SAM-6D 位姿驗證"
        elif st["panel"] == "contacts":
            c[460:780, 1290:1910] = V.fit(contacts_img, 620, 320, (10, 11, 13))
            lab2 = f"N5K3 第 {cand} 組接觸區域（投影到場景相機）"
        cv2.line(c, (0, 52), (1278, 52), GOLD, 2)
        im = Image.fromarray(c)
        d = ImageDraw.Draw(im)
        d.text((14, 10), title, font=f_title, fill=WHITE)
        d.text((1296, 10), st["phase"], font=f_phase, fill=CYAN)
        d.text((1300, 60), "場景 RGB-D 相機", font=f_lab, fill=GOLD)
        if lab2:
            d.text((1300, 432), lab2, font=f_lab, fill=GOLD)
        d.text((24, 796), "流程紀錄", font=f_lab, fill=GOLD)
        for k, s in enumerate(st["log"][-7:]):
            d.text((24, 830 + k * 30), s, font=f_line, fill=WHITE)
        d.text((1000, 796), "步驟時間（本次執行，秒）", font=f_lab, fill=GOLD)
        for k, (n, t) in enumerate(st["timings"]):
            d.text((1000, 830 + k * 30), n, font=f_line, fill=WHITE)
            s = f"{t:.1f}"
            d.text((1385 - d.textlength(s, font=f_line), 830 + k * 30), s, font=f_line, fill=WHITE)
        d.text((1500, 826), f"合計 {sum(t for _, t in st['timings']):.1f}", font=f_sum, fill=CYAN)
        return np.asarray(im)

    out = os.path.join(run, "sam6d_pipeline.mp4")
    wr = V.Writer(out, FPS)
    i = 0
    for fr in frames:
        while i < len(tl) and tl[i]["frame"] <= fr["frame"]:
            e = tl[i]
            i += 1
            if e.get("phase"):
                st["phase"] = e["phase"]
            if e.get("panel"):
                st["panel"] = e["panel"]
            if e.get("log"):
                st["log"].append(e["log"])
            if e.get("timing"):
                st["timings"].append(tuple(e["timing"]))
            if e.get("hold_s"):
                wr.put(compose(fr), repeat=int(round(e["hold_s"] * FPS)))
        wr.put(compose(fr))
    wr.close()
    print(f"[影片] {wr.n} 格（{wr.n / FPS:.1f} s）-> {out}")


if __name__ == "__main__":
    main()
