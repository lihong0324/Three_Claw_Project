# ============================================================
# scan2cad 掃描 + 點雲 / 接觸點 + ADAPT 夾取 的完整影片
#
#   1. <run>/process.mp4                     scan2cad 自己的掃描影片（AprilTag、偵測、visual hull、TRELLIS、CAD）
#   2. 點雲 / 接觸點卡片                       convert_ply_to_npz（2048 點）+ infer_contacts（N5K3）、ADAPT 挑哪一組
#   3. <run>/grasp/rec 的夾取錄影              版面跟 scan2cad 的 video.py 一樣（左 = 錄影機、右 = 腕部相機 + 規劃圖）
#   4. 結果卡片                                抬起高度（模擬真值，只拿來判斷結果）
# 輸出 <run>/full_pipeline.mp4（1920x1080、15 fps）
#
# 用法（scan2cad 環境：有 cv2 / PIL / trimesh）：
#   ~/miniconda3/envs/scan2cad/bin/python grasp/scan2cad_grasp_video.py baseball_scan --run runs/baseball
# ============================================================

import argparse
import json
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))                 # Three_Claw_Project
DATA = os.path.abspath(os.path.expanduser(os.environ.get("THREE_CLAW_DATA", ROOT)))   # objects/、contact_regions/ 放哪（預設專案根目錄）
FPS = 15
PAL = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (148, 103, 189), (140, 86, 75)]


def cloud_image(P, rid, size=430, contacts=None, approach=None, center=None, yaw=-60.0):
    """點雲斜上方正交投影（顏色 = 區域）；有 contacts 就畫三指接觸點"""
    import cv2
    az, el = np.radians(yaw), np.radians(30.0)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    m = (P.min(0) + P.max(0)) / 2
    f = size * 0.38 / np.linalg.norm(P - m, axis=1).max()

    def proj(X):
        Q = (np.atleast_2d(X) - m) @ Rz.T @ Rx.T
        return np.c_[size / 2 + Q[:, 0] * f, size / 2 - Q[:, 2] * f].astype(int), Q[:, 1]

    img = np.full((size, size, 3), 250, np.uint8)
    uv, depth = proj(P)
    r = max(2, size // 180)
    for i in np.argsort(-depth):
        col = (185, 185, 185) if rid is None or rid[i] < 0 else PAL[rid[i] % len(PAL)]
        cv2.circle(img, tuple(uv[i]), r + (1 if rid is not None and rid[i] >= 0 else 0), col, -1, cv2.LINE_AA)
    if approach is not None:
        (u0, u1), _ = proj(np.stack([center - approach * 0.075, center - approach * 0.02]))
        cv2.arrowedLine(img, tuple(u0), tuple(u1), (0, 0, 0), 3, cv2.LINE_AA, tipLength=0.25)
    for name, col in zip("CAB", ((220, 40, 40), (30, 90, 220), (20, 150, 60))):
        if contacts and name in contacts:
            (u,), _ = proj(np.asarray(contacts[name]))
            cv2.circle(img, tuple(u), size // 40, col, -1, cv2.LINE_AA)
            cv2.circle(img, tuple(u), size // 40, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(img, name, (u[0] + size // 30, u[1] - size // 50), cv2.FONT_HERSHEY_SIMPLEX,
                        size / 700, col, 2, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--run", required=True)
    ap.add_argument("--repo", default=os.path.join(ROOT, "scan2cad"), help="scan2cad 程式（預設本專案的 scan2cad/）")
    ap.add_argument("--scan-video", default="process.mp4", help="接在前面的 scan2cad 影片（run 底下）")
    ap.add_argument("--grasp-dir", default="grasp", help="夾取的輸出（run 底下）")
    ap.add_argument("--short", action="store_true",
                    help="精簡版：scan2cad 影片只留掃描錄影（去掉最後的 5 TRELLIS、6 位姿、7 CAD 卡片），"
                         "不放 8、9 卡片，直接接 10 夾取 -> full_pipeline_short.mp4")
    ap.add_argument("--trim-scan", action="store_true", help="scan2cad 影片去掉 5~7 卡片，但保留 8、9（--hull 版本預設）")
    args = ap.parse_args()
    run = os.path.abspath(os.path.expanduser(args.run))
    gdir = os.path.join(run, args.grasp_dir)
    sys.path.insert(0, os.path.join(args.repo, "scan2cad"))
    import cv2
    import video as V                                # scan2cad 的版面 / 字型 / Writer
    from PIL import Image

    ns = {"__name__": "npz_grasp_planner", "__file__": os.path.join(HERE, "npz_grasp_planner.py")}
    exec(compile(open(ns["__file__"], encoding="utf-8").read(), ns["__file__"], "exec"), ns)
    info = json.load(open(os.path.join(DATA, "objects", args.name, "object.json"), encoding="utf-8"))
    res = json.load(open(os.path.join(gdir, "result.json"), encoding="utf-8"))
    cdir = os.path.join(DATA, "contact_regions", "multi_contact", args.name)
    man = json.load(open(os.path.join(cdir, "manifest.json"), encoding="utf-8"))
    tmp = os.path.join(gdir, "grasp_part_short.mp4" if args.short else "grasp_part.mp4")
    wr = V.Writer(tmp, FPS)

    def card(title, sub=None):
        c = np.full((V.H, V.W, 3), V.BG, np.uint8)
        V.text(c, (40, 24), title, V.F_BIG, V.ACCENT)
        if sub:
            V.text(c, (40, 80), sub, V.F_SMALL, (190, 190, 195))
        return c

    def paste(c, img, x, y):
        c[y:y + img.shape[0], x:x + img.shape[1]] = img

    # ---- 8：CAD -> 2048 點雲（convert_ply_to_npz）；--short 不放 8、9 ----
    pr = info["prepare"]
    is_hull = pr.get("scan2cad", {}).get("source") == "visual_hull"
    if is_hull:
        args.trim_scan = True                          # TRELLIS 的卡片沒用到
    if not args.short:
        d = np.load(os.path.join(DATA, "objects", args.name, "points_2048.npz"))
        P0 = np.asarray(d["points"] if "points" in d.files else d[d.files[0]], float)
        import trimesh
        mesh = trimesh.load(os.path.join(DATA, "objects", args.name, "mesh.ply"), force="mesh", process=False)
        if len(mesh.faces) > 20000:
            mesh = mesh.simplify_quadric_decimation(face_count=20000)
        for k in range(FPS * 5):
            yaw = -60 + k * 360 / (FPS * 5)
            c = (card("6  visual hull -> mesh -> 物體座標 -> 2048 點點雲（convert_ply_to_npz.py）；不用 TRELLIS",
                      "4 mm 方塊（4 張遮罩切出來）-> 模糊 + marching cubes + 平滑，底部補到桌面；只有輪廓資訊：凹處是實心的")
                 if is_hull else
                 card("8  掃描的 CAD -> 物體座標 -> 2048 點點雲（convert_ply_to_npz.py）",
                      "物體座標：底面中心為原點、z 朝上、公尺；法向量 = 三角形頂點順序（TRELLIS 的內殼 / 反面先用可見性清掉）"))
            paste(c, V.fit(V.render_mesh(mesh, yaw=yaw), 760, 760, (38, 41, 47)), 60, 140)
            paste(c, V.fit(cloud_image(P0, None, size=760, yaw=yaw), 760, 760), 1000, 140)
            V.text(c, (60, 920), f"visual hull mesh（{len(mesh.faces):,} 面，封閉）" if is_hull else
                   f"CAD（{len(mesh.faces):,} 面顯示用）：內殼 / 看不到的面刪 {pr['faces_removed']:,}、翻正 {pr['faces_flipped']} 面", V.F_MID)
            V.text(c, (1000, 920), f"2048 點、法向量朝外 {pr['points_outward'] * 100:.1f}%  ·  "
                                   f"{pr['size_m'][0] * 1000:.0f} x {pr['size_m'][1] * 1000:.0f} x {pr['size_m'][2] * 1000:.0f} mm", V.F_MID)
            V.text(c, (60, 980), f"來源：{os.path.relpath(pr['source'], os.path.dirname(run))}" +
                   ("" if is_hull else f"（輪廓 IoU {pr['scan2cad']['silhouette_iou']:.3f}）"),
                   V.F_SMALL, (170, 170, 175))
            wr.put(c)

        # ---- 9：N5K3 接觸區域（infer_contacts）+ ADAPT ----
        # 夾法數用夾取時實際場景（基座位置、桌面高度）的規劃結果；object.json 的 check 是離線預設位置，數字會不一樣
        tried = {int(m.group(1)): m.group(2) for m in
                 (re.match(r"候選 (\d+)：\d+ 區，(\d+ 個夾法(?:，[^，]+)?)", s) for s in res["adapt_log"]) if m}
        c = card(("7" if is_hull else "9") + "  接觸區域生成（infer_contacts.py：N5K3 = 5 組候選、每組最多 3 區）",
                 "ADAPT：照 seed 順序，取第一組「>= 2 區、不放寬就有可達夾法」的候選（灰點 = 不屬於任何區域）")
        for k, cand in enumerate(man["candidates"][:5]):
            cl = ns["load_contact_npz"](os.path.join(cdir, cand["file"]))
            x = 30 + k * 376
            img = cloud_image(cl["points"], cl["region_ids"], size=360)
            picked = cand["file"] == os.path.basename(res["file"])
            if picked:
                cv2.rectangle(img, (0, 0), (359, 359), (255, 196, 64), 8)
            paste(c, img, x, 170)
            V.text(c, (x + 8, 545), f"候選 {cand['candidate_id']}（seed {k}）", V.F_MID, V.ACCENT if picked else (235, 235, 235))
            V.text(c, (x + 8, 585), f"{cand['num_regions']} 區 · " + tried.get(int(cand["candidate_id"]), "（ADAPT 沒用到）"), V.F_SMALL)
        y = 660
        for line in res["adapt_log"]:
            line = line.replace("0 個夾法，都不可達", "0 個夾法")
            V.text(c, (60, y), "· " + line, V.F_SMALL, (225, 225, 225))
            y += 34
        V.text(c, (60, y + 16), f"-> 用候選 {res['candidate']}：{res['mode']} 指型，三指落在 {res['n_regions']} 區，"
                                f"A_1/B_1 {res['spread_deg'][0]:.0f}/{res['spread_deg'][1]:.0f}°，第 {res['plan_index'] + 1}/{res['n_plans']} 個夾法"
                                + "（前面的 IK 不可達）" * (res["plan_index"] > 0), V.F_MID, V.ACCENT)
        V.text(c, (60, y + 60), "IK（scan2cad 的 FR3 DH + 三爪 TCP）：高處移動點、到預抓取點的直線、下降、抬起都要解得出來",
               V.F_SMALL, (170, 170, 175))
        wr.put(c, FPS * 6)

    # ---- 10：夾取錄影 ----
    frames = [json.loads(s) for s in open(os.path.join(gdir, "rec", "frames.jsonl")) if s.strip()]
    events = [json.loads(s) for s in open(os.path.join(gdir, "rec", "events.jsonl")) if s.strip()]
    track = {}
    tp = os.path.join(gdir, "sim_private", "object_track.jsonl")
    for s in open(tp):
        t = json.loads(s)
        track[t["frame"]] = t["object_xyz"]
    z0 = np.mean([v[2] for v in list(track.values())[:5]])
    overlay = V.fit(np.array(Image.open(os.path.join(gdir, "plan.png")).convert("RGB")), 640, 360, (255, 255, 255))
    log_lines, phase, ev_i = [], "", 0
    title = "FR3 三爪手臂 · 掃描得到的 CAD + 接觸點生成 · ADAPT 夾取（同一個模擬世界，物體沒重放）"

    def compose(fr, note=None):
        cv = np.full((V.H, V.W, 3), V.BG, np.uint8)
        ext = cv2.imread(os.path.join(gdir, f"rec/ext/{fr['frame']:06d}.jpg"))[..., ::-1]
        wrist = cv2.imread(os.path.join(gdir, f"rec/wrist/{fr['frame']:06d}.jpg"))[..., ::-1]
        cv[60:780, 0:1280] = V.fit(ext, 1280, 720)
        cv[60:420, 1280:1920] = V.label(V.fit(wrist, 640, 360), "腕部相機 (即時)")
        cv[420:780, 1280:1920] = V.label(overlay.copy(), f"ADAPT 選的夾法（候選 {res['candidate']}）")
        V.text(cv, (20, 10), title, V.F_MID, (200, 200, 205))
        V.text(cv, (1300, 10), phase, V.F_MID, V.ACCENT)
        y = 792
        for line in log_lines[-6:]:
            V.text(cv, (40, y), line[:70], V.F_SMALL, (225, 225, 225))
            y += 46
        if fr["frame"] in track:
            dz = (track[fr["frame"]][2] - z0) * 100
            V.text(cv, (1340, 800), "物體高度變化（模擬真值，只顯示）", V.F_SMALL, (150, 150, 155))
            V.text(cv, (1340, 840), f"{dz:+.1f} cm", V.F_BIG, (120, 230, 140) if dz > 2 else (235, 235, 235))
        if note:
            V.text(cv, (20, 735), note, V.F_SMALL, (150, 220, 255))
        V.text(cv, (1150, 735), f"t = {fr['t']:.1f}s (sim)", V.F_SMALL, (170, 170, 170))
        return cv

    last = None
    for fr in frames:
        while ev_i < len(events) and events[ev_i]["frame"] <= fr["frame"]:
            ev = events[ev_i]
            ev_i += 1
            if ev.get("phase"):
                # 夾取錄影記的是 10（接在 scan2cad 的 1~7、卡片 8、9 後面；更舊的錄影是 6）；hull 版沒有 TRELLIS 的 5~7 -> 8
                phase = re.sub(r"^(6|10) ", "8 " if is_hull else "10 ", ev["phase"])
            if ev.get("text"):
                log_lines.append(re.sub(r"^6 ", "", ev["text"]))
            if ev.get("hold_s", 0) > 0:
                wr.put(compose(fr, "（計算中：模擬時間暫停）"), repeat=int(ev["hold_s"] * FPS))
        last = compose(fr)
        wr.put(last)

    # ---- 11：結果 ----
    r = res["result"]
    c = card(("9" if is_hull else "11") + "  結果", "成功判斷用模擬真值（物體實際位置），夾取本身只用掃描估的 CAD / 位姿")
    if last is not None:
        paste(c, V.fit(last[60:780, 0:1280], 1120, 630), 40, 150)
    ok = r["success"]
    V.text(c, (1200, 170), "成功" if ok else "失敗", V.font(80), (120, 230, 140) if ok else (240, 90, 90))
    lines = [f"物體抬高 {r['rise_m'] * 100:.1f} cm（目標抬 {15} cm）",
             f"ADAPT：候選 {res['candidate']}、{res['mode']}、{res['n_regions']} 區",
             "碰到物體的關節："]
    g = res.get("grip", {})
    held = [n.replace("_Joint", "") for n, j in g.get("joints", {}).items() if j["state"] in ("contact", "held")]
    lines.append("  " + ("、".join(held) if held else "（沒有）"))
    lines.append(f"閉合 {g.get('seconds', 0):.1f} s")
    for k, s in enumerate(lines):
        V.text(c, (1200, 300 + k * 50), s, V.F_MID)
    wr.put(c, FPS * 5)
    wr.close()

    tag = "" if args.grasp_dir == "grasp" else "_" + args.grasp_dir.replace("grasp_", "")
    out = os.path.join(run, ("full_pipeline_short" if args.short else "full_pipeline") + tag + ".mp4")
    scan = os.path.join(run, args.scan_video)
    if args.short or args.trim_scan:
        # scan2cad video.py 在掃描錄影後面接的卡片：5 TRELLIS 3 s、6 位姿 4 s、7 CAD 轉盤 6 s（有對應檔案才會有）
        tail = 3 * os.path.exists(os.path.join(run, "trellis", "result.json")) \
            + 10 * os.path.exists(os.path.join(run, "cad", "pose_and_scale.json"))
        dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", scan],
                                   capture_output=True, text=True, check=True).stdout)
        cut = os.path.join(gdir, "scan_part_trim.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", scan, "-t", f"{dur - tail:.3f}",
                        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", cut], check=True)
        scan = cut
    lst = os.path.join(gdir, "concat.txt")
    with open(lst, "w") as fh:
        fh.write(f"file '{scan}'\nfile '{tmp}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(FPS),
                    "-movflags", "+faststart", out], check=True)
    print(f"[影片] {wr.n} 張夾取段畫格 -> {tmp}\n[影片] 完整影片 -> {out}")


if __name__ == "__main__":
    main()
