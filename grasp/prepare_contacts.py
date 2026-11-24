# ============================================================
# 掃描的 CAD -> 2048 點點雲 -> 接觸區域生成（N5K3）
# （從 Three_jaw_clamp/python/point_cloud/new_object_pipeline.py 只留 --scan2cad 的 prepare + contacts；
#   place / check / scene / trials / K5 重新分群 / 寫 USD 都不在 full_pipeline.mp4 的流程裡，拿掉了）
#
# 用法（three_finger_grasp 環境 = 有 torch / trimesh / scipy；Three_Claw_Project 根目錄）：
#   P=~/miniconda3/envs/three_finger_grasp/bin/python
#   $P grasp/prepare_contacts.py baseball_scan --scan2cad runs/baseball
#   輸出已經存在的步驟會跳過，--force 重做
#
# 步驟：
#   prepare   <run>/cad/object_cad_mm.stl（原點 = 桌面上的底面中心、z 朝上、mm -> 自動 x0.001）
#             -> 物體座標 PLY（不封閉 / 多層殼的 TRELLIS mesh 先刪掉看不到的面、把面翻正）
#             -> convert_ply_to_npz.py -> points_2048.npz（含法向量）
#             讀 <run>/cad/pose_and_scale.json 的輪廓 IoU（< 0.85 會提醒）
#   contacts  infer_contacts.py：5 組、每組最多 3 區（N5K3，夾取的 ADAPT 照 seed 順序從這 5 組挑）
#             -> contact_regions/multi_contact/<名稱>/
#
# 檔案：objects/<名稱>/{mesh.ply, points_2048.npz, object.json}、contact_regions/multi_contact/<名稱>/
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
DATA = os.path.abspath(os.path.expanduser(os.environ.get("THREE_CLAW_DATA", ROOT)))   # objects/、contact_regions/ 放哪（預設專案根目錄）
sys.path.insert(0, HERE)
import asset_to_object_ply as a2p  # noqa: E402

TFG = os.path.join(ROOT, "three_finger_touch_point")              # 接觸點程式

# ---- contact 生成（N5K3）----
NUM_CANDIDATES, MAX_REGIONS = 5, 3
# ---- fr3-scan2cad 的輸出（run 資料夾底下）----
SCAN2CAD_CAD, SCAN2CAD_POSE = "cad/object_cad_mm.stl", "cad/pose_and_scale.json"
SCAN2CAD_BOARD_MESH = "cad/object_board_frame.stl"     # 夾取時算物體位姿用（scan2cad_grasp.py）
SCAN2CAD_MIN_IOU = 0.85           # 輪廓 IoU 低於這個：TRELLIS 形狀 / 對齊可能不對（scan2cad 自己也用 0.85 判斷要不要換 seed 重試）


def rel(p):
    return os.path.relpath(p, DATA)


class Paths:
    def __init__(self, name):
        self.obj = os.path.join(DATA, "objects", name)
        self.ply = os.path.join(self.obj, "mesh.ply")
        self.points = os.path.join(self.obj, "points_2048.npz")
        self.json = os.path.join(self.obj, "object.json")
        self.contacts = os.path.join(DATA, "contact_regions", "multi_contact", name)


def load_info(paths):
    if os.path.isfile(paths.json):
        with open(paths.json, encoding="utf-8") as fh:
            return json.load(fh)
    return {}


def save_info(paths, info):
    os.makedirs(paths.obj, exist_ok=True)
    with open(paths.json, "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def nonempty(d):
    return os.path.isdir(d) and bool(os.listdir(d))


def say(step, msg):
    print(f"[{step}] {msg}", flush=True)


# ------------------------------------------------------------
# prepare
# ------------------------------------------------------------
def scan2cad_source(run):
    """fr3-scan2cad 的 run 資料夾（或它的 cad/）-> (CAD 路徑, 掃描資訊)。CAD 已經在物體座標（底面中心、z 朝上），單位 mm"""
    run = os.path.abspath(os.path.expanduser(run))
    if os.path.basename(run.rstrip(os.sep)) == "cad":
        run = os.path.dirname(run.rstrip(os.sep))
    cad, pose = os.path.join(run, SCAN2CAD_CAD), os.path.join(run, SCAN2CAD_POSE)
    if not os.path.isfile(cad):
        sys.exit(f"[prepare] {run} 裡沒有 {SCAN2CAD_CAD}（scan2cad 的 register 階段跑完了嗎？）")
    meta = dict(run=run, source="trellis", board_mesh=os.path.join(run, SCAN2CAD_BOARD_MESH))
    if os.path.isfile(pose):
        with open(pose, encoding="utf-8") as fh:
            ps = json.load(fh)
        meta.update(align=ps.get("align"), silhouette_iou=ps.get("silhouette_iou_mean"),
                    size_m=ps.get("dimensions_m_board_axes"))
    return cad, meta


def step_prepare(name, args, paths, info):
    """回傳 True = 重新做了（接觸點也要重新生成）"""
    mesh_path, scan = scan2cad_source(args.scan2cad)
    same_run = info.get("prepare", {}).get("scan2cad", {}).get("run") == scan["run"]
    if os.path.isfile(paths.points) and same_run and not args.force:
        say("prepare", f"已經有 {rel(paths.points)}（同一個 run），跳過（--force 重做）")
        return False
    if "prepare" in info and not same_run:
        say("prepare", f"{rel(paths.obj)} 是別的 run（{info['prepare'].get('scan2cad', {}).get('run')}）做的，重做")
    scale = 0.001 * args.scale                      # mm -> m
    iou = scan.get("silhouette_iou")
    say("prepare", f"scan2cad：{mesh_path}" + ("" if iou is None else f"，輪廓 IoU {iou:.3f}"))
    if iou is not None and iou < SCAN2CAD_MIN_IOU:
        say("prepare", f"注意：輪廓 IoU < {SCAN2CAD_MIN_IOU}，CAD 形狀或尺度可能不對，接觸點也會跟著偏")
    geo = a2p.convert(mesh_path, paths.ply, None, scale)
    subprocess.run([sys.executable, os.path.join(TFG, "scripts", "convert_ply_to_npz.py"),
                    "--input", paths.ply, "--output", paths.points], check=True, stdout=subprocess.DEVNULL)
    d = np.load(paths.points)
    P, N = d["points"], d["normals"]
    outward = float(np.mean(((P - P.mean(axis=0)) * N).sum(axis=1) > 0))
    info["prepare"] = dict(source=mesh_path, source_scale=scale, size_m=geo["size"],
                           watertight=geo["watertight"], faces_flipped=geo["faces_flipped"],
                           faces_removed=geo["faces_removed"], points_outward=outward,
                           # p_物體 = offset + 0.001 * p_CAD(mm)：夾取時把接觸點從物體座標換回 scan2cad 的 CAD 座標（再用掃描位姿到基座）
                           scan2cad=dict(scan, cad_offset_m=geo["offset"]))
    save_info(paths, info)
    sx, sy, sz = (v * 1000 for v in geo["size"])
    say("prepare", f"尺寸 {sx:.1f} x {sy:.1f} x {sz:.1f} mm，封閉={geo['watertight']}" +
                   (f"（翻了 {geo['faces_flipped']} 個面、刪了 {geo['faces_removed']} 個看不到的面）"
                    if geo["faces_flipped"] or geo["faces_removed"] else "") +
                   f"，點的法向量朝外 {outward*100:.0f}%")
    if max(geo["size"]) > 0.5 or min(geo["size"]) < 0.005:
        say("prepare", "注意：尺寸不像桌上物品，單位對嗎？（--scale）")
    if outward < 0.8:
        say("prepare", "注意：很多法向量朝內（杯子、碗的內壁本來就朝內；其他形狀就是面的方向修不好），接觸點和規劃都會受影響")
    return True


# ------------------------------------------------------------
# contacts
# ------------------------------------------------------------
def step_contacts(name, args, paths, info, redo=False):
    if nonempty(paths.contacts) and not (args.force or redo):
        say("contacts", f"已經有 {rel(paths.contacts)}，跳過（--force 重新生成）")
    else:
        try:
            import torch  # noqa: F401
        except ImportError:
            sys.exit("[contacts] 這個 Python 沒有 torch：用 three_finger_grasp 環境執行")
        shutil.rmtree(paths.contacts, ignore_errors=True)
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.join(TFG, "scripts", "infer_contacts.py"),
                            "--input", paths.points, "--output", paths.contacts,
                            "--num-candidates", str(NUM_CANDIDATES), "--max-regions", str(MAX_REGIONS),
                            "--object-name", name, "--seed", "0"], capture_output=True, text=True)
        if r.returncode != 0:
            print(r.stdout[-3000:], r.stderr[-3000:])
            sys.exit("[contacts] infer_contacts.py 失敗")
        say("contacts", f"生成 {NUM_CANDIDATES} 組，{time.time() - t0:.0f} s -> {rel(paths.contacts)}")
    with open(os.path.join(paths.contacts, "manifest.json"), encoding="utf-8") as fh:
        regions = [c["num_regions"] for c in json.load(fh)["candidates"]]
    say("contacts", f"N5K3 各組區域數 {regions}")


def main():
    ap = argparse.ArgumentParser(description="掃描的 CAD -> 2048 點點雲 -> 接觸區域生成（N5K3）")
    ap.add_argument("name", help="物體名稱（objects/<名稱>/、contact_regions/multi_contact/<名稱>/；英數底線）")
    ap.add_argument("--scan2cad", metavar="RUN", required=True,
                    help="scan2cad 的 run 資料夾：用它的 cad/object_cad_mm.stl（mm，自動換成 m）")
    ap.add_argument("--scale", type=float, default=1.0, help="mm->m 之外再乘的尺寸校正")
    ap.add_argument("--force", action="store_true", help="輸出已經存在也重做")
    args = ap.parse_args()
    if not args.name.replace("_", "").isalnum():
        sys.exit("名稱只能用英數字和底線")
    paths = Paths(args.name)
    info = load_info(paths)
    info.setdefault("name", args.name)
    t0 = time.time()
    redo = step_prepare(args.name, args, paths, info)
    step_contacts(args.name, args, paths, info, redo=redo)
    print(f"完成：prepare, contacts（{time.time() - t0:.0f} s）")


if __name__ == "__main__":
    main()
