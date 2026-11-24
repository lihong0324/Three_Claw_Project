# ============================================================
# 掃描的 CAD（mesh）-> 物體座標的 PLY，給 contact 生成用
# （從 Three_jaw_clamp/python/point_cloud/asset_to_object_ply.py；拿掉 USD 讀寫，這個流程的輸入一律是 scan2cad 的 STL）
#
# 物體座標：原點在物體底面中心（包圍盒 x/y 中心、z 最低點）、z 朝上、單位 m。
#   做法：先旋轉（--rot）、再等比縮放（--scale），最後平移讓底面中心落在原點（p_物體 = offset + R (s p_mesh)）。
#   不封閉的 mesh（TRELLIS 原始輸出、fr3-scan2cad 的 CAD）先用 clean_open_mesh 刪掉看不到的面、把面翻正。
#
# 單獨用法（通常由 prepare_contacts.py 呼叫）：
#   python grasp/asset_to_object_ply.py runs/baseball/cad/object_cad_mm.stl --scale 0.001 --output /tmp/mesh.ply
# ============================================================

import argparse
import os

import numpy as np
import trimesh


def load_mesh(path):
    m = trimesh.load(path, force="mesh")
    if not isinstance(m, trimesh.Trimesh):
        raise ValueError(f"{path} 讀不成單一 mesh")
    return m


def rotation(axis, deg):
    return trimesh.transformations.rotation_matrix(np.deg2rad(deg), {"X": [1, 0, 0], "Y": [0, 1, 0], "Z": [0, 0, 1]}[axis])


def view_dirs(n=96, zmin=-0.15):
    """球面上大致均勻的方向（Fibonacci），只留 z >= zmin：物體放在桌上，相機 / 手指從上半球和水平方向來"""
    i = np.arange(n) + 0.5
    z = 1 - 2 * i / n
    r = np.sqrt(1 - z * z)
    th = np.pi * (1 + 5 ** 0.5) * i
    d = np.c_[r * np.cos(th), r * np.sin(th), z]
    return d[d[:, 2] >= zmin]


def clean_open_mesh(mesh, n_samples=2_000_000, per_pixel=10):
    """不封閉 mesh 的清理（原地），做法同 TRELLIS 官方 to_glb 的「刪掉看不到的面」：
    從 view_dirs 每個方向做正交 z-buffer（表面密集取樣點當 splat），
      - 哪個方向都看不到的面刪掉：TRELLIS 解碼器的原始 mesh 常是有厚度的中空殼（外皮朝外、內皮朝向殼裡面；
        fr3-scan2cad 附的罐頭預覽：頂蓋朝上的面在 z 100~104 mm、朝下的在 90~100 mm），內皮留著的話取樣點有一大半落在物體裡面
      - 看得到的面用 N·d 加權投票（d：物體 -> 相機；掠射角的權重小），朝反的把頂點順序反過來（三角形湯也能用）
    杯子、碗的內壁從上面看得到，保留且朝向杯內。
    像素大小讓正對相機的表面每個像素平均有 per_pixel 個 splat：空像素 ~e^-per_pixel，後面的面不會從洞裡漏出來
    （2M 點、100 cm² 的物體 -> 0.7 mm）。回傳 (翻了幾個面, 刪了幾個面)"""
    pts, fid = trimesh.sample.sample_surface(mesh, max(n_samples, 3 * len(mesh.faces)), seed=0)
    pitch = float(np.sqrt(per_pixel * mesh.area / len(pts)))
    T = np.vstack([mesh.triangles_center, pts])                 # 測試點：每個面的中心 + 取樣點
    TF = np.concatenate([np.arange(len(mesh.faces)), fid])
    n_test = np.bincount(TF, minlength=len(mesh.faces))
    N = mesh.face_normals
    seen, vote = np.zeros(len(mesh.faces), int), np.zeros(len(mesh.faces))
    for d in view_dirs():
        a = np.cross(d, [0.0, 0.0, 1.0] if abs(d[2]) < 0.9 else [1.0, 0.0, 0.0])
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        u, v = np.floor(pts @ a / pitch).astype(np.int64), np.floor(pts @ b / pitch).astype(np.int64)
        u0, v0 = u.min(), v.min()
        W, H = u.max() - u0 + 1, v.max() - v0 + 1
        zbuf = np.full(W * H, -np.inf)
        np.maximum.at(zbuf, (u - u0) * H + (v - v0), pts @ d)     # 離相機最近 = 沿 d 最大
        tu, tv = np.floor(T @ a / pitch).astype(np.int64) - u0, np.floor(T @ b / pitch).astype(np.int64) - v0
        ok = (tu >= 0) & (tu < W) & (tv >= 0) & (tv < H)
        vis = np.zeros(len(T), bool)
        vis[ok] = T[ok] @ d >= zbuf[tu[ok] * H + tv[ok]] - 1.5 * pitch
        fv = np.bincount(TF[vis], minlength=len(mesh.faces)) >= 0.25 * n_test   # 零星漏過來的點不算
        seen += fv
        vote += fv * (N @ d)
    flip = (seen > 0) & (vote < 0)
    if flip.any():
        F = mesh.faces.copy()
        F[flip] = F[flip][:, ::-1]
        mesh.faces = F
    hidden = seen == 0
    if hidden.any():
        mesh.update_faces(~hidden)
        mesh.remove_unreferenced_vertices()
    return int(flip.sum()), int(hidden.sum())


def to_object_frame(mesh, rot=None, scale=1.0):
    """原地把 mesh 轉到物體座標，回傳 (offset（旋轉縮放之後的平移）, 不封閉 mesh 清理時 (翻了幾個面, 刪了幾個面))"""
    T = rotation(rot[0].upper(), float(rot[1])) if rot else np.eye(4)
    T[:3, :3] *= scale
    mesh.apply_transform(T)
    lo, hi = mesh.bounds
    offset = -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    mesh.apply_translation(offset)
    # 法向量朝外：convert_ply_to_npz 用三角形頂點順序算法向量，封閉 mesh 翻反的話整個翻回來；
    # 不封閉的（TRELLIS / 掃描出來的 mesh）用可見性一個面一個面修、刪掉看不到的；
    # 封閉但有好幾塊的也一樣（TRELLIS 常給兩層封閉殼：內殼整個藏在外殼裡，取樣到的點手指碰不到）
    fixed = (0, 0)
    if mesh.is_watertight and mesh.body_count == 1:
        if mesh.volume < 0:
            mesh.invert()
    else:
        fixed = clean_open_mesh(mesh)
    return offset, fixed


def convert(mesh_path, ply_out, rot=None, scale=1.0):
    """mesh -> 物體座標 PLY。回傳 dict：offset、size (m)、watertight、outward（法向量朝外的面比例）"""
    mesh = load_mesh(os.path.expanduser(mesh_path))
    offset, (flipped, removed) = to_object_frame(mesh, rot, scale)
    outward = float(np.mean(np.einsum("ij,ij->i", mesh.face_normals, mesh.triangles_center - mesh.centroid) > 0))
    os.makedirs(os.path.dirname(os.path.abspath(ply_out)), exist_ok=True)
    mesh.export(ply_out)
    return {"offset": [float(v) for v in offset], "size": [float(v) for v in mesh.bounds[1] - mesh.bounds[0]],
            "watertight": bool(mesh.is_watertight), "outward": outward, "faces_flipped": flipped, "faces_removed": removed,
            "vertices": len(mesh.vertices), "faces": len(mesh.faces)}


def main():
    ap = argparse.ArgumentParser(description="mesh -> 物體座標（底面中心、z 朝上、m）的 PLY")
    ap.add_argument("mesh", help="STL / OBJ / PLY / GLB")
    ap.add_argument("--output", required=True, help="輸出 .ply")
    ap.add_argument("--rot", nargs=2, metavar=("AXIS", "DEG"), help="先繞 X/Y/Z 轉幾度，把物體朝上的軸轉成 z")
    ap.add_argument("--scale", type=float, default=1.0, help="等比縮放（mesh 單位不是 m、或尺寸要校正時）")
    args = ap.parse_args()

    info = convert(args.mesh, args.output, args.rot, args.scale)
    sx, sy, sz = (v * 1000 for v in info["size"])
    print(f"存到 {args.output}：{info['vertices']} 頂點 / {info['faces']} 三角形，封閉={info['watertight']}")
    print(f"尺寸 (mm) x/y/z = {sx:.1f} / {sy:.1f} / {sz:.1f}；法向量朝外的面 {info['outward']*100:.0f}%"
          + (f"（不封閉：翻了 {info['faces_flipped']} 個面、刪了 {info['faces_removed']} 個看不到的面）"
             if info["faces_flipped"] or info["faces_removed"] else ""))
    o = info["offset"]
    print(f"offset (m) = ({o[0]:.5f}, {o[1]:.5f}, {o[2]:.5f})")


if __name__ == "__main__":
    main()
