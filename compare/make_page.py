# ============================================================
# runs/ctrl/results.json -> compare/site/index.html（比較報告網頁；圖在 compare/site/img/）
#   主結果 = 控制變因固定的那一輪（compare/run_controlled.sh、compare_flows.py --ctrl runs/ctrl）
#   「跟控制前比」一節另外讀 compare/results.json（舊的：scan2cad 用 multi_ 場景、SAM-6D 用 0.57 m 相機）
# 用法：python3 compare/make_page.py   （只用標準函式庫）
# ============================================================

import html
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))
R = json.load(open(os.path.join(ROOT, "runs", "ctrl", "results.json"), encoding="utf-8"))
OLD = json.load(open(os.path.join(HERE, "results.json"), encoding="utf-8"))
ZH = {"banana": "香蕉", "baseball": "棒球", "cookie_box": "餅乾盒", "mug": "馬克杯", "mustard_bottle": "芥末瓶",
      "power_drill": "電鑽", "rubiks_cube": "魔術方塊", "soup_can": "湯罐"}
OBJ = list(R)
e = html.escape
B = "sam6d"
CAM_M = 0.562                           # 場景相機離標籤板中心的距離（sam6d_<物體>_cam562.json）


def f1(v):
    return "–" if v is None else f"{v:.1f}"


# ---------------------------------------------------------------- 啞鈴圖（同一物體：原本 vs 流程一）
def dumbbell(rows, x_of, ticks, tick_fmt, unit, aria):
    W, L, Rr, top, rh = 800, 120, 64, 34, 36
    H = top + rh * len(rows) + 8
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{e(aria)}" class="chart">']
    for t in ticks:
        x = x_of(t)
        s.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{H - 6}" class="grid"/>')
        s.append(f'<text x="{x:.1f}" y="{top - 14}" class="tick" text-anchor="middle">{tick_fmt(t)}</text>')
    s.append(f'<text x="{W - Rr + 8}" y="{top - 14}" class="tick">{e(unit)}</text>')
    for i, (label, a, b, tip_a, tip_b, note) in enumerate(rows):
        y = top + rh * i + rh / 2
        s.append(f'<text x="{L - 14}" y="{y + 5:.1f}" class="rowlab" text-anchor="end">{e(label)}</text>')
        if a is not None and b is not None:
            s.append(f'<line x1="{x_of(a):.1f}" y1="{y}" x2="{x_of(b):.1f}" y2="{y}" class="conn"/>')
        for v, cls, tip in ((a, "s1", tip_a), (b, "s2", tip_b)):
            if v is None:
                continue
            x = x_of(v)
            s.append(f'<circle cx="{x:.1f}" cy="{y}" r="6.5" class="dot {cls}"/>')
            s.append(f'<circle cx="{x:.1f}" cy="{y}" r="14" class="hit" tabindex="0" data-tip="{e(tip)}"/>')
        if note:
            s.append(f'<text x="{x_of(b) + 14:.1f}" y="{y + 5:.1f}" class="note">{e(note)}</text>')
    s.append("</svg>")
    return "\n".join(s)


def log_x(lo, hi, L=120, W=800, Rr=64):
    a, b = math.log10(lo), math.log10(hi)
    return lambda v: L + (math.log10(max(v, lo)) - a) / (b - a) * (W - L - Rr)


def lin_x(lo, hi, L=120, W=800, Rr=64):
    return lambda v: L + (v - lo) / (hi - lo) * (W - L - Rr)


err_rows, time_rows = [], []
for o in OBJ:
    a, b = R[o]["scan2cad"]["pose"], R[o][B]["pose"]
    ta = R[o]["scan2cad"]["times"]
    tb = R[o][B]["times"]
    na, nb = a["est_to_gt_mean_mm"], b["est_to_gt_mean_mm"]
    err_rows.append((ZH[o], na, nb,
                     f"{ZH[o]}｜原本流程：CAD→真值 平均 {na:.1f} mm，95% {a['est_to_gt_p95_mm']:.1f} mm，中心 {a['center_err_mm']:.1f} mm",
                     f"{ZH[o]}｜流程一：CAD→真值 平均 {nb:.1f} mm，95% {b['est_to_gt_p95_mm']:.1f} mm，中心 {b['center_err_mm']:.1f} mm",
                     None))
    pa = ta["scan"] + ta["trellis"] + ta["register"]
    pb = tb.get("SAM-6D 位姿")
    time_rows.append((ZH[o], pa, pb,
                      f"{ZH[o]}｜原本流程：掃描 {ta['scan']} s + TRELLIS {ta['trellis']} s"
                      + (f"（{ta['trellis_runs']} 次）" if ta["trellis_runs"] > 1 else "") + f" + 對齊 {ta['register']} s = {pa} s",
                      f"{ZH[o]}｜流程一：SAM-6D（分割 + 位姿）{pb:.1f} s", None))

err_svg = dumbbell(err_rows, log_x(0.4, 12), [0.5, 1, 2, 5, 10],
                   lambda t: f"{t:g}", "mm", "每個物體兩個流程的 CAD 表面到真值平均距離，對數軸")
time_svg = dumbbell(time_rows, lin_x(0, 650), [0, 100, 200, 300, 400, 500, 600], lambda t: f"{t:g}", "秒",
                    "每個物體兩個流程的感知時間")


# ---------------------------------------------------------------- 夾取結果
def pill(g):
    if "rise_mm" not in g:
        return '<span class="pill bad"><span aria-hidden="true">✕</span> 失敗</span>', "沒有可達的夾法"
    ok = g["success"]
    p = f'<span class="pill {"good" if ok else "bad"}"><span aria-hidden="true">{"✓" if ok else "✕"}</span> {"成功" if ok else "失敗"}</span>'
    d = f"抬升 {g['rise_mm']:.0f} mm · 第 {g['candidate']} 組 {g['mode']} {g['n_regions']} 區"
    return p, d


grasp_cells = {o: (pill(R[o]["scan2cad"]["grasp"]), pill(R[o][B]["grasp"])) for o in OBJ}
n_ok_a = sum(R[o]["scan2cad"]["grasp"]["success"] for o in OBJ)
n_ok_b = sum(R[o][B]["grasp"].get("success", False) for o in OBJ)
fail_a = [ZH[o] for o in OBJ if not R[o]["scan2cad"]["grasp"]["success"]]
fail_b = [ZH[o] for o in OBJ if not R[o][B]["grasp"].get("success", False)]

# ---------------------------------------------------------------- 重跑一致性（3 輪）
#   原本流程：runs/ctrl、ctrl_rep2、ctrl_rep3（compare/repeatability.json）
#   流程一：  runs/ctrl_s6_r1..3，SAM-6D 的 CAD 取樣固定種子之後（compare/repeatability_sam6d_fixed.json）
REP = json.load(open(os.path.join(HERE, "repeatability.json"), encoding="utf-8"))
REP6 = json.load(open(os.path.join(HERE, "repeatability_sam6d_fixed.json"), encoding="utf-8"))


def rounds(ent):
    """第 1 輪（基準）+ 後面各輪：成功、誤差 mm、跟第 1 輪的位移差 mm"""
    b = ent[0]
    return [(b["success_base"], b["err_base"], 0.0)] + [(x["success"], x["err"], x["pose_dt_mm"]) for x in ent]


RA = {o: rounds(REP[o]["scan2cad"]) for o in OBJ}
RB = {o: rounds(REP6[o]["sam6d"]) for o in OBJ}
RB0 = {o: rounds(REP[o]["sam6d"]) for o in OBJ}          # 流程一修正前的 3 輪
NR = len(RA[OBJ[0]])


def dots(rs):
    lab = "、".join(f"第 {i + 1} 輪{'成功' if s else '失敗'}" for i, (s, _, _) in enumerate(rs))
    return (f'<span class="rr" role="img" aria-label="{lab}">'
            + "".join(f'<b class="{"good" if s else "bad"}" aria-hidden="true">{"✓" if s else "✕"}</b>' for s, _, _ in rs) + "</span>")


rep_rows = []
for o in OBJ:
    a, b = RA[o], RB[o]
    rep_rows.append(f"<tr><th scope='row'>{ZH[o]}</th><td class='g'>{dots(a)}</td><td>{' / '.join(f1(x[1]) for x in a)}</td>"
                    f"<td>{max(x[2] for x in a):.1f}</td><td class='g'>{dots(b)}</td><td>{' / '.join(f1(x[1]) for x in b)}</td>"
                    f"<td>{max(x[2] for x in b):.2f}</td></tr>")
grasp_rows = []
for o in OBJ:
    (pa, da), (pb, db) = grasp_cells[o]
    grasp_rows.append(f'<tr><th scope="row">{ZH[o]}</th><td>{pa}<span class="sub">{e(da)}</span></td><td>{dots(RA[o])}</td>'
                      f'<td>{pb}<span class="sub">{e(db)}</span></td><td>{dots(RB0[o])}</td></tr>')
per_round = lambda RR: [sum(RR[o][i][0] for o in OBJ) for i in range(NR)]
ok_ra, ok_rb, ok_rb0 = per_round(RA), per_round(RB), per_round(RB0)
flip_a = [ZH[o] for o in OBJ if len({x[0] for x in RA[o]}) > 1]
flip_b = [ZH[o] for o in OBJ if len({x[0] for x in RB[o]}) > 1]
flip_b0 = [ZH[o] for o in OBJ if len({x[0] for x in RB0[o]}) > 1]
photo = [x["photo_diff_frac"] for o in OBJ for x in REP[o]["scan2cad"] if x["photo_diff_frac"] is not None and x["view_q_max_diff_rad"] < 0.01]
photo += [x["rgb"]["frac"] for o in OBJ for x in REP6[o]["sam6d"]]
noise_frac = f"{min(photo) * 100:.0f}–{max(photo) * 100:.0f}%"
rng2 = lambda v: f"{min(v):.2f}–{max(v):.2f}"
dtb = rng2([x[2] for o in OBJ for x in RB[o][1:]])
dta = [x[2] for o in OBJ if o != "power_drill" for x in RA[o][1:]]
drill = REP["power_drill"]["scan2cad"]
drill_bad = max(drill, key=lambda x: x["pose_dt_mm"])
errb_all = f"{min(x[1] for o in OBJ for x in RB[o]):.1f}–{max(x[1] for o in OBJ for x in RB[o]):.1f}"
mus6 = RB["mustard_bottle"]

# ---------------------------------------------------------------- 跟控制前比
old_rows = []
for o in OBJ:
    oa, ob = OLD[o]["scan2cad"], OLD[o].get("sam6d_near", OLD[o]["sam6d"])
    na, nb = R[o]["scan2cad"], R[o][B]
    c = lambda g: pill(g)[0]
    old_rows.append(f"<tr><th scope='row'>{ZH[o]}</th>"
                    f"<td>{f1(oa['pose']['est_to_gt_mean_mm'])} → {f1(na['pose']['est_to_gt_mean_mm'])}</td><td class='g'>{c(oa['grasp'])} → {c(na['grasp'])}</td>"
                    f"<td>{f1(ob['pose']['est_to_gt_mean_mm'])} → {f1(nb['pose']['est_to_gt_mean_mm'])}</td><td class='g'>{c(ob['grasp'])} → {c(nb['grasp'])}</td></tr>")
old_ok_a = sum(OLD[o]["scan2cad"]["grasp"]["success"] for o in OBJ)
old_ok_b = sum(OLD[o].get("sam6d_near", OLD[o]["sam6d"])["grasp"].get("success", False) for o in OBJ)

# ---------------------------------------------------------------- 詳細表
det = []
for o in OBJ:
    a, b = R[o]["scan2cad"]["pose"], R[o][B]["pose"]
    det.append(f"<tr><th scope='row'>{ZH[o]}</th>"
               f"<td>{f1(a['est_to_gt_mean_mm'])} / {f1(a['est_to_gt_p95_mm'])}</td><td>{f1(a['gt_to_est_mean_mm'])} / {f1(a['gt_to_est_p95_mm'])}</td><td>{f1(a['center_err_mm'])}</td>"
               f"<td>{R[o]['scan2cad']['silhouette_iou']:.2f}</td>"
               f"<td>{f1(b['est_to_gt_mean_mm'])} / {f1(b['est_to_gt_p95_mm'])}</td><td>{f1(b['gt_to_est_mean_mm'])} / {f1(b['gt_to_est_p95_mm'])}</td><td>{f1(b['center_err_mm'])}</td>"
               f"<td>{R[o][B]['sam6d_score']:.2f}</td></tr>")
tdet = []
for o in OBJ:
    t, u = R[o]["scan2cad"]["times"], R[o][B]["times"]
    tr = f"{t['trellis']}" + (f"（{t['trellis_runs']} 次）" if t["trellis_runs"] > 1 else "")
    tdet.append(f"<tr><th scope='row'>{ZH[o]}</th><td>{t['scan']}</td><td>{tr}</td><td>{t['register']}</td><td>{t['contacts']}</td>"
                f"<td>{f1(t['adapt'])}</td><td>{t['total_wall']}</td><td>{f1(u.get('SAM-6D 位姿'))}</td><td>{f1(u.get('N5K3'))}</td>"
                f"<td>{f1(u.get('ADAPT'))}</td><td>{f1(u.get('夾取'))}</td></tr>")

rng = lambda vals: f"{min(vals):.1f}–{max(vals):.1f}"
err_a = rng([R[o]["scan2cad"]["pose"]["est_to_gt_mean_mm"] for o in OBJ])
err_b = rng([R[o][B]["pose"]["est_to_gt_mean_mm"] for o in OBJ])
per_a = [R[o]["scan2cad"]["times"]["scan"] + R[o]["scan2cad"]["times"]["trellis"] + R[o]["scan2cad"]["times"]["register"] for o in OBJ]
per_b = [R[o][B]["times"]["SAM-6D 位姿"] for o in OBJ]
ratios = [R[o]["scan2cad"]["pose"]["est_to_gt_mean_mm"] / R[o][B]["pose"]["est_to_gt_mean_mm"] for o in OBJ]
ratio_t = (min(pa / pb for pa, pb in zip(per_a, per_b)), max(pa / pb for pa, pb in zip(per_a, per_b)))
mus = R["mustard_bottle"]["scan2cad"]
cams = [R[o][B]["scene_camera_err"] for o in OBJ if R[o][B].get("scene_camera_err")]
cam_txt = (f"{min(c['scene_camera_pos_err_mm'] for c in cams):.1f}–{max(c['scene_camera_pos_err_mm'] for c in cams):.1f} mm / "
           f"{min(c['scene_camera_rot_err_deg'] for c in cams):.2f}–{max(c['scene_camera_rot_err_deg'] for c in cams):.2f}°")
retry = [ZH[o] for o in OBJ if R[o]["scan2cad"]["times"]["trellis_runs"] > 1]

page = f"""<title>SAM-6D 與 scan2cad 流程比較</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Noto+Sans+TC:wght@400;500;700&display=swap">
<style>
/* 版面：單欄技術報告；每節先給結論句，再給圖和表。藍 = 原本流程，橘 = 流程一 */
:root {{
  --bg: #f5f6f8; --surface: #ffffff; --fg: #15191e; --muted: #56606b; --faint: #87909a;
  --line: #dfe3e8; --line-strong: #c4cad2;
  --s1: #2a78d6; --s2: #eb6834;
  --good: #11743a; --good-bg: #e3f3e8; --bad: #b8312b; --bad-bg: #fbe6e4;
  --sans: "Noto Sans TC", "PingFang TC", "Microsoft JhengHei", system-ui, sans-serif;
  --mono: "IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #111418; --surface: #191d22; --fg: #eceef1; --muted: #a9b1ba; --faint: #7b848e;
  --line: #2a3037; --line-strong: #3c444d; --s1: #3987e5; --s2: #d95926;
  --good: #52c27a; --good-bg: #173322; --bad: #f07a72; --bad-bg: #3a1c1a; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #111418; --surface: #191d22; --fg: #eceef1; --muted: #a9b1ba; --faint: #7b848e;
  --line: #2a3037; --line-strong: #3c444d; --s1: #3987e5; --s2: #d95926;
  --good: #52c27a; --good-bg: #173322; --bad: #f07a72; --bad-bg: #3a1c1a; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 15px; line-height: 1.7;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }}
main {{ max-width: 960px; margin: 0 auto; padding-block: 40px 64px; display: grid; gap: 48px; }}
h1, h2, h3 {{ text-wrap: balance; margin: 0; line-height: 1.3; }}
h1 {{ font-size: 1.9rem; font-weight: 700; letter-spacing: .01em; }}
h2 {{ font-size: 1.3rem; font-weight: 700; }}
h3 {{ font-size: 1rem; font-weight: 700; }}
p {{ margin: 0; max-width: 68ch; }}
section {{ display: grid; gap: 16px; min-width: 0; }}
.eyebrow {{ font-family: var(--mono); font-size: .78rem; letter-spacing: .06em; color: var(--muted); text-transform: uppercase; }}
.lede {{ color: var(--muted); }}
code, .mono {{ font-family: var(--mono); font-size: .88em; }}
.key {{ display: inline-flex; align-items: center; gap: 6px; white-space: nowrap; }}
.key i {{ width: 10px; height: 10px; border-radius: 50%; display: inline-block; }}
.k1 {{ background: var(--s1); }} .k2 {{ background: var(--s2); }}
.legend {{ display: flex; flex-wrap: wrap; gap: 8px 20px; color: var(--muted); font-size: .88rem; }}
.head {{ display: grid; gap: 12px; }}
.cmp {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
.cmp > div {{ background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 14px 16px; display: grid; gap: 8px; align-content: start; min-width: 0; }}
.cmp .m {{ font-size: .85rem; color: var(--muted); }}
.cmp .v {{ display: grid; gap: 2px; font-family: var(--mono); font-variant-numeric: tabular-nums; }}
.cmp .v span {{ display: flex; align-items: center; gap: 8px; }}
.cmp .v b {{ font-weight: 500; font-size: 1.15rem; }}
.cmp .v small {{ color: var(--muted); font-family: var(--sans); font-size: .8rem; }}
.find {{ display: grid; gap: 10px; padding: 0; margin: 0; list-style: none; counter-reset: f; }}
.find li {{ display: grid; grid-template-columns: 1.6rem minmax(0, 1fr); gap: 4px; counter-increment: f; }}
.find li::before {{ content: counter(f); font-family: var(--mono); color: var(--faint); }}
.flows {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
.flow {{ background: var(--surface); border: 1px solid var(--line); border-radius: 8px; overflow: hidden; display: grid; align-content: start; min-width: 0; }}
.flow img {{ display: block; width: 100%; height: auto; border-bottom: 1px solid var(--line); }}
.flow .body {{ padding: 14px 16px; display: grid; gap: 8px; }}
.flow dl {{ display: grid; grid-template-columns: 4.5em minmax(0, 1fr); gap: 4px 10px; margin: 0; font-size: .9rem; }}
.flow dt {{ color: var(--muted); }} .flow dd {{ margin: 0; }}
.chartbox {{ background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 12px 12px 4px; overflow-x: auto; }}
.chart {{ display: block; width: 100%; min-width: 560px; height: auto; font-family: var(--sans); }}
.chart .grid {{ stroke: var(--line); stroke-width: 1; }}
.chart .tick {{ fill: var(--faint); font-size: 12px; font-family: var(--mono); }}
.chart .rowlab {{ fill: var(--fg); font-size: 14px; }}
.chart .note {{ fill: var(--muted); font-size: 12.5px; }}
.chart .conn {{ stroke: var(--line-strong); stroke-width: 2; }}
.chart .dot {{ stroke: var(--surface); stroke-width: 2; }}
.chart .dot.s1 {{ fill: var(--s1); }} .chart .dot.s2 {{ fill: var(--s2); }}
.chart .hit {{ fill: transparent; cursor: default; outline: none; }}
.chart .hit:focus-visible {{ stroke: var(--fg); stroke-width: 1.5; }}
.fail {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; }}
td.g {{ font-family: var(--sans); }}
figure {{ margin: 0; display: grid; gap: 6px; min-width: 0; }}
figure img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--line); display: block; }}
figcaption {{ font-size: .85rem; color: var(--muted); }}
.tablewrap {{ overflow-x: auto; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; }}
table {{ border-collapse: collapse; width: 100%; font-size: .88rem; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 8px 12px; text-align: left; border-bottom: 1px solid var(--line); vertical-align: top; white-space: nowrap; }}
thead th {{ font-weight: 500; color: var(--muted); font-size: .8rem; }}
tbody tr:last-child > * {{ border-bottom: 0; }}
td {{ font-family: var(--mono); }}
.grasp td {{ font-family: var(--sans); }}
.grasp .sub {{ display: block; color: var(--muted); font-size: .8rem; margin-top: 2px; }}
.pill {{ display: inline-flex; align-items: center; gap: 4px; padding: 1px 9px; border-radius: 999px; font-size: .82rem; font-weight: 500; }}
.pill.good {{ color: var(--good); background: var(--good-bg); }}
.pill.bad {{ color: var(--bad); background: var(--bad-bg); }}
.rr {{ display: inline-flex; gap: 4px; }}
.rr b {{ width: 22px; height: 22px; border-radius: 50%; display: inline-grid; place-items: center; font-size: .75rem; font-weight: 500; }}
.rr b.good {{ color: var(--good); background: var(--good-bg); }} .rr b.bad {{ color: var(--bad); background: var(--bad-bg); }}
.wrap td {{ white-space: normal; min-width: 16em; }}
.grp {{ text-align: center; color: var(--fg); border-bottom: 1px solid var(--line-strong); }}
.limits {{ margin: 0; padding-left: 1.2em; display: grid; gap: 6px; max-width: 72ch; }}
.src {{ font-size: .85rem; color: var(--muted); display: grid; gap: 4px; }}
#tip {{ position: fixed; z-index: 20; max-width: 320px; pointer-events: none; background: var(--fg); color: var(--bg);
  font-size: .8rem; line-height: 1.5; padding: 6px 10px; border-radius: 6px; }}
@media (max-width: 720px) {{ .cmp, .flows, .fail {{ grid-template-columns: minmax(0, 1fr); }} h1 {{ font-size: 1.5rem; }} }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition: none !important; }} }}
</style>

<main>
  <header class="head">
    <div class="eyebrow">FR3 三爪手臂 · Isaac Sim · 8 個 YCB 物體 · 控制變因固定 · 2026-11-25</div>
    <h1>SAM-6D 與 scan2cad 流程比較</h1>
    <p class="lede">同樣是「看到物體 → 決定夾法 → 夾起來」。原本流程在不知道物體的情況下，從腕部相機的照片生成 CAD；流程一假設已經有 CAD，用一張 RGB-D 估位姿。後段的接觸區域生成（N5K3）、ADAPT 和夾取兩邊完全相同。這一版兩邊用同一個場景檔、同一份標定、同一組亂數種子。</p>
    <div class="legend" aria-label="圖例"><span class="key"><i class="k1"></i>原本流程（scan2cad）</span><span class="key"><i class="k2"></i>流程一（SAM-6D）</span></div>
  </header>

  <section aria-labelledby="sum">
    <h2 id="sum">一眼看</h2>
    <div class="cmp">
      <div><div class="m">CAD 表面到真值，平均</div><div class="v">
        <span><i class="key"><i class="k1"></i></i><b>{err_a}</b> mm</span>
        <span><i class="key"><i class="k2"></i></i><b>{err_b}</b> mm</span><small>8 個物體都算在內</small></div></div>
      <div><div class="m">夾取成功（{NR} 輪合計）</div><div class="v">
        <span><i class="key"><i class="k1"></i></i><b>{sum(ok_ra)}/{8 * NR}</b><small>每輪 {"、".join(map(str, ok_ra))}</small></span>
        <span><i class="key"><i class="k2"></i></i><b>{sum(ok_rb)}/{8 * NR}</b><small>每輪 {"、".join(map(str, ok_rb))}</small></span><small>每輪都失敗：電鑽（兩邊）；有成有敗：{"、".join(flip_a)}（原本）、{"、".join(flip_b)}（流程一）</small></div></div>
      <div><div class="m">感知時間（到得到 CAD 位姿為止）</div><div class="v">
        <span><i class="key"><i class="k1"></i></i><b>{min(per_a)}–{max(per_a)}</b> s</span>
        <span><i class="key"><i class="k2"></i></i><b>{min(per_b):.0f}–{max(per_b):.0f}</b> s</span><small>原本 = 掃描 + TRELLIS + 對齊</small></div></div>
    </div>
    <ol class="find">
      <li><p><b>位姿：流程一準 {min(ratios):.0f}–{max(ratios):.0f} 倍，8 個都估對。</b>它的 CAD 就是真實模型，只差位姿；原本流程的 CAD 是生成的，還多了形狀誤差。魔術方塊在 {CAM_M} m 的場景相機下也估對了。</p></li>
      <li><p><b>夾取：{NR} 輪合計原本 {sum(ok_ra)}/{8 * NR}、流程一 {sum(ok_rb)}/{8 * NR}。</b>電鑽兩邊每輪都失敗；流程一的電鑽位姿誤差不到 1 mm，所以問題在共用的接觸區域、ADAPT 和閉合。芥末瓶兩邊都有成有敗。原本流程生成的芥末瓶形狀本來就偏（TRELLIS 換了 3 個種子，輪廓 IoU 最高 {mus['silhouette_iou']:.2f}），另外香蕉、湯罐也各失敗一輪。</p></li>
      <li><p><b>重跑：後段每次都一樣，差異全部來自渲染雜訊。</b>輸入相同時，N5K3、ADAPT 和物理模擬每次結果逐位元相同。但 Isaac Sim 每次渲染的彩色影像都有一點不同，沒有種子可以固定。這點雜訊讓位姿差了不到 1 mm，有時就足以換掉選到的夾法，讓成敗翻轉。所以單跑一次的成功率不可靠，要看多輪。</p></li>
      <li><p><b>時間：流程一的感知快 {ratio_t[0]:.0f}–{ratio_t[1]:.0f} 倍。</b>SAM-6D 約 {min(per_b):.0f}–{max(per_b):.0f} 秒；原本流程要移動手臂拍照、跑 TRELLIS 再對齊，{min(per_a)}–{max(per_a)} 秒，TRELLIS 要重試的物體（{"、".join(retry)}）最慢。</p></li>
      <li><p><b>代價是前提條件。</b>流程一需要和實物一致、有貼圖的 CAD，加上一台標定好的深度相機；原本流程只要 RGB 相機和手臂，能處理沒看過的物體。</p></li>
    </ol>
  </section>

  <section aria-labelledby="ctrl">
    <h2 id="ctrl">控制變因</h2>
    <p>兩個流程只有「怎麼得到物體的 CAD 和位姿」不一樣，其他條件都固定成相同。</p>
    <div class="tablewrap"><table class="grasp wrap"><thead><tr><th>項目</th><th>兩邊共用的設定</th></tr></thead><tbody>
      <tr><th scope="row">場景</th><td>同一個場景檔 <code>sam6d_&lt;物體&gt;_cam562.json</code>：物體單獨放在標籤板中央 (0.47, −0.012) m，沒有其他物體；物體朝向、桌面、標籤板、燈光都相同</td></tr>
      <tr><th scope="row">手臂</th><td>同一個起始姿勢 home_q、同一個腕部相機（雜訊種子 7）</td></tr>
      <tr><th scope="row">標定</th><td>一份 <code>calibration/shared.json</code>，兩邊、8 個物體共用；不在每次執行時重新標定</td></tr>
      <tr><th scope="row">場景相機</th><td>流程一用的那台：離標籤板中心 {CAM_M} m，8 個物體同一個位置</td></tr>
      <tr><th scope="row">亂數種子</th><td>掃描規劃 1、TRELLIS 42（輪廓 IoU 低於 0.85 才依序換 43、44）、N5K3 0、網格取樣 7、夾取規劃 0、SAM-6D 42（PEM 另有 rd_seed 1；CAD 取樣 0）</td></tr>
      <tr><th scope="row">GPU</th><td>TRELLIS、N5K3、SAM-6D 都關掉 cuDNN 自動選演算法（benchmark 關、deterministic 開）；SAM-6D 另外固定 cuBLAS 的工作區</td></tr>
      <tr><th scope="row">後段</th><td>N5K3 → ADAPT → 夾取，程式和參數相同；成功 = 物體原點抬高至少 8 cm</td></tr>
    </tbody></table></div>
    <p>沒辦法固定的有兩個。一是原本流程腕部相機的拍照角度，它是依量到的物體大小規劃的，屬於方法本身，但規劃參數和種子都相同。二是 Isaac Sim 渲染的彩色影像：同一台相機同一個位置拍兩次，深度完全一樣，但彩色有 {noise_frac} 的像素差 1–2 個灰階。它用的即時路徑追蹤每一幀都隨機取樣，沒有種子可設；試過關掉降噪、陰影、反射、取樣抖動等四組設定，最好也只降到 22%。見下方「重跑一致性」。</p>
  </section>

  <section aria-labelledby="how">
    <h2 id="how">兩個流程拿到什麼輸入</h2>
    <div class="flows">
      <article class="flow"><img src="img/scan2cad_inputs.jpg" alt="腕部相機從四個角度拍的棒球照片，棒球放在標籤板中央" width="960" height="540">
        <div class="body"><h3><span class="key"><i class="k1"></i>原本流程（scan2cad）</span></h3>
        <dl><dt>前提</dt><dd>物體未知</dd><dt>相機</dt><dd>腕部 RGB，手臂移到 4 個角度拍；不用深度</dd>
        <dt>得到 CAD</dt><dd>visual hull + TRELLIS 生成，再對齊輪廓</dd><dt>外參</dt><dd>共用的手眼標定</dd></dl></div></article>
      <article class="flow"><img src="img/sam6d_inputs.jpg" alt="固定場景相機拍的棒球彩色影像與深度圖" width="960" height="540">
        <div class="body"><h3><span class="key"><i class="k2"></i>流程一（SAM-6D）</span></h3>
        <dl><dt>前提</dt><dd>有物體的貼圖 CAD</dd><dt>相機</dt><dd>固定的場景 RGB-D，離標籤板中心 {CAM_M} m，一張 640×480</dd>
        <dt>得到位姿</dt><dd>SAM-6D 分割 + 位姿 + RGB-D 一致性檢查</dd><dt>外參</dt><dd>畫面裡的 AprilTag PnP + 共用標定的 base_T_board</dd></dl></div></article>
    </div>
  </section>

  <section aria-labelledby="pose">
    <h2 id="pose">位姿與形狀</h2>
    <p>擺好位姿的 CAD 表面，到模擬裡真實物體表面的平均距離（基座座標，表面各取 30000 點）。這個量不受對稱影響，也能用在生成的 CAD 上。橫軸是對數刻度。</p>
    <div class="chartbox">{err_svg}</div>
    <h3>為什麼場景相機放在 {CAM_M} m</h3>
    <p>SAM-6D 先用 SAM 把影像切成候選區域，再跟 CAD 渲染出的範本比對。魔術方塊小而多色，相機在 0.94 m 和 0.57 m 時，候選裡沒有「整顆方塊」，只能選到一格貼紙，位姿差了 20 多公分。相機在 {CAM_M} m 時可以框到整顆方塊，在這個位置跑了 3 次都成功，所以兩個流程都固定用這台相機。其他 7 個物體在三種距離都估對。</p>
    <div class="fail">
      <figure><img src="img/rubiks_ism_far.jpg" alt="相機 0.94 米時的 SAM-6D 分割，只有一格綠色貼紙被框出" width="480" height="360"><figcaption>相機 0.94 m（方塊約 44 px）：只框到一格貼紙。失敗。</figcaption></figure>
      <figure><img src="img/rubiks_ism_near.jpg" alt="相機 0.57 米時的 SAM-6D 分割，只有一格貼紙被框出" width="480" height="360"><figcaption>相機 0.57 m（約 75 px）：又只框到一格貼紙。失敗。</figcaption></figure>
      <figure><img src="img/rubiks_ism_v1.jpg" alt="相機 0.56 米時的 SAM-6D 分割，整顆方塊被框出" width="480" height="360"><figcaption>相機 {CAM_M} m（約 75 px，本頁用的相機）：整顆方塊被框出。誤差 {f1(R['rubiks_cube'][B]['pose']['est_to_gt_mean_mm'])} mm，夾取成功。</figcaption></figure>
    </div>
  </section>

  <section aria-labelledby="rep">
    <h2 id="rep">重跑一致性（{NR} 輪）</h2>
    <p>兩個流程用完全相同的設定各跑 {NR} 輪。結論：後段每次都一樣，唯一會變的是 Isaac Sim 渲染的彩色影像。這點雜訊在幾個「選一個」的步驟被放大，最後讓部分物體的成敗翻轉。</p>
    <h3>輸入相同時，哪些步驟每次都一樣</h3>
    <p class="lede">把單一步驟用完全相同的輸入重跑，看它自己會不會變。</p>
    <div class="tablewrap"><table class="grasp wrap"><thead><tr><th>步驟</th><th>相同輸入重跑的結果</th></tr></thead><tbody>
      <tr><th scope="row">深度圖</th><td><span class="pill good">每次相同</span> 每一輪、每個物體都逐像素相同</td></tr>
      <tr><th scope="row">彩色影像</th><td><span class="pill bad">每次不同</span> {noise_frac} 的像素差 1–2 個灰階（渲染雜訊，無法固定）</td></tr>
      <tr><th scope="row">SAM-6D 位姿</th><td><span class="pill good">每次相同</span> 同一張 RGB-D 跑兩次，位移差 0.00006 mm，分數完全相同（修正後，見下）</td></tr>
      <tr><th scope="row">N5K3 接觸區域</th><td><span class="pill good">每次相同</span> 同一個擺好位姿的 CAD 跑 3 次，5 組輸出逐位元相同</td></tr>
      <tr><th scope="row">ADAPT + IK + 物理模擬</th><td><span class="pill good">每次相同</span> 同一組接觸區域夾 3 次，選到的夾法、關節角、物體最後的位置每一位數都相同</td></tr>
    </tbody></table></div>
    <p><b>這次找到並修正了一個沒被種子控制到的地方。</b>SAM-6D 的分割和位姿兩步都會從 CAD 表面隨機取點。新版 trimesh 沒給種子時，每次都建一個全新的亂數產生器，前面設的種子管不到。所以同一張 RGB-D 跑兩次，位姿會差 0.1–0.16 mm、0.4°。現在把取樣的種子固定為 0，同一張 RGB-D 的位姿差降到 0.00006 mm。剩下這點差異來自 GPU 的浮點運算順序，可以忽略。本頁其他節的流程一數據（<code>runs/ctrl</code>）是修正前跑的；下表流程一的 {NR} 輪是修正後重跑的，每輪誤差都在 {errb_all} mm，跟修正前同一個範圍。</p>
    <h3>{NR} 輪的結果</h3>
    <p class="lede">圓點依序是第 1、2、3 輪的夾取成敗。誤差是 CAD 表面到真值的平均距離。位移差是第 2、3 輪的物體位置跟第 1 輪差多少，取較大的那個。</p>
    <div class="tablewrap"><table><thead>
      <tr><th></th><th colspan="3" class="grp"><span class="key"><i class="k1"></i>原本流程</span></th><th colspan="3" class="grp"><span class="key"><i class="k2"></i>流程一（修正後）</span></th></tr>
      <tr><th>物體</th><th>夾取</th><th>誤差 mm</th><th>位移差 mm</th><th>夾取</th><th>誤差 mm</th><th>位移差 mm</th></tr></thead>
      <tbody>{"".join(rep_rows)}</tbody></table></div>
    <p>流程一每輪的位置差 {dtb} mm。原本流程除了電鑽以外，每輪差 {min(dta):.1f}–{max(dta):.1f} mm；電鑽有一輪 TRELLIS 換成另一個種子的形狀，輪廓 IoU {drill_bad['iou_base']:.2f} → {drill_bad['iou']:.2f}，位置差 {drill_bad['pose_dt_mm']:.0f} mm。流程一修正前的 {NR} 輪也一樣：每輪成功 {"、".join(map(str, ok_rb0))} 個，只有{"、".join(flip_b0)}翻轉。</p>
    <h3>雜訊在哪裡被放大</h3>
    <ul class="limits">
      <li><b>掃描視角。</b>原本流程先從正上方拍一張估物體大小，再規劃斜拍的距離。芥末瓶有一輪估出的半徑是 41.2 mm（另兩輪 37.4、37.8 mm），斜拍距離就從 0.42 m 變成 0.48 m，後面的照片全都不同。</li>
      <li><b>TRELLIS 保留哪個種子。</b>輪廓 IoU 低於 0.85 時會依序試 42、43、44，留 IoU 最高的一個。IoU 差一點點，留下的種子就換了（芥末瓶 44 → 43、電鑽 44 → 42），形狀跟著變。</li>
      <li><b>對稱物體的朝向。</b>棒球、湯罐繞對稱軸轉幾度到 180°，表面幾乎不變，所以誤差不受影響，但接觸區域是在轉過的 CAD 上算的，結果不同。</li>
      <li><b>ADAPT 挑哪一組。</b>位姿差不到 1 mm，接觸區域就會變，第一個可行的候選組可能換掉。流程一的芥末瓶就是這樣：位姿每輪只差 0.2 mm，夾取卻是 {"、".join("成功" if x[0] else "失敗" for x in mus6)}。</li>
    </ul>
    <p class="lede">要讓每次結果完全一樣，唯一的辦法是第一輪把相機影像存下來，之後每輪都用同一批影像。但這樣就測不到渲染雜訊對流程的影響了，所以這次沒有這樣做。</p>
  </section>

  <section aria-labelledby="grasp">
    <h2 id="grasp">夾取</h2>
    <p>成功 = 物體原點抬高至少 8 cm（目標 15 cm）。兩邊的場景、手臂起始姿勢和後段程式都相同。左欄是第 1 輪（<code>runs/ctrl</code>）的細節，圓點是 <code>runs/ctrl</code>、<code>ctrl_rep2</code>、<code>ctrl_rep3</code> 這 {NR} 輪的成敗（流程一是 SAM-6D 修正前跑的，見「重跑一致性」）。</p>
    <div class="tablewrap"><table class="grasp"><thead><tr><th>物體</th><th><span class="key"><i class="k1"></i>原本流程</span>（第 1 輪）</th><th>{NR} 輪</th><th><span class="key"><i class="k2"></i>流程一</span>（第 1 輪）</th><th>{NR} 輪</th></tr></thead>
    <tbody>{"".join(grasp_rows)}</tbody></table></div>
  </section>

  <section aria-labelledby="time">
    <h2 id="time">感知時間</h2>
    <p>從開始到得到「擺好位姿的 CAD」為止。原本流程 = 手臂掃描拍照 + TRELLIS + 對齊；流程一 = SAM-6D。{"、".join(retry)}的 TRELLIS 重試了 3 次，對齊也比較久。</p>
    <div class="chartbox">{time_svg}</div>
  </section>

  <section aria-labelledby="before">
    <h2 id="before">跟控制前比</h2>
    <p>上一版的兩個流程用的是不同場景：原本流程的目標物放在標籤板外，旁邊還有兩個其他物體；流程一的物體單獨在板中央，相機在 0.57 m；兩邊各用每個物體自己的標定檔。統一條件後，第 1 輪的夾取從 {old_ok_a}/8 比 {old_ok_b}/8 變成 {n_ok_a}/8 比 {n_ok_b}/8。流程一多成功的是魔術方塊，因為相機換到 {CAM_M} m。原本流程失敗的還是芥末瓶和電鑽，但芥末瓶的原因變了：之前位姿誤差 {OLD['mustard_bottle']['scan2cad']['pose']['est_to_gt_mean_mm']:.1f} mm 還是夾空，這次換了場景，TRELLIS 拿到的照片不同，生成的形狀偏掉（中心差 {mus['pose']['center_err_mm']:.0f} mm）。</p>
    <div class="tablewrap"><table><thead>
      <tr><th></th><th colspan="2" class="grp">原本流程</th><th colspan="2" class="grp">流程一</th></tr>
      <tr><th>物體</th><th>誤差 mm（前 → 後）</th><th>夾取</th><th>誤差 mm（前 → 後）</th><th>夾取</th></tr></thead>
      <tbody>{"".join(old_rows)}</tbody></table></div>
  </section>

  <section aria-labelledby="detail">
    <h2 id="detail">詳細數據</h2>
    <h3>位姿 / 形狀（mm）</h3>
    <p class="lede">CAD→真值：CAD 表面離真實表面多遠（準確度）。真值→CAD：真實表面有沒有被 CAD 涵蓋（完整度）。格式為平均 / 95%。輪廓 IoU 是原本流程自己的對齊分數，score 是 SAM-6D 的位姿分數。</p>
    <div class="tablewrap"><table><thead>
      <tr><th></th><th colspan="4" class="grp">原本流程</th><th colspan="4" class="grp">流程一</th></tr>
      <tr><th>物體</th><th>CAD→真值</th><th>真值→CAD</th><th>中心</th><th>輪廓 IoU</th><th>CAD→真值</th><th>真值→CAD</th><th>中心</th><th>score</th></tr></thead>
      <tbody>{"".join(det)}</tbody></table></div>
    <h3>時間（秒）</h3>
    <p class="lede">原本流程的「整條」含兩次 Isaac Sim 啟動；流程一的步驟時間不含 Isaac Sim 啟動（約 1 分鐘、只啟動一次）。</p>
    <div class="tablewrap"><table><thead>
      <tr><th></th><th colspan="6" class="grp">原本流程</th><th colspan="4" class="grp">流程一</th></tr>
      <tr><th>物體</th><th>掃描</th><th>TRELLIS</th><th>對齊</th><th>N5K3</th><th>ADAPT</th><th>整條</th><th>SAM-6D</th><th>N5K3</th><th>ADAPT</th><th>夾取</th></tr></thead>
      <tbody>{"".join(tdet)}</tbody></table></div>
  </section>

  <section aria-labelledby="lim">
    <h2 id="lim">這次比較的限制</h2>
    <ul class="limits">
      <li><b>每個流程只跑了 {NR} 輪。</b>有些物體的成敗會因渲染雜訊翻轉，{NR} 輪只能看出哪些物體不穩定，還算不出可靠的成功率。</li>
      <li><b>只測了「單一物體、沒有其他物體」的場景。</b>雜物對分割（SAM3、SAM-6D）的干擾不在這次比較裡。</li>
      <li><b>渲染的彩色影像每次有微小差異</b>，沒辦法固定，所以兩個流程都做不到每次結果完全一樣。</li>
      <li><b>流程一用的 CAD 就是模擬裡的物體</b>，是 SAM-6D 的最佳情況；實際物體和 CAD 會有落差。</li>
      <li><b>流程一的場景相機位置是挑過的</b>，挑的是魔術方塊能被分割出來的位置。流程一的場景相機外參對真值誤差 {cam_txt}。</li>
      <li>真值只在事後評估時使用，兩個流程本身都沒有用到。</li>
    </ul>
  </section>

  <footer class="src">
    <div>資料：<code>runs/ctrl/scan2cad_&lt;物體&gt;/</code>、<code>runs/ctrl/sam6d_&lt;物體&gt;/</code>、<code>runs/ctrl/logs/</code>（由 <code>compare/run_controlled.sh</code> 產生）；重跑：原本流程 <code>runs/ctrl</code>、<code>runs/ctrl_rep2</code>、<code>runs/ctrl_rep3</code>，流程一（修正後）<code>runs/ctrl_s6_r1..3</code>；控制前的結果在 <code>compare/results.json</code></div>
    <div>計算：<code>compare/compare_flows.py --ctrl runs/ctrl</code> → <code>runs/ctrl/results.json</code>；重跑比較：<code>compare/repeatability.py</code> → <code>compare/repeatability*.md</code>；網頁：<code>compare/make_page.py</code></div>
  </footer>
</main>
<div id="tip" role="tooltip" hidden></div>
<script>
(() => {{
  const tip = document.getElementById("tip");
  const show = (el, x, y) => {{
    tip.textContent = el.dataset.tip; tip.hidden = false;
    const w = tip.offsetWidth, h = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(x + 12, innerWidth - w - 8)) + "px";
    tip.style.top = Math.max(8, y - h - 12) + "px";
  }};
  document.querySelectorAll("[data-tip]").forEach(el => {{
    el.addEventListener("pointermove", ev => show(el, ev.clientX, ev.clientY));
    el.addEventListener("pointerleave", () => {{ tip.hidden = true; }});
    el.addEventListener("focus", () => {{ const r = el.getBoundingClientRect(); show(el, r.right, r.top); }});
    el.addEventListener("blur", () => {{ tip.hidden = true; }});
  }});
}})();
</script>
"""
os.makedirs(os.path.join(HERE, "site"), exist_ok=True)
open(os.path.join(HERE, "site", "index.html"), "w", encoding="utf-8").write(page)
print("wrote", os.path.join(HERE, "site", "index.html"))
