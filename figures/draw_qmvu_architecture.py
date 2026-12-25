"""Vẽ sơ đồ kiến trúc QMVU (QuARI cho multi-vector) theo phong cách hình 2 của paper QuARI.
Chạy: python -X utf8 figures/draw_qmvu_architecture.py  ->  figures/qmvu_architecture.{png,pdf,svg}"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle, FancyArrowPatch

plt.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "stix",
    "font.size": 7,
    "axes.linewidth": 0.6,
})

# ---------------------------------------------------------------- palette (flat, low saturation, như QuARI)
INK = "#2b2b2b"
EDGE = "#4a4a4a"
CONT_FC, CONT_EC = "#f3f3f1", "#b9b9b4"
Q_FC, Q_EC = "#e7dcf0", "#8c6bb1"          # câu hỏi (tím)
UV_FC, UV_EC = "#fde9b8", "#d69a2d"        # token U / V, T (vàng cam)
TR_FC, TR_EC = "#fbd79a", "#d48a1f"        # transformer
D_FC, D_EC = "#dcefd6", "#5f9e5f"          # patch trang (xanh lá)
ENC_FC, ENC_EC = "#e4e9f1", "#6f86a6"      # backbone đóng băng (xanh xám)
GREY = "#8a8a8a"

X0, X1, Y0, Y1 = 0.0, 170.0, -2.5, 68.0
FIG_W = 11.0
FIG_H = FIG_W * (Y1 - Y0) / (X1 - X0)

fig = plt.figure(figsize=(FIG_W, FIG_H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(X0, X1)
ax.set_ylim(Y0, Y1)
ax.set_aspect("equal")
ax.axis("off")


# ---------------------------------------------------------------- helpers
def rbox(x, y, w, h, fc, ec, r=1.0, lw=0.7, ls="-", z=1, alpha=1.0):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, ls=ls,
                       zorder=z, alpha=alpha)
    ax.add_patch(p)
    return p


def rect(x, y, w, h, fc, ec, lw=0.6, z=3, ls="-", hatch=None):
    p = Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls, hatch=hatch)
    ax.add_patch(p)
    return p


def trap(x, y, w, h, k, fc, ec, wide="left", z=3, lw=0.7):
    """Hình thang nằm ngang: cạnh rộng cao h, cạnh hẹp cao h*k."""
    d = h * (1 - k) / 2
    if wide == "left":
        pts = [(x, y), (x + w, y + d), (x + w, y + h - d), (x, y + h)]
    else:
        pts = [(x, y + d), (x + w, y), (x + w, y + h), (x, y + h - d)]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z))


FSC = 1.2                                  # phóng to mọi chữ (để chiếu slide)


def T(x, y, s, size=7, ha="center", va="center", color=INK, z=6, **kw):
    return ax.text(x, y, s, fontsize=size * FSC, ha=ha, va=va, color=color, zorder=z, **kw)


def arrow(p0, p1, color=EDGE, lw=0.75, ls="-", z=4, head=5.5, cs=None):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, ls=ls, zorder=z,
                        shrinkA=0, shrinkB=0, connectionstyle=cs or "arc3,rad=0", joinstyle="miter", capstyle="butt")
    ax.add_patch(a)


def poly_arrow(pts, color=EDGE, lw=0.75, ls="-", z=4, head=5.5):
    xs, ys = zip(*pts[:-1])
    ax.plot(list(xs) + [pts[-2][0]], list(ys) + [pts[-2][1]], color=color, lw=lw, ls=ls, zorder=z,
            solid_capstyle="butt", solid_joinstyle="miter")
    arrow(pts[-2], pts[-1], color=color, lw=lw, ls=ls, z=z, head=head)


def line(pts, color=EDGE, lw=0.75, ls="-", z=4):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", solid_joinstyle="miter")


def opnode(x, y, sym="+", r=1.15, z=6):
    ax.add_patch(Circle((x, y), r, fc="white", ec=EDGE, lw=0.7, zorder=z))
    if sym == "+":
        line([(x - r * 0.62, y), (x + r * 0.62, y)], lw=0.7, z=z + 1)
        line([(x, y - r * 0.62), (x, y + r * 0.62)], lw=0.7, z=z + 1)
    else:  # ×
        c = r * 0.45
        line([(x - c, y - c), (x + c, y + c)], lw=0.7, z=z + 1)
        line([(x - c, y + c), (x + c, y - c)], lw=0.7, z=z + 1)


def snowflake(x, y, s=1.05, color="#5b84b1"):
    for ang in (0, 60, 120):
        a = np.deg2rad(ang)
        dx, dy = s * np.cos(a), s * np.sin(a)
        line([(x - dx, y - dy), (x + dx, y + dy)], color=color, lw=0.6, z=8)
        for sgn in (1, -1):
            bx, by = x + sgn * dx * 0.6, y + sgn * dy * 0.6
            for off in (40, -40):
                b = a + np.deg2rad(off) + (np.pi if sgn < 0 else 0)
                line([(bx, by), (bx + 0.35 * s * np.cos(b), by + 0.35 * s * np.sin(b))], color=color, lw=0.5, z=8)


def stack(x, y, w, hcell, n, fc, ec, labels=None, gap=0.35, fs=5.6, dots_at=None, z=3):
    """Cột token từ trên xuống; trả về toạ độ tâm từng ô."""
    centers = []
    for i in range(n):
        yy = y - i * (hcell + gap)
        if dots_at is not None and i == dots_at:
            T(x + w / 2, yy + hcell / 2 + 0.25, r"$\vdots$", size=7, color=GREY)
            centers.append((x + w / 2, yy + hcell / 2))
            continue
        rect(x, yy, w, hcell, fc, ec, lw=0.55, z=z)
        if labels and labels[i]:
            T(x + w / 2, yy + hcell / 2, labels[i], size=fs)
        centers.append((x + w / 2, yy + hcell / 2))
    return centers


def hcells(x, y, wcell, h, n, fc, ec, gap=0.3, dots_at=None, z=3):
    out = []
    for i in range(n):
        xx = x + i * (wcell + gap)
        if dots_at is not None and i == dots_at:
            T(xx + wcell / 2, y + h / 2, r"$\cdots$", size=7, color=GREY)
        else:
            rect(xx, y, wcell, h, fc, ec, lw=0.5, z=z)
        out.append(xx + wcell / 2)
    return out


# =====================================================================================================
# (a) Frozen multi-vector encoder (ColPali family) — gói trong một khung gần vuông
# =====================================================================================================
EX, EY, EW, EH = 1.5, 6.0, 44.0, 55.5
rbox(EX, EY, EW, EH, CONT_FC, CONT_EC, r=2.0, lw=0.8, z=0)
T(EX + EW / 2, EY + EH + 2.4, "Frozen multi-vector encoder", size=8.2, weight="bold")
T(EX + EW / 2, EY + EH + 0.0 - 1.6, "ColQwen2.5  ·  ColPali  ·  ColSmol", size=6.2, color="#555555")

# query text
qx, qy, qw, qh = EX + 2.0, 42.0, 15.5, 9.6
rbox(qx, qy, qw, qh, "#f1ebf6", Q_EC, r=0.8, lw=0.6, z=2)
T(qx + qw / 2, qy + qh / 2 + 0.2, "Query: What was\nACME's revenue\nin 2023?", size=5.7, family="Consolas",
  linespacing=1.15)

# page image with patch grid
px, py, pw, ph = EX + 2.5, 11.0, 14.0, 22.0
rect(px + 0.5, py - 0.5, pw, ph, "#e2e2e2", "none", z=2)               # bóng giấy mảnh
rect(px, py, pw, ph, "white", "#9a9a9a", lw=0.6, z=3)
rect(px + 1.0, py + ph - 2.0, 6.5, 0.9, "#5a6b7d", "none", z=4)       # tiêu đề
for k in range(3):
    rect(px + 1.0, py + ph - 3.4 - k * 0.9, pw - 2.0 - (k == 2) * 3.0, 0.35, "#c9c9c9", "none", z=4)
# bar chart
bx0, by0 = px + 1.2, py + 6.6
for k, hh in enumerate([2.2, 3.1, 2.6, 4.0]):
    rect(bx0 + k * 1.35, by0, 0.9, hh, ["#9fb4c9", "#9fb4c9", "#9fb4c9", "#d69a2d"][k], "none", z=4)
line([(bx0 - 0.3, by0), (bx0 + 5.4, by0)], color="#9a9a9a", lw=0.4, z=4)
# table
tx0, ty0, tw, th = px + 7.6, py + 6.6, 4.4, 4.0
for r_ in range(4):
    for c_ in range(3):
        rect(tx0 + c_ * tw / 3, ty0 + r_ * th / 4, tw / 3, th / 4, "#eef2f6" if r_ == 3 else "white", "#b3b3b3",
             lw=0.3, z=4)
for k in range(3):
    rect(px + 1.0, py + 1.2 + k * 1.3, pw - 2.0 - (k == 0) * 4.0, 0.35, "#c9c9c9", "none", z=4)
# patch grid overlay
for c_ in range(1, 5):
    line([(px + c_ * pw / 5, py), (px + c_ * pw / 5, py + ph)], color="#6f86a6", lw=0.35, ls=(0, (2, 1.5)), z=5)
for r_ in range(1, 6):
    line([(px, py + r_ * ph / 6), (px + pw, py + r_ * ph / 6)], color="#6f86a6", lw=0.35, ls=(0, (2, 1.5)), z=5)
T(px + pw / 2, py - 2.3, "page image (patches)", size=5.8, color="#555555")

# vision encoder (page only)
vx = px + pw + 2.2
trap(vx, py + 3.0, 5.0, 11.5, 0.62, ENC_FC, ENC_EC, wide="left")
T(vx + 2.5, py + 8.75, "Vision\nenc.", size=5.9)
arrow((px + pw + 0.2, py + 8.75), (vx, py + 8.75))

# shared language model
lx, ly, lw_, lh = vx + 7.2, 13.5, 6.0, 36.0
rbox(lx, ly, lw_, lh, ENC_FC, ENC_EC, r=0.8, lw=0.7, z=3)
T(lx + lw_ / 2, ly + lh / 2, "Language model", size=6.6, rotation=90)
snowflake(lx + lw_ - 0.2, ly + lh + 0.2, s=1.05)
arrow((vx + 5.0, py + 8.75), (lx, py + 8.75))
arrow((qx + qw, qy + qh / 2), (lx, qy + qh / 2))

# projection 128-d
prx = lx + lw_ + 2.2
for yy in (qy + qh / 2, py + 8.75):
    rect(prx, yy - 3.2, 1.6, 6.4, "white", ENC_EC, lw=0.6, z=3)
    arrow((lx + lw_, yy), (prx, yy))
T(prx + 0.8, py + 8.75 - 4.6, "proj.", size=5.4, color="#555555")
T(prx + 0.8, qy + qh / 2 - 4.6, "proj.", size=5.4, color="#555555")

# outputs: Q (m×128) and D (n×128)
ox = prx + 4.0
qc = stack(ox, qy + qh / 2 + 3.6, 3.6, 1.35, 5, Q_FC, Q_EC, labels=[r"$q_1$", r"$q_2$", None, r"$q_m$", ""],
           dots_at=2, fs=5.6)
arrow((prx + 1.6, qy + qh / 2), (ox, qy + qh / 2))
T(EX + EW - 0.9, qy + qh / 2 - 6.9, r"$Q\in\mathbb{R}^{m\times128}$", size=6.4, ha="right")
dc = stack(ox, py + 8.75 + 4.4, 3.6, 1.35, 6, D_FC, D_EC, labels=[r"$d_1$", r"$d_2$", r"$d_3$", None, r"$d_n$", ""],
           dots_at=3, fs=5.6)
arrow((prx + 1.6, py + 8.75), (ox, py + 8.75))
T(EX + EW - 0.9, py + 8.75 - 7.4, r"$D\in\mathbb{R}^{n\times128}$", size=6.4, ha="right")
# ô cuối của Q = token đệm (augmentation) — gạch chéo nhẹ
rect(ox, qc[4][1] - 0.675, 3.6, 1.35, "white", Q_EC, lw=0.55, z=4, hatch="////")

QOUT = (ox + 3.6, qc[0][1])          # điểm ra của Q
DOUT = (ox + 3.6, py + 8.75)         # điểm ra của D

# =====================================================================================================
# (b) Query adaptation network H_θ
# =====================================================================================================
HX, HY, HW, HH = 52.0, 20.0, 74.5, 41.5
rbox(HX, HY, HW, HH, CONT_FC, CONT_EC, r=2.0, lw=0.8, z=0)
T(HX + HW / 2, HY + HH + 2.4, r"Query adaptation network $H_\theta$", size=8.2, weight="bold")

ytop = 52.5                            # dòng câu hỏi
# noise (train only)
nx = HX + 4.2
opnode(nx, ytop)
T(nx - 1.0, ytop + 5.0, r"noise $\sigma\,\mathcal{U}[0,1]\,\mathcal{N}(0,I)$", size=6.0, ha="left")
T(nx + 14.6, ytop + 5.0, "(training only)", size=5.3, color=GREY, style="italic", ha="left")
poly_arrow([(nx, ytop + 4.1), (nx, ytop + 1.15)], ls=(0, (2, 1.4)))
poly_arrow([QOUT, (HX - 1.8, QOUT[1]), (HX - 1.8, ytop), (nx - 1.15, ytop)])

# input MLP
mx = nx + 3.2
rbox(mx, ytop - 2.6, 5.2, 5.2, "white", Q_EC, r=0.5, lw=0.6, z=3)
T(mx + 2.6, ytop, "MLP\n+LN", size=5.6)
arrow((nx + 1.15, ytop), (mx, ytop))

# token column (input): m query tokens + r U-tokens + r V-tokens
cx, cw, chh = HX + 17.5, 4.4, 1.25
qtok = stack(cx, ytop + 1.6, cw, chh, 3, Q_FC, Q_EC, labels=[r"$x_1$", None, r"$x_m$"], dots_at=1, gap=0.3)
arrow((mx + 5.2, ytop), (cx, ytop))
T(mx + 2.6, ytop - 3.9, "+ pos, type emb.", size=5.2, color=GREY)
T(mx + 2.6, ytop - 5.7, r"$128\rightarrow256$", size=5.4, color="#555555")
T(cx - 0.5, ytop - 1.5, r"$m{\times}256$", size=5.2, color="#555555", ha="right")
utok = stack(cx, 46.4, cw, chh, 4, UV_FC, UV_EC, labels=[r"$u_1$", r"$u_2$", None, r"$u_r$"], dots_at=2, gap=0.3)
vtok = stack(cx, 39.4, cw, chh, 4, "#fff3d6", UV_EC, labels=[r"$v_1$", r"$v_2$", None, r"$v_r$"], dots_at=2, gap=0.3)
# brace for factor tokens
bxr = cx - 0.9
line([(bxr, 47.65), (bxr - 0.7, 47.65), (bxr - 0.7, 34.85), (bxr, 34.85)], lw=0.6)
T(bxr - 1.2, 41.2, "factor\ntokens", size=5.6, ha="right")
T(bxr - 1.2, 37.4, r"$2r{\times}256$", size=5.6, ha="right", color="#555555")
T(bxr - 1.2, 35.6, r"$(r=128)$", size=5.2, ha="right", color=GREY)

# transformer encoder
tx, ty, tw_, th_ = HX + 29.5, 36.0, 13.5, 14.5
rbox(tx, ty, tw_, th_, TR_FC, TR_EC, r=1.2, lw=0.75, z=3)
T(tx + tw_ / 2, ty + th_ / 2 + 2.4, "Transformer\nencoder", size=6.8)
T(tx + tw_ / 2, ty + 4.0, r"4 layers, $d{=}256$", size=5.4, color="#5a4a2a")
T(tx + tw_ / 2, ty + 2.2, "8 heads, FFN 1024", size=5.4, color="#5a4a2a")
T(tx + tw_ / 2, ty - 1.6, r"$(m{+}2r)\times256 \rightarrow (m{+}2r)\times256$", size=5.2, color="#555555")
mid = ty + th_ / 2
line([(cx + cw + 0.4, ytop + 2.85), (cx + cw + 1.4, ytop + 2.85), (cx + cw + 1.4, 35.0), (cx + cw + 0.4, 35.0)], lw=0.6)
arrow((cx + cw + 1.4, mid), (tx, mid))

# output column (refined)
ocx = tx + tw_ + 3.6
hq = stack(ocx, ytop + 1.6, cw, chh, 3, Q_FC, Q_EC, labels=[r"$h_1$", None, r"$h_m$"], dots_at=1, gap=0.3)
uo = stack(ocx, 46.4, cw, chh, 4, UV_FC, UV_EC, labels=[r"$u_1$", r"$u_2$", None, r"$u_r$"], dots_at=2, gap=0.3)
vo = stack(ocx, 39.4, cw, chh, 4, "#fff3d6", UV_EC, labels=[r"$v_1$", r"$v_2$", None, r"$v_r$"], dots_at=2, gap=0.3)
line([(ocx - 0.4, ytop + 2.85), (ocx - 1.4, ytop + 2.85), (ocx - 1.4, 35.0), (ocx - 0.4, 35.0)], lw=0.6)
arrow((tx + tw_, mid), (ocx - 1.4, mid))

# loop "L times"
ly_ = HY + 4.0
poly_arrow([(ocx + cw / 2, 34.6), (ocx + cw / 2, ly_), (cx + cw / 2, ly_), (cx + cw / 2, 34.6)], lw=0.7)
T((cx + ocx + cw) / 2, ly_ + 1.4, r"repeat $L=4$ times  (+ step embedding $t$)", size=6.0)

# decoders
dx_ = ocx + cw + 3.0
dw, dh = 5.0, 5.0
dqy, duy, dvy = ytop, 44.1, 37.1
for yy, lab in ((dqy, r"MLP$_q$"), (duy, r"MLP$_u$"), (dvy, r"MLP$_v$")):
    trap(dx_, yy - dh / 2, dw, dh, 0.6, "white", Q_EC if yy == dqy else UV_EC, wide="right")
    T(dx_ + dw / 2, yy, lab, size=5.7)
arrow((ocx + cw, dqy), (dx_, dqy))
arrow((ocx + cw, duy), (dx_, duy))
arrow((ocx + cw, dvy), (dx_, dvy))
T(dx_ - 1.0, 29.6, r"MLP$_{q,u,v}$: LN, Linear, GELU, Linear", size=5.2, ha="left", color="#555555")
T(dx_ - 1.0, 27.8, r"$256\rightarrow256\rightarrow128$, per token", size=5.2, ha="left", color="#555555")

# q' = normalize(q + Δ)
rx = dx_ + dw + 3.2
opnode(rx, dqy)
arrow((dx_ + dw, dqy), (rx - 1.15, dqy))
T((dx_ + dw + rx - 1.15) / 2, dqy + 1.4, r"$\Delta_i$", size=6.4)
# skip connection: clean q
sky = HY + HH - 2.2
poly_arrow([(HX - 1.8, ytop), (HX - 1.8, sky), (rx, sky), (rx, dqy + 1.15)], lw=0.65)
ax.add_patch(Circle((HX - 1.8, ytop), 0.42, fc=EDGE, ec="none", zorder=6))
T((ocx + rx) / 2 + 1.0, sky + 1.0, r"clean $q_i$ (residual)", size=5.4, color=GREY)
nrm_x = rx + 2.6
rbox(nrm_x, dqy - 2.0, 5.6, 4.0, "white", Q_EC, r=0.5, lw=0.6, z=3)
T(nrm_x + 2.8, dqy, r"$\ell_2$ norm", size=5.6)
arrow((rx + 1.15, dqy), (nrm_x, dqy))

# U, V = P + decoded columns
pu_x = rx - 1.2
for yy, nm in ((duy, "U"), (dvy, "V")):
    opnode(rx, yy)
    arrow((dx_ + dw, yy), (rx - 1.15, yy))
    T(rx, yy + 2.3, r"$+P$", size=6.0)
# U and V matrices (tall thin)
mux = rx + 3.0
rect(mux, duy - 3.0, 1.8, 6.0, UV_FC, UV_EC, lw=0.6)
rect(mux, dvy - 3.0, 1.8, 6.0, "#fff3d6", UV_EC, lw=0.6)
T(mux + 3.0, duy, r"$U$", size=7.2)
T(mux + 3.0, dvy, r"$V$", size=7.2)
arrow((rx + 1.15, duy), (mux, duy))
arrow((rx + 1.15, dvy), (mux, dvy))
T(mux + 0.9, dvy - 4.6, r"$U,V\in\mathbb{R}^{128\times r}$", size=5.4, color="#555555")
# T_q = U V^T
txq = HX + HW + 3.2
tqy = 36.5
tqs = 6.4
rect(txq, tqy, tqs, tqs, UV_FC, UV_EC, lw=0.75, z=3)
for k in range(1, 4):
    line([(txq + k * tqs / 4, tqy), (txq + k * tqs / 4, tqy + tqs)], color="#e7c27a", lw=0.35, z=4)
    line([(txq, tqy + k * tqs / 4), (txq + tqs, tqy + k * tqs / 4)], color="#e7c27a", lw=0.35, z=4)
T(txq + tqs / 2, tqy + tqs / 2, r"$T_q$", size=8.2, z=7)
T(txq + tqs / 2, tqy + tqs + 4.9, r"$T_q = UV^{\top}$", size=6.2)
T(txq + tqs / 2, tqy + tqs + 3.0, r"$\in\mathbb{R}^{128\times128}$", size=5.4, color="#555555")
T(txq + tqs / 2, tqy + tqs + 1.2, r"(init: $T_q=I$)", size=5.2, color=GREY)
line([(mux + 4.6, duy), (mux + 6.0, duy), (mux + 6.0, dvy), (mux + 4.6, dvy)], lw=0.6)
arrow((mux + 6.0, tqy + tqs / 2), (txq, tqy + tqs / 2))

# =====================================================================================================
# (c) Query-specific late interaction
# =====================================================================================================
LX = 137.0
T(LX + 15.5, HY + HH + 2.4, "Query-specific late interaction", size=8.2, weight="bold")

# q' column
qpx = LX + 4.0
n_r, n_c = 5, 7
cell_w, cell_h = 2.2, 2.2
mx0, my0 = qpx + 5.0, 33.0
qp = []
for i in range(n_r):
    yy = my0 + (n_r - 1 - i) * cell_h
    rect(qpx, yy + 0.2, 3.2, cell_h - 0.4, Q_FC, Q_EC, lw=0.5)
    qp.append(yy + cell_h / 2)
T(qpx + 1.6, my0 + n_r * cell_h + 1.6, r"$q^{\prime}$", size=7.4)
# q' arrives from l2-norm
poly_arrow([(nrm_x + 5.6, dqy), (qpx + 1.6, dqy), (qpx + 1.6, my0 + n_r * cell_h + 3.0)])
T(HX + HW + 1.6, dqy + 1.4, r"updated query tokens  $q^{\prime}\in\mathbb{R}^{m\times128}$", size=5.4, color=GREY, ha="left")

# similarity matrix
rng = np.random.default_rng(7)
S = rng.uniform(0.08, 0.55, size=(n_r, n_c))
best = [2, 5, 1, 5, 3]
for i, j in enumerate(best):
    S[i, j] = rng.uniform(0.72, 0.92)
cmap = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#f7f7f4", "#a9bfd4", "#4f6f8f"])
for i in range(n_r):
    for j in range(n_c):
        yy = my0 + (n_r - 1 - i) * cell_h
        rect(mx0 + j * cell_w, yy, cell_w, cell_h, cmap(S[i, j]), "white", lw=0.4, z=3)
for i, j in enumerate(best):
    yy = my0 + (n_r - 1 - i) * cell_h
    rect(mx0 + j * cell_w, yy, cell_w, cell_h, "none", "#c0392b", lw=0.9, z=5)
T(mx0 + n_c * cell_w / 2, my0 + n_r * cell_h + 1.5, r"$\cos(q_i^{\prime},\,\tilde d_j)$,  $m{\times}n$", size=6.4)

# transformed patches row under the matrix
trow_y = my0 - 3.6
cols = []
for j in range(n_c):
    rect(mx0 + j * cell_w + 0.2, trow_y, cell_w - 0.4, 2.6, D_FC, UV_EC, lw=0.5)
    cols.append(mx0 + j * cell_w + cell_w / 2)
T(mx0 - 1.2, trow_y + 1.3, r"$\tilde d$", size=7.0, ha="right")
T(mx0 - 1.2, trow_y - 1.4, r"$n{\times}128$", size=5.2, color="#555555", ha="right")
for c_ in cols:
    line([(c_, trow_y + 2.6), (c_, my0)], color="#b9b9b4", lw=0.35, z=2)

# D path: long bottom arrow -> (×) T_q -> l2 norm -> d~
dline_y = 1.6
xop = txq + tqs / 2
poly_arrow([DOUT, (EX + EW + 3.0, DOUT[1]), (EX + EW + 3.0, dline_y), (xop - 1.15, dline_y)])
opnode(xop, dline_y, sym="x")
arrow((xop, tqy), (xop, dline_y + 1.15))
T(xop + 1.0, (tqy + dline_y) / 2 + 3.0, r"$T_q d_j\in\mathbb{R}^{128}$", size=6.2, ha="left")
T((EX + EW + 3.0 + xop) / 2, dline_y - 1.6, r"patch embeddings of candidate pages  $D\in\mathbb{R}^{n\times128}$", size=5.6,
  color=GREY)
nx2 = xop + 4.0
rbox(nx2, dline_y - 2.0, 5.6, 4.0, "white", UV_EC, r=0.5, lw=0.6, z=3)
T(nx2 + 2.8, dline_y, r"$\ell_2$ norm", size=5.6)
arrow((xop + 1.15, dline_y), (nx2, dline_y))
poly_arrow([(nx2 + 5.6, dline_y), (mx0 + n_c * cell_w / 2, dline_y), (mx0 + n_c * cell_w / 2, trow_y)])

# row max + mean
rmx = mx0 + n_c * cell_w + 2.6
for i in range(n_r):
    yy = my0 + (n_r - 1 - i) * cell_h
    rect(rmx, yy + 0.2, 2.4, cell_h - 0.4, cmap(S[i, best[i]]), "#c0392b", lw=0.6)
    arrow((mx0 + n_c * cell_w + 0.2, yy + cell_h / 2), (rmx - 0.1, yy + cell_h / 2), lw=0.45, head=3.2,
          color="#9a9a9a")
T(rmx + 1.2, my0 + n_r * cell_h + 1.5, r"$\max_j$", size=6.4)
# score
sx, sy = rmx - 5.6, 18.5
arrow((rmx + 1.2, my0 - 0.2), (rmx + 1.2, sy + 2.2))
T(rmx + 2.0, (my0 + sy + 3.0) / 2, r"mean$_i$", size=5.6, ha="left", color="#555555")
rbox(sx + 1.5, sy - 2.2, 8.0, 4.4, "white", EDGE, r=0.6, lw=0.7, z=3)
T(sx + 5.5, sy, r"$s(q,p)$", size=8.0)

# =====================================================================================================
# legend
# =====================================================================================================
lgx, lgy = HX + 0.5, 17.4
snowflake(lgx + 1.0, lgy, s=1.0)
T(lgx + 2.8, lgy, "frozen", size=5.8, ha="left")
rbox(lgx + 10.6, lgy - 0.75, 2.8, 1.5, CONT_FC, CONT_EC, r=0.3, lw=0.6, z=4)
T(lgx + 14.2, lgy, r"trainable: $H_\theta$ only (≈3.7M params)", size=5.8, ha="left")
line([(lgx + 39.0, lgy), (lgx + 43.0, lgy)], ls=(0, (2, 1.4)))
T(lgx + 44.0, lgy, "training only", size=5.8, ha="left")
rect(lgx + 56.0, lgy - 0.65, 2.6, 1.3, "white", Q_EC, lw=0.5, z=4, hatch="////")
T(lgx + 59.4, lgy, "aug. tokens", size=5.8, ha="left")

# ---------------------------------------------------------------- hai biến thể: QMVU vs QT (khoảng trống giữa-dưới)
QP_FC = "#cbb3e3"                          # q' đã đổi (tím đậm hơn q)


def mini_stack(x, yc, fc, ec, n=3, w=3.2, h=0.8, gap=0.22):
    tot = n * h + (n - 1) * gap
    for k_ in range(n):
        rect(x, yc + tot / 2 - (k_ + 1) * h - k_ * gap, w, h, fc, ec, lw=0.5, z=4)


def card(x0, title, sub, qt):
    y0, w, h = 3.2, 36.0, 12.6
    rbox(x0, y0, w, h, "white", Q_EC if not qt else UV_EC, r=1.0, lw=0.8, z=1)
    T(x0 + 1.6, y0 + h - 1.7, title, size=7.0, ha="left", weight="bold", color=Q_EC if not qt else TR_EC)
    T(x0 + 1.6 + (7.2 if not qt else 3.6), y0 + h - 1.7, sub, size=5.6, ha="left", color=GREY)
    ym = y0 + 4.9
    qx, hx, ox = x0 + 4.2, x0 + 12.0, x0 + 26.5
    mini_stack(qx, ym, Q_FC, Q_EC)
    T(qx - 1.2, ym, r"$q$", size=7.0)
    rbox(hx, ym - 2.0, 8.0, 4.0, TR_FC, TR_EC, r=0.6, lw=0.6, z=3)
    T(hx + 4.0, ym, r"$H_\theta$", size=7.4)
    arrow((qx + 3.2, ym), (hx, ym))
    yq, yt = ym + 2.9, ym - 2.6
    # T_q (cả hai biến thể)
    rect(ox + 0.2, yt - 1.4, 2.8, 2.8, UV_FC, UV_EC, lw=0.6, z=4)
    T(ox + 4.0, yt, r"$T_q$", size=7.0, ha="left")
    poly_arrow([(hx + 8.0, ym - 1.0), (hx + 10.5, ym - 1.0), (hx + 10.5, yt), (ox + 0.2, yt)], lw=0.65)
    if not qt:
        mini_stack(ox, yq, QP_FC, Q_EC)
        T(ox + 4.0, yq, r"$q^{\prime}$", size=7.0, ha="left")
        poly_arrow([(hx + 8.0, ym + 1.0), (hx + 10.5, ym + 1.0), (hx + 10.5, yq), (ox, yq)], lw=0.65)
    else:
        mini_stack(ox, yq, Q_FC, Q_EC)
        T(ox + 4.0, yq, r"$q^{\prime}=q$", size=7.0, ha="left")
        poly_arrow([(qx + 1.6, ym + 1.4), (qx + 1.6, yq), (ox, yq)], lw=0.65, color=Q_EC)


card(HX, "QMVU", "query tokens + pages adapted", qt=False)
card(HX + 38.5, "QT", "only pages adapted", qt=True)

# nhánh chỉ có ở QMVU trong sơ đồ chính
rbox(dx_ - 1.0, dqy - 3.5, nrm_x + 5.6 + 1.0 - (dx_ - 1.0), 6.9, "none", Q_EC, r=0.8, lw=0.8, ls=(0, (3, 2)), z=2)
T(nrm_x + 5.6 + 0.6, dqy + 4.4, "QMVU only", size=5.4, ha="right", color=Q_EC, weight="bold")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qmvu_architecture")
kw = dict(bbox_inches="tight", pad_inches=0.04)
fig.savefig(out + ".png", dpi=300, **kw)
fig.savefig(out + ".pdf", **kw)
fig.savefig(out + ".svg", **kw)
print("saved", out)
