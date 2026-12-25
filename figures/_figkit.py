"""Bảng màu + hàm vẽ dùng chung cho các hình QMVU (cùng phong cách với draw_qmvu_architecture.py)."""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle, Circle, FancyArrowPatch

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "stix", "font.size": 7, "axes.linewidth": 0.6})

INK, EDGE, GREY, SUB = "#2b2b2b", "#4a4a4a", "#8a8a8a", "#555555"
CONT_FC, CONT_EC = "#f3f3f1", "#b9b9b4"
Q_FC, Q_EC = "#e7dcf0", "#8c6bb1"
UV_FC, UV_EC = "#fde9b8", "#d69a2d"
TR_FC, TR_EC = "#fbd79a", "#d48a1f"
D_FC, D_EC = "#dcefd6", "#5f9e5f"
ENC_FC, ENC_EC = "#e4e9f1", "#6f86a6"
NEG_FC, NEG_EC = "#f4d6cf", "#c0604a"
RED = "#c0392b"


class Kit:
    def __init__(self, x1, y0, y1, width=11.0):
        self.fig = plt.figure(figsize=(width, width * (y1 - y0) / x1))
        self.ax = ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.axis("off")

    def rbox(self, x, y, w, h, fc, ec, r=1.0, lw=0.7, ls="-", z=1):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec,
                                         lw=lw, ls=ls, zorder=z))

    def rect(self, x, y, w, h, fc, ec, lw=0.6, z=3, ls="-", hatch=None):
        self.ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, ls=ls, hatch=hatch))

    def trap(self, x, y, w, h, k, fc, ec, wide="left", z=3, lw=0.7):
        d = h * (1 - k) / 2
        pts = ([(x, y), (x + w, y + d), (x + w, y + h - d), (x, y + h)] if wide == "left"
               else [(x, y + d), (x + w, y), (x + w, y + h), (x, y + h - d)])
        self.ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=lw, zorder=z))

    def T(self, x, y, s, size=7, ha="center", va="center", color=INK, z=6, **kw):
        return self.ax.text(x, y, s, fontsize=size, ha=ha, va=va, color=color, zorder=z, **kw)

    def arrow(self, p0, p1, color=EDGE, lw=0.75, ls="-", z=4, head=5.5, cs=None):
        self.ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=head, lw=lw, color=color, ls=ls,
                                          zorder=z, shrinkA=0, shrinkB=0, connectionstyle=cs or "arc3,rad=0",
                                          joinstyle="miter", capstyle="butt"))

    def line(self, pts, color=EDGE, lw=0.75, ls="-", z=4):
        xs, ys = zip(*pts)
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt", solid_joinstyle="miter")

    def poly_arrow(self, pts, color=EDGE, lw=0.75, ls="-", z=4, head=5.5):
        self.line(pts[:-1], color=color, lw=lw, ls=ls, z=z)
        self.arrow(pts[-2], pts[-1], color=color, lw=lw, ls=ls, z=z, head=head)

    def dot(self, x, y, r=0.42, color=EDGE, z=6):
        self.ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=z))

    def snowflake(self, x, y, s=1.0, color="#5b84b1"):
        for ang in (0, 60, 120):
            a = np.deg2rad(ang)
            dx, dy = s * np.cos(a), s * np.sin(a)
            self.line([(x - dx, y - dy), (x + dx, y + dy)], color=color, lw=0.6, z=8)
            for sgn in (1, -1):
                bx, by = x + sgn * dx * 0.6, y + sgn * dy * 0.6
                for off in (40, -40):
                    b = a + np.deg2rad(off) + (np.pi if sgn < 0 else 0)
                    self.line([(bx, by), (bx + 0.35 * s * np.cos(b), by + 0.35 * s * np.sin(b))], color=color,
                              lw=0.5, z=8)

    def panel(self, x, y, w, h, title, tag=None):
        self.rbox(x, y, w, h, CONT_FC, CONT_EC, r=2.0, lw=0.8, z=0)
        self.T(x + w / 2, y + h + 2.2, title, size=8.2, weight="bold")

    def kv(self, x, y, rows, dy=2.25, kx=0.0, vx=14.0, size=6.0):
        """Bảng khoá–giá trị gọn (khoá xám, giá trị đậm)."""
        for i, (k, v) in enumerate(rows):
            yy = y - i * dy
            self.T(x + kx, yy, k, size=size, ha="left", color=SUB)
            self.T(x + vx, yy, v, size=size, ha="left")

    def save(self, name):
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        kw = dict(bbox_inches="tight", pad_inches=0.04)
        self.fig.savefig(out + ".png", dpi=300, **kw)
        self.fig.savefig(out + ".pdf", **kw)
        self.fig.savefig(out + ".svg", **kw)
        print("saved", out)
