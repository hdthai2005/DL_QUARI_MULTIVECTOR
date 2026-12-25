"""Khung slide chỉ có chữ (16:9, chữ lớn để chiếu)."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "stix"})

INK, SUB, RULE = "#222222", "#6b6b6b", "#d4d4cf"
ACCENT = "#c27a12"            # cam (cùng tông T_q trong hình kiến trúc)
ACCENT2 = "#6a4c93"           # tím (cùng tông câu hỏi)
BODY = 15.5


class Slide:
    W, H = 13.333, 7.5

    def __init__(self, title):
        self.fig = plt.figure(figsize=(self.W, self.H))
        self.ax = ax = self.fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, self.W)
        ax.set_ylim(0, self.H)
        ax.axis("off")
        self.t(0.55, 6.85, title, size=26, weight="bold")
        ax.plot([0.55, self.W - 0.55], [6.42, 6.42], color=INK, lw=1.2)

    def t(self, x, y, s, size=BODY, color=INK, ha="left", va="baseline", **kw):
        return self.ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va, **kw)

    def rule(self, x0, x1, y, color=RULE, lw=0.8):
        self.ax.plot([x0, x1], [y, y], color=color, lw=lw)

    def col_header(self, x, text, color=ACCENT, y=5.85):
        self.t(x, y, text, size=20, weight="bold", color=color)
        return x, y - 0.62

    def sub(self, x, y, text):
        self.t(x, y, text, size=17, weight="bold", color=ACCENT2)
        return y - 0.5

    def kv(self, x, y, rows, key_w=1.7, dy=0.44, dl=0.31, size=BODY):
        """rows: (khoá, giá trị); giá trị nhiều dòng tách bằng '\n' (mỗi dòng một lệnh vẽ, cùng baseline)."""
        for k, v in rows:
            self.t(x, y, k, size=size, color=SUB)
            for i, ln in enumerate(v.split("\n")):
                self.t(x + key_w, y - i * dl, ln, size=size)
            y -= dy + dl * v.count("\n")
        return y

    def bullets(self, x, y, items, dy=0.48, size=BODY):
        for it in items:
            self.t(x + 0.05, y, "•", size=size, color=SUB)
            self.t(x + 0.35, y, it, size=size)
            y -= dy
        return y

    def save(self, name):
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        for ext, kw in ((".png", dict(dpi=200)), (".pdf", {}), (".svg", {})):
            self.fig.savefig(out + ext, facecolor="white", **kw)
        print("saved", out)
