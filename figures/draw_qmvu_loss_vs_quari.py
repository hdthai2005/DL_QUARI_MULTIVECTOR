"""Slide chữ: hàm loss đối xứng (qmv_update.loss_fn) + khác biệt ngắn so với QuARI gốc (arXiv 2505.21647).
Chạy: python -X utf8 figures/draw_qmvu_loss_vs_quari.py  ->  figures/qmvu_loss_vs_quari.{png,pdf,svg}"""
from _slidetext import Slide, SUB, ACCENT, ACCENT2

s = Slide("Loss and differences from QuARI")

# ---------------- loss
x, y = s.col_header(0.55, "Symmetric contrastive loss")
s.t(x, y, r"$S_{bc} = s(q_b, p_c)$:  score of query $b$ and page $c$")
y -= 0.8
s.t(x, y, "Query → pages", size=16, color=ACCENT2, weight="bold")
s.t(x, y - 0.62, r"$\mathcal{L}_{row} = -\sum_c\, \alpha_{bc}\,\log\,\mathrm{softmax}_c\,(S_{bc}/\tau)$", size=19)
s.t(x, y - 1.15, r"$\alpha = 1$ gold page,  $w_k$ semi-positive,  $0$ otherwise", color=SUB)
y -= 1.85
s.t(x, y, "Gold page → queries", size=16, color=ACCENT2, weight="bold")
s.t(x, y - 0.62, r"$\mathcal{L}_{col} = -\log\,\mathrm{softmax}_b\,(S_{bb}/\tau)$", size=19)
y -= 1.6
s.t(x, y, r"$\mathcal{L} = \frac{1}{2}\,(\mathcal{L}_{row} + \mathcal{L}_{col}),\qquad \tau = 0.07$", size=21)
s.t(x, y - 0.55, "averaged over the batch; duplicate gold pages are masked", color=SUB)

# ---------------- QuARI vs ours
x0 = 7.0
x, y = s.col_header(x0, "vs. original QuARI")
c1, c2, x_end = x0 + 1.85, x0 + 3.85, s.W - 0.55
s.t(c1, y, "QuARI", size=15, color=SUB, weight="bold")
s.t(c2, y, "Ours", size=15, color=ACCENT, weight="bold")
s.rule(x0, x_end, y - 0.2, color="#222222", lw=1.0)
rows = [("Embedding", "single vector", "multi-vector, MaxSim"),
        ("Rank $r$", "64", "128"),
        ("Init", "zero $U/V$ tokens", "$T_q = I$ (start = M0)"),
        ("Noise", r"$\mathcal{N}(0,1)$", r"$\sigma = 0.1$"),
        ("Batch", "320, in-batch", "32 + 7 hard negatives"),
        ("Semi-pos.", "both directions", "query → page only"),
        ("Query $q'$", "one control token", "per token (QMVU)\nunchanged (QT)")]
y -= 0.62
for k, a, b in rows:
    lines = b.split("\n")
    s.t(x0, y, k, color=SUB)
    s.t(c1, y, a)
    for i, ln in enumerate(lines):
        s.t(c2, y - i * 0.31, ln)
    y -= 0.31 * (len(lines) - 1)
    s.rule(x0, x_end, y - 0.2)
    y -= 0.52
s.t(x0, y - 0.05, r"Kept: $\tau = 0.07$, AdamW + cosine LR, $T = UV^{\top}$, $\ell_2$-normalised $T d$", size=14,
    color=SUB)

s.save("qmvu_loss_vs_quari")
