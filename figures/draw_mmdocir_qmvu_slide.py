"""Slide mới (PDF riêng, KHÔNG sửa slide_main_DL.pdf): MMDocIR có thêm QMVU τ0,07.

Nguồn số (tính lại từ file per-query, không gõ tay):
  - MaxSim, QMVU τ0,07 (best), QT τ0,07 nb18 (best): resultsnb29/mmdocir_qmvu07/<model>/mmdocir_per_query_qmvu07.pkl
  - QT train trên MMDocIR (seed như slide 10: ColQwen s2, ColPali s1, ColSmol s3; best): so-lieu-nb28/<model>/mmdocir_per_query_mmd.pkl
Khung slide (thanh tiêu đề, logo, đường kẻ chân trang) lấy từ ảnh nền của slide_main_DL.pdf (chỉ đọc).
Font: Latin Modern Sans (figures/fonts, bản OTF của GUST, cùng họ font với deck).

Chạy: python -X utf8 figures/draw_mmdocir_qmvu_slide.py  ->  slide/slide_mmdocir_qmvu.pdf + figures/slide_mmdocir_qmvu.png
"""
import os

import pandas as pd
import pymupdf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECK = os.path.join(HERE, "slide", "slide_main_DL.pdf")
OUT_PDF = os.path.join(HERE, "slide", "slide_mmdocir_qmvu.pdf")
OUT_PNG = os.path.join(HERE, "figures", "slide_mmdocir_qmvu.png")
FONTS = os.path.join(HERE, "figures", "fonts")

MODELS = [("ColQwen2.5", "colqwen2.5", "colqwen", "MMD_QT_tau07_s2@best", 79.48),
          ("ColPali", "colpali", "colpali", "MMD_QT_tau07_s1@best", 74.33),
          ("ColSmol", "colsmol", "colsmol", "MMD_QT_tau07_s3@best", 76.64)]     # số nDCG@10 cuối = slide 10 (tự kiểm)

NAVY, TEXT, NOTE = 0x07325A, 0x172F46, 0x486176
POS, NEG, RULE, FILL = 0x007286, 0xB64D2B, (0.66275, 0.74118, 0.81569), (0.86, 0.92259, 0.93356)


def rgb(h):
    return ((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255


def load():
    rows = {}
    for lab, m29, m28, mmd, slide_val in MODELS:
        A = pd.read_pickle(os.path.join(HERE, "resultsnb29", "mmdocir_qmvu07", m29, "mmdocir_per_query_qmvu07.pkl"))
        B = pd.read_pickle(os.path.join(HERE, "so-lieu-nb28", m28, "mmdocir_per_query_mmd.pkl"))
        a0, b0 = A[A.method == "M0"].set_index("qidx"), B[B.method == "M0"].set_index("qidx")
        assert len(a0) == 1658 and float((a0[["nd10", "hit1"]] - b0.loc[a0.index][["nd10", "hit1"]]).abs().max().max()) == 0
        r = {}
        for key, T, meth in (("MaxSim", A, "M0"), ("QMVU", A, "QMVU_tau07_s0@best"), ("QT_v", A, "QT_tau07_s0@best"),
                             ("QT_m", B, mmd)):
            g = T[T.method == meth]
            assert len(g) == 1658, (lab, meth)
            r[key] = {k: 100 * float(g[k].mean()) for k in ("nd10", "hit1")}
        assert abs(round(r["QT_m"]["nd10"], 2) - slide_val) < 1e-9, (lab, r["QT_m"]["nd10"])
        rows[lab] = r
    return rows


class Page:
    def __init__(self, page):
        self.p = page
        self.f = {k: pymupdf.Font(fontfile=os.path.join(FONTS, f"{k}.otf"))
                  for k in ("lmsans10-regular", "lmsans10-bold", "lmsans9-regular")}

    def text(self, x, y, s, size, font="lmsans10-regular", color=TEXT, align="left"):
        w = self.f[font].text_length(s, fontsize=size)
        x = x - w if align == "right" else (x - w / 2 if align == "center" else x)
        self.p.insert_text((x, y), s, fontsize=size, fontname=font.replace("-", ""),
                           fontfile=os.path.join(FONTS, f"{font}.otf"), color=rgb(color))
        return w

    def rule(self, x0, x1, y, w):
        self.p.draw_line((x0, y), (x1, y), color=RULE, width=w)


def delta(v):
    r = round(v, 2)
    if r == 0:
        return "±0.00", NOTE
    return ("+" if r > 0 else "−") + f"{abs(r):.2f}", (POS if r > 0 else NEG)


def main():
    R = load()
    deck = pymupdf.open(DECK)
    bg = deck.extract_image(deck[9].get_images()[0][0])["image"]           # nền chung của deck (thanh tiêu đề + chân trang)
    W, H = deck[9].rect.width, deck[9].rect.height
    doc = pymupdf.open()
    pg = doc.new_page(width=W, height=H)
    pg.insert_image(pg.rect, stream=bg)
    P = Page(pg)

    L, Rx = 21.8, 431.7
    P.text(22.0, 17.2, "MMDocIR Results with QMVU", 14.35, "lmsans10-bold", 0xFFFFFF)
    P.text(L, 59.0, "Without MMDocIR training, QMVU stays level with MaxSim", 11.96, "lmsans10-bold", NAVY)

    # cột: (nhãn, mép phải của số, mép phải của Δ)
    cols = {"MaxSim": 184.0, "QMVU": 232.0, "QT_v": 298.0, "QT_m": 384.0}
    DW = 26.0                                                    # chỗ cho Δ bên phải số
    BX = 76.0                                                    # cột Backbone
    y = 70.0
    P.rule(L, Rx, y, 0.867)
    # tiêu đề nhóm
    gy = 82.5
    x0, x1 = cols["QMVU"] - 34, cols["QT_v"] + DW
    w = P.text((x0 + x1) / 2, gy, "ViDoRe-trained (seed 0)", 9.96, "lmsans10-bold", NAVY, "center")
    x2, x3 = Rx - 90.0, Rx
    assert w < x1 - x0 and x1 < x2 - 8, (w, x1, x2)
    P.rule(x0, x1, gy + 3.2, 0.325)
    w = P.text((x2 + x3) / 2, gy, "MMDocIR-trained", 9.96, "lmsans10-bold", NAVY, "center")
    assert w < x3 - x2, w
    P.rule(x2, x3, gy + 3.2, 0.325)
    hy = 98.0
    P.text(L, hy, "Metric", 9.96, "lmsans10-bold", NAVY)
    P.text(BX, hy, "Backbone", 9.96, "lmsans10-bold", NAVY)
    for k, lab in (("MaxSim", "MaxSim"), ("QMVU", "QMVU"), ("QT_v", "QT"), ("QT_m", "QT")):
        P.text(cols[k] + (DW if k != "MaxSim" else 0), hy, lab, 9.96, "lmsans10-bold", NAVY, "right")
    P.rule(L, Rx, hy + 4.0, 0.542)

    step, y = 13.6, hy + 4.0
    # nền nhạt cho cột QMVU (cột mới)
    n_rows = 6
    pg.draw_rect(pymupdf.Rect(cols["QMVU"] - 31, y + 1.2, cols["QMVU"] + DW + 3, y + 1.2 + 2 * 3 * step + 4.0),
                 color=None, fill=FILL, overlay=True)
    for gi, (met, mlab) in enumerate((("nd10", "nDCG@10"), ("hit1", "Hit@1"))):
        for i, (lab, *_rest) in enumerate(MODELS):
            y += step
            if i == 0:
                P.text(L, y, mlab, 9.96, "lmsans10-bold", NAVY)
            P.text(BX, y, lab, 9.96)
            base = R[lab]["MaxSim"][met]
            P.text(cols["MaxSim"], y, f"{base:.2f}", 9.96, align="right")
            for k in ("QMVU", "QT_v", "QT_m"):
                v = R[lab][k][met]
                P.text(cols[k], y, f"{v:.2f}", 9.96, align="right")
                s, c = delta(v - base)
                P.text(cols[k] + DW, y, s, 7.47, "lmsans9-regular", c, "right")
        y += 4.0
        P.rule(L, Rx, y, 0.867 if gi == 1 else 0.542)
    n1 = y + 10.0
    notes = ["Micro averages over all 1,658 test questions. Small numbers: change from MaxSim in points.",
             "ViDoRe-trained: seed 0, best-validation checkpoint, no MMDocIR training. Last column repeats slide 10.",
             "All QMVU changes have 95% CIs (bootstrap over documents) that include 0."]
    for i, t in enumerate(notes):
        w = P.text(L, n1 + 10.0 * i, t, 8.97, "lmsans9-regular", NOTE)
        assert L + w <= Rx + 0.5, (t, w)
    assert n1 + 20.0 < 232, "chữ chạm chân trang"
    doc.save(OUT_PDF, garbage=3, deflate=True)
    doc[0].get_pixmap(dpi=200).save(OUT_PNG)
    for lab in R:
        print(lab, {k: {m: round(v, 2) for m, v in d.items()} for k, d in R[lab].items()})
    print("ghi", OUT_PDF, "và", OUT_PNG)


if __name__ == "__main__":
    main()
