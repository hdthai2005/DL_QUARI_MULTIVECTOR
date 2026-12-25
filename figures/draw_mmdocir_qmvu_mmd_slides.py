"""2 slide QMVU (train trên MMDocIR, nb30) y như slide 10 và 11 của QT trong slide_main_DL.pdf -> PDF riêng.

Cách làm: chép trang 10, 11 của deck (chỉ đọc deck), xoá phần chữ của QT bằng redaction (giữ ảnh nền và đường kẻ),
ghi chữ / số QMVU vào đúng vị trí cũ bằng cùng họ font Latin Modern Sans (figures/fonts).
Số tính lại từ colqwen/, colpali/, colsmol/ (output nb30) bằng local_tools/nb30_qmvu_slide_numbers.py; seed QMVU chọn cùng quy tắc
với slide QT (ColQwen2.5 s1, ColPali s3, ColSmol s1). Tự kiểm: hàm tính tái lập đúng số QT của slide 10 / 11.

Chạy: python -X utf8 figures/draw_mmdocir_qmvu_mmd_slides.py -> slide/slide_mmdocir_qmvu_mmd.pdf + figures/slide_mmdocir_qmvu_mmd_{1,2}.png
"""
import os
import sys

import pymupdf

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "local_tools"))
import nb30_qmvu_slide_numbers as N  # noqa: E402

DECK = os.path.join(HERE, "slide", "slide_main_DL.pdf")
OUT_PDF = os.path.join(HERE, "slide", "slide_mmdocir_qmvu_mmd.pdf")
FONTS = os.path.join(HERE, "figures", "fonts")
NAVY, TEXT, NOTE, WHITE, POS, NEG = 0x07325A, 0x172F46, 0x486176, 0xFFFFFF, 0x007286, 0xB64D2B
BACKBONES = ["ColQwen2.5", "ColPali", "ColSmol"]


def rgb(h):
    return ((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255


FONT = {k: pymupdf.Font(fontfile=os.path.join(FONTS, f"{k}.otf")) for k in ("lmsans10-regular", "lmsans10-bold", "lmsans9-regular")}


def put(page, x, y, s, size, font, color, align="left"):
    w = FONT[font].text_length(s, fontsize=size)
    x = x - w if align == "right" else x
    page.insert_text((x, y), s, fontsize=size, fontname=font.replace("-", ""), fontfile=os.path.join(FONTS, f"{font}.otf"),
                     color=rgb(color))
    return x, x + w


def sgn(v):
    r = round(v, 2)
    return ("+" if r >= 0 else "−") + f"{abs(r):.2f}", (POS if r >= 0 else NEG)


def numbers():
    data = {b: N.load(b) for b in N.DIRS}
    G = N.groups(data["ColQwen2.5"][1])
    for i, b in enumerate(BACKBONES):                       # tự kiểm: hàm tính ra đúng số QT trên slide
        PQ, Q = data[b]
        r = N.row10(PQ, Q, f"MMD_QT_tau07_s{N.QT_SEED[b]}@best")
        assert [round(r[k], 2) for k in ("m0", "new", "d", "r1", "r3", "r5")] == list(N.SLIDE10[b]), b
        g = N.grp(PQ, Q, G, f"MMD_QT_tau07_s{N.QT_SEED[b]}@best")
        assert all(round(g[k][0], 2) == N.SLIDE11[k][i] for k in N.SLIDE11), b
    seed = {}
    for b, (PQ, Q) in data.items():
        nd = {s: PQ[PQ.method == f"MMD_QMVU_tau07_s{s}@best"]["nd10"].mean() for s in range(4)}
        seed[b] = max(nd, key=nd.get)
    s10, s11 = {}, {}
    for b, (PQ, Q) in data.items():
        meth = f"MMD_QMVU_tau07_s{seed[b]}@best"
        s10[b] = N.row10(PQ, Q, meth)
        s11[b] = {k: v[0] for k, v in N.grp(PQ, Q, G, meth).items()}
    return seed, s10, s11


def redact(page, rects):
    for r in rects:
        page.add_redact_annot(pymupdf.Rect(r), fill=False)
    page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)


def slide10(page, S):
    rows_y = {"ColQwen2.5": 133.0, "ColPali": 148.9, "ColSmol": 164.8}
    cols = [("new", 199.7), ("d", 256.7), ("r1", 313.8), ("r3", 370.9), ("r5", 431.8)]
    rects = [(21, 5, 300, 21.5),                         # tiêu đề
             (21, 51, 330, 64.5),                        # dòng nhấn mạnh
             (180, 103, 201, 114),                       # nhãn cột "QT"
             (21, 177.5, 320, 188),                      # chú thích
             (21, 197, 425, 223),                        # câu chọn checkpoint / seed
             (427, 240, 441, 251)]                       # số trang
    for y in rows_y.values():
        rects += [(170, y - 8.5, 201, y + 2.5), (225, y - 8.5, 258, y + 2.5), (282, y - 8.5, 315, y + 2.5),
                  (339, y - 8.5, 372, y + 2.5), (400, y - 8.5, 433, y + 2.5)]
    redact(page, rects)
    put(page, 22.0, 17.2, "MMDocIR Results with QMVU on the Full Test Set", 14.35, "lmsans10-bold", WHITE)
    pos = [b for b in BACKBONES if round(S[b]["d"], 2) > 0]
    head = ("QMVU improves nDCG@10 on all three backbones" if len(pos) == 3 else
            "QMVU improves nDCG@10 on " + " and ".join(pos))
    _, x1 = put(page, 21.8, 61.2, head, 11.96, "lmsans10-bold", NAVY)
    assert x1 < 431.7
    put(page, 199.7, 111.5, "QMVU", 9.96, "lmsans10-bold", NAVY, "right")
    for b, y in rows_y.items():
        for k, xr in cols:
            if k == "new":
                put(page, xr, y, f"{S[b]['new']:.2f}", 9.96, "lmsans10-regular", TEXT, "right")
            else:
                s, c = sgn(S[b][k])
                put(page, xr, y, s, 9.96, "lmsans10-regular", c, "right")
    put(page, 21.8, 185.3, "Changes show QMVU minus MaxSim in points across all 1,658 test questions.", 8.97, "lmsans9-regular", NOTE)
    put(page, 21.8, 206.5, "We used validation nDCG@10 to choose checkpoints.", 10.91, "lmsans10-regular", TEXT)


def slide11(page, S):
    rows_y = {"table": 82.3, "recur": 96.6, "both": 116.6, "other": 130.9}
    cols = {"ColQwen2.5": 286.9, "ColPali": 356.4, "ColSmol": 431.8}
    rects = [(21, 4, 300, 20),                           # tiêu đề
             (21, 143, 290, 153.5),                      # chú thích
             (21, 196.5, 210, 208.5),                    # "QT may help distinguish the right cell"
             (238, 196.5, 405, 208.5),                   # "that QT can weaken false matches."
             (427, 240, 441, 251)]                       # số trang
    for y in rows_y.values():
        for xr in cols.values():
            rects.append((xr - 30, y - 8.5, xr + 1.5, y + 2.5))
    redact(page, rects)
    put(page, 22.0, 15.8, "MMDocIR Gains by Question Group with QMVU", 14.35, "lmsans10-bold", WHITE)
    for k, y in rows_y.items():
        for b, xr in cols.items():
            s, c = sgn(S[b][k])
            put(page, xr, y, s, 9.96, "lmsans10-regular", c, "right")
    put(page, 21.8, 150.9, "QMVU minus MaxSim in micro nDCG@10 points on the full test set.", 8.97, "lmsans9-regular", NOTE)
    _, x1 = put(page, 21.8, 205.5, "QMVU may help distinguish the right cell", 10.91, "lmsans10-regular", TEXT)
    assert x1 < 236, x1
    _, x1 = put(page, 239.1, 205.5, "that QMVU can weaken false matches.", 10.91, "lmsans10-regular", TEXT)
    assert x1 < 432, x1


def main():
    seed, s10, s11 = numbers()
    # câu chữ giữ nguyên của slide 11 phải còn đúng với số QMVU
    assert all(max(s11[b], key=s11[b].get) == "table" for b in BACKBONES), "Table không còn là nhóm tăng nhiều nhất"
    assert all(s11[b]["recur"] > 0 for b in BACKBONES)
    deck = pymupdf.open(DECK)
    doc = pymupdf.open()
    doc.insert_pdf(deck, from_page=9, to_page=10)
    slide10(doc[0], s10)
    slide11(doc[1], s11)
    doc.save(OUT_PDF, garbage=3, deflate=True)
    for i in range(2):
        doc[i].get_pixmap(dpi=200).save(os.path.join(HERE, "figures", f"slide_mmdocir_qmvu_mmd_{i + 1}.png"))
    print("seed QMVU:", seed)
    for b in BACKBONES:
        print(b, {k: round(v, 2) for k, v in s10[b].items() if k != "ci"}, {k: round(v, 2) for k, v in s11[b].items()})
    print("ghi", OUT_PDF)


if __name__ == "__main__":
    main()
