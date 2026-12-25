# Historical NB15 outputs only. For the current comparison run nb19_tau07_report.py.
"""Các bảng bổ sung cho ViDoRe v3, phương án B. Dùng chung hàm chọn câu của v4_2000_report.py.
Báo cáo theo ngôn ngữ câu hỏi, ngôn ngữ tài liệu, ctype và qtype. Các nhóm nhãn có thể chồng nhau.

Chạy: python -X utf8 local_tools/v4_2000_extra.py  → ket_qua_local/luu_tru_tau02/V4_2000_extra_{QT,QMVU}.csv, ket_qua_local/luu_tru_tau02/SO_LIEU_V4_2000_THEM.md
"""
import datetime, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nb22_local as L
import v4_2000_report as V

DOC_LANG = {"computer_science": "english", "finance_en": "english", "pharmaceuticals": "english", "hr": "english",
            "industrial": "english", "physics": "french", "energy": "french", "finance_fr": "french"}
LANGS = ["english", "french", "spanish", "german", "italian", "portuguese"]
CTYPES = ["Text", "Table", "Chart", "Infographic", "Image", "Mixed", "Other"]
QTYPES = ["extractive", "numerical", "boolean", "enumerative", "open-ended", "compare-contrast", "multi-hop"]
EXP_ALL = {"QT": (0.85, 0.66, 1.28), "QMVU": (-2.71, -0.83, -0.77)}


def main():
    os.makedirs("ket_qua_local/luu_tru_tau02", exist_ok=True)
    Q, SQ, RJ, OUT = V.load()
    assert "QMVU" in OUT, "cần per_query.pkl của notebook 15 bản 2"
    KEEP, H1, H2, H12, KHAC = V.keep_mask(Q, SQ, RJ, OUT)
    CL = Q["cluster"].astype(str).values
    lang = Q["lang"].astype(str).values
    dlang = Q["corpus"].astype(str).map(DOC_LANG).values
    has = lambda col, v: Q[col].apply(lambda xs: v in xs).values
    G = [("cả tập", V.ALL_LABEL, KEEP)]
    G += [("nhóm luật", "Hàng 1: con số / bảng", KEEP & H1), ("nhóm luật", "Hàng 2: nội dung không phải chữ", KEEP & H2),
          ("nhóm luật", "Hàng 1 + 2", KEEP & H12), ("nhóm luật", "Khác", KEEP & KHAC)]
    G += [("ngôn ngữ", l, KEEP & (lang == l)) for l in LANGS]
    G += [("ngôn ngữ", "5 ngôn ngữ khác tiếng Anh", KEEP & (lang != "english"))]
    G += [("cùng / khác", "cùng ngôn ngữ tài liệu", KEEP & (lang == dlang)),
          ("cùng / khác", "khác ngôn ngữ tài liệu", KEEP & (lang != dlang))]
    G += [("ctype", c, KEEP & has("ctype", c)) for c in CTYPES]
    G += [("qtype", t, KEEP & has("qtype", t)) for t in QTYPES]
    res = {}
    for meth, O in OUT.items():
        rows = []
        for part, name, sel in G:
            for r in L.group_rows(O, CL, name, part, sel):
                r["phương pháp"] = meth
                rows.append(r)
        R = pd.DataFrame(rows)
        got = tuple(round(v, 2) for v in R[R["nhóm"] == V.ALL_LABEL]["ΔnDCG@10"])
        assert all(abs(a - b) < 0.006 for a, b in zip(got, EXP_ALL[meth])), (meth, got)
        V.public_rows(R, meth).to_csv(f"ket_qua_local/luu_tru_tau02/V4_2000_extra_{meth}.csv", index=False)
        res[meth] = R
    print("tự kiểm OK: cả tập khớp SO_LIEU_V4_2000.md")

    vn = V.vn
    md = [f"""# ViDoRe v3 — Số liệu bổ sung cho phương án B

Tạo ngày {datetime.date.today().isoformat()} bằng `local_tools/v4_2000_extra.py`, cùng dữ liệu và cùng tập 12.498 câu như
[bảng chính](SO_LIEU_V4_2000.md). Tập này được chọn sau khi xem kết quả QT, loại 947 lượt thuộc hợp hai hàng và 1.069 lượt Khác.
 Δ = phương pháp − M0 (thang 0–100); CI95 bootstrap theo cụm câu hỏi, {L.N_BOOT} lần; thắng / thua theo dấu Δ.
Nhãn ctype / qtype là nhãn gốc của ViDoRe v3; một câu nhiều nhãn được tính ở mọi nhãn của nó. "Cùng ngôn ngữ tài liệu" = câu
tiếng Anh trên 5 bộ tiếng Anh và câu tiếng Pháp trên 3 bộ tiếng Pháp.
"""]
    for meth, R in res.items():
        md.append(f"\n## {V.METH[meth]}\n\n| Phần | Nhóm | Số câu | ΔnDCG@10 (ColQwen · ColPali · ColSmol) | CI95 ΔnDCG@10 | nDCG thắng / thua | ΔHit@1 | CI95 ΔHit@1 | Hit@1 thắng / thua |\n|---|---|---|---|---|---|---|---|---|\n")
        for (name, part), g in R.groupby(["nhóm", "bước"], sort=False):
            ci = lambda k: " · ".join(s.replace(".", ",") for s in g[f"CI Δ{k}"])
            md.append(f"| {part} | {name} | {int(g['số câu'].iloc[0])} | {' · '.join(vn(v) for v in g['ΔnDCG@10'])} | {ci('nDCG@10')} | "
                      f"{' · '.join(f'{w}/{l}' for w, l in zip(g['_nd10_W'], g['_nd10_L']))} | "
                      f"{' · '.join(vn(v) for v in g['ΔHit@1'])} | {ci('Hit@1')} | "
                      f"{' · '.join(f'{w}/{l}' for w, l in zip(g['_hit1_W'], g['_hit1_L']))} |\n")
    open("ket_qua_local/luu_tru_tau02/SO_LIEU_V4_2000_THEM.md", "w", encoding="utf-8").write("".join(md))
    print("đã ghi ket_qua_local/luu_tru_tau02/SO_LIEU_V4_2000_THEM.md và ket_qua_local/luu_tru_tau02/V4_2000_extra_*.csv")


if __name__ == "__main__":
    main()
