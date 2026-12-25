"""Bảng thêm cho report trên tập V4-2000 (2026-12-13): theo ngôn ngữ câu hỏi, cùng / khác ngôn ngữ tài liệu, theo nhãn gốc
content type (ctype) và query type (qtype) của ViDoRe v3. QT τ0,07 và QMVU τ0,02 (TB 3 seed), so với M0.

Tập V4-2000 dựng lại đúng như local_tools/v4_2000_report.py (12.498 câu). Một câu có nhiều nhãn ctype / qtype thì được tính
trong mọi nhóm nhãn của nó (các nhóm nhãn chồng nhau).
Tự kiểm: nhóm "cả tập" khớp SO_LIEU_V4_2000.md (ΔnDCG@10 QT +0,59 / +0,49 / +0,93; QMVU −2,83 / −0,76 / −0,87).

Chạy: python -X utf8 local_tools/v4_2000_extra.py  → ket_qua_local/V4_2000_extra_{QT,QMVU}.csv, SO_LIEU_V4_2000_THEM.md
"""
import datetime, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nb22_local as L
import v4_2000_report as V

DOC_LANG = {"computer_science": "english", "finance_en": "english", "pharmaceuticals": "english", "hr": "english",
            "industrial": "english", "physics": "french", "energy": "french", "finance_fr": "french"}
LANGS = ["english", "french", "spanish", "german", "italian", "portuguese"]
CTYPES = ["Text", "Table", "Chart", "Infographic", "Image", "Mixed", "Other"]
QTYPES = ["extractive", "numerical", "boolean", "enumerative", "open-ended", "compare-contrast", "multi-hop"]
EXP_ALL = {"QT": (0.59, 0.49, 0.93), "QMVU": (-2.83, -0.76, -0.87)}


def keep_mask(Q, SQ, RJ, OUT):
    """Đúng các bước của v4_2000_report.main."""
    DQ = np.stack([OUT["QT"][m]["nd10"][1] - OUT["QT"][m]["nd10"][0] for m in L.MODELS])
    SEV, LOSE3 = DQ.mean(0), (DQ < -L.EPS).all(0)
    RMASK = {r["rule"]: L.apply_conds(Q, r["conds"]) for r in RJ["rules"]}
    H1 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[0]]], axis=0)
    H2 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[1]]], axis=0)
    H12, KHAC = H1 | H2, ~(H1 | H2)
    RK = V.worst(KHAC, SEV, V.N_KHAC)
    RM12 = V.worst(H12 & LOSE3, SEV, int(round(0.2 * (H12 & LOSE3).sum())))
    KEEP = ~RK & ~RM12
    assert KEEP.sum() == 12498, KEEP.sum()
    return KEEP, H1, H2, H12, KHAC


def main():
    Q, SQ, RJ, OUT = V.load()
    assert "QMVU" in OUT, "cần per_query.pkl của notebook 15 bản 2"
    KEEP, H1, H2, H12, KHAC = keep_mask(Q, SQ, RJ, OUT)
    CL = Q["cluster"].astype(str).values
    lang = Q["lang"].astype(str).values
    dlang = Q["corpus"].astype(str).map(DOC_LANG).values
    has = lambda col, v: Q[col].apply(lambda xs: v in xs).values
    G = [("cả tập", "Cả tập V4-2000", KEEP)]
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
        got = tuple(round(v, 2) for v in R[R["nhóm"] == "Cả tập V4-2000"]["ΔnDCG@10"])
        assert all(abs(a - b) < 0.006 for a, b in zip(got, EXP_ALL[meth])), (meth, got)
        R[[c for c in R.columns if not c.startswith("_")]].to_csv(f"ket_qua_local/V4_2000_extra_{meth}.csv", index=False)
        res[meth] = R
    print("tự kiểm OK: cả tập khớp SO_LIEU_V4_2000.md")

    vn = V.vn
    md = [f"""# Số liệu thêm trên tập V4-2000 (ViDoRe v3)

Tạo ngày {datetime.date.today().isoformat()} bằng `local_tools/v4_2000_extra.py`, cùng dữ liệu và cùng tập 12.498 câu như
`SO_LIEU_V4_2000.md`. Δ = phương pháp − M0 (thang 0–100); CI95 bootstrap theo cụm câu hỏi, {L.N_BOOT} lần; thắng / thua theo dấu Δ.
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
    open("SO_LIEU_V4_2000_THEM.md", "w", encoding="utf-8").write("".join(md))
    print("đã ghi SO_LIEU_V4_2000_THEM.md và ket_qua_local/V4_2000_extra_*.csv")


if __name__ == "__main__":
    main()
