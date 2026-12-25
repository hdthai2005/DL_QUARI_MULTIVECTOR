"""Điểm từng bộ con ViDoRe v3 (8 corpus × 6 ngôn ngữ), M0 và QT τ0,07, 3 model, tính trên máy từ per_query22.pkl (output nb22).
nDCG@10 và Hit@1, thang 0–100; Δ = QT − M0, CI95 bootstrap theo cụm câu hỏi (2.000 lần). Mỗi bộ có số câu bằng nhau ở 6 ngôn ngữ,
nên TB mọi câu của một bộ = TB đều 6 ngôn ngữ (cách tính một ô của Bảng 1). Tự kiểm: TB đều 8 bộ khớp Bảng 1 (nb18 / nb19).
Chạy: python -X utf8 local_tools/vidore_per_corpus.py   → ket_qua_local/vidore_per_corpus.csv
"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb22_local as L
D = "du_lieu_nb22/qmvu_subset22"
P = pd.read_pickle(f"{D}/per_query22.pkl")
Q = pd.read_pickle(f"{D}/questions22.pkl")[["corpus", "qid", "lang", "cluster"]]
for c in ("corpus", "qid"):
    P[c] = P[c].astype(str); Q[c] = Q[c].astype(str)
P = P.merge(Q, on=["corpus", "qid"], how="left", validate="many_to_one")
assert P["cluster"].notna().all()
EXP = {"colqwen2.5": (55.25, 55.21), "colpali": (43.92, 43.69), "colsmol": (27.68, 27.42)}   # Bảng 1 M0 / QT τ0,07 (nb18/19)
rows = []
for m in L.MODELS:
    x = P[P.model == m]
    for c, g in x.groupby("corpus"):
        assert g.groupby("lang").size().nunique() == 1, (m, c)
        r = {"model": L.LABEL[m], "corpus": c, "số câu": len(g), "số cụm": g.cluster.nunique()}
        for k, nm in (("nd10", "nDCG@10"), ("hit1", "Hit@1")):
            d = (g[f"{k}_QT"] - g[f"{k}_M0"]).values
            mu, lo, hi = L.cluster_ci(d, g.cluster.astype(str).values)
            W, Lo = int((d > 1e-9).sum()), int((d < -1e-9).sum())
            r.update({f"{nm} M0": 100 * g[f"{k}_M0"].mean(), f"{nm} QT": 100 * g[f"{k}_QT"].mean(), f"Δ{nm}": 100 * mu,
                      f"CI Δ{nm}": f"[{100*lo:+.2f}; {100*hi:+.2f}]", f"{nm} thắng/thua": f"{W}/{Lo}",
                      f"{nm} mức": ("C" if W > Lo and lo > 0 else "A" if W > Lo else "—")})
        rows.append(r)
R = pd.DataFrame(rows)
for m in L.MODELS:
    g = R[R.model == L.LABEL[m]]
    got = (round(g["nDCG@10 M0"].mean(), 2), round(g["nDCG@10 QT"].mean(), 2))
    assert abs(got[0] - EXP[m][0]) < 0.011 and abs(got[1] - EXP[m][1]) < 0.011, (m, got, EXP[m])
    print(f"tự kiểm OK {L.LABEL[m]}: TB đều 8 bộ nDCG@10 M0 {got[0]:.2f}, QT {got[1]:.2f} (Bảng 1: {EXP[m][0]}, {EXP[m][1]})")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.round(2).to_string(index=False))
R.round(3).to_csv("ket_qua_local/vidore_per_corpus.csv", index=False)
