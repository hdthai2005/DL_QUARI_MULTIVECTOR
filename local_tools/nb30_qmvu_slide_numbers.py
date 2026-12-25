"""Số cho slide MMDocIR có QMVU train trên MMDocIR (nb30), cùng cách tính slide 10 / 11 của slide_main_DL.pdf.

Slide 10: nDCG@10 micro (MaxSim, phương pháp, Δ) + Δ Recall@1/3/5 macro.
Slide 11: Δ nDCG@10 micro theo nhóm: Table evidence ngoài luật lặp (314), Recurring noisy pages (405, MMDOCIR_NB28_H2_TRANG_SAI_LAP.csv,
          luật chỉ dùng M0), gộp 719, Other 939.
Seed QT như slide: ColQwen2.5 s2, ColPali s1, ColSmol s3 (seed có nDCG@10 micro test cao nhất). QMVU: cùng quy tắc chọn seed, kèm TB4.
Tự kiểm: tái lập đúng số QT trên slide 10 / 11 từ file nb30 (QT-MMD chấm lại, lệch 0 so với nb28).
Chạy: python -X utf8 local_tools/nb30_qmvu_slide_numbers.py
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
import mmdocir as mm  # noqa: E402

DIRS = {"ColQwen2.5": "colqwen", "ColPali": "colpali", "ColSmol": "colsmol"}
QT_SEED = {"ColQwen2.5": 2, "ColPali": 1, "ColSmol": 3}
SLIDE10 = {"ColQwen2.5": (78.90, 79.48, +0.58, +1.57, +0.82, -0.52), "ColPali": (74.39, 74.33, -0.06, -0.55, +0.71, +0.38),
           "ColSmol": (76.07, 76.64, +0.57, +1.60, -0.58, -0.41)}
SLIDE11 = {"table": (+1.66, +0.30, +1.42), "recur": (+0.67, +0.16, +0.54), "both": (+1.10, +0.22, +0.92),
           "other": (+0.18, -0.27, +0.29)}


def load(b):
    d = os.path.join(HERE, DIRS[b])
    return pd.read_pickle(os.path.join(d, "mmdocir_per_query_mmd_qmvu.pkl")), pd.read_pickle(os.path.join(d, "questions.pkl"))


def row10(PQ, Q, meth):
    t = mm.delta_table(PQ, Q, [("x", meth, "M0")], ("nd10", "R1", "R3", "R5"), 2000).set_index("thước đo")
    return dict(m0=t.loc["nd10", "gốc"], new=t.loc["nd10", "mới"], d=t.loc["nd10", "Δ (micro)"],
                ci=t.loc["nd10", "CI95 theo tài liệu"], **{f"r{k}": t.loc[f"R{k}", "Δ (macro)"] for k in (1, 3, 5)})


def groups(Q):
    rec = set(pd.read_csv(os.path.join(HERE, "MMDOCIR_NB28_H2_TRANG_SAI_LAP.csv"))["qidx"])
    q = Q.set_index("qidx")
    R = q.index.isin(list(rec))
    T = q["ev_table"].values.astype(bool) & ~R
    return {"table": T, "recur": R, "both": T | R, "other": ~(T | R)}


def grp(PQ, Q, G, meth, ref="M0"):
    out = {}
    for k, sel in G.items():
        t = mm.delta_table(PQ, Q, [("x", meth, ref)], ("nd10",), 2000, sel=sel).iloc[0]
        out[k] = (t["Δ (micro)"], t["CI95 theo tài liệu"], t["thắng/thua/hoà"], int(sel.sum()))
    return out


def main():
    data = {b: load(b) for b in DIRS}
    G = groups(data["ColQwen2.5"][1])
    print("Số câu nhóm:", {k: int(v.sum()) for k, v in G.items()})
    assert [int(G[k].sum()) for k in ("table", "recur", "both", "other")] == [314, 405, 719, 939]
    # tự kiểm QT
    for i, b in enumerate(DIRS):
        PQ, Q = data[b]
        r = row10(PQ, Q, f"MMD_QT_tau07_s{QT_SEED[b]}@best")
        got = (r["m0"], r["new"], r["d"], r["r1"], r["r3"], r["r5"])
        assert np.allclose(np.round(got, 2), SLIDE10[b], atol=0.011), (b, got)
        g = grp(PQ, Q, G, f"MMD_QT_tau07_s{QT_SEED[b]}@best")
        for k in SLIDE11:
            assert abs(round(g[k][0], 2) - SLIDE11[k][i]) < 0.011, (b, k, g[k][0])
    print("Tự kiểm: tái lập đúng số QT của slide 10 và slide 11 (cả 3 backbone)\n")

    seeds = {}
    for b, (PQ, Q) in data.items():
        nd = {s: PQ[PQ.method == f"MMD_QMVU_tau07_s{s}@best"]["nd10"].mean() for s in range(4)}
        seeds[b] = max(nd, key=nd.get)
    print("Seed QMVU theo quy tắc của slide (nDCG@10 micro test cao nhất):", seeds, "\n")

    variants = [("QT (slide)", lambda b: f"MMD_QT_tau07_s{QT_SEED[b]}@best"),
                ("QMVU seed chọn", lambda b: f"MMD_QMVU_tau07_s{seeds[b]}@best"),
                ("QMVU TB4", lambda b: "MMD_QMVU_tau07_TB4@best"),
                ("QT TB4", lambda b: "MMD_QT_tau07_TB4@best")]
    print("=== Kiểu slide 10: nDCG@10 micro + Δ Recall macro ===")
    rows = []
    for name, f in variants:
        for b, (PQ, Q) in data.items():
            r = row10(PQ, Q, f(b))
            rows.append(dict(method=name, backbone=b, MaxSim=r["m0"], new=r["new"], d_nd10=r["d"], CI=r["ci"],
                             dR1_macro=r["r1"], dR3_macro=r["r3"], dR5_macro=r["r5"]))
    T10 = pd.DataFrame(rows)
    print(T10.round(2).to_string(index=False))

    print("\n=== Kiểu slide 11: Δ nDCG@10 micro theo nhóm (so với MaxSim) ===")
    rows = []
    for name, f in variants:
        for b, (PQ, Q) in data.items():
            g = grp(PQ, Q, G, f(b))
            for k in ("table", "recur", "both", "other"):
                rows.append(dict(method=name, group=k, n=g[k][3], backbone=b, delta=g[k][0], CI=g[k][1], WLT=g[k][2]))
    T11 = pd.DataFrame(rows)
    print(T11.pivot_table(index=["method", "group"], columns="backbone", values="delta", sort=False).round(2).to_string())

    print("\n=== Kiểu slide 11, kèm CI và thắng/thua/hoà ===")
    print(T11.round(2).to_string(index=False))

    print("\n=== QMVU − QT theo nhóm (cùng cách chọn: seed chọn vs seed slide; TB4 vs TB4) ===")
    rows = []
    for name, fq, ft in [("seed chọn", variants[1][1], variants[0][1]), ("TB4", variants[2][1], variants[3][1])]:
        for b, (PQ, Q) in data.items():
            g = grp(PQ, Q, G, fq(b), ft(b))
            for k in ("table", "recur", "both", "other"):
                rows.append(dict(cmp=name, group=k, backbone=b, delta=g[k][0], CI=g[k][1]))
    print(pd.DataFrame(rows).pivot_table(index=["cmp", "group"], columns="backbone", values="delta", sort=False).round(2).to_string())
    out = os.path.join(HERE, "ket_qua_local")
    os.makedirs(out, exist_ok=True)
    T10.to_csv(os.path.join(out, "NB30_slide10_style.csv"), index=False)
    T11.to_csv(os.path.join(out, "NB30_slide11_style.csv"), index=False)


if __name__ == "__main__":
    main()
