"""So sánh mọi version (2026-12-11), tính trên máy từ output notebook 22.

Version:
  V0-14k : toàn bộ bộ test 14.514 câu, không lọc
  V0-8k  : nd10_C_all 8.661 câu, không lọc
  V1     : nd10_C_all bỏ 20% câu thua nặng nhất (câu QT thua M0 nDCG@10 ở cả 3 model, trong nd10_C_all) — như nb22_local.py (A)
  V2     : 14k bỏ 20% câu thua nặng nhất (câu thua ở cả 3 model, trên cả 14k) — như nb22_local_v2.py
  V3-N   : 14k bỏ N câu "Khác" có ΔnDCG@10 trung bình 3 model thấp nhất (Khác = không khớp luật hàng 1 / hàng 2)
  V4-N   : V3-N + bỏ 20% câu thua nặng nhất trong hàng 1 + 2 (câu thua ở cả 3 model, trong hàng 1 + 2)
Xếp hạng câu: ΔnDCG@10 trung bình 3 model tăng dần (thua nặng nhất trước); hoà thì theo thứ tự câu.

Chạy: python -X utf8 local_tools/nb22_local_v3.py --data du_lieu_nb22/qmvu_subset22 --out ket_qua_local
"""
import argparse, json, os, sys, datetime
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb22_local as L


def worst(mask, sev, n):
    """n câu trong mask có sev nhỏ nhất (hoà thì theo chỉ số câu)."""
    idx = np.where(mask)[0]
    order = idx[np.lexsort((idx, sev[idx]))]
    out = np.zeros(len(sev), bool); out[order[:n]] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="du_lieu_nb22/qmvu_subset22")
    ap.add_argument("--out", default="ket_qua_local")
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--khac", default="2000,2500,3000")
    a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    SUBDIR = os.path.join(a.data, "subsets", "nd10_C_all")
    PERQ = pd.read_pickle(os.path.join(a.data, "per_query22.pkl"))
    Q = pd.read_pickle(os.path.join(a.data, "questions22.pkl")).reset_index(drop=True)
    SQ = pd.read_csv(os.path.join(SUBDIR, "subset_questions.csv"))
    RJ = json.load(open(os.path.join(SUBDIR, "rules.json"), encoding="utf-8"))
    assert len(Q) == L.N_ALL and len(SQ) == L.N_SUBSET

    key = lambda c, q: list(zip(c.astype(str), q.astype(str)))
    Q["_k"] = key(Q["corpus"], Q["qid"])
    OUT = {}
    for m in L.MODELS:
        x = PERQ[PERQ["model"] == m].copy()
        x["_k"] = key(x["corpus"], x["qid"])
        x = x.set_index("_k").reindex(Q["_k"])
        assert x["hit1_M0"].notna().all() and x["nd10_QT"].notna().all(), m
        OUT[m] = {k: (x[f"{k}_M0"].values.astype(float), x[f"{k}_QT"].values.astype(float)) for k in ("hit1", "nd10")}
    CL = Q["cluster"].astype(str).values
    D_ND = np.stack([OUT[m]["nd10"][1] - OUT[m]["nd10"][0] for m in L.MODELS])
    SEV = D_ND.mean(0)
    LOSE3 = (D_ND < -L.EPS).all(0)

    RMASK = {r["rule"]: L.apply_conds(Q, r["conds"]) for r in RJ["rules"]}
    SQ["_k"] = key(SQ["corpus"], SQ["query_id"])
    IN8 = Q["_k"].isin(set(SQ["_k"])).values
    assert (np.any(list(RMASK.values()), axis=0) == IN8).all()
    H1 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[0]]], axis=0)
    H2 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[1]]], axis=0)
    H12, KHAC = H1 | H2, ~(H1 | H2)
    ALL = np.ones(len(Q), bool)
    print(f"tự kiểm OK: 30 luật ra đúng {IN8.sum()} câu; hàng 1 {H1.sum()}, hàng 2 {H2.sum()}, hàng 1 + 2 {H12.sum()}, Khác {KHAC.sum()}")

    nr = lambda mask: int(round(a.frac * (mask & LOSE3).sum()))
    RM1 = worst(IN8 & LOSE3, SEV, nr(IN8))          # V1
    RM2 = worst(LOSE3, SEV, nr(ALL))                  # V2
    RM12 = worst(H12 & LOSE3, SEV, nr(H12))           # phần hàng 1 + 2 của V4
    assert RM1.sum() == 23 and RM2.sum() == 48, (RM1.sum(), RM2.sum())
    VERS = {"V0-14k (toàn bộ, không lọc)": ALL, "V0-8k (nd10_C_all, không lọc)": IN8,
            "V1 (8k bỏ 20% câu thua)": IN8 & ~RM1, "V2 (14k bỏ 20% câu thua)": ~RM2}
    NOTE = {"V1 (8k bỏ 20% câu thua)": f"bỏ {RM1.sum()}", "V2 (14k bỏ 20% câu thua)": f"bỏ {RM2.sum()}"}
    for n in [int(s) for s in a.khac.split(",")]:
        RK = worst(KHAC, SEV, n)
        thr = 100 * SEV[RK].max()
        VERS[f"V3-{n} (14k bỏ {n} câu Khác)"] = ~RK
        NOTE[f"V3-{n} (14k bỏ {n} câu Khác)"] = f"bỏ {n} Khác (Δ TB ≤ {thr:+.2f})"
        VERS[f"V4-{n} (V3-{n} + bỏ 20% câu thua hàng 1 + 2)"] = ~RK & ~RM12
        NOTE[f"V4-{n} (V3-{n} + bỏ 20% câu thua hàng 1 + 2)"] = f"bỏ {n} Khác + {RM12.sum()} hàng 1 + 2"
    print(f"V4: hàng 1 + 2 có {(H12 & LOSE3).sum()} câu thua ở cả 3 model, bỏ {RM12.sum()}")

    # bảng 1: cả tập của mỗi version
    rows = []
    for v, keep in VERS.items():
        rows += L.group_rows(OUT, CL, v, NOTE.get(v, "—"), keep)
    RES = pd.DataFrame(rows)
    SUM = L.summary(RES)
    print("\n=== CẢ TẬP CỦA MỖI VERSION ===")
    print(SUM.to_string(index=False))

    # bảng 2: từng hàng trong mỗi version 14k
    rows = []
    for v, keep in VERS.items():
        if v.startswith("V0-8k") or v.startswith("V1"):
            continue
        for g, s in (("Hàng 1", H1), ("Hàng 2", H2), ("Hàng 1 + 2", H12), ("Khác", KHAC)):
            rows += L.group_rows(OUT, CL, g, v, s & keep)
    RESG = pd.DataFrame(rows)
    SUMG = L.summary(RESG)
    print("\n=== TỪNG HÀNG TRONG CÁC VERSION 14k ===")
    print(SUMG.to_string(index=False))

    os.makedirs(a.out, exist_ok=True)
    SUM.to_csv(os.path.join(a.out, "V_all_versions_summary.csv"), index=False)
    SUMG.to_csv(os.path.join(a.out, "V_all_versions_by_group.csv"), index=False)
    drop = lambda R: R[[c for c in R.columns if not c.startswith("_")]].round(4)
    drop(RES).to_csv(os.path.join(a.out, "V_all_versions_detail.csv"), index=False)
    drop(RESG).to_csv(os.path.join(a.out, "V_all_versions_by_group_detail.csv"), index=False)
    for v, keep in VERS.items():
        if v.startswith(("V3", "V4")):
            tag = v.split(" ")[0]
            R = Q.loc[~keep, ["corpus", "qid"] + [c for c in ("lang", "cluster") if c in Q.columns]].copy()
            R["nhóm"] = np.where(H12[~keep], "hàng 1 + 2", "Khác")
            for i, m in enumerate(L.MODELS):
                R[f"ΔnDCG@10 {L.LABEL[m]}"] = 100 * D_ND[i][~keep]
            R["ΔnDCG@10 TB 3 model"] = 100 * SEV[~keep]
            R.sort_values("ΔnDCG@10 TB 3 model").to_csv(os.path.join(a.out, f"{tag}_removed_questions.csv"), index=False)
    print(f"\nđã lưu V_all_versions_*.csv và V3-*/V4-*_removed_questions.csv vào {a.out} ({datetime.date.today()})")


if __name__ == "__main__":
    main()
