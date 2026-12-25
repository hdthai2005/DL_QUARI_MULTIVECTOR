"""Luật cho V3-3000 / V4-3000 (2026-12-12), tính trên máy từ output notebook 22. Dùng đúng quy trình luật của notebook 22
(baselines/qmvu_subset.py: điều kiện trên đặc trưng không phụ thuộc model, ngưỡng phân vị trên cả 14.514 câu; luật 1–2 điều kiện
≥ 100 câu, ≥ 20 cụm; gộp tham lam mức A / B / C ở cả 3 model).

Phần 1 — 3.000 câu "Khác" đã bỏ (giống nhau ở V3-3000 và V4-3000):
  1a. Trong 7.699 câu Khác: luật mà QT THUA > thắng M0 (nDCG@10) ở cả 3 model, gộp tham lam theo chiều thua (đổi dấu Δ), mức A/B/C;
      đo tập gộp phủ bao nhiêu câu trong 3.000 câu đã bỏ.
  1b. Luật 1–2 điều kiện có tỉ lệ câu bị bỏ cao nhất trong Khác (mô tả).
Phần 2 — phần còn lại của V3-3000 (11.514 câu) và V4-3000 (11.498 câu): luật thắng > thua ở cả 3 model, gộp tham lam mức A/B/C
  (nDCG@10 và Hit@1); thêm riêng phần Khác còn lại (4.699 câu).
Tự kiểm: chạy lại quy trình notebook 22 trên cả 14.514 câu (nDCG@10, mức C) phải ra đúng 8.661 câu của nd10_C_all.

Chạy: python -X utf8 local_tools/nb22_local_v34_rules.py --data du_lieu_nb22/qmvu_subset22 --out ket_qua_local
"""
import argparse, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "baselines"))
import nb22_local as L
import qmvu_subset as qs

N_KHAC_RM = 3000


def worst(mask, sev, n):
    idx = np.where(mask)[0]
    order = idx[np.lexsort((idx, sev[idx]))]
    out = np.zeros(len(sev), bool); out[order[:n]] = True
    return out


def run_greedy(conds, sel, D, CLs, levels=("A", "B", "C")):
    """Tìm luật + gộp tham lam trên các câu trong sel. conds: [(cond, mask trên 14k)]. Trả về {level: (mask 14k, steps)}."""
    idx = np.where(sel)[0]
    sub = [(c, m[idx]) for c, m in conds if m[idx].any() and not m[idx].all()]
    codes = pd.factorize(CLs[idx])[0]
    Dm = {m: D[m][idx] for m in L.MODELS}
    pool, tried = qs.rule_pool(sub, Dm, codes, L.MODELS, 100, 20)
    out = {}
    for lv in levels:
        U, steps = qs.greedy_union(pool, Dm, codes, L.MODELS, level=lv)
        full = np.zeros(len(sel), bool); full[idx[U]] = True
        out[lv] = (full, steps)
    return out, len(pool), tried


def steps_df(steps, label):
    rows = []
    for s in steps:
        r = {"tập": label, "bước": s["step"], "luật": s["rule"], "thêm": s["gain"], "cộng dồn": s["n"]}
        r["thắng/thua (cộng dồn)"] = " · ".join(f"{s['per'][m]['W']}/{s['per'][m]['L']}" for m in L.MODELS)
        r["Δ cộng dồn"] = " · ".join(f"{100 * s['per'][m]['d']:+.2f}" for m in L.MODELS)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="du_lieu_nb22/qmvu_subset22")
    ap.add_argument("--out", default="ket_qua_local")
    a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.max_colwidth", 90)
    SUBDIR = os.path.join(a.data, "subsets", "nd10_C_all")
    PERQ = pd.read_pickle(os.path.join(a.data, "per_query22.pkl"))
    Q = pd.read_pickle(os.path.join(a.data, "questions22.pkl")).reset_index(drop=True)
    SQ = pd.read_csv(os.path.join(SUBDIR, "subset_questions.csv"))
    RJ = json.load(open(os.path.join(SUBDIR, "rules.json"), encoding="utf-8"))
    key = lambda c, q: list(zip(c.astype(str), q.astype(str)))
    Q["_k"] = key(Q["corpus"], Q["qid"])
    OUT = {}
    for m in L.MODELS:
        x = PERQ[PERQ["model"] == m].copy(); x["_k"] = key(x["corpus"], x["qid"]); x = x.set_index("_k").reindex(Q["_k"])
        OUT[m] = {k: (x[f"{k}_M0"].values.astype(float), x[f"{k}_QT"].values.astype(float)) for k in ("hit1", "nd10")}
    CL = Q["cluster"].astype(str).values
    DN = {m: OUT[m]["nd10"][1] - OUT[m]["nd10"][0] for m in L.MODELS}
    DH = {m: OUT[m]["hit1"][1] - OUT[m]["hit1"][0] for m in L.MODELS}
    D_ND = np.stack([DN[m] for m in L.MODELS]); SEV = D_ND.mean(0); LOSE3 = (D_ND < -L.EPS).all(0)

    RMASK = {r["rule"]: L.apply_conds(Q, r["conds"]) for r in RJ["rules"]}
    SQ["_k"] = key(SQ["corpus"], SQ["query_id"])
    IN8 = Q["_k"].isin(set(SQ["_k"])).values
    H1 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[0]]], axis=0)
    H2 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[1]]], axis=0)
    H12, KHAC = H1 | H2, ~(H1 | H2)
    RK = worst(KHAC, SEV, N_KHAC_RM)
    RM12 = worst(H12 & LOSE3, SEV, int(round(0.2 * (H12 & LOSE3).sum())))
    V3, V4 = ~RK, ~RK & ~RM12
    assert V3.sum() == 11514 and V4.sum() == 11498, (V3.sum(), V4.sum())

    conds = qs.conditions(Q)
    # ---- tự kiểm: quy trình notebook 22 trên cả 14k → nd10_C_all ----
    chk, npool, tried = run_greedy(conds, np.ones(len(Q), bool), DN, CL, levels=("C",))
    assert (chk["C"][0] == IN8).all(), f"tự kiểm lỗi: ra {chk['C'][0].sum()} câu, nd10_C_all {IN8.sum()}"
    print(f"tự kiểm OK: {len(conds)} điều kiện, {tried} luật thử, chạy lại notebook 22 (nDCG, mức C) ra đúng {IN8.sum()} câu")

    ALLSTEPS, SUMROWS = [], []

    def report(label, U, extra=""):
        rows = L.group_rows(OUT, CL, label, extra, U)
        SUMROWS.extend(rows)
        g = pd.DataFrame(rows)
        print(f"   → {label}: {int(U.sum())} câu | ΔnDCG {' · '.join(f'{v:+.2f}' for v in g['ΔnDCG@10'])} "
              f"{' · '.join(g['CI ΔnDCG@10'])} | ΔHit@1 {' · '.join(f'{v:+.2f}' for v in g['ΔHit@1'])} | "
              f"nDCG thắng/thua {' · '.join(f'{w}/{l}' for w, l in zip(g['_nd10_W'], g['_nd10_L']))} "
              f"| mức nDCG {L.level(g, 'nd10')}, Hit@1 {L.level(g, 'hit1')}")

    # ================= Phần 1: 3.000 câu Khác đã bỏ =================
    print(f"\n===== PHẦN 1: {RK.sum()} câu Khác đã bỏ (trong {KHAC.sum()} câu Khác; tỉ lệ nền {100 * RK.sum() / KHAC.sum():.1f}%) =====")
    print("1a. luật QT THUA > thắng ở cả 3 model trong Khác (nDCG@10), gộp tham lam theo chiều thua")
    NEG = {m: -DN[m] for m in L.MODELS}
    res, npool, tried = run_greedy(conds, KHAC, NEG, CL)
    print(f"    {tried} luật thử, {npool} luật đạt (thua > thắng ở cả 3 model)")
    for lv, (U, steps) in res.items():
        cov = (U & RK).sum()
        print(f"  mức {lv} (theo chiều thua): {len(steps)} luật, {U.sum()} câu; phủ {cov}/{RK.sum()} câu đã bỏ "
              f"({100 * cov / RK.sum():.1f}%); trong tập gộp {100 * cov / max(U.sum(), 1):.1f}% là câu đã bỏ")
        df = steps_df(steps, f"1a Khác — luật thua, mức {lv}")
        ALLSTEPS.append(df)
        if lv == "C":
            print(df.drop(columns="tập").to_string(index=False))
            report(f"1a luật thua mức C ({U.sum()} câu Khác)", U)
            report("1a Khác ngoài luật thua mức C", KHAC & ~U)

    print("\n1b. luật 1–2 điều kiện có tỉ lệ câu đã bỏ cao nhất trong Khác (≥ 100 câu, ≥ 20 cụm; mô tả)")
    idx = np.where(KHAC)[0]
    sub = [(c, m[idx]) for c, m in conds if m[idx].any() and not m[idx].all()]
    A = np.stack([m for _, m in sub]).astype(np.float32)
    n = A @ A.T; r = (A * RK[idx]) @ A.T
    feats = np.array([c["feat"] for c, _ in sub])
    rows, seen = [], set()
    for i in range(len(sub)):
        for j in range(i, len(sub)):
            if n[i, j] < 100 or (i != j and feats[i] == feats[j]):
                continue
            mk = sub[i][1] & sub[j][1] if i != j else sub[i][1]
            k = qs._key(mk)
            if k in seen or len(np.unique(CL[idx][mk])) < 20:
                continue
            seen.add(k)
            txt = " & ".join(sorted({qs.qa.cond_text(sub[i][0]), qs.qa.cond_text(sub[j][0])}))
            rows.append({"luật": txt, "số câu": int(n[i, j]), "câu đã bỏ": int(r[i, j]),
                         "% đã bỏ": 100 * r[i, j] / n[i, j], "% phủ 3.000": 100 * r[i, j] / RK.sum()})
    TOP = pd.DataFrame(rows).sort_values(["% đã bỏ", "số câu"], ascending=False)
    print(f"    {len(TOP)} luật; 20 luật có % đã bỏ cao nhất:")
    print(TOP.head(20).round(1).to_string(index=False))
    print("    20 luật phủ nhiều câu đã bỏ nhất trong số luật có % đã bỏ ≥ 50%:")
    print(TOP[TOP["% đã bỏ"] >= 50].sort_values("câu đã bỏ", ascending=False).head(20).round(1).to_string(index=False))

    # ================= Phần 2: phần còn lại =================
    for vname, keep in (("V3-3000", V3), ("V4-3000", V4)):
        print(f"\n===== PHẦN 2: {vname} ({keep.sum()} câu): luật thắng > thua ở cả 3 model =====")
        report(f"{vname} cả tập", keep)
        for yname, D in (("nDCG@10", DN), ("Hit@1", DH)):
            res, npool, tried = run_greedy(conds, keep, D, CL)
            print(f"  [{yname}] {tried} luật thử, {npool} luật đạt")
            for lv, (U, steps) in res.items():
                print(f"   mức {lv}: {len(steps)} luật, {U.sum()} câu (hàng 1 + 2: {(U & H12).sum()}, Khác: {(U & KHAC).sum()})")
                df = steps_df(steps, f"{vname} {yname} mức {lv}")
                ALLSTEPS.append(df)
                if lv == "C" and yname == "nDCG@10":
                    print(df.drop(columns="tập").head(25).to_string(index=False))
                    report(f"{vname} luật nDCG mức C", U)
                    report(f"{vname} ngoài luật nDCG mức C", keep & ~U)
        if vname == "V4-3000":
            print(f"\n  [Khác còn lại của {vname}: {(keep & KHAC).sum()} câu] nDCG@10")
            res, npool, tried = run_greedy(conds, keep & KHAC, DN, CL, levels=("B", "C"))
            print(f"   {tried} luật thử, {npool} luật đạt")
            for lv, (U, steps) in res.items():
                print(f"   mức {lv}: {len(steps)} luật, {U.sum()} câu")
                df = steps_df(steps, f"{vname} Khác còn lại mức {lv}")
                ALLSTEPS.append(df)
                if lv == "B":
                    print(df.drop(columns="tập").head(15).to_string(index=False))
                    report(f"{vname} Khác còn lại, luật mức B", U)

    os.makedirs(a.out, exist_ok=True)
    pd.concat(ALLSTEPS).to_csv(os.path.join(a.out, "R34_rules_steps.csv"), index=False)
    TOP.round(2).to_csv(os.path.join(a.out, "R34_removed_khac_top_rules.csv"), index=False)
    S = pd.DataFrame(SUMROWS)
    S[[c for c in S.columns if not c.startswith("_")]].round(4).to_csv(os.path.join(a.out, "R34_sets_detail.csv"), index=False)
    print(f"\nđã lưu R34_*.csv vào {a.out}")


if __name__ == "__main__":
    main()
