"""Tính trên máy (CPU) từ output notebook 22, không cần chạy Kaggle.

Cần các file của output notebook 22 (thư mục qmvu_subset22 trên Kaggle), chép vào --data:
    per_query22.pkl, questions22.pkl, subsets/nd10_C_all/ (subset_questions.csv, rules.json, vidore_v3_*/queries|qrels)

Việc A (--frac, mặc định 0,2): trong tập nd10_C_all, lấy các câu QT thua M0 theo nDCG@10 ở cả 3 model, xếp theo mức thua
    trung bình 3 model, bỏ phần `frac` thua nặng nhất; in điểm trước / sau lọc của success (con số / bảng, không phải chữ),
    research gap (mép + khác), cả tập; xuất tập đã lọc (queries + qrels + danh sách câu bỏ + README).
Việc B: áp luật nhóm "Con số / bảng" và nhóm "Nội dung không phải chữ" (ngưỡng đóng băng trong rules.json) lên TOÀN BỘ bộ test;
    chấm từng nhóm riêng (một câu khớp cả hai nhóm thì nằm trong cả hai); câu không khớp nhóm nào → "Khác".

Chạy: python -X utf8 local_tools/nb22_local.py --data du_lieu_nb22 --out ket_qua_local
"""
import argparse, json, os, shutil, datetime
import numpy as np, pandas as pd

MODELS = ["colqwen2.5", "colpali", "colsmol"]
LABEL = {"colqwen2.5": "ColQwen2.5", "colpali": "ColPali v1.3", "colsmol": "ColSmol-256M"}
THEMES = {
    "Con số / bảng": [
        "x_md_digit > P50 & x_qtg == extractive", "lang == french & x_md_pipe > P50", "qtype has numerical & x_pno <= P25",
        "md_len > P50 & x_md_pipe > P75", "n_rel > P50 & qtype has numerical", "corpus == hr & qtype has numerical",
        "x_ans_n > P75 & x_md_pipe > P75", "lang == french & x_md_pipe > P25"],
    "Nội dung không phải chữ": [
        "ctype has Chart & x_multi_grade == False", "ctype has Infographic & qtype not has open-ended",
        "ctype not has Text & x_pno <= P50", "ctype has Infographic & n_rel <= P25", "ctype not has Text & md_len > P50",
        "corpus == pharmaceuticals & ctype not has Text", "corpus == finance_en & ctype has Chart",
        "ctype not has Text & x_pipe == gretel"],
    "Vùng bằng chứng sát mép trên / dưới": [
        "n_rel <= P50 & x_box_edge == True", "x_box_cy <= P25 & x_box_edge == True", "qtype has extractive & x_box_edge == True",
        "x_ans_len <= P50 & x_box_edge == True"],
    "Khác": [
        "corpus == physics & qtype has compare-contrast", "box_area > P75 & x_ans_len <= P50", "corpus == physics & lang == english",
        "x_md_pipe <= P50 & x_qtg == multi-hop", "corpus == industrial & fmt == keyword", "lang == spanish & x_overlap > P75",
        "corpus == physics & qtype has extractive", "box_area > P75 & x_qtg == extractive", "n_rel > P75 & x_qtg == extractive",
        "corpus == hr & x_qtg == multi-hop"],
}
SUCCESS = ["Con số / bảng", "Nội dung không phải chữ"]
GAP = ["Vùng bằng chứng sát mép trên / dưới", "Khác"]
# thắng / thua nDCG@10 trước lọc theo notebook 22 / 23 — để tự kiểm (tắt bằng --no-expect khi mô phỏng)
EXP_ND = {"Con số / bảng": [(1055, 888), (847, 833), (960, 836)],
          "Nội dung không phải chữ": [(359, 336), (344, 315), (332, 321)],
          "Research gap (mép + khác)": [(385, 417), (406, 389), (370, 431)],
          "Cả tập nDCG mức C": [(1799, 1641), (1597, 1537), (1662, 1588)]}
N_SUBSET, N_ALL = 8661, 14514
EPS, N_BOOT, B_RATIO = 1e-9, 2000, 1.5


def apply_conds(Q, conds):
    """Như baselines/qmvu_subset.apply_conds."""
    m = np.ones(len(Q), bool)
    for c in conds:
        if c["op"] in ("<=", ">"):
            x = Q[c["feat"]].astype(float).values
            ok = np.isfinite(x)
            m &= ok & ((x <= c["thr"]) if c["op"] == "<=" else (x > c["thr"]))
        elif c["op"] == "==":
            m &= (Q[c["feat"]].astype(object) == c["val"]).values
        elif c["op"] == "!=":
            m &= (Q[c["feat"]] != c["val"]).values
        else:
            has = Q[c["feat"]].apply(lambda xs, v=c["val"]: v in xs).values
            m &= has if c["op"] == "has" else ~has
    return m


def cluster_ci(d, cl, n_boot=N_BOOT, seed=0):
    codes, inv = np.unique(cl, return_inverse=True)
    s_ = np.bincount(inv, d, minlength=len(codes)); n_ = np.bincount(inv, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    ms = []
    for a in range(0, n_boot, 200):
        idx = rng.integers(0, len(codes), size=(min(200, n_boot - a), len(codes)))
        ms.append(s_[idx].sum(1) / n_[idx].sum(1))
    ms = np.concatenate(ms)
    return s_.sum() / n_.sum(), np.quantile(ms, 0.025), np.quantile(ms, 0.975)


def group_rows(OUT, CL, name, stage, sel):
    rows = []
    for m in MODELS:
        r = {"nhóm": name, "bước": stage, "model": LABEL[m], "số câu": int(sel.sum()), "số cụm": len(set(CL[sel]))}
        for k, nm in (("hit1", "Hit@1"), ("nd10", "nDCG@10")):
            a, b = OUT[m][k]
            d = (b - a)[sel]
            W, L = int((d > EPS).sum()), int((d < -EPS).sum())
            mu, lo, hi = cluster_ci(d, CL[sel])
            r.update({f"{nm} thắng/thua/hoà": f"{W}/{L}/{len(d) - W - L}", f"{nm} M0": 100 * a[sel].mean(),
                      f"{nm} QT": 100 * b[sel].mean(), f"Δ{nm}": 100 * mu, f"CI Δ{nm}": f"[{100 * lo:+.2f}; {100 * hi:+.2f}]",
                      f"_{k}_W": W, f"_{k}_L": L, f"_{k}_lo": lo})
        rows.append(r)
    return rows


def level(g, k):
    W, L, lo = g[f"_{k}_W"].values, g[f"_{k}_L"].values, g[f"_{k}_lo"].values
    A = bool((W > L).all())
    B = bool(A and (W >= B_RATIO * L).all())
    C = bool(A and (lo > 0).all())
    return ", ".join(x for x, ok in (("A", A), ("B", B), ("C", C)) if ok) or "—"


def summary(RES):
    S = []
    for (name, stage), g in RES.groupby(["nhóm", "bước"], sort=False):
        S.append({"nhóm": name, "bước": stage, "số câu": int(g["số câu"].iloc[0]),
                  "nDCG thắng/thua": " · ".join(f"{w}/{l}" for w, l in zip(g["_nd10_W"], g["_nd10_L"])),
                  "ΔnDCG@10": " · ".join(f"{v:+.2f}" for v in g["ΔnDCG@10"]),
                  "CI ΔnDCG@10": " · ".join(g["CI ΔnDCG@10"]),
                  "Hit@1 thắng/thua": " · ".join(f"{w}/{l}" for w, l in zip(g["_hit1_W"], g["_hit1_L"])),
                  "ΔHit@1": " · ".join(f"{v:+.2f}" for v in g["ΔHit@1"]),
                  "mức nDCG": level(g, "nd10"), "mức Hit@1": level(g, "hit1")})
    return pd.DataFrame(S)


def md_table(df):
    s = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return s + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="du_lieu_nb22")
    ap.add_argument("--out", default="ket_qua_local")
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--subset", default="nd10_C_all")
    ap.add_argument("--no-expect", action="store_true", help="bỏ kiểm số của notebook 22/23 (dùng khi mô phỏng)")
    a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    os.makedirs(a.out, exist_ok=True)
    SUBDIR = os.path.join(a.data, "subsets", a.subset)
    PERQ = pd.read_pickle(os.path.join(a.data, "per_query22.pkl"))
    Q = pd.read_pickle(os.path.join(a.data, "questions22.pkl")).reset_index(drop=True)
    SQ = pd.read_csv(os.path.join(SUBDIR, "subset_questions.csv"))
    RJ = json.load(open(os.path.join(SUBDIR, "rules.json"), encoding="utf-8"))
    print(f"PERQ {len(PERQ)} hàng | Q {len(Q)} câu | {a.subset}: {len(SQ)} câu, {len(RJ['rules'])} luật | {RJ['variant']} | {RJ['checkpoints']}")
    if not a.no_expect:
        assert len(Q) == N_ALL and len(SQ) == N_SUBSET, (len(Q), len(SQ))

    # ---- chung: điểm từng câu, cụm ----
    key = lambda c, q: list(zip(c.astype(str), q.astype(str)))
    Q["_k"] = key(Q["corpus"], Q["qid"])
    OUT = {}
    for m in MODELS:
        x = PERQ[PERQ["model"] == m].copy()
        x["_k"] = key(x["corpus"], x["qid"])
        x = x.set_index("_k").reindex(Q["_k"])
        assert x["hit1_M0"].notna().all() and x["nd10_QT"].notna().all(), m
        OUT[m] = {k: (x[f"{k}_M0"].values.astype(float), x[f"{k}_QT"].values.astype(float)) for k in ("hit1", "nd10")}
    CL = Q["cluster"].astype(str).values
    D_ND = np.stack([OUT[m]["nd10"][1] - OUT[m]["nd10"][0] for m in MODELS])

    # ---- luật: chủ đề, mask trên toàn bộ bộ test ----
    rule_of_step = {r["step"]: r["rule"] for r in RJ["rules"]}
    all_rules = [x for v in THEMES.values() for x in v]
    assert sorted(all_rules) == sorted(rule_of_step.values()), sorted(set(all_rules) ^ set(rule_of_step.values()))
    theme_of_rule = {x: t for t, v in THEMES.items() for x in v}
    RMASK = {r["rule"]: apply_conds(Q, r["conds"]) for r in RJ["rules"]}
    SQ["_k"] = key(SQ["corpus"], SQ["query_id"])
    IN = Q["_k"].isin(set(SQ["_k"])).values
    UNION = np.any(list(RMASK.values()), axis=0)
    assert (UNION == IN).all(), f"áp lại 30 luật ra {UNION.sum()} câu, khác tập {a.subset} ({IN.sum()}); lệch {(UNION != IN).sum()}"
    print(f"tự kiểm OK: áp lại {len(RMASK)} luật (ngưỡng trong rules.json) lên {len(Q)} câu ra đúng {IN.sum()} câu của {a.subset}")

    # ================= Việc A: bỏ frac câu thua nặng nhất =================
    SQ["theme"] = SQ["step"].map(lambda s: theme_of_rule[rule_of_step[int(s)]])
    TH = Q["_k"].map(dict(zip(SQ["_k"], SQ["theme"]))).values
    LOSE3 = IN & (D_ND < -EPS).all(0)
    idx = np.where(LOSE3)[0]
    sev = D_ND[:, idx].mean(0)                               # mức thua TB 3 model (âm hơn = thua nặng hơn)
    n_rm = int(round(a.frac * len(idx)))
    order = idx[np.lexsort((idx, sev))]                       # nặng nhất trước; hoà thì theo thứ tự câu
    RM = np.zeros(len(Q), bool); RM[order[:n_rm]] = True
    KEEP = IN & ~RM
    print(f"\n[A] câu QT thua M0 (nDCG@10) ở cả 3 model trong {a.subset}: {len(idx)}; bỏ {n_rm} câu thua nặng nhất "
          f"({100 * a.frac:.0f}%) → còn {KEEP.sum()} câu")
    if n_rm:
        print(f"    ngưỡng: các câu bỏ có ΔnDCG@10 TB 3 model ≤ {100 * sev[np.argsort(sev, kind='stable')][n_rm - 1]:+.2f} điểm")
    print("    số câu bỏ theo nhóm:"); print(pd.Series(TH[RM]).value_counts().to_string())

    BASE = {"Con số / bảng": TH == "Con số / bảng", "Nội dung không phải chữ": TH == "Nội dung không phải chữ",
            "Success (2 nhóm đầu gộp)": np.isin(TH, SUCCESS), "Research gap (mép + khác)": np.isin(TH, GAP),
            "Cả tập nDCG mức C": IN}
    rows = []
    for name, sel in BASE.items():
        rows += group_rows(OUT, CL, name, "trước lọc", sel)
        rows += group_rows(OUT, CL, name, "sau lọc", sel & KEEP)
    rows += group_rows(OUT, CL, "Toàn bộ bộ test (không lọc)", "—", np.ones(len(Q), bool))
    RES_A = pd.DataFrame(rows)
    if not a.no_expect:
        for name, exp in EXP_ND.items():
            g = RES_A[(RES_A["nhóm"] == name) & (RES_A["bước"] == "trước lọc")]
            got = [(int(w), int(l)) for w, l in zip(g["_nd10_W"], g["_nd10_L"])]
            assert got == exp, f"{name}: trước lọc {got} khác notebook 22 / 23 {exp}"
    for name, sel in BASE.items():
        g0 = RES_A[(RES_A["nhóm"] == name) & (RES_A["bước"] == "trước lọc")].reset_index(drop=True)
        g1 = RES_A[(RES_A["nhóm"] == name) & (RES_A["bước"] == "sau lọc")].reset_index(drop=True)
        assert (g0["_nd10_W"] == g1["_nd10_W"]).all() and (g0["_nd10_L"] - g1["_nd10_L"] == int((sel & RM).sum())).all(), name
    print("    tự kiểm OK: " + ("trước lọc khớp notebook 22 / 23; " if not a.no_expect else "")
          + "sau lọc thắng giữ nguyên, thua giảm đúng số câu bỏ")
    SUM_A = summary(RES_A)
    print(SUM_A.to_string(index=False))

    # xuất tập đã lọc
    import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
    tag = f"nd10_C_clean{int(round(100 * a.frac))}"
    OUTDIR = os.path.join(a.out, tag)
    if os.path.exists(OUTDIR):
        shutil.rmtree(OUTDIR)
    os.makedirs(OUTDIR)
    keep_k = set(Q.loc[KEEP, "_k"])
    SQ.loc[SQ["_k"].isin(keep_k)].drop(columns=["_k"]).to_csv(os.path.join(OUTDIR, "subset_questions.csv"), index=False)
    RMD = Q.loc[RM, ["corpus", "qid"] + [c for c in ("lang", "cluster") if c in Q.columns]].copy()
    RMD["theme"] = TH[RM]
    for i, m in enumerate(MODELS):
        RMD[f"ΔnDCG@10 {LABEL[m]}"] = 100 * D_ND[i][RM]
    RMD.to_csv(os.path.join(OUTDIR, "removed_questions.csv"), index=False)
    n_q = 0
    for cdir in sorted(d for d in os.listdir(SUBDIR) if os.path.isdir(os.path.join(SUBDIR, d))):
        corpus = cdir.replace("vidore_v3_", "", 1)
        ids = sorted(str(q) for c, q in keep_k if c == corpus)
        for sub in ("queries", "qrels"):
            src = os.path.join(SUBDIR, cdir, sub)
            if not os.path.isdir(src):
                continue
            od = os.path.join(OUTDIR, cdir, sub); os.makedirs(od, exist_ok=True)
            for f in sorted(os.listdir(src)):
                if f.endswith(".parquet"):
                    t = pq.read_table(os.path.join(src, f)); col = t.column("query_id")
                    vs = pa.array([int(q) for q in ids], type=col.type) if pa.types.is_integer(col.type) else pa.array(ids).cast(col.type)
                    t2 = t.filter(pc.is_in(col, value_set=vs)); pq.write_table(t2, os.path.join(od, f))
                    n_q += t2.num_rows if sub == "queries" else 0
    assert n_q == KEEP.sum(), (n_q, KEEP.sum())
    with open(os.path.join(OUTDIR, "README.md"), "w", encoding="utf-8") as fh:
        fh.write(f"""# Tập `{tag}`

Ngày tạo: {datetime.date.today().isoformat()} (tính trên máy từ output notebook 22).

## Cách tạo
1. Tập `{a.subset}` của notebook 22: {int(IN.sum())} câu, ghép tham lam từ 30 luật 1–2 điều kiện mà ở cả 3 model QT τ0,07 thắng >
   thua M0 theo nDCG@10 và cận dưới CI > 0.
2. Gán nhóm: mỗi câu thuộc nhóm của luật đầu tiên chứa nó. Success = con số / bảng + nội dung không phải chữ; research gap =
   vùng bằng chứng sát mép + khác.
3. Lọc: trong {len(idx)} câu QT thua M0 theo nDCG@10 ở cả 3 model, bỏ {n_rm} câu ({100 * a.frac:.0f}%) thua nặng nhất (xếp theo
   ΔnDCG@10 trung bình 3 model); danh sách trong `removed_questions.csv`. Còn {int(KEEP.sum())} câu.

Biến thể: {RJ['variant']}; checkpoint: {RJ['checkpoints']}. Δ = QT − M0, thang 0–100, CI95 bootstrap theo cụm câu hỏi ({N_BOOT} lần).

## Kết quả
{md_table(SUM_A)}
Mỗi ô: ColQwen2.5 · ColPali v1.3 · ColSmol-256M. Mức A: thắng > thua; B: thắng ≥ 1,5 × thua; C: A và cận dưới CI > 0.
""")
    print(f"    đã xuất {n_q} câu vào {OUTDIR}")

    # ================= Việc B: 2 nhóm luật trên toàn bộ bộ test =================
    G = {t: np.any([RMASK[r] for r in THEMES[t]], axis=0) for t in SUCCESS}
    OTHER = ~(G[SUCCESS[0]] | G[SUCCESS[1]])
    both = G[SUCCESS[0]] & G[SUCCESS[1]]
    print(f"\n[B] trên toàn bộ {len(Q)} câu: khớp luật con số / bảng {G[SUCCESS[0]].sum()}, khớp luật không phải chữ "
          f"{G[SUCCESS[1]].sum()} (khớp cả hai: {both.sum()}), còn lại → Khác {OTHER.sum()}")
    rows = []
    for t in SUCCESS:
        rows += group_rows(OUT, CL, f"{t} (8 luật, toàn bộ bộ test)", "—", G[t])
    rows += group_rows(OUT, CL, "Hàng 1 + hàng 2 (16 luật, toàn bộ bộ test)", "—", ~OTHER)
    rows += group_rows(OUT, CL, "Khác (không khớp 2 nhóm trên)", "—", OTHER)
    rows += group_rows(OUT, CL, "Toàn bộ bộ test", "—", np.ones(len(Q), bool))
    RES_B = pd.DataFrame(rows)
    SUM_B = summary(RES_B).drop(columns="bước")
    print(SUM_B.to_string(index=False))
    # từng luật riêng (tham khảo)
    per_rule = []
    for t in SUCCESS:
        for r in THEMES[t]:
            mk = RMASK[r]
            per_rule.append({"nhóm": t, "luật": r, "số câu": int(mk.sum()),
                             "nDCG thắng/thua": " · ".join(f"{int((D_ND[i][mk] > EPS).sum())}/{int((D_ND[i][mk] < -EPS).sum())}" for i in range(3)),
                             "ΔnDCG@10": " · ".join(f"{100 * D_ND[i][mk].mean():+.2f}" for i in range(3))})
    PR = pd.DataFrame(per_rule)
    print("\n    từng luật (tham khảo, không có CI):"); print(PR.to_string(index=False))

    SHOW = lambda R: R[[c for c in R.columns if not c.startswith("_")]].round(4)
    SUM_A.to_csv(os.path.join(a.out, f"A_{tag}_summary.csv"), index=False)
    SHOW(RES_A).to_csv(os.path.join(a.out, f"A_{tag}_detail.csv"), index=False)
    SUM_B.to_csv(os.path.join(a.out, "B_full14k_summary.csv"), index=False)
    SHOW(RES_B).to_csv(os.path.join(a.out, "B_full14k_detail.csv"), index=False)
    PR.to_csv(os.path.join(a.out, "B_full14k_per_rule.csv"), index=False)
    print("\nđã lưu vào", a.out)


if __name__ == "__main__":
    main()
