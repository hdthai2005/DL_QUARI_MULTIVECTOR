"""Bản 2 (2026-12-11): lọc 20% câu thua nặng nhất trên TOÀN BỘ bộ test (14.514 câu), rồi chấm 4 nhóm như việc B của nb22_local.py.

- Câu thua = QT τ0,07 thua M0 theo nDCG@10 ở cả 3 model (cùng định nghĩa với bản 1 / việc A, nhưng xét trên cả 14.514 câu).
- Xếp theo ΔnDCG@10 trung bình 3 model, bỏ `--frac` (mặc định 0,2) câu thua nặng nhất.
- Nhóm (như việc B): hàng 1 = khớp bất kỳ luật nào trong 8 luật "Con số / bảng"; hàng 2 = 8 luật "Nội dung không phải chữ"
  (ngưỡng trong rules.json của nd10_C_all); hàng 1 + 2 = khớp ít nhất một trong hai; Khác = không khớp cả hai.
- Bản 1 (nb22_local.py, ket_qua_local/A_*, B_*) giữ nguyên; file này chỉ ghi file mới tên B2_*.

Chạy: python -X utf8 local_tools/nb22_local_v2.py --data du_lieu_nb22/qmvu_subset22 --out ket_qua_local
"""
import argparse, json, os, sys, datetime
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nb22_local as L  # dùng lại apply_conds, group_rows, summary, THEMES… (main() không chạy khi import)

# số của việc B (bản 1, trước lọc) để tự kiểm: (số câu, ΔnDCG@10 3 model)
EXP_B = {"Hàng 1": (5036, "+0.28 · +0.23 · +0.45"), "Hàng 2": (3198, "+0.17 · +0.28 · +0.79"),
         "Hàng 1 + 2": (6815, "+0.22 · +0.18 · +0.48"), "Khác": (7699, "-0.26 · -0.60 · -0.77")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="du_lieu_nb22/qmvu_subset22")
    ap.add_argument("--out", default="ket_qua_local")
    ap.add_argument("--frac", type=float, default=0.2)
    ap.add_argument("--subset", default="nd10_C_all")
    ap.add_argument("--no-expect", action="store_true")
    a = ap.parse_args()
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
    SUBDIR = os.path.join(a.data, "subsets", a.subset)
    PERQ = pd.read_pickle(os.path.join(a.data, "per_query22.pkl"))
    Q = pd.read_pickle(os.path.join(a.data, "questions22.pkl")).reset_index(drop=True)
    SQ = pd.read_csv(os.path.join(SUBDIR, "subset_questions.csv"))
    RJ = json.load(open(os.path.join(SUBDIR, "rules.json"), encoding="utf-8"))
    if not a.no_expect:
        assert len(Q) == L.N_ALL and len(SQ) == L.N_SUBSET, (len(Q), len(SQ))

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

    # luật → nhóm; tự kiểm: áp lại 30 luật ra đúng tập nd10_C_all
    RMASK = {r["rule"]: L.apply_conds(Q, r["conds"]) for r in RJ["rules"]}
    assert sorted(x for v in L.THEMES.values() for x in v) == sorted(RMASK)
    SQ["_k"] = key(SQ["corpus"], SQ["query_id"])
    IN = Q["_k"].isin(set(SQ["_k"])).values
    assert (np.any(list(RMASK.values()), axis=0) == IN).all()
    H1 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[0]]], axis=0)
    H2 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[1]]], axis=0)
    GROUPS = {"Hàng 1": H1, "Hàng 2": H2, "Hàng 1 + 2": H1 | H2, "Khác": ~(H1 | H2), "Toàn bộ bộ test": np.ones(len(Q), bool)}
    print(f"tự kiểm OK: áp lại {len(RMASK)} luật ra đúng {IN.sum()} câu của {a.subset}")

    # lọc trên toàn bộ bộ test
    LOSE3 = (D_ND < -L.EPS).all(0)
    idx = np.where(LOSE3)[0]
    sev = D_ND[:, idx].mean(0)
    n_rm = int(round(a.frac * len(idx)))
    order = idx[np.lexsort((idx, sev))]
    RM = np.zeros(len(Q), bool); RM[order[:n_rm]] = True
    KEEP = ~RM
    thr = 100 * np.sort(sev, kind="stable")[n_rm - 1] if n_rm else float("nan")
    print(f"\ncâu QT thua M0 (nDCG@10) ở cả 3 model trên {len(Q)} câu: {len(idx)}; bỏ {n_rm} câu ({100 * a.frac:.0f}%) "
          f"thua nặng nhất → còn {KEEP.sum()} câu; câu bỏ có ΔnDCG@10 TB 3 model ≤ {thr:+.2f} điểm")
    rm_tab = pd.DataFrame([{"nhóm": g, "số câu": int(s.sum()), "câu thua ở cả 3 model": int((s & LOSE3).sum()),
                            "số câu bỏ": int((s & RM).sum()), "còn lại": int((s & KEEP).sum())} for g, s in GROUPS.items()])
    print(rm_tab.to_string(index=False))

    rows = []
    for g, s in GROUPS.items():
        rows += L.group_rows(OUT, CL, g, "trước lọc", s)
        rows += L.group_rows(OUT, CL, g, "sau lọc", s & KEEP)
    RES = pd.DataFrame(rows)
    # tự kiểm: trước lọc khớp việc B bản 1; sau lọc thắng giữ nguyên, thua giảm đúng số câu bỏ
    for g, s in GROUPS.items():
        g0 = RES[(RES["nhóm"] == g) & (RES["bước"] == "trước lọc")].reset_index(drop=True)
        g1 = RES[(RES["nhóm"] == g) & (RES["bước"] == "sau lọc")].reset_index(drop=True)
        assert (g0["_nd10_W"] == g1["_nd10_W"]).all() and (g0["_nd10_L"] - g1["_nd10_L"] == int((s & RM).sum())).all(), g
        if not a.no_expect and g in EXP_B:
            got = (int(g0["số câu"].iloc[0]), " · ".join(f"{v:+.2f}" for v in g0["ΔnDCG@10"]))
            assert got == EXP_B[g], f"{g}: {got} khác việc B bản 1 {EXP_B[g]}"
    print("tự kiểm OK: " + ("trước lọc khớp việc B bản 1; " if not a.no_expect else "")
          + "sau lọc thắng giữ nguyên, thua giảm đúng số câu bỏ")
    SUM = L.summary(RES)
    print(SUM.to_string(index=False))

    tag = f"full14k_clean{int(round(100 * a.frac))}"
    os.makedirs(a.out, exist_ok=True)
    SUM.to_csv(os.path.join(a.out, f"B2_{tag}_summary.csv"), index=False)
    RES[[c for c in RES.columns if not c.startswith("_")]].round(4).to_csv(os.path.join(a.out, f"B2_{tag}_detail.csv"), index=False)
    rm_tab.to_csv(os.path.join(a.out, f"B2_{tag}_removed_by_group.csv"), index=False)
    RMD = Q.loc[RM, ["corpus", "qid"] + [c for c in ("lang", "cluster") if c in Q.columns]].copy()
    RMD["hàng 1"], RMD["hàng 2"], RMD["trong nd10_C_all"] = H1[RM], H2[RM], IN[RM]
    for i, m in enumerate(L.MODELS):
        RMD[f"ΔnDCG@10 {L.LABEL[m]}"] = 100 * D_ND[i][RM]
    RMD["ΔnDCG@10 TB 3 model"] = 100 * D_ND[:, RM].mean(0)
    RMD.sort_values("ΔnDCG@10 TB 3 model").to_csv(os.path.join(a.out, f"B2_{tag}_removed_questions.csv"), index=False)
    with open(os.path.join(a.out, f"B2_{tag}_README.md"), "w", encoding="utf-8") as fh:
        fh.write(f"""# Bản 2: toàn bộ bộ test, bỏ {100 * a.frac:.0f}% câu thua nặng nhất

Ngày tạo: {datetime.date.today().isoformat()} (tính trên máy từ output notebook 22, script `local_tools/nb22_local_v2.py`).

## Cách tạo
1. Toàn bộ bộ test ViDoRe v3: {len(Q)} câu (8 corpus × 6 ngôn ngữ).
2. Lọc: trong {len(idx)} câu QT τ0,07 thua M0 theo nDCG@10 ở cả 3 model, bỏ {n_rm} câu ({100 * a.frac:.0f}%) thua nặng nhất
   (xếp theo ΔnDCG@10 trung bình 3 model; các câu bỏ có Δ trung bình ≤ {thr:+.2f} điểm). Danh sách trong
   `B2_{tag}_removed_questions.csv`. Còn {int(KEEP.sum())} câu.
3. Nhóm: hàng 1 = khớp ít nhất một trong 8 luật "Con số / bảng"; hàng 2 = khớp ít nhất một trong 8 luật "Nội dung không phải
   chữ" (ngưỡng đóng băng trong `rules.json` của `{a.subset}`); một câu có thể thuộc cả hai hàng; Khác = không khớp hàng nào.

Biến thể: {RJ['variant']}; checkpoint: {RJ['checkpoints']}. Δ = QT − M0, thang 0–100, CI95 bootstrap theo cụm câu hỏi ({L.N_BOOT} lần).

## Số câu bỏ theo nhóm
{L.md_table(rm_tab)}
## Kết quả
{L.md_table(SUM)}
Mỗi ô: ColQwen2.5 · ColPali v1.3 · ColSmol-256M. Mức A: thắng > thua; B: thắng ≥ 1,5 × thua; C: A và cận dưới CI > 0.
""")
    print("\nđã lưu B2_*.csv / README vào", a.out)


if __name__ == "__main__":
    main()
