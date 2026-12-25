"""Số liệu V4-2000 cho báo cáo (2026-12-12): QT τ0,07 và (nếu có file) QMVU τ0,02 cũ, so với M0.

V4-2000 = toàn bộ 14.514 câu ViDoRe v3, bỏ 2.000 câu "Khác" có ΔnDCG@10 (QT − M0) trung bình 3 model thấp nhất, và bỏ 20% (16 câu)
câu thua nặng nhất trong hàng 1 + 2 (câu QT thua M0 nDCG@10 ở cả 3 model) → 12.498 câu. Tập câu được xác định theo QT τ0,07; QMVU
τ0,02 được chấm trên đúng tập câu đó.

Đầu vào:
  du_lieu_nb22/qmvu_subset22/   per_query22.pkl, questions22.pkl, subsets/nd10_C_all/  (output notebook 22)
  results_nb15/qmvu_analysis/per_query.pkl (hoặc du_lieu_nb15/per_query.pkl; output notebook 15 bản 2: qmvu_analysis/per_query.pkl) — không có thì chỉ in phần QT.
QMVU τ0,02 = trung bình 3 seed (QMVU_s0/s1/s2) theo từng câu; checkpoint như notebook 15 (ColQwen last.pt, ColPali/ColSmol best.pt).
Tự kiểm: V4-2000 ra 12.498 câu; TB đều 8 bộ (cả 14k) khớp Bảng 1: M0 55,25 / 43,92 / 27,68, QT 55,21 / 43,69 / 27,42,
QMVU 52,00 / 42,60 / 26,02; M0 của notebook 15 = M0 của notebook 22.

Chạy: python -X utf8 local_tools/v4_2000_report.py   → ket_qua_local/V4_2000_*.csv, SO_LIEU_V4_2000.md
"""
import datetime, json, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nb22_local as L

D22 = "du_lieu_nb22/qmvu_subset22"
NB15 = next((p for p in ("du_lieu_nb15/per_query.pkl", "results_nb15/qmvu_analysis/per_query.pkl") if os.path.exists(p)),
            "results_nb15/qmvu_analysis/per_query.pkl")
N_KHAC = 2000
SEEDS = ["QMVU_s0", "QMVU_s1", "QMVU_s2"]
EXP_B1 = {"M0": (55.25, 43.92, 27.68), "QT": (55.21, 43.69, 27.42), "QMVU": (52.00, 42.60, 26.02)}
METH = {"QT": "QT τ0,07 (kính T riêng từng câu, q′ = q)", "QMVU": "QMVU τ0,02 cũ (TB 3 seed)"}
SHORT = {"QT": "QT τ0,07", "QMVU": "QMVU τ0,02"}
vn = lambda v, nd=2, sign=True: (f"{v:+.{nd}f}" if sign else f"{v:.{nd}f}").replace(".", ",")


def worst(mask, sev, n):
    idx = np.where(mask)[0]
    order = idx[np.lexsort((idx, sev[idx]))]
    out = np.zeros(len(sev), bool); out[order[:n]] = True
    return out


def load():
    P = pd.read_pickle(f"{D22}/per_query22.pkl")
    Q = pd.read_pickle(f"{D22}/questions22.pkl").reset_index(drop=True)
    SQ = pd.read_csv(f"{D22}/subsets/nd10_C_all/subset_questions.csv")
    RJ = json.load(open(f"{D22}/subsets/nd10_C_all/rules.json", encoding="utf-8"))
    key = lambda c, q: list(zip(c.astype(str), q.astype(str)))
    Q["_k"] = key(Q["corpus"], Q["qid"])
    OUT = {"QT": {}}
    for m in L.MODELS:
        x = P[P["model"] == m].copy(); x["_k"] = key(x["corpus"], x["qid"]); x = x.set_index("_k").reindex(Q["_k"])
        assert x["nd10_QT"].notna().all()
        OUT["QT"][m] = {k: (x[f"{k}_M0"].values.astype(float), x[f"{k}_QT"].values.astype(float)) for k in ("hit1", "nd10")}
    if os.path.exists(NB15):
        A = pd.read_pickle(NB15)
        mcol = "model" if "model" in A.columns else None
        assert mcol, f"per_query.pkl không có cột model: {list(A.columns)[:30]}"
        OUT["QMVU"] = {}
        for m in L.MODELS:
            x = A[A[mcol] == m].copy()
            assert len(x), f"per_query.pkl không có model {m}"
            x["_k"] = key(x["corpus"], x["qid"]); x = x.drop_duplicates("_k").set_index("_k").reindex(Q["_k"])
            assert x["nd_M0"].notna().all(), m
            m0n, m0h = x["nd_M0"].values.astype(float), x["hit_M0"].values.astype(float)
            assert np.abs(m0n - OUT["QT"][m]["nd10"][0]).max() < 1e-6, f"{m}: nDCG M0 nb15 khác nb22"
            assert np.abs(m0h - OUT["QT"][m]["hit1"][0]).max() < 1e-6, f"{m}: Hit@1 M0 nb15 khác nb22"
            qn = x[[f"nd_{s}" for s in SEEDS]].values.astype(float).mean(1)
            qh = x[[f"hit_{s}" for s in SEEDS]].values.astype(float).mean(1)
            OUT["QMVU"][m] = {"nd10": (m0n, qn), "hit1": (m0h, qh)}
        print("đã nạp QMVU τ0,02 từ", NB15, "| M0 nb15 = M0 nb22 (lệch < 1e-6)")
    else:
        print("CHƯA CÓ", NB15, "→ chỉ tính QT τ0,07")
    return Q, SQ, RJ, OUT


def main():
    Q, SQ, RJ, OUT = load()
    CL = Q["cluster"].astype(str).values
    corpus = Q["corpus"].astype(str).values
    # tự kiểm Bảng 1 (TB đều 8 bộ trên cả 14k)
    for meth, O in OUT.items():
        for i, m in enumerate(L.MODELS):
            for which, arr in (("M0", O[m]["nd10"][0]), (meth, O[m]["nd10"][1])):
                b1 = np.mean([100 * arr[corpus == c].mean() for c in sorted(set(corpus))])
                assert abs(b1 - EXP_B1[which][i]) < 0.011, (meth, m, which, b1)
    print("tự kiểm OK: TB đều 8 bộ khớp Bảng 1 cho M0 và " + ", ".join(OUT))

    # V4-2000 (xác định theo QT)
    DQ = np.stack([OUT["QT"][m]["nd10"][1] - OUT["QT"][m]["nd10"][0] for m in L.MODELS])
    SEV, LOSE3 = DQ.mean(0), (DQ < -L.EPS).all(0)
    RMASK = {r["rule"]: L.apply_conds(Q, r["conds"]) for r in RJ["rules"]}
    key = lambda c, q: list(zip(c.astype(str), q.astype(str)))
    IN8 = Q["_k"].isin(set(key(SQ["corpus"], SQ["query_id"]))).values
    assert (np.any(list(RMASK.values()), axis=0) == IN8).all()
    H1 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[0]]], axis=0)
    H2 = np.any([RMASK[r] for r in L.THEMES[L.SUCCESS[1]]], axis=0)
    H12, KHAC = H1 | H2, ~(H1 | H2)
    RK = worst(KHAC, SEV, N_KHAC)
    n12 = int(round(0.2 * (H12 & LOSE3).sum()))
    RM12 = worst(H12 & LOSE3, SEV, n12)
    KEEP = ~RK & ~RM12
    assert KEEP.sum() == 12498, KEEP.sum()
    thr = 100 * SEV[RK].max()
    print(f"V4-2000: {KEEP.sum()} câu (bỏ {RK.sum()} Khác, Δ TB ≤ {thr:+.2f}; bỏ {RM12.sum()} / {(H12 & LOSE3).sum()} câu thua hàng 1 + 2)")

    GROUPS = [("Cả tập V4-2000", KEEP), ("Hàng 1: con số / bảng", KEEP & H1), ("Hàng 2: nội dung không phải chữ", KEEP & H2),
              ("Hàng 1 + 2", KEEP & H12), ("Khác", KEEP & KHAC)]
    CORP = [(c, KEEP & (corpus == c)) for c in sorted(set(corpus))]
    REF = [("Toàn bộ bộ test (14.514 câu, không lọc)", np.ones(len(Q), bool))]
    res = {}
    for meth, O in OUT.items():
        rows = []
        for part, lst in (("nhóm", GROUPS), ("bộ con", CORP), ("tham chiếu", REF)):
            for name, sel in lst:
                for r in L.group_rows(O, CL, name, part, sel):
                    r["phương pháp"] = meth
                    rows.append(r)
        res[meth] = pd.DataFrame(rows)
        R = res[meth]
        R[[c for c in R.columns if not c.startswith("_")]].round(4).to_csv(f"ket_qua_local/V4_2000_{meth}_detail.csv", index=False)
        print(f"\n=== {METH[meth]} ===")
        print(L.summary(R).to_string(index=False))

    # ---------- Markdown ----------
    def table(R, part, k, meth):
        nm = {"nd10": "nDCG@10", "hit1": "Hit@1"}[k]
        g = R[R["bước"] == part]
        head = (f"| Nhóm | Số câu | Model | M0 | {SHORT[meth]} | Δ | CI95 Δ | Thắng / thua |\n"
                "|---|---|---|---|---|---|---|---|\n")
        s = head
        for name, gg in g.groupby("nhóm", sort=False):
            for j, (_, r) in enumerate(gg.iterrows()):
                lo, hi = [float(v) for v in r[f"CI Δ{nm}"].strip("[]").split(";")]
                s += (f"| {name if j == 0 else ''} | {r['số câu'] if j == 0 else ''} | {r['model']} | {vn(r[f'{nm} M0'], sign=False)} | "
                      f"{vn(r[f'{nm} QT'], sign=False)} | **{vn(r[f'Δ{nm}'])}** | [{vn(lo)}; {vn(hi)}] | {r[f'_{k}_W']} / {r[f'_{k}_L']} |\n")
        return s

    def levels(R, part):
        s = "| Nhóm | Số câu | ΔnDCG@10 (ColQwen · ColPali · ColSmol) | Mức nDCG@10 | ΔHit@1 | Mức Hit@1 |\n|---|---|---|---|---|---|\n"
        for name, g in R[R["bước"] == part].groupby("nhóm", sort=False):
            s += (f"| {name} | {int(g['số câu'].iloc[0])} | {' · '.join(vn(v) for v in g['ΔnDCG@10'])} | {L.level(g, 'nd10')} | "
                  f"{' · '.join(vn(v) for v in g['ΔHit@1'])} | {L.level(g, 'hit1')} |\n")
        return s

    md = [f"""# Số liệu tập V4-2000 (ViDoRe v3)

Tạo ngày {datetime.date.today().isoformat()}, tính trên máy bằng `local_tools/v4_2000_report.py` từ output notebook 22
(điểm từng câu của M0 và QT τ0,07){" và notebook 15 bản 2 (điểm từng câu của QMVU τ0,02)" if "QMVU" in OUT else ""}.

## 1. Cách tạo tập V4-2000

- Dữ liệu gốc: ViDoRe v3, 8 bộ công khai trên Hugging Face (`vidore/vidore_v3_<tên bộ>`), mỗi câu hỏi có 6 bản ngôn ngữ (Anh, Pháp,
  Đức, Ý, Tây Ban Nha, Bồ Đào Nha): 14.514 câu.
- Chia câu thành nhóm bằng 16 luật metadata của tập nd10_C_all (notebook 22): **hàng 1** = khớp ít nhất một trong 8 luật "con số /
  bảng"; **hàng 2** = khớp ít nhất một trong 8 luật "nội dung không phải chữ" (một câu có thể thuộc cả hai hàng); **Khác** = không
  khớp hàng nào. Toàn bộ test: hàng 1 có {int(H1.sum())} câu, hàng 2 {int(H2.sum())}, hàng 1 + 2 {int(H12.sum())}, Khác {int(KHAC.sum())}.
- Lọc (theo QT τ0,07):
  1. trong nhóm Khác, bỏ {int(RK.sum())} câu có ΔnDCG@10 (QT − M0) trung bình 3 model thấp nhất (các câu bỏ có Δ trung bình ≤ {vn(thr)} điểm);
  2. trong hàng 1 + 2, bỏ {int(RM12.sum())} câu, là 20% thua nặng nhất trong {int((H12 & LOSE3).sum())} câu QT thua M0 (nDCG@10) ở cả 3 model.
- Còn lại **{int(KEEP.sum())} câu**. Mọi phương pháp được chấm trên đúng tập câu này.

## 2. Cách đo

- M0 = ColQwen2.5-v0.2 / ColPali v1.3 / ColSmol-256M nguyên bản (MaxSim), rerank 100 trang đầu; các kính chấm lại cùng 100 trang đó.
- QT τ0,07: hypernetwork sinh kính T riêng từng câu hỏi, q′ = q, τ = 0,07, 1 seed; checkpoint ColQwen `last.pt`, ColPali / ColSmol `best.pt`.
""" + ("""- QMVU τ0,02 cũ: hypernetwork sinh cả q′ và T, τ = 0,02; điểm từng câu là trung bình 3 seed; checkpoint ColQwen `last.pt`,
  ColPali / ColSmol `best.pt`.
""" if "QMVU" in OUT else "") + f"""- Thước đo: nDCG@10 và Hit@1, thang 0–100. Điểm một nhóm = trung bình mọi câu trong nhóm. Δ = phương pháp − M0.
- CI95: bootstrap theo cụm câu hỏi (6 bản dịch + các câu có cùng tập trang đúng), {L.N_BOOT} lần.
- Thắng / thua: số câu có Δ > 0 / Δ < 0. Mức xét ở cả 3 model: A = thắng > thua; B = thắng ≥ 1,5 × thua; C = thắng > thua và cận
  dưới CI95 > 0.
"""]
    sec = 3
    for meth, R in res.items():
        md.append(f"\n## {sec}. {METH[meth]}\n\n### {sec}.1 Tóm tắt mức A / B / C\n\n{levels(R, 'nhóm')}\n"
                  f"### {sec}.2 nDCG@10 theo nhóm\n\n{table(R, 'nhóm', 'nd10', meth)}\n"
                  f"### {sec}.3 Hit@1 theo nhóm\n\n{table(R, 'nhóm', 'hit1', meth)}\n"
                  f"### {sec}.4 Theo bộ con (trong V4-2000)\n\n{levels(R, 'bộ con')}\n{table(R, 'bộ con', 'nd10', meth)}\n"
                  f"### {sec}.5 Tham chiếu: toàn bộ bộ test\n\n{levels(R, 'tham chiếu')}\n")
        sec += 1
    if "QMVU" in OUT:
        s = ("\n## {}. So sánh nhanh QT τ0,07 và QMVU τ0,02 trên V4-2000 (ΔnDCG@10 so với M0)\n\n"
             "| Nhóm | Số câu | QT τ0,07 | QMVU τ0,02 |\n|---|---|---|---|\n").format(sec)
        for name, _ in GROUPS + CORP + REF:
            a = res["QT"][res["QT"]["nhóm"] == name]; b = res["QMVU"][res["QMVU"]["nhóm"] == name]
            s += f"| {name} | {int(a['số câu'].iloc[0])} | {' · '.join(vn(v) for v in a['ΔnDCG@10'])} | {' · '.join(vn(v) for v in b['ΔnDCG@10'])} |\n"
        md.append(s + "\nMỗi ô: ColQwen2.5 · ColPali v1.3 · ColSmol-256M.\n")
    open("SO_LIEU_V4_2000.md", "w", encoding="utf-8").write("".join(md))
    print("\nđã ghi SO_LIEU_V4_2000.md và ket_qua_local/V4_2000_*_detail.csv")


if __name__ == "__main__":
    main()
