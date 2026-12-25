"""Tính trên máy (CPU) từ output notebook 26 (MMDocIR), không cần chạy Kaggle.

Chép thư mục results của từng notebook 26 vào --data/<model>/ (model = colqwen2.5 / colpali / colsmol):
    du_lieu_mmdocir/colqwen2.5/{mmdocir_per_query.pkl, questions.pkl, summary.json}
    du_lieu_mmdocir/colpali/...   du_lieu_mmdocir/colsmol/...
(thiếu model nào thì bỏ model đó; mức A/B/C chỉ xét trên các model có mặt, ghi rõ số model).

In và lưu vào --out (tiền tố MMD_):
  1. Bảng kiểu Bảng 5 của paper (Recall@1/3/5 macro / micro) cho M0 và các kính, từng model;
  2. Δ (QT τ0,07 − M0, QMVU cũ τ0,02 TB3 − M0, QT − QMVU cũ; chỉ QT, không TA) mọi thước đo: TB mọi câu, CI95 bootstrap theo cụm tài liệu, thắng / thua / hoà;
  3. Theo nhóm (cả bộ, loại bằng chứng, lĩnh vực): ΔnDCG@10 / ΔHit@1 / ΔR@1 của QT − M0 ở từng model + mức A / B / C
     (A: thắng > thua ở mọi model; B: thắng ≥ 1,5 × thua; C: A và cận dưới CI > 0) — giống phần ViDoRe.

Chạy: python -X utf8 local_tools/mmdocir_local.py --data du_lieu_mmdocir --out ket_qua_local
Giai đoạn 2 (output notebook 28: results_mmd/ chép vào du_lieu_mmdocir2/<model>/):
      python -X utf8 local_tools/mmdocir_local.py --phase2 --data du_lieu_mmdocir2 --out ket_qua_local   (tiền tố MMD2_)
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
import mmdocir as mm  # noqa: E402

MODELS = ["colqwen2.5", "colpali", "colsmol"]
LABEL = {"colqwen2.5": "ColQwen2.5", "colpali": "ColPali v1.3", "colsmol": "ColSmol-256M"}
B_RATIO = 1.5
GROUP_METRICS = (("nd10", "nDCG@10"), ("hit1", "Hit@1"), ("R1", "R@1"))


def level(W, L, lo):
    W, L, lo = map(np.asarray, (W, L, lo))
    A = bool((W > L).all())
    B = bool(A and (W >= B_RATIO * L).all())
    C = bool(A and (lo > 0).all())
    return ", ".join(x for x, ok in (("A", A), ("B", B), ("C", C)) if ok) or "—"


def md_table(df):
    s = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return s + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="du_lieu_mmdocir")
    ap.add_argument("--out", default="ket_qua_local")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--phase2", action="store_true",
                    help="đọc output notebook 28 (kính QT train trên MMDocIR): mmdocir_per_query_mmd.pkl; so QT-MMD TB 4 seed với M0")
    a = ap.parse_args()
    FILE = "mmdocir_per_query_mmd.pkl" if a.phase2 else "mmdocir_per_query.pkl"
    PRE = "MMD2_" if a.phase2 else "MMD_"
    if a.phase2:
        NEW = lambda m: "MMD_QT_tau07_TB4@best"
        OLD = lambda m: f"OLD_QT_tau07_s0@{mm.REF_CK[m]}"
        OLDQ = lambda m: f"OLD_QMVU_TB3@{mm.REF_CK[m]}"
        METH = lambda m: ["M0", NEW(m)] + [f"MMD_QT_tau07_s{i}@best" for i in range(4)] + [OLD(m), OLDQ(m)]
        PAIRS = lambda m: [("QT-MMD TB4 − M0", NEW(m), "M0"), ("QT-MMD TB4 − QT cũ (nb18)", NEW(m), OLD(m)),
                           ("QT cũ (nb18) − M0", OLD(m), "M0"), ("QT-MMD TB4 − QMVU cũ τ0,02 TB3", NEW(m), OLDQ(m)),
                           ("QMVU cũ τ0,02 TB3 − M0", OLDQ(m), "M0")]
        LAB = "QT-MMD TB4"
    else:
        REF = lambda m: mm.REF_CK[m]
        NEW = lambda m: f"QT_tau07_s0@{REF(m)}"
        OLDQ = lambda m: f"QMVU_TB3@{REF(m)}"
        METH = lambda m: ["M0", NEW(m), OLDQ(m)] + [f"QMVU_s{i}@{REF(m)}" for i in range(3)]
        PAIRS = lambda m: [("QT τ0,07 − M0", NEW(m), "M0"), ("QMVU cũ τ0,02 TB3 − M0", OLDQ(m), "M0"),
                           ("QT τ0,07 − QMVU cũ τ0,02 TB3", NEW(m), OLDQ(m))]
        LAB = "QT τ0,07"
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50); pd.set_option("display.max_rows", 300)
    os.makedirs(a.out, exist_ok=True)
    D = {}
    for m in MODELS:
        d = os.path.join(a.data, m)
        if os.path.isfile(os.path.join(d, FILE)):
            PQ = pd.read_pickle(os.path.join(d, FILE))
            Q = pd.read_pickle(os.path.join(d, "questions.pkl"))
            S = json.load(open(os.path.join(d, "summary.json"), encoding="utf-8"))
            assert not S.get("smoke"), f"{m}: là bản SMOKE, không dùng"
            D[m] = dict(PQ=PQ, Q=Q, S=S)
            extra = (f"fingerprint dữ liệu {S['fingerprint'][:12]}…, kết luận trong notebook {S.get('verdict')}" if a.phase2 else
                     f"checkpoint chính {S['ref_ck']}, M0 vs MaxSim cùng hạng 1 {100 * S['m0_vs_raw']['same_top1']:.2f}%")
            print(f"{LABEL[m]}: {len(Q)} câu, {PQ['method'].nunique()} phương pháp, {extra}")
    assert D, f"không thấy {FILE} trong {a.data}/<model>/"
    if a.phase2:
        fps = {D[m]["S"]["fingerprint"] for m in D}
        print("fingerprint dữ liệu train giống nhau ở mọi model:", len(fps) == 1)
    ms = list(D)
    q0 = D[ms[0]]["Q"]
    for m in ms[1:]:                                    # cùng bộ câu hỏi, cùng thứ tự ở mọi model
        assert D[m]["Q"][["qidx", "doc_idx", "page_start", "page_end"]].equals(q0[["qidx", "doc_idx", "page_start", "page_end"]])
    print(f"model có mặt: {[LABEL[m] for m in ms]} -> mức A/B/C xét trên {len(ms)} model\n")

    # 1. bảng kiểu paper
    rows = []
    for m in ms:
        meth = [x for x in METH(m) if x in set(D[m]["PQ"]["method"])]
        t = mm.paper_table(D[m]["PQ"], D[m]["Q"], meth).reset_index()
        t.insert(0, "model", LABEL[m])
        rows.append(t if m == ms[-1] else t[~t["phương pháp"].str.contains("paper")])
    PT = pd.concat(rows, ignore_index=True)
    print("=== 1. Bảng kiểu Bảng 5 của paper (Recall@k, thang 0–100; dòng (paper) là model khác phiên bản) ===")
    print(PT.round(1).to_string(index=False))

    # 2. Δ mọi thước đo
    rows = []
    for m in ms:
        t = mm.delta_table(D[m]["PQ"], D[m]["Q"], PAIRS(m), n_boot=a.n_boot)
        t.insert(0, "model", LABEL[m])
        rows.append(t)
    DT = pd.concat(rows, ignore_index=True)
    print("\n=== 2. Δ (thang 0–100): micro có CI theo tài liệu, macro = TB đều 10 lĩnh vực ===")
    print(DT.drop(columns=["_lo", "_hi", "_W", "_L"]).round(2).to_string(index=False))

    # 3. theo nhóm + mức A/B/C
    groups = [("Cả bộ", "", np.ones(len(q0), bool))]
    groups += [("Loại bằng chứng", v, (q0["ev_group"] == v).values) for v in q0["ev_group"].value_counts().index]
    groups += [("Bảng + biểu đồ / hình", "", q0["ev_group"].isin(["Bảng", "Biểu đồ / hình"]).values)]
    groups += [("Lĩnh vực", v, (q0["domain"] == v).values) for v in mm.DOMAINS if (q0["domain"] == v).any()]
    rows = []
    for kind, v, sel in groups:
        n_doc = int(q0.loc[sel, "doc_idx"].nunique())
        r = {"theo": kind, "nhóm": v, "số câu": int(sel.sum()), "số tài liệu": n_doc}
        for k, nm in GROUP_METRICS:
            Ws, Ls, los, mus, cis = [], [], [], [], []
            for m in ms:
                t = mm.delta_table(D[m]["PQ"], D[m]["Q"], [("x", NEW(m), "M0")], (k,), a.n_boot, sel=sel).iloc[0]
                ok = n_doc >= 2                          # 1 tài liệu (vd. News) -> CI theo cụm suy biến, không dùng
                Ws.append(t["_W"]); Ls.append(t["_L"]); los.append(t["_lo"] if ok else -np.inf)
                mus.append(t["Δ (micro)"]); cis.append(t["CI95 theo tài liệu"] if ok else "(1 tài liệu, không có CI)")
            r[f"Δ{nm}"] = " · ".join(f"{x:+.2f}" for x in mus)
            r[f"CI Δ{nm}"] = " · ".join(cis)
            r[f"{nm} thắng/thua"] = " · ".join(f"{w}/{l}" for w, l in zip(Ws, Ls))
            r[f"mức {nm}"] = level(Ws, Ls, los)
        rows.append(r)
    GT = pd.DataFrame(rows)
    print(f"\n=== 3. {LAB} − M0 theo nhóm (thứ tự số: {' · '.join(LABEL[m] for m in ms)}) ===")
    print(GT.to_string(index=False))

    PT.to_csv(os.path.join(a.out, PRE + "paper_table.csv"), index=False, encoding="utf-8-sig")
    DT.drop(columns=["_lo", "_hi"]).to_csv(os.path.join(a.out, PRE + "deltas.csv"), index=False, encoding="utf-8-sig")
    GT.to_csv(os.path.join(a.out, PRE + "groups.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(a.out, PRE + "summary.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# MMDocIR: {LAB} so với M0 (model: {', '.join(LABEL[m] for m in ms)})\n\n")
        fh.write("Chấm trong từng tài liệu như paper MMDocIR. Δ thang 0–100; CI95 bootstrap theo cụm tài liệu.\n\n")
        fh.write("## Bảng kiểu paper\n\n" + md_table(PT.round(1)) + "\n## Theo nhóm\n\n" + md_table(GT) + "\n")
    print(f"\nĐã lưu {a.out}/{PRE}paper_table.csv, {PRE}deltas.csv, {PRE}groups.csv, {PRE}summary.md")


if __name__ == "__main__":
    main()
