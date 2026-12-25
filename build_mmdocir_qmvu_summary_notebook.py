"""Sinh notebook 31: gộp kết quả MMDocIR của notebook 30 (QMVU τ0,07 train trên MMDocIR, 4 seed) cho cả 3 model.

  notebooks/31_mmdocir_qmvu_mmd_summary.ipynb — CPU, OFFLINE, không train, không chấm lại.
  Đọc `results_mmd_qmvu/` của từng output notebook 30 (per-query của M0, QMVU-MMD s0..s3 + TB4, QT-MMD s0..s3 + TB4 đã chấm
  lại trên cùng GPU), kiểm hợp lệ, in bảng gộp 3 model, Δ có CI theo tài liệu, từng seed, theo loại bằng chứng, kết luận theo
  tiêu chí đặt trước (như notebook 28 / 30) và gộp ≥ 2/3 model.

Lý do (user, 2026-12-24): notebook 30 đã chạy xong cho 3 model; cần một notebook eval chung.
Không sửa mmdocir.py / build_mmdocir_qmvu_train_notebook.py. Không sửa .ipynb bằng tay.
Chạy: python -X utf8 build_mmdocir_qmvu_summary_notebook.py
"""
import json
import os

from build_qmvu_notebooks import OUT, code, md, module_cells, notebook

NAME = "31_mmdocir_qmvu_mmd_summary.ipynb"
EXPECTED_FP = "190c3b8c9cd89da102c3ae8ebd9fa49a86423efd9304e82747f9ee8a8df21a97"


def nb31():
    return [
        md("""
# Notebook 31 — MMDocIR: tổng hợp **QMVU τ0,07 train trên MMDocIR** (notebook 30) cho cả 3 model

**Notebook này không train và không chấm lại.** Notebook 30 đã chấm bộ test MMDocIR ngay sau khi train và lưu điểm từng câu
cho M0, `MMD_QMVU_tau07_s0..s3` (+ TB4) và `MMD_QT_tau07_s0..s3` của notebook 28 (+ TB4). Cả 9 phương pháp được chấm lại trên
cùng một GPU trong notebook 30. Notebook này đọc các file đó của cả 3 model và:

1. kiểm tra hợp lệ (đúng notebook 30, không phải bản SMOKE, cùng vân tay dữ liệu train với notebook 28, `best.pt` là bước đã
   train, đủ 1.658 câu, M0 / QT-MMD chấm lại khớp số cũ của notebook 26 / 28);
2. bảng gộp 3 model (micro, thang 0–100) và bảng kiểu Bảng 5 của paper MMDocIR;
3. Δ có CI95 bootstrap theo cụm tài liệu (2.000 lần): QMVU-MMD TB4 − M0, QMVU-MMD TB4 − QT-MMD TB4, từng seed;
4. theo loại bằng chứng (mô tả);
5. kết luận theo tiêu chí đặt trước.

**Tiêu chí đặt trước (như notebook 28 / 30, ghi trước khi xem số):** checkpoint chính `best.pt`; QMVU-MMD TB4 = TB theo câu
của 4 seed. QMVU-MMD TB4 − M0, nDCG@10 micro: **ĐẠT** khi Δ ≥ +0,5 điểm và cận dưới CI95 > 0; **HẠI** khi cận trên CI95 < 0;
còn lại **KHÔNG ĐẠT**. Kết luận chung cần ≥ 2/3 model. So với QT-MMD, số seed có Δ > 0, R@k macro, `last.pt`, theo loại
bằng chứng: **chỉ mô tả**.

**Chạy với:** CPU (không cần GPU), **Internet OFF**. Ước lượng dưới 5 phút (chỉ là ước lượng; phần lâu nhất là bootstrap).

**Gắn input:** **output notebook 30** của ColQwen, ColPali, ColSmol (Add Input → tab Notebooks, đúng version đã chạy xong).
Không cần dataset nào khác. Model nào không gắn thì tự bỏ qua. Notebook tìm theo file `results_mmd_qmvu/summary.json`, nên
gắn dạng dataset (thư mục `results_mmd_qmvu/` tải về rồi up lại) cũng được.

**Kết quả để tải về:** `/kaggle/working/mmdocir_qmvu_mmd_summary/` (`summary_31.json`, `micro_3models.csv`,
`seeds_3models.csv`, `deltas_3models.csv`).
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]
CK = "best"                # checkpoint chính (đặt trước)
N_BOOT = 2000
EXPECTED_FP = "__FP__"     # vân tay dữ liệu train MMDocIR (notebook 27 / 28 / 30)
N_Q = 1658

import os, sys, time, json, importlib
T0 = time.time()
WORK = "/kaggle/working/mmdocir_qmvu_mmd_summary"
os.makedirs(WORK, exist_ok=True)
Q_RUNS = [f"MMD_QMVU_tau07_s{s}" for s in range(4)]
QT_RUNS = [f"MMD_QT_tau07_s{s}" for s in range(4)]
TB, QT_TB = "MMD_QMVU_tau07_TB4", "MMD_QT_tau07_TB4"
LAB = {"colqwen2.5": "ColQwen2.5", "colpali": "ColPali v1.3", "colsmol": "ColSmol-256M"}
""".replace("__FP__", EXPECTED_FP)),
        md("## 2. Ghi module (nhúng từ `baselines/`, chỉ dùng hàm tính bảng của `mmdocir.py`)"),
        *module_cells(extra=("mmdocir.py",)),
        code("""
sys.path.insert(0, "/kaggle/working/bl_src")
import numpy as np, pandas as pd, torch
import vidore_bl as bl, qmv_update as qmvu, mmdocir as mm
for mod in (bl, qmvu, mm):
    importlib.reload(mod)
print(mm.selftest())
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
"""),
        md("## 3. Tìm output notebook 30 của từng model + kiểm hợp lệ"),
        code("""
INP = {}
for p in bl.find_paths("summary.json", max_depth=8, kind="file"):
    d = os.path.dirname(p)
    if os.path.basename(d) != "results_mmd_qmvu" or not os.path.isfile(os.path.join(d, "mmdocir_per_query_mmd_qmvu.pkl")):
        continue
    S_ = json.load(open(p, encoding="utf-8"))
    m = S_.get("model")
    if m in INP:
        print(f"CHÚ Ý: {m} có nhiều bản output notebook 30, dùng {INP[m]['dir']}, bỏ {d}")
        continue
    INP[m] = dict(dir=d, S=S_)
INP = {m: INP[m] for m in MODELS_TO_RUN if m in INP}
print("thấy output notebook 30 của:", list(INP) or "KHÔNG model nào")
assert INP, "Chưa gắn output notebook 30 (cần thư mục results_mmd_qmvu/ có summary.json + mmdocir_per_query_mmd_qmvu.pkl)"

PQS, QS, VALID = {}, {}, {}
for m, I in INP.items():
    S_, d = I["S"], I["dir"]
    PQ = pd.read_pickle(os.path.join(d, "mmdocir_per_query_mmd_qmvu.pkl"))
    Q = pd.read_pickle(os.path.join(d, "questions.pkl"))
    meth = set(PQ.method)
    need = {"M0", f"{TB}@{CK}"} | {f"{n}@{CK}" for n in Q_RUNS}
    steps = {n: (S_.get("checkpoints", {}).get(f"{n}@{CK}") or {}).get("step") for n in Q_RUNS}
    gaps = {k: v["nd10_micro_gap"] for k, v in S_.get("m0_check", {}).items()}
    ok = {
        "notebook 30": S_.get("notebook") == 30,
        "không phải SMOKE": S_.get("smoke") is False,
        "checkpoint chính = best": S_.get("ck") == CK,
        "vân tay dữ liệu train = notebook 28": S_.get("fingerprint") == EXPECTED_FP,
        f"đủ {N_Q} câu": len(Q) == N_Q and all(PQ[PQ.method == x].qidx.nunique() == N_Q for x in meth),
        "đủ M0 + 4 seed QMVU + TB4": need <= meth,
        "best.pt của 4 seed là bước đã train (≥ 0)": all(s is not None and s >= 0 for s in steps.values()),
        "M0 / QT-MMD chấm lại lệch số cũ ≤ 0,05 điểm": bool(gaps) and all(g <= 0.05 for g in gaps.values()),
    }
    VALID[m] = ok
    print(f"\\n=== {LAB[m]} | {d}")
    print(f"  dùng lại dữ liệu nb28: {S_.get('reuse_nb28')} | thời gian nb30: {S_.get('hours', float('nan')):.2f} giờ | "
          f"bước best: {steps}")
    print("  so số cũ (|ΔnDCG@10 micro|, điểm):", {k: round(v, 4) for k, v in gaps.items()} or "KHÔNG CÓ")
    for k, v in ok.items():
        print(f"  [{'OK' if v else 'LỖI'}] {k}")
    print("  QT-MMD có trong file:", sorted(x for x in meth if x.startswith("MMD_QT")) or "KHÔNG (bảng so với QT-MMD sẽ trống)")
    if all(ok.values()):
        PQS[m], QS[m] = PQ, Q
    else:
        print(f"  -> {LAB[m]} KHÔNG HỢP LỆ, bỏ khỏi mọi bảng và kết luận")
fps = {I["S"].get("fingerprint") for m, I in INP.items() if m in PQS}
assert PQS, "Không model nào hợp lệ — xem dòng [LỖI] ở trên"
assert len(fps) == 1, f"Các model dùng dữ liệu train khác nhau: {fps}"
print("\\nmodel hợp lệ:", list(PQS))
"""),
        md("## 4. Bảng gộp 3 model (micro = TB mọi câu, thang 0–100; checkpoint chính)"),
        code("""
C = lambda n, ck=CK: f"{n}@{ck}"
KEYS = ("nd10", "hit1", "R1", "R3", "R5", "mrr")
NAMES = {"M0": "M0 (MaxSim)", C(TB): "QMVU-MMD TB4", C(QT_TB): "QT-MMD TB4"}
rows = []
for m, PQ in PQS.items():
    for meth in ["M0", C(TB), C(QT_TB)]:
        g = PQ[PQ.method == meth]
        if len(g):
            rows.append(dict(model=LAB[m], method=NAMES[meth], **{k: 100 * float(g[k].mean()) for k in KEYS}))
MICRO = pd.DataFrame(rows)
display(MICRO.round(2))
MICRO.to_csv(os.path.join(WORK, "micro_3models.csv"), index=False)
"""),
        md("""
## 5. Từng seed (micro, thang 0–100; mô tả)

Δ = seed − M0. Nếu chỉ đưa **một** seed lên slide thì phải ghi rõ seed nào và chọn theo tiêu chí gì; mặc định nên dùng TB4.
"""),
        code("""
rows = []
for m, PQ in PQS.items():
    m0 = PQ[PQ.method == "M0"].set_index("qidx")
    for kind, runs in (("QMVU-MMD", Q_RUNS), ("QT-MMD", QT_RUNS)):
        for s, n in enumerate(runs):
            g = PQ[PQ.method == C(n)].set_index("qidx")
            if not len(g):
                continue
            r = dict(model=LAB[m], kind=kind, seed=s)
            for k in ("nd10", "hit1", "R1"):
                r[k] = 100 * float(g[k].mean()); r[f"Δ{k}"] = 100 * float((g[k] - m0.loc[g.index, k]).mean())
            rows.append(r)
SEEDS = pd.DataFrame(rows)
display(SEEDS.round(2))
SEEDS.to_csv(os.path.join(WORK, "seeds_3models.csv"), index=False)
"""),
        md("## 6. Bảng kiểu Bảng 5 của paper MMDocIR (Recall@k macro / micro, thang 0–100), từng model"),
        code("""
PTS = {}
for m, PQ in PQS.items():
    meth = [x for x in ["M0", C(TB)] + [C(n) for n in Q_RUNS] + [C(QT_TB)] + [C(n) for n in QT_RUNS] + [C(TB, "last")]
            if x in set(PQ.method)]
    PTS[m] = mm.paper_table(PQ, QS[m], meth)
    print(f"\\n=== {LAB[m]} ==="); display(PTS[m].round(1))
"""),
        md("## 7. Δ (thang 0–100): micro có CI95 theo cụm tài liệu, thắng / thua / hoà; macro = TB đều 10 lĩnh vực"),
        code("""
PAIRS = [("QMVU-MMD TB4 − M0", C(TB), "M0"),
         ("QMVU-MMD TB4 − QT-MMD TB4", C(TB), C(QT_TB)),
         ("QT-MMD TB4 − M0", C(QT_TB), "M0")] + \\
        [(f"QMVU-MMD s{i} − M0", C(n), "M0") for i, n in enumerate(Q_RUNS)] + \\
        [(f"QMVU-MMD s{i} − QT-MMD s{i}", C(a), C(b)) for i, (a, b) in enumerate(zip(Q_RUNS, QT_RUNS))] + \\
        [("[last] QMVU-MMD TB4 − M0", C(TB, "last"), "M0")]
DTS = {}
for m, PQ in PQS.items():
    DTS[m] = mm.delta_table(PQ, QS[m], PAIRS, n_boot=N_BOOT)
    for lab in DTS[m]["so sánh"].unique():
        print(f"\\n=== {LAB[m]} | {lab} ===")
        display(DTS[m][DTS[m]["so sánh"] == lab].drop(columns=["so sánh", "_lo", "_hi", "_W", "_L"]).round(2))
pd.concat([d.assign(model=LAB[m]) for m, d in DTS.items()]).drop(columns=["_lo", "_hi"]).to_csv(
    os.path.join(WORK, "deltas_3models.csv"), index=False)
"""),
        md("## 8. Theo loại bằng chứng (mô tả): QMVU-MMD TB4 − M0 và QMVU-MMD TB4 − QT-MMD TB4"),
        code("""
for m, PQ in PQS.items():
    Q = QS[m]; rows = []
    for v, g in Q.groupby("ev_group"):
        sel = Q["qidx"].isin(g["qidx"]).values
        prs = [p for p in [("− M0", C(TB), "M0"), ("− QT-MMD TB4", C(TB), C(QT_TB))] if p[2] in set(PQ.method)]
        d = mm.delta_table(PQ, Q, prs, ("hit1", "nd10"), N_BOOT, sel=sel)
        for r in d.itertuples():
            rows.append({"nhóm": v, "số câu": r[3], "số tài liệu": int(g["doc_idx"].nunique()), "so sánh": r[1], "thước đo": r[2],
                         "gốc": r[4], "QMVU-MMD": r[5], "Δ": r[6],
                         "CI95": r[7] if g["doc_idx"].nunique() > 1 else "(1 tài liệu)", "thắng/thua/hoà": r[9]})
    print(f"\\n=== {LAB[m]} ==="); display(pd.DataFrame(rows).round(2))
"""),
        md("## 9. Kết luận theo tiêu chí đặt trước + lưu tóm tắt"),
        code("""
def _row(DT, lab, k="nd10"):
    r = DT[(DT["so sánh"] == lab) & (DT["thước đo"] == k)]
    return r.iloc[0] if len(r) else None

VERD = {}
for m, DT in DTS.items():
    r = _row(DT, "QMVU-MMD TB4 − M0")
    v = "ĐẠT" if (r["Δ (micro)"] >= 0.5 and r["_lo"] > 0) else ("HẠI" if r["_hi"] < 0 else "KHÔNG ĐẠT")
    pos = sum(1 for i in range(len(Q_RUNS)) if (x := _row(DT, f"QMVU-MMD s{i} − M0")) is not None and x["Δ (micro)"] > 0)
    q = _row(DT, "QMVU-MMD TB4 − QT-MMD TB4")
    VERD[m] = dict(delta=float(r["Δ (micro)"]), ci=r["CI95 theo tài liệu"], verdict=v, seeds_pos=f"{pos}/{len(Q_RUNS)}",
                   vs_qt=None if q is None else dict(delta=float(q["Δ (micro)"]), ci=q["CI95 theo tài liệu"]))
    print(f"{LAB[m]}: QMVU-MMD TB4 − M0 nDCG@10 = {r['Δ (micro)']:+.2f} {r['CI95 theo tài liệu']} -> {v} "
          f"| seed Δ > 0: {pos}/{len(Q_RUNS)}"
          + ("" if q is None else f" | [mô tả] − QT-MMD TB4 = {q['Δ (micro)']:+.2f} {q['CI95 theo tài liệu']}"))
cnt = {k: sum(v["verdict"] == k for v in VERD.values()) for k in ("ĐẠT", "HẠI", "KHÔNG ĐẠT")}
n = len(VERD)
if n < 3:
    ALLV = f"CHƯA ĐỦ (chỉ {n}/3 model hợp lệ)"
else:
    ALLV = "ĐẠT" if cnt["ĐẠT"] >= 2 else "HẠI" if cnt["HẠI"] >= 2 else "KHÔNG ĐẠT"
print(f"\\nKết luận chung (cần ≥ 2/3 model): {ALLV} | đếm {cnt}")
S = dict(notebook=31, mmdocir_version=mm.VERSION, ck=CK, fingerprint=fps.pop(), models=list(PQS), valid=VALID,
         verdict=VERD, verdict_all=ALLV, micro=MICRO.to_dict(orient="records"), seeds=SEEDS.to_dict(orient="records"),
         paper_table={m: t.reset_index().to_dict(orient="records") for m, t in PTS.items()},
         deltas={m: d.drop(columns=["_lo", "_hi"]).to_dict(orient="records") for m, d in DTS.items()},
         minutes=(time.time() - T0) / 60)
qmvu.write_json(os.path.join(WORK, "summary_31.json"), S)
print(f"Tổng thời gian {(time.time() - T0) / 60:.1f} phút | tải về thư mục {WORK}")
"""),
    ]


def main():
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, NAME)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(notebook(nb31()), fh, ensure_ascii=False, indent=1)
    print("ghi", p)


if __name__ == "__main__":
    main()
