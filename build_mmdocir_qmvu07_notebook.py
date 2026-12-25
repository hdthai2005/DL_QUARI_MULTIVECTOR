"""Sinh notebook 29: chấm QMVU τ0,07 (checkpoint notebook 18, train trên ColPali train + VDR EN) trên bộ test MMDocIR.

  notebooks/29_mmdocir_eval_qmvu07.ipynb — GPU (1 card là đủ), OFFLINE, chạy mọi model có đủ input.
  Dùng lại embedding + questions.pkl + per_query của notebook 26 (không encode lại). Chấm M0, QMVU_tau07_s0 (best, last) và
  QT_tau07_s0 (best, last; để tự kiểm so với notebook 26) trong từng tài liệu, đúng cách chấm của MMDocIR.

Lý do (user, 2026-12-23): slide MMDocIR cũ thiếu QMVU; trước đây chưa từng chấm QMVU τ0,07 trên MMDocIR.
Không sửa build_mmdocir_notebooks.py / mmdocir.py (notebook 25–28 giữ nguyên). Không sửa .ipynb bằng tay.
Chạy: python -X utf8 build_mmdocir_qmvu07_notebook.py
"""
import json
import os

from build_qmvu_notebooks import OUT, PIP, SETUP, code, md, module_cells, notebook

NAME = "29_mmdocir_eval_qmvu07.ipynb"


def nb29():
    return [
        md("""
# Notebook 29 — MMDocIR: chấm **QMVU τ0,07** (checkpoint notebook 18) cho cả 3 model

**Vì sao có notebook này.** Notebook 26 chỉ chấm QT τ0,07 và QMVU cũ τ0,02 trên MMDocIR; **QMVU τ0,07 chưa từng được chấm**
trên MMDocIR. Notebook này chấm checkpoint `QMVU_tau07_s0` của notebook 18 (train trên ColPali train + VDR tiếng Anh,
**không train trên MMDocIR**), không train gì mới.

**Chấm gì (mỗi model):** M0, `QMVU_tau07_s0` (best + last), `QT_tau07_s0` (best + last) của notebook 18. QT được chấm lại để
**tự kiểm** với notebook 26 (phải ra đúng số cũ) và để có cặp so sánh sạch "QT − QMVU" (cùng dữ liệu train, cùng seed 0,
cùng τ). QMVU cũ τ0,02 (TB 3 seed) chép từ kết quả notebook 26 để so.

**Cách chấm = notebook 26 = cách của MMDocIR:** mỗi câu hỏi chỉ xếp hạng các trang của tài liệu chứa nó; Recall@1/3/5
(macro = TB đều 10 lĩnh vực, micro = TB mọi câu), Hit@1, nDCG@10 (gain nhị phân), MRR; CI95 bootstrap theo cụm tài liệu.

**Checkpoint chính: `best.pt`** (val cao nhất trong các bước đã train, như bảng ViDoRe hiện hành "best theo validation").
`last.pt` in kèm để mô tả.

**Cách đọc (ghi trước khi chạy, giống tiêu chí notebook 28):** QMVU τ0,07 − M0, nDCG@10 micro, checkpoint best:
**ĐẠT** khi Δ ≥ +0,5 điểm và cận dưới CI95 > 0; **HẠI** khi cận trên CI95 < 0; còn lại **không khác M0**. Mọi bảng khác chỉ
để mô tả. Đây là 1 seed, train trên ViDoRe (không train trên MMDocIR như QT-MMD của notebook 28).

**Chạy với:** GPU (L4 như các lần trước; notebook chỉ dùng **1 card**), **Internet OFF**. Ước lượng **dưới 30 phút** cho cả 3
model. Đây **chỉ là ước lượng**: chấm thật ở notebook 28 mất 24–34 giây mỗi model cho 9 kính; phần lớn thời gian là đọc
embedding (ColQwen vài GB).

**Gắn input** (model nào thiếu input thì tự bỏ qua):

| Input | Dùng để |
|---|---|
| `qb-offline-core` | wheels (colpali-engine cho selftest) |
| **output notebook 26** của ColQwen, ColPali, ColSmol | embedding MMDocIR + `questions.pkl` + kết quả cũ để tự kiểm |
| **output notebook 18** của ColQwen, ColPali, ColSmol (đúng bản đã dùng cho nb19 / nb22 / nb26) | checkpoint `QMVU_tau07_s0`, `QT_tau07_s0` |

Mỗi model chỉ gắn **một** bản output notebook 18 (nếu thấy nhiều bản, notebook dùng bản đầu và in cảnh báo).

**Kết quả để tải về:** `/kaggle/working/mmdocir_qmvu07/` (vài MB): mỗi model một thư mục `<model>/` có
`mmdocir_per_query_qmvu07.pkl`, `mmdocir_scores_qmvu07.npz`, `questions.pkl`; và `summary_qmvu07.json` chung.
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]
DEVICES = None             # None = mọi GPU (chỉ dùng card đầu)
MAIN_CK = "best"
N_BOOT = 2000

import os, sys, time, json, glob, gc, shutil, subprocess, importlib
T0 = time.time()
WORK = "/kaggle/working/mmdocir_qmvu07"
os.makedirs(WORK, exist_ok=True)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("mmdocir.py",)),
        code(SETUP + """
import numpy as np, pandas as pd
import mmdocir as mm
importlib.reload(mm)
print(mm.selftest())
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
DEV = DEVICES[0]
AMP = getattr(torch, qmvu.CFG["train"]["amp"]) if torch.device(DEV).type == "cuda" else None
if AMP is torch.bfloat16 and torch.device(DEV).type == "cuda" and not torch.cuda.is_bf16_supported():
    print("CẢNH BÁO: GPU này không hỗ trợ bf16 — số có thể lệch nhẹ so với notebook 26 (chạy trên L4)")
"""),
        md("## 4. Tìm input của từng model"),
        code("""
NEW = ["QMVU_tau07_s0", "QT_tau07_s0"]
KIND = {"QMVU_tau07_s0": "QMVU", "QT_tau07_s0": "QT"}      # last.pt không lưu kind

def first(tail, kind="file"):
    hits = bl.find_paths(tail, max_depth=5, kind=kind)
    return hits, (hits[0] if hits else None)

INP, notes = {}, []
for m in MODELS_TO_RUN:
    _, emb = first(os.path.join("mmdocir_run", m, "emb", m, mm.CORPUS, "pages.safetensors"))
    _, pq26 = first(os.path.join("mmdocir_run", m, "results", "mmdocir_per_query.pkl"))
    _, q26 = first(os.path.join("mmdocir_run", m, "results", "questions.pkl"))
    runs = {}
    for n in NEW:
        ds = sorted({os.path.dirname(p) for ck in ("best.pt", "last.pt")
                     for p in bl.find_paths(os.path.join("qmvu_runs", m, "runs", n, ck), max_depth=5, kind="file")})
        if len(ds) > 1:
            notes.append(f"{m}/{n}: thấy {len(ds)} bản, dùng {ds[0]}")
        if ds:
            runs[n] = ds[0]
    ok = bool(emb and pq26 and q26 and "QMVU_tau07_s0" in runs)
    print(f"{m}: embedding nb26 {'có' if emb else 'THIẾU'} | kết quả nb26 {'có' if pq26 else 'THIẾU'} | "
          + " | ".join(f"{n}: " + (",".join(ck for ck in ("best", "last") if os.path.isfile(os.path.join(runs[n], f'{ck}.pt')))
                                  if n in runs else "THIẾU") for n in NEW) + ("" if ok else "  -> BỎ QUA model này"))
    if ok:
        INP[m] = dict(emb=os.path.dirname(emb), pq26=pq26, q26=q26, runs=runs)
for n in notes:
    print("CHÚ Ý:", n)
assert INP, "Không model nào đủ input (output notebook 26 + output notebook 18 cùng model)"
print("sẽ chấm:", list(INP))
"""),
        md("""
## 5. Chấm trong từng tài liệu + tự kiểm với notebook 26

Tự kiểm: M0 phải **khớp tuyệt đối** notebook 26 (lệch ≤ 1e-6); QT τ0,07 (cùng checkpoint) phải khớp gần như tuyệt đối
(dừng nếu nDCG@10 micro lệch > 0,05 điểm).
"""),
        code("""
PQS, QS, CKI, CHECK = {}, {}, {}, {}
MC = mm.METRICS + ["rank1"]
for m, I in INP.items():
    t = time.time()
    Q = pd.read_pickle(I["q26"])
    pembs, pmeta = bl.load_emb(os.path.join(I["emb"], "pages.safetensors"))
    qembs, qmeta = bl.load_emb(os.path.join(I["emb"], "queries.safetensors"))
    assert pmeta["ids"] == [str(i) for i in range(len(pembs))], "thứ tự trang khác chỉ số dòng"
    assert qmeta["ids"] == [str(int(i)) for i in Q["qidx"]], "thứ tự câu hỏi khác questions.pkl"
    PF, QF = qmvu.Flat.from_list(pembs), qmvu.Flat.from_list(qembs, qmvu.last10_types(qembs))
    del pembs, qembs
    MCFG = qmvu.CFG["model"]
    assert QF.lengths().max() <= MCFG["max_len"]
    NETS = {"M0": mm.identity_net(MCFG).to(DEV)}
    for n, d in I["runs"].items():
        for ck in ("best", "last"):
            p = os.path.join(d, f"{ck}.pt")
            if os.path.isfile(p):
                net, info = mm.load_net(KIND[n], p, MCFG)
                NETS[f"{n}@{ck}"], CKI[f"{m}/{n}@{ck}"] = net.to(DEV), dict(info, path=p)
                print(f"  {m} {n}@{ck}: bước {info['step']} | val {json.dumps(info['val'])}")
    SC = mm.doc_scores(NETS, QF, PF, Q, DEV, AMP, raw=False)
    del NETS, PF, QF; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
    PQ = mm.per_query_table(m, SC, Q)
    P26 = pd.read_pickle(I["pq26"])
    a = P26[P26.method == "M0"].set_index("qidx")[mm.METRICS]; b = PQ[PQ.method == "M0"].set_index("qidx")[mm.METRICS]
    gap = float((a - b.loc[a.index]).abs().max().max())
    CHECK[m] = {"M0 lệch lớn nhất": gap}
    print(f"  {m}: M0 so với notebook 26, lệch lớn nhất {gap:.2e}")
    assert gap <= 1e-6, "M0 không khớp notebook 26 — dừng, đừng diễn giải"
    for ck in ("best", "last"):
        k = f"QT_tau07_s0@{ck}"
        if k in set(PQ.method) and k in set(P26.method):
            a = P26[P26.method == k].set_index("qidx"); b = PQ[PQ.method == k].set_index("qidx").loc[a.index]
            dm = 100 * abs(float(a["nd10"].mean() - b["nd10"].mean()))
            nq = int((a[mm.METRICS] - b[mm.METRICS]).abs().max(axis=1).gt(1e-6).sum())
            CHECK[m][k] = dict(nd10_micro_gap=dm, n_questions_differ=nq)
            print(f"  {m}: {k} so với notebook 26: |ΔnDCG@10 micro| {dm:.4f} điểm, {nq} câu có thước đo khác")
            assert dm <= 0.05, f"{k} lệch notebook 26 quá 0,05 điểm — dừng, đừng diễn giải"
    ref = mm.REF_CK[m]
    old = P26[P26.method == f"QMVU_TB3@{ref}"].copy()
    if len(old):
        old["method"] = "OLD_QMVU_tau02_TB3"
        PQ = pd.concat([PQ, old[PQ.columns]], ignore_index=True)
    print(f"  {m}: QMVU cũ τ0,02 TB3 ({ref}) từ notebook 26:", "có" if len(old) else "không có")
    RD = os.path.join(WORK, m); os.makedirs(RD, exist_ok=True)
    mm.save_scores(os.path.join(RD, "mmdocir_scores_qmvu07.npz"), SC)
    PQ.to_pickle(os.path.join(RD, "mmdocir_per_query_qmvu07.pkl"))
    Q.to_pickle(os.path.join(RD, "questions.pkl"))
    PQS[m], QS[m] = PQ, Q
    print(f"  {m}: xong trong {time.time() - t:.0f}s | phương pháp: {sorted(PQ.method.unique())}")
"""),
        md("""
## 6. Bảng kiểu Bảng 5 của paper (Recall@k macro / micro, thang 0–100), từng model
"""),
        code("""
C = lambda n, ck=MAIN_CK: f"{n}@{ck}"
OTHER = "last" if MAIN_CK == "best" else "best"
PTS = {}
for m, PQ in PQS.items():
    meth = [x for x in ["M0", C("QMVU_tau07_s0"), C("QMVU_tau07_s0", OTHER), C("QT_tau07_s0"), C("QT_tau07_s0", OTHER),
                        "OLD_QMVU_tau02_TB3"] if x in set(PQ.method)]
    PTS[m] = mm.paper_table(PQ, QS[m], meth)
    print(f"\\n=== {m} ==="); display(PTS[m].round(1))
"""),
        md("""
## 7. Δ (thang 0–100): micro có CI95 theo cụm tài liệu, thắng / thua / hoà; macro = TB đều 10 lĩnh vực
"""),
        code("""
PAIRS = [("QMVU τ0,07 − M0", C("QMVU_tau07_s0"), "M0"),
         (f"[{OTHER}] QMVU τ0,07 − M0", C("QMVU_tau07_s0", OTHER), "M0"),
         ("QT τ0,07 (nb18) − M0", C("QT_tau07_s0"), "M0"),
         ("QT τ0,07 − QMVU τ0,07 (cùng dữ liệu train, seed 0)", C("QT_tau07_s0"), C("QMVU_tau07_s0")),
         ("QMVU τ0,07 − QMVU cũ τ0,02 TB3", C("QMVU_tau07_s0"), "OLD_QMVU_tau02_TB3"),
         ("QMVU cũ τ0,02 TB3 − M0", "OLD_QMVU_tau02_TB3", "M0")]
DTS = {}
for m, PQ in PQS.items():
    DTS[m] = mm.delta_table(PQ, QS[m], PAIRS, n_boot=N_BOOT)
    for lab in DTS[m]["so sánh"].unique():
        print(f"\\n=== {m} | {lab} ===")
        display(DTS[m][DTS[m]["so sánh"] == lab].drop(columns=["so sánh", "_lo", "_hi", "_W", "_L"]).round(2))
"""),
        md("""
## 8. Đọc kết quả theo cách đã ghi ở đầu notebook (QMVU τ0,07 − M0, nDCG@10 micro, checkpoint chính)
"""),
        code("""
VERD = {}
for m, DT in DTS.items():
    r = DT[(DT["so sánh"] == "QMVU τ0,07 − M0") & (DT["thước đo"] == "nd10")].iloc[0]
    v = "ĐẠT" if (r["Δ (micro)"] >= 0.5 and r["_lo"] > 0) else ("HẠI" if r["_hi"] < 0 else "không khác M0")
    VERD[m] = dict(delta=float(r["Δ (micro)"]), ci=r["CI95 theo tài liệu"], verdict=v)
    print(f"{m}: Δ nDCG@10 = {r['Δ (micro)']:+.2f} {r['CI95 theo tài liệu']} -> {v}")
"""),
        md("""
## 9. QMVU τ0,07 − M0 theo loại bằng chứng (mô tả; cách gộp nhóm như notebook 26)
"""),
        code("""
for m, PQ in PQS.items():
    Q = QS[m]; rows = []
    for v, g in Q.groupby("ev_group"):
        sel = Q["qidx"].isin(g["qidx"]).values
        d = mm.delta_table(PQ, Q, [("x", C("QMVU_tau07_s0"), "M0")], ("R1", "hit1", "nd10"), N_BOOT, sel=sel)
        for r in d.itertuples():
            rows.append({"nhóm": v, "số câu": r[3], "thước đo": r[2], "M0": r[4], "QMVU τ0,07": r[5], "Δ": r[6], "CI95": r[7],
                         "thắng/thua/hoà": r[9]})
    print(f"\\n=== {m} ==="); display(pd.DataFrame(rows).round(2))
"""),
        md("## 10. Bảng gộp 3 model (micro, thang 0–100) + lưu tóm tắt"),
        code("""
rows = []
for m, PQ in PQS.items():
    for meth in [x for x in ["M0", C("QMVU_tau07_s0"), C("QT_tau07_s0"), "OLD_QMVU_tau02_TB3"] if x in set(PQ.method)]:
        g = PQ[PQ.method == meth]
        rows.append(dict(model=m, method=meth, **{k: 100 * float(g[k].mean()) for k in ("nd10", "hit1", "R1", "R3", "R5")}))
ALL = pd.DataFrame(rows)
display(ALL.round(2))
S = dict(notebook=29, mmdocir_version=mm.VERSION, main_ck=MAIN_CK, models=list(PQS), checks=CHECK, checkpoints=CKI,
         verdict=VERD, micro=ALL.to_dict(orient="records"),
         paper_table={m: t.reset_index().to_dict(orient="records") for m, t in PTS.items()},
         deltas={m: d.drop(columns=["_lo", "_hi"]).to_dict(orient="records") for m, d in DTS.items()},
         hours=(time.time() - T0) / 3600)
qmvu.write_json(os.path.join(WORK, "summary_qmvu07.json"), S)
print(f"Tổng thời gian {(time.time() - T0) / 3600:.2f} giờ")
print("Tải về thư mục", WORK)
"""),
    ]


def main():
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, NAME)
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(notebook(nb29()), fh, ensure_ascii=False, indent=1)
    print("ghi", p)


if __name__ == "__main__":
    main()
