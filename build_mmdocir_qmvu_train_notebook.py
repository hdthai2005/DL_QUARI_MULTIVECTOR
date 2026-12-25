"""Sinh notebook 30 ×3: train QMVU τ0,07 trên bộ train MMDocIR (4 seed), chấm MMDocIR test — đối xứng với QT-MMD (notebook 28).

  notebooks/30_mmdocir_train_qmvu_<model>.ipynb — GPU L4 ×4, OFFLINE.
  Cùng dữ liệu train (cùng vân tay 190c3b8c…), cùng cấu hình, cùng seed 0–3 với notebook 28; chỉ đổi kính QT -> QMVU.
  Gắn output notebook 28 cùng model thì dùng lại dữ liệu train đã encode + tài nguyên (PCA, negative), không encode lại.
  Chỉ chấm MMDocIR (CLAUDE.md: làm MMDocIR thì không đưa ViDoRe v3 vào đánh giá).

Lý do (user, 2026-12-24): muốn QMVU τ0,07 train trên MMDocIR để đặt cạnh QT-MMD ở slide MMDocIR.
Không sửa build_mmdocir_notebooks.py / notebook 25–28. Không sửa .ipynb bằng tay.
Chạy: python -X utf8 build_mmdocir_qmvu_train_notebook.py
"""
import json
import os

from build_qmvu_notebooks import LABEL, MODELS, OUT, PIP, SETUP, code, md, module_cells, notebook

EXPECTED_FP = "190c3b8c9cd89da102c3ae8ebd9fa49a86423efd9304e82747f9ee8a8df21a97"   # in ở cả 3 notebook 28 (đã đọc log)


def nb30(model):
    lab = LABEL[model]
    return [
        md(f"""
# Notebook 30 — MMDocIR: train **QMVU τ0,07** trên bộ train MMDocIR (4 seed), chấm MMDocIR test — **{lab}**

**Mục đích (user, 2026-12-24):** có QMVU train trên MMDocIR để đặt cạnh QT-MMD của notebook 28. Notebook 29 chỉ chấm QMVU
train trên ViDoRe, nên chưa so ngang được.

**Giống hệt notebook 28, chỉ đổi kính QT → QMVU:**

| GPU | Lần chạy | Kính |
|---|---|---|
| 0 | `MMD_QMVU_tau07_s0` | QMVU (T riêng từng câu + sửa từng token câu hỏi q′), seed 0 |
| 1 | `MMD_QMVU_tau07_s1` | QMVU, seed 1 |
| 2 | `MMD_QMVU_tau07_s2` | QMVU, seed 2 |
| 3 | `MMD_QMVU_tau07_s3` | QMVU, seed 3 |

- Cùng dữ liệu train: 30.000 câu MMDocIR của notebook 27, cùng vân tay dữ liệu `{EXPECTED_FP[:12]}…` (notebook tự kiểm).
- Cùng cấu hình: τ = 0,07, batch 32, 5000 bước, AdamW 1e-5 → 2e-7, 7 hard negative, 2 semi-positive, val 5% theo tài liệu,
  `best.pt` = val cao nhất trong các bước đã train.
- **Chỉ chấm MMDocIR test** (1.658 câu, trong từng tài liệu như paper). Không chấm ViDoRe v3.

**Tiêu chí ĐẶT TRƯỚC (giống notebook 28, ghi trước khi chạy).** Checkpoint chính `best.pt`. "QMVU-MMD TB4" = trung bình theo
câu của 4 seed.
- **QMVU-MMD TB4 − M0, nDCG@10 TB mọi câu:** **ĐẠT** khi Δ ≥ +0,5 điểm và cận dưới CI95 (theo cụm tài liệu) > 0; **HẠI**
  khi cận trên CI < 0; còn lại **KHÔNG ĐẠT**. Kết luận chung cần ≥ 2/3 model.
- Mô tả (không phải tiêu chí): số seed có Δ > 0; QMVU-MMD − QT-MMD (cùng dữ liệu, cùng seed); Recall@1/3/5 macro như paper;
  theo loại bằng chứng.

**Chỗ lệch so với QuARI:** multi-vector (MaxSim), mỗi token câu hỏi có q′ riêng; hạng 128; T = I lúc đầu; token U/V không
khởi tạo 0; batch 32 (paper 320); σ = 0,1; L = 4 (giả định); dữ liệu nhỏ hơn paper; ảnh train thu nhỏ 1024 px (notebook 27).

**Chạy với:** GPU **RTX 6000** (1 card) hoặc **L4 ×4**, **Internet OFF**. Chỉ có 1 GPU thì 4 seed chạy **song song trên cùng
card** (`RUNS_PER_GPU = 4`, mỗi seed một tiến trình); nếu báo hết bộ nhớ GPU thì đặt `RUNS_PER_GPU = 2` (chạy 2 đợt) rồi chạy lại.
Ước lượng: trên L4 ×4 **khoảng 1 giờ** khi gắn output notebook 28 (bước "train + chấm best" của notebook 28 đo thật 40–52
phút, gồm cả chấm ViDoRe mà notebook này bỏ). **Chưa có số đo nào trên RTX 6000**, nên chỉ ước lượng thô **1–2 giờ**. Không
gắn notebook 28 thì phải encode lại: trên L4 ×4 cộng thêm 35–104 phút (đo thật) + 12 phút tài nguyên.

**Khác GPU với notebook 28 (L4):** phép nhân bf16 trên card khác có thể lệch ở chữ số rất nhỏ, làm vài câu hoà điểm đổi thứ tự.
Vì vậy notebook **chấm lại cả M0 và QT-MMD (checkpoint của notebook 28) trên cùng GPU này**: mọi so sánh QMVU − M0 và
QMVU − QT-MMD đều cùng một card. Số chấm lại được so với số cũ của notebook 26 / 28 và in độ lệch; chỉ dừng khi nDCG@10 TB
lệch quá 0,05 điểm (dấu hiệu gắn sai dữ liệu, không phải do GPU).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core` | wheels{", ColQwen2.5" if model == "colqwen2.5" else ""} |
| **output notebook 28 của {lab}** | dữ liệu train đã encode + tài nguyên + điểm QT-MMD để so |
| **output notebook 26 của {lab}** | embedding bộ test MMDocIR + `questions.pkl` + M0 để tự kiểm |
| *chỉ khi không có output notebook 28:* `qb-offline-eval`{", `colpali-colsmol`" if model != "colqwen2.5" else ""}, output notebook 27, output notebook 25 | dựng lại danh sách dữ liệu train (giống notebook 28) và encode |

**KHÔNG gắn** output notebook 12 / 13 (dữ liệu train ViDoRe): notebook sẽ dừng nếu thấy.

**Kết quả để tải về:** `/kaggle/working/qmvu_runs/{model}/results_mmd_qmvu/` (vài MB): `mmdocir_per_query_mmd_qmvu.pkl`,
`mmdocir_scores_mmd_qmvu.npz`, `questions.pkl`, `summary.json`.
"""),
        md("## 1. Cấu hình"),
        code("""
MODEL = "__MODEL__"
DTYPE = "auto"             # như notebook 11 / 28
DEVICES = None             # None = mọi GPU
RUNS_PER_GPU = 4           # chỉ khi ít GPU hơn số lần train (RTX 6000 = 1 card): số seed chạy song song trên mỗi card
TIME_BUDGET_HOURS = 11.5
SMOKE = False              # True: 20 bước, bỏ kiểm vân tay — chỉ để bắt lỗi, số KHÔNG có ý nghĩa
N_BOOT = 2000
EXPECTED_FP = "__FP__"     # vân tay dữ liệu train MMDocIR của notebook 28
T07 = dict(train=dict(tau=0.07))
RUNS = [["QMVU", s, T07, f"MMD_QMVU_tau07_s{s}"] for s in range(4)]
Q_RUNS = [r[3] for r in RUNS]
TB = f"MMD_QMVU_tau07_TB{len(Q_RUNS)}"
L_ = f"QMVU-MMD TB{len(Q_RUNS)}"
QT_RUNS = [f"MMD_QT_tau07_s{s}" for s in range(4)]
QT_TB = "MMD_QT_tau07_TB4"
CK = "best"                # checkpoint chính (đặt trước)

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
T0 = time.time(); DEADLINE = T0 + TIME_BUDGET_HOURS * 3600
SUF = "_smoke" if SMOKE else ""
ENC = f"/kaggle/working/qmvu_enc{SUF}/{MODEL}"
WORK = f"/kaggle/working/qmvu_runs{SUF}/{MODEL}"
RD = os.path.join(WORK, "results_mmd_qmvu")
for d in (ENC, WORK, RD):
    os.makedirs(d, exist_ok=True)
print("MODEL =", MODEL, "| ENC =", ENC, "| WORK =", WORK, "| SMOKE =", SMOKE)
""".replace("__MODEL__", model).replace("__FP__", EXPECTED_FP)),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("mmdocir.py", "mmdocir_train.py")),
        code(SETUP + """
import numpy as np, pandas as pd
import mmdocir as mm, mmdocir_train as mt
for mod in (mm, mt):
    importlib.reload(mod)
print(mm.selftest()); print(mt.selftest())
if len(DEVICES) < len(RUNS):                                 # 1 GPU: nhiều tiến trình train trên cùng card
    DEVICES = [d for d in DEVICES for _ in range(RUNS_PER_GPU)]
print("thiết bị cho các tiến trình:", DEVICES, "| bf16:", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else "-")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
"""),
        md("""
## 4. Tìm input + dữ liệu train

Có output notebook 28 (cùng vân tay) thì dùng lại nguyên dữ liệu train đã encode của nó. Không có thì dựng lại danh sách bằng
đúng code notebook 28 (phải ra cùng vân tay) rồi encode.
"""),
        code("""
CFG = copy.deepcopy(qmvu.CFG)
CFG["data"].update(ct_max_queries=0, vdr_max_queries=30000)          # như notebook 28 (chỉ MMDocIR, nhãn kỹ thuật "vdr")
if SMOKE:
    CFG["train"].update(steps=20, eval_every=10, val_q=32, log_every=5)
CFG["runs"] = RUNS
NAMES = [qmvu.run_spec(r)["name"] for r in RUNS]
assert all(qmvu.run_spec(r)["kind"] == "QMVU" for r in RUNS)

prev = qmvu.find_shard(ENC, os.path.join("train", "DONE.json"))
REUSE = bool(prev) and os.path.isfile(os.path.join(os.path.dirname(prev), "manifest.json")) and \\
    (SMOKE or qmvu.read_json(prev).get("fingerprint") == EXPECTED_FP)
if REUSE:
    TRAIN_DIR = os.path.dirname(prev)
    MAN = qmvu.read_json(os.path.join(TRAIN_DIR, "manifest.json"))
    assert MAN["fingerprint"] == qmvu.read_json(prev)["fingerprint"]
    print("dùng lại dữ liệu train đã encode (output notebook 28):", TRAIN_DIR)
else:
    if prev:
        raise RuntimeError(f"Đang gắn dữ liệu train KHÁC notebook 28 ({prev}) — gỡ output notebook 12/13 ra rồi chạy lại")
    print("không thấy output notebook 28 -> dựng lại danh sách dữ liệu train như notebook 28 rồi encode")
    if SMOKE:
        CFG["data"].update(vdr_max_queries=120, max_pages=400, query_chunk=32)
    SUB = mt.find_subset()
    assert SUB, "Thiếu output notebook 28 (nên gắn) hoặc output notebook 27 (mmdocir_train/DONE.json)"
    MMD = mm.find_data()
    assert MMD, "Thiếu output notebook 25 (mmdocir_beir)"
    V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
    assert all(V3.values()), "Thiếu qb-offline-core + qb-offline-eval (chỉ dùng để loại câu trùng, giống notebook 28)"
    REF_Q = set().union(*[{qmvu.norm_query(q["text"]) for q in bl.load_queries(d)} for d in V3.values()])
    REF_Q |= {qmvu.norm_query(x) for x in pd.read_pickle(os.path.join(MMD, "questions.pkl"))["question"]}
    rows, FILES = mt.scan_subset(SUB)
    MAN = qmvu.build_manifest(rows, FILES, set(), REF_Q, CFG)
    MAN["source_files"] = FILES
    del rows
    print("FINGERPRINT dữ liệu:", MAN["fingerprint"])
    assert SMOKE or MAN["fingerprint"] == EXPECTED_FP, "Dữ liệu train khác notebook 28 — dừng (không so ngang được với QT-MMD)"
    spec = bl.MODELS[MODEL]
    BASE = bl.find_model_dir(spec["base"], ("config.json",))
    ADAPTER = bl.find_model_dir(spec["adapter"], ("adapter_config.json", "adapter_model.safetensors"))
    assert BASE and ADAPTER, ("Thiếu model để encode: " + ("ColQwen2.5 trong qb-offline-core" if MODEL == "colqwen2.5" else
                              f"{spec['label']} — gắn dataset colpali-colsmol"))
    t = time.time()
    OK = qmvu.run_encode(MODEL, BASE, ADAPTER, MAN, FILES, ENC, DEVICES, DTYPE, deadline=DEADLINE - 3 * 3600)
    print(f"encode: {(time.time() - t) / 60:.1f} phút | xong = {OK}")
    assert OK, "Encode chưa xong — Save Version, gắn output này làm input rồi chạy lại"
    TRAIN_DIR = os.path.dirname(qmvu.find_shard(ENC, os.path.join("train", "DONE.json")))
    if not os.path.isfile(os.path.join(TRAIN_DIR, "manifest.json")):
        qmvu.write_json(os.path.join(TRAIN_DIR, "manifest.json"), MAN)
print(json.dumps(qmvu.read_json(os.path.join(TRAIN_DIR, "DONE.json"))), "| vân tay", MAN["fingerprint"][:12])

def _one(tail):
    hits = bl.find_paths(tail, max_depth=5, kind="file")
    if len(hits) > 1:
        print(f"CHÚ Ý: thấy {len(hits)} bản {tail}, dùng {hits[0]}")
    return hits[0] if hits else None

E26 = _one(os.path.join("mmdocir_run", MODEL, "emb", MODEL, mm.CORPUS, "pages.safetensors"))
PQ26 = _one(os.path.join("mmdocir_run", MODEL, "results", "mmdocir_per_query.pkl"))
Q26 = _one(os.path.join("mmdocir_run", MODEL, "results", "questions.pkl"))
assert E26 and PQ26 and Q26, f"Thiếu output notebook 26 của {MODEL} (embedding + kết quả MMDocIR)"
EMB26 = os.path.dirname(E26)
PQ28 = _one(os.path.join("qmvu_runs", MODEL, "results_mmd", "mmdocir_per_query_mmd.pkl"))
print("embedding MMDocIR:", EMB26, "| QT-MMD (notebook 28):", PQ28 or "KHÔNG THẤY (bảng so với QT-MMD sẽ trống)")
QM = pd.read_pickle(Q26)
"""),
        md("## 5. Tài nguyên train (dùng lại của notebook 28 nếu cùng khoá)"),
        code("""
def _reuse(name):
    p = os.path.join(WORK, name)
    if os.path.isfile(p):
        return p
    hits = bl.find_paths(os.path.join(os.path.basename(os.path.dirname(WORK)), MODEL, name), max_depth=4, kind="file")
    if hits:
        shutil.copy2(hits[0], p)
        return p
    return None

KEY = qmvu.digest([MAN["fingerprint"], CFG["train"]])
meta_p = _reuse("resources_meta.json")
if meta_p and qmvu.read_json(meta_p).get("key") == KEY and _reuse("resources.json") and _reuse("pca.pt"):
    print("dùng lại resources.json + pca.pt (cùng dữ liệu + cấu hình với notebook 28)")
else:
    t = time.time()
    P, cum = qmvu.pca_basis(qmvu.Flat.load(os.path.join(TRAIN_DIR, "pages")))
    torch.save(dict(P=P, cum=cum), os.path.join(WORK, "pca.pt"))
    RES = qmvu.build_resources(TRAIN_DIR, MAN, WORK, DEVICES, CFG)
    qmvu.write_json(os.path.join(WORK, "resources_meta.json"), dict(key=KEY))
    print(f"tài nguyên: {(time.time() - t) / 60:.1f} phút")
print(json.dumps(qmvu.read_json(os.path.join(WORK, "resources.json"))["stats"], indent=1, ensure_ascii=False))
"""),
        md("""
## 6. Train 4 lần QMVU τ0,07 song song (mỗi GPU một seed)

Không chấm ViDoRe (danh sách chấm rỗng). Log ở `WORK/logs/train_<tên>.log`; cột `val_vdr` = val của dữ liệu MMDocIR.
"""),
        code("""
t = time.time()
codes = qmvu.run_training(TRAIN_DIR, WORK, DEVICES, CFG, [], deadline=DEADLINE - 20 * 60)
print(f"train: {(time.time() - t) / 60:.1f} phút | exit code {codes}")
assert all(c == 0 for c in codes), "CÓ TIẾN TRÌNH LỖI — xem log ở trên. Chạy lại (gắn output này) để làm tiếp phần còn thiếu."
for n in NAMES:
    b = qmvu.read_json(os.path.join(WORK, "runs", n, "final.json"))["evals"]["best"]
    print(f"  {n}: best.pt = bước {b['step']} | val {json.dumps(b['val'])}")
"""),
        md("""
## 7. MMDocIR test: chấm trong từng tài liệu (M0 + 4 seed QMVU + 4 seed QT-MMD của notebook 28, × best / last)

Mọi phương pháp chấm trên cùng GPU này. Tự kiểm: M0 và QT-MMD chấm lại so với số cũ của notebook 26 / 28 (in độ lệch; dừng
nếu nDCG@10 TB lệch quá 0,05 điểm). Kết quả được lưu TRƯỚC khi kiểm.
"""),
        code("""
t = time.time()
pembs, pmeta = bl.load_emb(os.path.join(EMB26, "pages.safetensors"))
qembs, qmeta = bl.load_emb(os.path.join(EMB26, "queries.safetensors"))
assert pmeta["ids"] == [str(i) for i in range(len(pembs))] and qmeta["ids"] == [str(int(i)) for i in QM["qidx"]]
PF, QF = qmvu.Flat.from_list(pembs), qmvu.Flat.from_list(qembs, qmvu.last10_types(qembs))
del pembs, qembs
DEV = DEVICES[0]
AMP = getattr(torch, CFG["train"]["amp"]) if torch.device(DEV).type == "cuda" else None
NETS, CKI = {"M0": mm.identity_net(CFG["model"]).to(DEV)}, {}
for n in NAMES:
    for ck in ("best", "last"):
        p = os.path.join(WORK, "runs", n, f"{ck}.pt")
        if os.path.isfile(p):
            net, info = mm.load_net("QMVU", p, CFG["model"])
            NETS[f"{n}@{ck}"], CKI[f"{n}@{ck}"] = net.to(DEV), dict(info, path=p)
for n in QT_RUNS:                                              # checkpoint QT-MMD trong output notebook 28
    for ck in ("best", "last"):
        p = _one(os.path.join("qmvu_runs", MODEL, "runs", n, f"{ck}.pt"))
        if p:
            net, info = mm.load_net("QT", p, CFG["model"])
            NETS[f"{n}@{ck}"], CKI[f"{n}@{ck}"] = net.to(DEV), dict(info, path=p)
print("QT-MMD tìm thấy:", sorted(k for k in NETS if k.startswith("MMD_QT")) or "KHÔNG (không gắn output notebook 28)")
SC = mm.doc_scores(NETS, QF, PF, QM, DEV, AMP, raw=False)
del NETS, PF, QF; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
PQ = mm.per_query_table(MODEL, SC, QM)
MC = [c for c in PQ.columns if c not in ("model", "method", "qidx")]
for runs_, tb_ in ((Q_RUNS, TB), (QT_RUNS, QT_TB)):          # TB 4 seed = trung bình thước đo theo câu (như notebook 28)
    for ck in ("best", "last"):
        parts = [PQ[PQ.method == f"{n}@{ck}"].set_index("qidx")[MC] for n in runs_]
        if all(len(p) for p in parts):
            m_ = (sum(parts) / len(parts)).reset_index()
            m_.insert(0, "method", f"{tb_}@{ck}"); m_.insert(0, "model", MODEL)
            PQ = pd.concat([PQ, m_[PQ.columns]], ignore_index=True)
mm.save_scores(os.path.join(RD, "mmdocir_scores_mmd_qmvu.npz"), SC)
PQ.to_pickle(os.path.join(RD, "mmdocir_per_query_mmd_qmvu.pkl"))
QM.to_pickle(os.path.join(RD, "questions.pkl"))
print(f"chấm MMDocIR: {time.time() - t:.0f}s | phương pháp: {sorted(PQ.method.unique())}")
CHECK = {}
for lab_, path in (("notebook 26", PQ26), ("notebook 28", PQ28)):
    if not path:
        continue
    X = pd.read_pickle(path)
    for meth in ["M0"] + [f"{n}@{ck}" for n in QT_RUNS + [QT_TB] for ck in ("best", "last")]:
        if meth not in set(X.method) or meth not in set(PQ.method):
            continue
        a = X[X.method == meth].set_index("qidx")[mm.METRICS]; b = PQ[PQ.method == meth].set_index("qidx").loc[a.index][mm.METRICS]
        gap = 100 * abs(float(a["nd10"].mean() - b["nd10"].mean()))
        nq = int((a - b).abs().max(axis=1).gt(1e-6).sum())
        CHECK[f"{lab_} | {meth}"] = dict(nd10_micro_gap=gap, n_questions_differ=nq)
        print(f"{meth}: chấm lại so với {lab_}: |ΔnDCG@10 TB| {gap:.4f} điểm, {nq}/{len(a)} câu có thước đo khác")
assert all(v["nd10_micro_gap"] <= 0.05 for v in CHECK.values()), "Lệch số cũ quá 0,05 điểm — kiểm lại input, đừng diễn giải"
"""),
        md("### 7a. Bảng kiểu Bảng 5 của paper (Recall@k macro / micro, thang 0–100)"),
        code("""
C = lambda n, ck=CK: f"{n}@{ck}"
HAS = set(PQ.method)
METH = [m for m in ["M0", C(TB)] + [C(n) for n in Q_RUNS] + [C(QT_TB)] + [C(n) for n in QT_RUNS] if m in HAS]
PT = mm.paper_table(PQ, QM, METH)
display(PT.round(1))
"""),
        md("### 7b. Δ (thang 0–100): micro có CI95 theo cụm tài liệu, thắng / thua / hoà; macro = TB đều 10 lĩnh vực"),
        code("""
PAIRS = [(f"{L_} − M0", C(TB), "M0")] + [(f"QMVU-MMD s{i} − M0", C(n), "M0") for i, n in enumerate(Q_RUNS)] + \\
        [(f"{L_} − QT-MMD TB4", C(TB), C(QT_TB))] + \\
        [(f"QMVU-MMD s{i} − QT-MMD s{i}", C(a), C(b)) for i, (a, b) in enumerate(zip(Q_RUNS, QT_RUNS))] + \\
        [("QT-MMD TB4 − M0", C(QT_TB), "M0"), (f"[last] {L_} − M0", C(TB, "last"), "M0")]
PAIRS = [p for p in PAIRS if p[1] in HAS and p[2] in HAS]
DT = mm.delta_table(PQ, QM, PAIRS, n_boot=N_BOOT)
for lab in DT["so sánh"].unique():
    print("\\n=== " + lab + " ==="); display(DT[DT["so sánh"] == lab].drop(columns=["so sánh", "_lo", "_hi", "_W", "_L"]).round(2))
"""),
        md("### 7c. QMVU-MMD TB4 − M0 theo loại bằng chứng và lĩnh vực (mô tả)"),
        code("""
rows = []
for col in ("ev_group", "domain"):
    for v, g in QM.groupby(col):
        sel = QM["qidx"].isin(g["qidx"]).values
        d = mm.delta_table(PQ, QM, [("x", C(TB), "M0")], ("R1", "hit1", "nd10"), N_BOOT, sel=sel)
        for r in d.itertuples():
            rows.append({"theo": col, "nhóm": v, "số câu": r[3], "số tài liệu": int(g["doc_idx"].nunique()), "thước đo": r[2],
                         "M0": r[4], "QMVU-MMD": r[5], "Δ": r[6], "CI95": r[7] if g["doc_idx"].nunique() > 1 else "(1 tài liệu)",
                         "thắng/thua/hoà": r[9]})
BYG = pd.DataFrame(rows)
for (col, k), g in BYG.groupby(["theo", "thước đo"], sort=False):
    print(f"\\n--- {col} | {k} ---"); display(g.drop(columns=["theo", "thước đo"]).round(2))
"""),
        md("## 8. Kết luận theo tiêu chí đặt trước + lưu tóm tắt"),
        code("""
def _get(tab, lab, **kw):
    r = tab[(tab["so sánh"] == lab)]
    for k, v in kw.items():
        r = r[r[k] == v]
    return r.iloc[0] if len(r) else None

V = {}
r1 = _get(DT, f"{L_} − M0", **{"thước đo": "nd10"})
seeds = [_get(DT, f"QMVU-MMD s{i} − M0", **{"thước đo": "nd10"}) for i in range(len(Q_RUNS))]
V["MMDocIR"] = ("ĐẠT" if r1["Δ (micro)"] >= 0.5 and r1["_lo"] > 0 else "HẠI (cận trên CI < 0)" if r1["_hi"] < 0 else "KHÔNG ĐẠT")
print(f"MMDocIR nDCG@10: {L_} − M0 = {r1['Δ (micro)']:+.2f} {r1['CI95 theo tài liệu']} | "
      f"seed Δ > 0: {sum(x is not None and x['Δ (micro)'] > 0 for x in seeds)}/{len(Q_RUNS)} -> {V['MMDocIR']}")
r2 = _get(DT, f"{L_} − QT-MMD TB4", **{"thước đo": "nd10"})
if r2 is not None:
    print(f"[mô tả] {L_} − QT-MMD TB4 = {r2['Δ (micro)']:+.2f} {r2['CI95 theo tài liệu']}")
S = dict(model=MODEL, notebook=30, version=dict(mmdocir=mm.VERSION, mmdocir_train=mt.VERSION, qmvu=qmvu.VERSION), smoke=SMOKE,
         ck=CK, fingerprint=MAN["fingerprint"], reuse_nb28=REUSE, m0_check=CHECK, checkpoints=CKI, verdict=V,
         paper_table=PT.reset_index().to_dict(orient="records"),
         mmdocir_deltas=DT.drop(columns=["_lo", "_hi"]).to_dict(orient="records"), hours=(time.time() - T0) / 3600)
qmvu.write_json(os.path.join(RD, "summary.json"), S)
print(f"\\nTổng thời gian {(time.time() - T0) / 3600:.2f} giờ | đĩa trống {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
print("Tải về thư mục", RD, "(mmdocir_per_query_mmd_qmvu.pkl, questions.pkl, mmdocir_scores_mmd_qmvu.npz, summary.json).")
"""),
    ]


def main():
    os.makedirs(OUT, exist_ok=True)
    for short, model in MODELS.items():
        p = os.path.join(OUT, f"30_mmdocir_train_qmvu_{short}.ipynb")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(notebook(nb30(model)), fh, ensure_ascii=False, indent=1)
        print("ghi", p)


if __name__ == "__main__":
    main()
