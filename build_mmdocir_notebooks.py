"""Sinh notebook MMDocIR (giai đoạn 1: chỉ test kính đã train ở notebook 18, không train mới):

  notebooks/25_mmdocir_download.ipynb          — CPU, Internet ON: tải bộ test MMDocIR (trang + annotations), kiểm thứ tự dòng,
                                                 đổi sang định dạng BEIR như ViDoRe v3, kiểm trùng với dữ liệu train (nếu gắn nb12)
  notebooks/26_mmdocir_eval_<model>.ipynb      — GPU L4 ×4, OFFLINE: encode 20.395 trang + 1.658 câu bằng model gốc, chấm M0 và
                                                 các kính của notebook 18 TRONG TỪNG TÀI LIỆU (đúng cách chấm của MMDocIR)

Nhúng baselines/vidore_bl.py + qmv_update.py + mmdocir.py. Không sửa .ipynb bằng tay.
Chạy: python -X utf8 build_mmdocir_notebooks.py
"""
import json
import os

from build_qmvu_notebooks import HERE, LABEL, MODELS, OUT, PIP, SETUP, code, md, module_cells, notebook

EST = {"colqwen2.5": "0,9", "colpali": "0,4", "colsmol": "1,2"}


def download_nb():
    return [
        md("""
# Notebook 25 — MMDocIR: tải bộ test, kiểm, đổi sang định dạng BEIR

**MMDocIR** (arXiv 2501.08828): 313 tài liệu dài (TB 65 trang), 1.658 câu hỏi, 20.395 trang, 10 lĩnh vực; nguồn
MMLongBench-Doc + DocBench. Notebook này chỉ tải **bộ test** (`MMDocIR_pages.parquet` 1,6 GB + `MMDocIR_annotations.jsonl`);
không tải phần layout (không dùng).

**Chạy với:** CPU, **Internet ON**. Ước lượng 5–20 phút (**chỉ là ước lượng**; trên máy của mình bước đổi định dạng mất
khoảng 20 giây, phần còn lại là tải 1,6 GB).

**Gắn input (không bắt buộc):** output notebook 12 của **một** model bất kỳ (chỉ đọc `manifest.json`) để kiểm trùng khớp chính
xác giữa bộ test MMDocIR và dữ liệu train của kính (ColPali train + VDR EN). Không gắn thì bỏ qua bước kiểm này.

**Làm gì:**
1. Tải 2 file từ `MMDocIR/MMDocIR_Evaluation_Dataset`.
2. Kiểm như code chấm của paper ngầm giả định: khoảng trang các tài liệu liền nhau; mọi dòng trong khoảng trang của tài liệu
   có `doc_name`, `domain` đúng và `passage_id` = vị trí trang trong tài liệu; trang đúng nằm trong tài liệu.
3. Ghi `/kaggle/working/mmdocir_beir/` dạng BEIR như ViDoRe v3 (`corpus/`, `queries/`, `qrels/`) + `questions.pkl` (bảng câu
   hỏi: tài liệu, lĩnh vực, loại bằng chứng, trang đúng) + `page_hashes.npy` + `audit.json`.

**Sau khi xong:** Save Version, rồi gắn output này vào 3 notebook `26_mmdocir_eval_<model>` (Add Input → tab Notebooks).
"""),
        md("## 1. Cấu hình"),
        code("""
REPO = "MMDocIR/MMDocIR_Evaluation_Dataset"
FILES = ["MMDocIR_annotations.jsonl", "MMDocIR_pages.parquet"]
RAW = "/tmp/mmdocir_raw"                    # không nằm trong output
OUT_DIR = "/kaggle/working/mmdocir_beir"
EXPECT = (313, 1658, 20395)                 # số tài liệu / câu / trang của bộ test (paper, Bảng 3 + HF)

import os, sys, time, json, glob, shutil, importlib
T0 = time.time()
os.makedirs(RAW, exist_ok=True)
"""),
        md("## 2. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("mmdocir.py",)),
        code("""
sys.path.insert(0, "/kaggle/working/bl_src")
import vidore_bl as bl, qmv_update as qmvu, mmdocir as mm
for mod in (bl, qmvu, mm):
    importlib.reload(mod)
print(mm.selftest())
"""),
        md("## 3. Tải"),
        code("""
def fetch(name):
    dst = os.path.join(RAW, name)
    if os.path.isfile(dst):
        return dst
    try:
        from huggingface_hub import hf_hub_download
        return hf_hub_download(REPO, name, repo_type="dataset", local_dir=RAW)
    except Exception as e:
        print("hf_hub_download lỗi, thử urllib:", str(e)[:200])
        import urllib.request
        urllib.request.urlretrieve(f"https://huggingface.co/datasets/{REPO}/resolve/main/{name}?download=true", dst + ".part")
        os.replace(dst + ".part", dst)
        return dst

t = time.time()
PATHS = {n: fetch(n) for n in FILES}
for n, p in PATHS.items():
    print(f"{n}: {os.path.getsize(p) / 1e9:.3f} GB | sha256 {bl.sha256_file(p)[:16]}…")
print(f"tải: {time.time() - t:.0f}s")
"""),
        md("## 4. Kiểm + đổi sang định dạng BEIR"),
        code("""
t = time.time()
if os.path.isdir(OUT_DIR):
    shutil.rmtree(OUT_DIR)
AUDIT = mm.convert_to_beir(PATHS["MMDocIR_pages.parquet"], PATHS["MMDocIR_annotations.jsonl"], OUT_DIR)
shutil.copy2(PATHS["MMDocIR_annotations.jsonl"], os.path.join(OUT_DIR, "MMDocIR_annotations.jsonl"))
print(json.dumps(AUDIT, indent=1, ensure_ascii=False))
assert EXPECT is None or (AUDIT["docs"], AUDIT["questions"], AUDIT["pages"]) == EXPECT, "số tài liệu / câu / trang khác paper"
print(f"đổi định dạng: {time.time() - t:.0f}s | các kiểm thứ tự dòng đã qua: {AUDIT['row_checks']}")
"""),
        md("""
## 5. Kiểm trùng với dữ liệu train của kính (nếu gắn output notebook 12)

Chỉ bắt **trùng khớp chính xác**: cùng byte ảnh (sha1) hoặc cùng câu hỏi sau khi chuẩn hoá. Cùng một trang nhưng ảnh được
mã hoá lại thì không bắt được.
"""),
        code("""
import pandas as pd
MANS = bl.find_paths(os.path.join("qmvu_enc", "*", "train", "manifest.json"), max_depth=5, kind="file")
if MANS:
    MAN = qmvu.read_json(MANS[0])
    OV = mm.overlap_check(OUT_DIR, pd.read_pickle(os.path.join(OUT_DIR, "questions.pkl")), MAN)
    OV.update(manifest=MANS[0], fingerprint=MAN.get("fingerprint"), train_pages=len(MAN["pages"]), train_queries=len(MAN["queries"]))
    qmvu.write_json(os.path.join(OUT_DIR, "overlap.json"), OV)
    print(json.dumps({k: (v if k != "docs_affected" else f"{len(v)} tài liệu: {v[:20]}") for k, v in OV.items()}, indent=1, ensure_ascii=False))
else:
    print("Không gắn output notebook 12 -> bỏ qua kiểm trùng (notebook 26 sẽ ghi là chưa kiểm).")
shutil.rmtree(RAW, ignore_errors=True)
print(f"Xong trong {(time.time() - T0) / 60:.1f} phút | output {sum(os.path.getsize(p) for p in glob.glob(OUT_DIR + '/**', recursive=True) if os.path.isfile(p)) / 1e9:.2f} GB")
print("Save Version, rồi gắn output này vào 3 notebook 26_mmdocir_eval_<model>.")
"""),
    ]


def eval_nb(model, short):
    return [
        md(f"""
# Notebook 26 — MMDocIR: chấm M0 và kính QT τ0,07 (+ QMVU cũ τ0,02 để so) — **{LABEL[model]}**

**Giai đoạn 1: chỉ test, không train.** Kính QT τ0,07 dùng nguyên checkpoint của notebook 18 (train trên ColPali train + VDR
tiếng Anh). Checkpoint chính như mọi báo cáo trước: ColQwen → `last.pt`, ColPali / ColSmol → `best.pt`; chấm thêm checkpoint
còn lại để mô tả. **Theo lựa chọn của user (2026-12-12): chỉ chạy QT, không chấm TA.** Nếu gắn output notebook 13, chấm thêm
**QMVU cũ τ0,02** (3 seed, cùng checkpoint chính) làm mốc so.

**Cách chấm = cách của MMDocIR** (đã đọc code `search.py` / `metric_eval.py` của paper):
- mỗi câu hỏi **chỉ tìm trong các trang của tài liệu chứa nó** (TB 65 trang, nhiều nhất 844); mọi trang của tài liệu đều
  được chấm (không cần lấy top-100 như ViDoRe);
- Recall@k = (số trang đúng trong top-k) / (số trang đúng), k = 1, 3, 5; **macro** = TB đều 10 lĩnh vực, **micro** = TB mọi câu;
- thêm Hit@1, nDCG@10 (gain nhị phân), MRR như phần ViDoRe.

M0 = MaxSim của model gốc chấm **cùng đường chấm** với kính (kính T = I), kèm `M0raw` = MaxSim tích vô hướng để đối chiếu.
Số trong paper là ColPali **v1.1** và ColQwen2 v1.0, còn ở đây là ColPali v1.3 / ColQwen2.5 v0.2 / ColSmol-256M, nên chỉ so
gần đúng, không tái lập y hệt. Encode dùng lại `vidore_bl.run_model` (cùng prefix, dtype và cách giữ token như notebook 11);
bước này cũng in thêm điểm M0 khi tìm trên **toàn bộ** 20.395 trang (chỉ để mô tả, không phải cách chấm của MMDocIR).

**Chạy với:** GPU **L4 ×4**, **Internet OFF**. Ước lượng khoảng **{EST[model]} giờ**. Đây **chỉ là ước lượng**: lấy tốc độ encode
đo thật ở notebook 11 nhân với 20.395 trang. Ảnh MMDocIR nhỏ (612×792) nên có thể nhanh hơn.

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core` | wheels{", ColQwen2.5" if model == "colqwen2.5" else ""} |
{"| **`colpali-colsmol`** (BẮT BUỘC, tab Datasets) | trọng số " + LABEL[model] + " |" + chr(10) if model != "colqwen2.5" else ""}| **output notebook 25** | bộ test MMDocIR dạng BEIR |
| **output notebook 18 của {LABEL[model]}** (đúng bản đã dùng cho nb19 / nb22) | checkpoint QT τ0,07 |
| (nên) output notebook 13 của {LABEL[model]} | checkpoint QMVU cũ τ0,02 (3 seed) để so; không gắn thì bỏ qua |

**Kết quả để tải về** (`/kaggle/working/mmdocir_run/{model}/results/`, vài MB): `mmdocir_per_query.pkl` (thước đo từng câu ×
phương pháp), `mmdocir_scores.npz` (điểm thô từng trang), `questions.pkl`, `summary.json`. Embedding trang được lưu ở
`mmdocir_run/{model}/emb/` để dùng lại nếu làm giai đoạn 2.
"""),
        md("## 1. Cấu hình"),
        code(f"""
MODEL = "{model}"
DTYPE = "auto"             # như notebook 11: ColQwen2.5 bf16, ColPali/ColSmol fp16
DEVICES = None             # None = mọi GPU
TIME_BUDGET_HOURS = 11.5
SMOKE = False              # True: chỉ 3 tài liệu đầu, để bắt lỗi — số KHÔNG có ý nghĩa
N_BOOT = 2000

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
T0 = time.time(); DEADLINE = T0 + TIME_BUDGET_HOURS * 3600
WORK = f"/kaggle/working/mmdocir_run{{'_smoke' if SMOKE else ''}}/{{MODEL}}"
os.makedirs(os.path.join(WORK, "results"), exist_ok=True)
print("MODEL =", MODEL, "| WORK =", WORK, "| SMOKE =", SMOKE)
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
"""),
        md("## 4. Tìm input"),
        code("""
DATA = mm.find_data()
assert DATA, "Thiếu output notebook 25 (mmdocir_beir/DONE.json) — gắn nó qua Add Input → Notebooks"
print("dữ liệu MMDocIR:", DATA, "|", json.dumps(qmvu.read_json(os.path.join(DATA, "audit.json"))["row_checks"]))
if SMOKE:
    DATA, nq, lim = mm.make_subset(DATA, 3, os.path.join(WORK, "smoke_data"))
    print(f"SMOKE: {nq} câu, {lim} trang")
Q = pd.read_pickle(os.path.join(DATA, "questions.pkl"))
spec = bl.MODELS[MODEL]
BASE = bl.find_model_dir(spec["base"], ("config.json",))
ADAPTER = bl.find_model_dir(spec["adapter"], ("adapter_config.json", "adapter_model.safetensors"))
print("model:", BASE, "|", ADAPTER)
if not (BASE and ADAPTER):                                     # in input đang gắn để biết thiếu gì
    print("KHÔNG THẤY:", [n for n, d in ((spec["base"], BASE), (spec["adapter"], ADAPTER)) if not d])
    for r in sorted(glob.glob("/kaggle/input/*/*/*")) + sorted(glob.glob("/kaggle/input/*/*")):
        print("  input:", r)
    for r in bl.find_paths("bl_models", max_depth=4):
        print("  có bl_models:", r, "->", sorted(os.listdir(r)))
assert BASE and ADAPTER, ("Thiếu model: " + ("ColQwen2.5 trong qb-offline-core" if MODEL == "colqwen2.5" else
                          f"{spec['label']} — gắn dataset colpali-colsmol (Add Input -> Datasets)"))
RUNS, notes = mm.find_nb18_runs(MODEL)
for n in notes:
    print("CHÚ Ý:", n)
REF_CK = mm.REF_CK[MODEL]
for n in mm.VARIANTS + mm.OLD_QMVU:
    d = RUNS.get(n)
    print(f"  {n}: " + (", ".join(ck for ck in ("best", "last") if os.path.isfile(os.path.join(d, f"{ck}.pt"))) + f" | {d}" if d else "KHÔNG THẤY"))
assert "QT_tau07_s0" in RUNS and os.path.isfile(os.path.join(RUNS["QT_tau07_s0"], f"{REF_CK}.pt")), \\
    f"Thiếu QT_tau07_s0/{REF_CK}.pt — gắn output notebook 18 của {MODEL}"
"""),
        md("""
## 5. Encode trang + câu hỏi trên mọi GPU (dùng lại embedding nếu đã có)

Log in lại khoảng mỗi 20 giây. Bước gộp cuối cũng chấm M0 trên **toàn bộ** 20.395 trang (chỉ để mô tả).
"""),
        code("""
EMB = os.path.join(WORK, "emb", MODEL, mm.CORPUS)
if not os.path.isfile(os.path.join(EMB, "pages.safetensors")) and not SMOKE:
    hits = bl.find_paths(os.path.join("mmdocir_run", MODEL, "emb", MODEL, mm.CORPUS, "pages.safetensors"), max_depth=5, kind="file")
    if hits:
        EMB = os.path.dirname(hits[0])
        print("dùng lại embedding đã có ở input:", EMB)
if not os.path.isfile(os.path.join(EMB, "pages.safetensors")):
    t = time.time()
    done = bl.run_model(MODEL, BASE, ADAPTER, [(mm.CORPUS, DATA)], WORK, DEVICES, DTYPE, deadline=DEADLINE - 20 * 60,
                        save_embeddings=True)
    print(f"encode + gộp: {(time.time() - t) / 60:.1f} phút | xong {done}")
    U = qmvu.read_json(os.path.join(WORK, "results", "units", f"{bl.unit_tag(MODEL, mm.CORPUS)}.json"))
    print(f"[mô tả] M0 tìm trên toàn bộ {U['n_pages']} trang (không phải cách chấm của MMDocIR): nDCG@10 "
          f"{100 * U['ndcg10_by_lang']['english']:.2f}, Recall@100 {100 * U['recall100_by_lang']['english']:.2f} | "
          f"token/trang TB {U['page_tokens_mean']:.0f}, token/câu TB {U['query_tokens_mean']:.0f}")
assert os.path.isfile(os.path.join(EMB, "pages.safetensors")), "Embedding chưa được lưu (hết giờ hoặc thiếu đĩa) — xem log ở trên"
"""),
        md("## 6. Chấm trong từng tài liệu: M0 + QT τ0,07 (best, last) + QMVU cũ τ0,02 (checkpoint chính, nếu có)"),
        code("""
t = time.time()
pembs, pmeta = bl.load_emb(os.path.join(EMB, "pages.safetensors"))
qembs, qmeta = bl.load_emb(os.path.join(EMB, "queries.safetensors"))
assert pmeta["ids"] == [str(i) for i in range(len(pembs))], "thứ tự trang khác chỉ số dòng"
assert qmeta["ids"] == [str(int(i)) for i in Q["qidx"]], "thứ tự câu hỏi khác questions.pkl"
assert int(Q["page_end"].max()) < len(pembs)
PF, QF = qmvu.Flat.from_list(pembs), qmvu.Flat.from_list(qembs, qmvu.last10_types(qembs))
MCFG = qmvu.CFG["model"]
qlen = QF.lengths()
print(f"{len(PF)} trang (token TB {PF.lengths().mean():.0f}, lớn nhất {PF.lengths().max()}) | {len(QF)} câu "
      f"(token TB {qlen.mean():.0f}, lớn nhất {qlen.max()}; giới hạn của kính {MCFG['max_len']})")
assert qlen.max() <= MCFG["max_len"]
DEV = DEVICES[0]
NETS, CKI = {"M0": mm.identity_net(MCFG).to(DEV)}, {}
for n, d in RUNS.items():
    for ck in (("best", "last") if n in mm.VARIANTS else (REF_CK,)):     # QMVU cũ: chỉ checkpoint chính (ColQwen best.pt cũ = khởi tạo)
        p = os.path.join(d, f"{ck}.pt")
        if os.path.isfile(p):
            net, info = mm.load_net(n.split("_")[0], p, MCFG)
            NETS[f"{n}@{ck}"], CKI[f"{n}@{ck}"] = net.to(DEV), dict(info, path=p)
            print(f"  {n}@{ck}: bước {info['step']} | val {json.dumps(info['val'])}")
AMP = getattr(torch, qmvu.CFG["train"]["amp"]) if torch.device(DEV).type == "cuda" else None
SC = mm.doc_scores(NETS, QF, PF, Q, DEV, AMP)
del NETS; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
PQ = mm.per_query_table(MODEL, SC, Q)
OLDQ = [f"{n}@{REF_CK}" for n in mm.OLD_QMVU if f"{n}@{REF_CK}" in SC]
if len(OLDQ) == 3:                                              # QMVU cũ TB 3 seed = TB thước đo theo câu (như nb15)
    MC = [c for c in PQ.columns if c not in ("model", "method", "qidx")]
    m_ = (sum(PQ[PQ.method == x].set_index("qidx")[MC] for x in OLDQ) / 3).reset_index()
    m_.insert(0, "method", f"QMVU_TB3@{REF_CK}"); m_.insert(0, "model", MODEL)
    PQ = pd.concat([PQ, m_[PQ.columns]], ignore_index=True)
print("QMVU cũ τ0,02:", OLDQ or "không gắn output notebook 13 -> bỏ qua")
RD = os.path.join(WORK, "results")
mm.save_scores(os.path.join(RD, "mmdocir_scores.npz"), SC)
PQ.to_pickle(os.path.join(RD, "mmdocir_per_query.pkl"))
Q.to_pickle(os.path.join(RD, "questions.pkl"))
print(f"chấm {len(SC)} phương pháp × {len(Q)} câu: {time.time() - t:.0f}s")
"""),
        md("""
## 7. Kiểm tra: M0 (cùng đường chấm với kính) so với MaxSim tích vô hướng

Hai cách chỉ khác ở chỗ M0 chuẩn hoá lại vector trang sau phép T (= I); vector của model đã gần chuẩn hoá nên thứ hạng phải
gần như trùng.
"""),
        code("""
a, b = PQ[PQ.method == "M0"].set_index("qidx"), PQ[PQ.method == "M0raw"].set_index("qidx")
same_top1 = float(np.mean([np.argmax(x) == np.argmax(y) for x, y in zip(SC["M0"], SC["M0raw"])]))
gap = {k: 100 * float((a[k] - b[k]).abs().mean()) for k in ("R1", "nd10")}
print(f"cùng trang hạng 1: {100 * same_top1:.2f}% câu | |ΔR@1| TB {gap['R1']:.3f}, |ΔnDCG@10| TB {gap['nd10']:.3f} điểm")
assert same_top1 >= 0.98, "M0 và MaxSim lệch nhiều — dừng, đừng diễn giải"
"""),
        md("""
## 8. Bảng kiểu Bảng 5 của paper (Recall@k, thang 0–100)

Dòng `(paper)` chép từ paper, **model khác phiên bản**, chỉ để tham khảo.
"""),
        code("""
REF = lambda n: f"{n}@{REF_CK}"
METHODS = ["M0", "M0raw"] + [m for m in [REF("QT_tau07_s0"), REF("QMVU_TB3")] + OLDQ if m in set(PQ.method)]
PT = mm.paper_table(PQ, Q, METHODS)
display(PT.round(1))
"""),
        md("""
## 9. Δ so với M0 (thang 0–100): micro (TB mọi câu) có CI95 bootstrap theo cụm tài liệu, thắng / thua / hoà; macro (TB đều 10
lĩnh vực) không có CI
"""),
        code("""
OTHER = "best" if REF_CK == "last" else "last"
PAIRS = [("QT τ0,07 − M0", REF("QT_tau07_s0"), "M0"), (f"QT τ0,07 ({OTHER}) − M0", f"QT_tau07_s0@{OTHER}", "M0"),
         ("QMVU cũ τ0,02 TB3 − M0", REF("QMVU_TB3"), "M0"), ("QT τ0,07 − QMVU cũ τ0,02 TB3", REF("QT_tau07_s0"), REF("QMVU_TB3"))]
DT = mm.delta_table(PQ, Q, PAIRS, n_boot=N_BOOT)
for lab in DT["so sánh"].unique():
    print("\\n=== " + lab + " ===")
    display(DT[DT["so sánh"] == lab].drop(columns=["so sánh", "_lo", "_hi", "_W", "_L"]).round(2))
"""),
        md("""
## 10. QT τ0,07 − M0 theo loại bằng chứng và theo lĩnh vực (mô tả)

Loại bằng chứng lấy từ trường `type` của câu hỏi; cách gộp nhóm là của mình: **Bảng** (Table / multimodal-t), **Biểu đồ /
hình** (Chart / Figure / multimodal-f), **Chữ**, **Thông tin tài liệu** (meta-data). Một câu có cả bảng và hình được xếp vào
"Bảng".
"""),
        code("""
rows = []
for col in ("ev_group", "domain"):
    for v, g in Q.groupby(col):
        sel = Q["qidx"].isin(g["qidx"]).values
        d = mm.delta_table(PQ, Q, [("QT τ0,07 − M0", REF("QT_tau07_s0"), "M0")], ("R1", "hit1", "nd10"), N_BOOT, sel=sel)
        for r in d.itertuples():
            rows.append({"theo": col, "nhóm": v, "số câu": r[3], "thước đo": r[2], "M0": r[4], "QT": r[5], "Δ": r[6],
                         "CI95": r[7], "thắng/thua/hoà": r[9]})
BYG = pd.DataFrame(rows)
for (col, k), g in BYG.groupby(["theo", "thước đo"], sort=False):
    print(f"\\n--- {col} | {k} ---"); display(g.drop(columns=["theo", "thước đo"]).round(2))
"""),
        md("## 11. Trùng với dữ liệu train của kính (từ notebook 25)"),
        code("""
OVP = os.path.join(DATA, "overlap.json")
OV = qmvu.read_json(OVP) if os.path.isfile(OVP) else None
if OV is None:
    print("Notebook 25 chưa kiểm trùng (không gắn output notebook 12 khi chạy) -> CHƯA KIỂM.")
else:
    print(f"trang trùng ảnh: {OV['pages_same_image']} | câu trùng chữ: {OV['questions_same_text']} | tài liệu dính: {len(OV['docs_affected'])}")
    if OV["docs_affected"]:
        keep = ~Q["doc_idx"].isin(OV["docs_affected"]).values
        d = mm.delta_table(PQ, Q, PAIRS[:1], ("R1", "hit1", "nd10"), N_BOOT, sel=keep)
        print("QT τ0,07 − M0 sau khi bỏ các tài liệu trùng:"); display(d.drop(columns=["_lo", "_hi", "_W", "_L"]).round(2))
"""),
        md("## 12. Lưu tóm tắt"),
        code("""
S = dict(model=MODEL, mmdocir_version=mm.VERSION, ref_ck=REF_CK, n_questions=len(Q), n_pages=len(PF), smoke=SMOKE,
         m0_vs_raw=dict(same_top1=same_top1, **gap), checkpoints=CKI, overlap=OV,
         paper_table=PT.reset_index().to_dict(orient="records"),
         deltas=DT.drop(columns=["_lo", "_hi"]).to_dict(orient="records"), hours=(time.time() - T0) / 3600)
qmvu.write_json(os.path.join(RD, "summary.json"), S)
print(f"Tổng thời gian {(time.time() - T0) / 3600:.2f} giờ | đĩa trống {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
print("Tải về thư mục", RD, "(mmdocir_per_query.pkl, questions.pkl, mmdocir_scores.npz, summary.json).")
"""),
    ]


# ============================================================================ giai đoạn 2
EST2 = {"colqwen2.5": "3–4,5", "colpali": "2–3", "colsmol": "3,5–5"}


def select_nb():
    return [
        md("""
# Notebook 27 — MMDocIR giai đoạn 2: chọn dữ liệu train từ bộ train MMDocIR

**Bộ train MMDocIR trên HF** (`MMDocIR/MMDocIR_Train_Dataset`, đã kiểm 2026-12-12): 7 nguồn (ArxivQA, DUDE, MP-DocVQA, SciQAG,
SlideVQA, TAT-DQA, Wiki-ss), tổng 65.319 câu; mỗi câu có 1 trang đúng + 1 trang negative (6 nguồn: negative cùng tài liệu,
Wiki-ss: tài liệu khác). Ảnh là PNG độ phân giải cao (vd. 1551×2000), 7 file parquet tổng 48,9 GB. Paper ghi 73.843 câu và
có CUAD; HF không có CUAD mà có Wiki-ss → **lệch giữa paper và dữ liệu**.

**Chạy với:** CPU, **Internet ON**. Ước lượng 1–2,5 giờ (**chỉ là ước lượng**, phụ thuộc tốc độ tải 49 GB từ HF và tốc độ giải
mã PNG; chưa đo trên Kaggle).

**Gắn input:**

| Input | Dùng để |
|---|---|
| **output notebook 25** | bộ test MMDocIR (ảnh + câu hỏi) để loại trùng |
| `qb-offline-core`, `qb-offline-eval` | 8 corpus ViDoRe v3 (ảnh + câu hỏi 6 ngôn ngữ) để loại trùng |

**Làm gì:**
1. Chọn câu (chỉ dựa trên nhãn, cố định theo seed 0):
   - bỏ câu trùng chữ (sau chuẩn hoá) với câu hỏi test của MMDocIR hoặc ViDoRe v3 (6 ngôn ngữ);
   - bỏ câu cùng chữ nhưng khác trang đúng (`qmv_update.build_manifest` cũng bỏ các câu này) và câu lặp;
   - **chia đều 30.000 câu cho 7 nguồn** (nguồn nào ít hơn phần chia thì lấy hết, phần dư chia lại); lấy thêm 5% + 50 câu dự
     phòng mỗi nguồn để bù câu bị loại ở bước 2.
2. Đọc lần lượt 7 file parquet (tải về đĩa tạm nếu đủ chỗ rồi xoá, không thì đọc thẳng từ HF). Với **mọi** trang: ảnh xám thu
   nhỏ 32×32 để kiểm gần trùng. **Chặn cả tài liệu train** nếu có ít nhất một trang gần trùng (cos ≥ 0,99, bỏ qua trang gần như
   trắng) hoặc trùng byte với một trang test (MMDocIR hoặc ViDoRe v3).
   - Vì sao không so byte như notebook 12: ảnh train là PNG lớn, ảnh test MMDocIR là JPEG 612×792, cùng một trang cũng khác
     byte. Đã hiệu chỉnh trên bộ test MMDocIR (máy của mình): cùng một trang sau khi phóng to lên 2000 px PNG hoặc nén JPEG q60
     vẫn có cos ≥ 0,996; chỉ 0,93% trang test có trang cos ≥ 0,99 ở tài liệu khác.
   - Giới hạn: chỉ bắt trang gần trùng về hình; cùng tài liệu nhưng khác trang thì không bắt được.
3. Trang cần dùng được **thu nhỏ cạnh dài về 1024 px** (không phóng to) và lưu JPEG chất lượng 90, để vừa ổ 20 GB.
   1024 px vẫn lớn hơn ảnh test (792 px) và lớn hơn độ phân giải ColQwen2.5 / ColPali thực dùng; ColSmol luôn đổi cạnh dài về
   2048 px trước khi cắt mảnh (giống khi chấm ảnh test 792 px). Đây là **một chỗ khác** so với dữ liệu gốc, cần nêu khi viết.
4. Câu cuối cùng: theo thứ tự đã định, bỏ câu có trang đúng thuộc tài liệu bị chặn, lấy đủ phần chia của mỗi nguồn; negative
   thuộc tài liệu bị chặn thì bỏ negative, giữ câu.

**Output** (`/kaggle/working/mmdocir_train/`, ước lượng 10–15 GB): `pages/pages-<nguồn>-<k>.parquet`, `queries.parquet`,
`audit.json`, `DONE.json`.

**Sau khi xong:** Save Version, rồi gắn output này vào 3 notebook `28_mmdocir_train_<model>`.
"""),
        md("## 1. Cấu hình"),
        code("""
import os, sys, time, json, glob, shutil, importlib
OUT_DIR = "/kaggle/working/mmdocir_train"
TMP = "/kaggle/temp/mmdocir_train_raw" if os.path.isdir("/kaggle/temp") else "/tmp/mmdocir_train_raw"
OUT_LIMIT_GB = 18.0          # dừng nếu output vượt mức này (ổ /kaggle/working 20 GB)
T0 = time.time()
os.makedirs(TMP, exist_ok=True); os.makedirs(OUT_DIR, exist_ok=True)
THREADS = max(2, os.cpu_count() or 4)
print("CPU:", os.cpu_count(), "| tạm:", TMP, "| trống ở tạm %.1f GB, ở working %.1f GB" %
      (shutil.disk_usage(TMP).free / 1e9, shutil.disk_usage("/kaggle/working").free / 1e9))
"""),
        md("## 2. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("mmdocir.py", "mmdocir_train.py")),
        code("""
sys.path.insert(0, "/kaggle/working/bl_src")
import numpy as np, pandas as pd
import vidore_bl as bl, qmv_update as qmvu, mmdocir as mm, mmdocir_train as mt
for mod in (bl, qmvu, mm, mt):
    importlib.reload(mod)
print(mt.selftest())
CFG = dict(mt.CFG)
print(json.dumps(CFG))
"""),
        md("## 3. Tham chiếu để loại trùng: bộ test MMDocIR (output notebook 25) + 8 corpus ViDoRe v3"),
        code("""
MMD = mm.find_data()
assert MMD, "Thiếu output notebook 25 (mmdocir_beir/DONE.json)"
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
if not all(V3.values()):
    bl.diagnose_v3()
assert all(V3.values()), "Thiếu ViDoRe v3: gắn qb-offline-core + qb-offline-eval"
t = time.time()
REF_V, REF_H, REF_Q, REF_ST = mt.reference([MMD] + list(V3.values()), CFG["thumb_n"], THREADS)
print(f"tham chiếu: {len(REF_V)} trang, {len(REF_Q)} câu | {time.time() - t:.0f}s")
"""),
        md("## 4. Nhãn train + chọn câu (chưa cần ảnh)"),
        code("""
from huggingface_hub import hf_hub_download, HfApi
ANN = {s: mt.load_ann(hf_hub_download(mt.REPO, f"annotations_top1_negative/{s}_train.jsonl", repo_type="dataset", local_dir=TMP), s)
       for s in mt.SOURCES}
SIZES = {os.path.basename(f.path): getattr(f, "size", None)
         for f in HfApi().list_repo_tree(mt.REPO, repo_type="dataset", path_in_repo="parquet")}
print({s: len(v) for s, v in ANN.items()}, "| tổng", sum(map(len, ANN.values())))
print({k: round(v / 1e9, 2) for k, v in SIZES.items() if v})
QUOTA, CAND, NEEDED, SEL_ST = mt.candidates(ANN, CFG, REF_Q)
print(json.dumps(SEL_ST, indent=1, ensure_ascii=False))
"""),
        md("""
## 5. Đọc 7 file ảnh: thumbnail mọi trang, chặn tài liệu gần trùng, thu nhỏ + ghi trang cần dùng

Chạy lại cell này trong cùng phiên thì nguồn nào đã xong sẽ được bỏ qua.
"""),
        code("""
def out_gb():
    return sum(os.path.getsize(p) for p in glob.glob(OUT_DIR + "/**", recursive=True) if os.path.isfile(p)) / 1e9

STATE = os.path.join(OUT_DIR, "state")
os.makedirs(STATE, exist_ok=True)
for s in mt.SOURCES:
    sp = os.path.join(STATE, f"{s}.json")
    if os.path.isfile(sp):
        print(s, ": đã xong, bỏ qua"); continue
    fn = f"{s}_filter.parquet"
    need_s = {k for k in NEEDED if k.startswith(s + "|")}
    t = time.time()
    size = SIZES.get(fn) or 0
    local = shutil.disk_usage(TMP).free > size + 3e9
    if local:
        src = hf_hub_download(mt.REPO, f"parquet/{fn}", repo_type="dataset", local_dir=TMP)
        print(f"{s}: tải {size / 1e9:.2f} GB về đĩa tạm trong {time.time() - t:.0f}s")
    else:
        from huggingface_hub import HfFileSystem
        src = HfFileSystem().open(f"datasets/{mt.REPO}/parquet/{fn}", "rb", block_size=8 << 20)
        print(f"{s}: đĩa tạm không đủ -> đọc thẳng từ HF")
    t1 = time.time()
    res = mt.stream_source(s, src, need_s, os.path.join(OUT_DIR, "pages"), CFG, threads=THREADS, log=lambda m: print(m, flush=True))
    blocked, bst = mt.block_docs(res, REF_V, REF_H, CFG)
    have = sorted(k for k in need_s if k in set(res["keys"]))
    st = dict(source=s, rows=res["n_rows"], written=res["n_written"], needed=len(need_s), have=len(have), files=res["files"],
              blocked_docs=sorted(blocked), block=bst, sec_read=time.time() - t1, sec_total=time.time() - t, local=local)
    qmvu.write_json(sp, st)
    if local:
        os.remove(src)
    del res
    print(f"{s}: {st['rows']} trang đọc, {st['written']} trang ghi, {len(blocked)} tài liệu bị chặn "
          f"({bst['pages_near_dup']} trang gần trùng / trùng byte) | {st['sec_total'] / 60:.1f} phút | output {out_gb():.2f} GB")
    print("   cos lớn nhất với trang test (phân vị):", {k: round(v, 3) for k, v in bst["maxcos_pct"].items()}, "| số trang ≥ ngưỡng:", bst["n_ge"])
    assert out_gb() < OUT_LIMIT_GB, "output vượt mức cho phép — dừng (giảm long_edge / jpeg_q trong mt.CFG rồi chạy lại)"
"""),
        md("## 6. Chốt câu cuối cùng + kiểm"),
        code("""
SST = {s: qmvu.read_json(os.path.join(STATE, f"{s}.json")) for s in mt.SOURCES}
BLOCKED = set().union(*[set(v["blocked_docs"]) for v in SST.values()])
HAVE = set()
import pyarrow.parquet as pq
for f in sorted(glob.glob(os.path.join(OUT_DIR, "pages", "*.parquet"))):
    HAVE |= set(pq.read_table(f, columns=["key"]).column("key").to_pylist())
FINAL, FST = mt.finalize(CAND, QUOTA, BLOCKED, HAVE)
mt.write_queries(FINAL, OUT_DIR)
rows, files = mt.scan_subset(OUT_DIR)                       # đúng định dạng notebook 28 sẽ đọc
TAB = pd.DataFrame({s: dict(FST[s], rows=SST[s]["rows"], docs=SST[s]["block"]["docs"], docs_blocked=SST[s]["block"]["docs_blocked"],
                            pages_near_dup=SST[s]["block"]["pages_near_dup"], minutes=round(SST[s]["sec_total"] / 60, 1))
                    for s in mt.SOURCES}).T
display(TAB)
AUDIT = dict(version=mt.VERSION, cfg=CFG, selection=SEL_ST, final=FST, n_final=len(FINAL),
             n_pages_used=len({k for r in FINAL for k in (r["pos"], r["neg"]) if k}), blocked_docs=len(BLOCKED),
             reference=REF_ST, sources=SST, out_gb=out_gb(), hours=(time.time() - T0) / 3600)
qmvu.write_json(os.path.join(OUT_DIR, "audit.json"), AUDIT)
qmvu.write_json(os.path.join(OUT_DIR, "DONE.json"), dict(n_final=len(FINAL), version=mt.VERSION))
print(f"{len(FINAL)} câu, {AUDIT['n_pages_used']} trang dùng | {len(BLOCKED)} tài liệu bị chặn | output {out_gb():.2f} GB | "
      f"{(time.time() - T0) / 3600:.2f} giờ")
shutil.rmtree(TMP, ignore_errors=True)
print("Save Version, rồi gắn output này vào 3 notebook 28_mmdocir_train_<model>.")
"""),
    ]


def train_nb(model, short):
    return [
        md(f"""
# Notebook 28 — MMDocIR giai đoạn 2: train kính trên bộ train MMDocIR, chấm MMDocIR + ViDoRe v3 — **{LABEL[model]}**

**Lựa chọn của user (2026-12-12):** chỉ dùng dữ liệu train MMDocIR (output notebook 27: tối đa 30.000 câu chia đều 7 nguồn,
tối đa 36.000 trang); **chỉ chạy QT, không có TA**; **4 GPU = 4 lần train QT, đều τ = 0,07, khác seed**:

| GPU | Lần chạy | Kính |
|---|---|---|
| 0 | `MMD_QT_tau07_s0` | QT (chỉ T riêng từng câu, q′ = q), seed 0 |
| 1 | `MMD_QT_tau07_s1` | QT, seed 1 |
| 2 | `MMD_QT_tau07_s2` | QT, seed 2 |
| 3 | `MMD_QT_tau07_s3` | QT, seed 3 |

Mọi thứ khác **như notebook 18** (cùng code `qmv_update`): batch 32, 5000 bước, AdamW 1e-5 → 2e-7, 7 hard negative (≤ 3 trang
cùng tài liệu do M0 chọn + negative có sẵn của MMDocIR + M0 hạng 4..100), 2 semi-positive, val 5% chia theo tài liệu,
`best.pt` = checkpoint đã train có val cao nhất (val trên phần val của chính bộ train MMDocIR).

**Chấm:**
- **MMDocIR test** (1.658 câu, trong từng tài liệu như paper), dùng lại embedding của notebook 26;
- **ViDoRe v3** (8 corpus, 6 ngôn ngữ; xếp lại top-100 của M0n như notebook 13/18), để xem kính train trên MMDocIR có chuyển
  sang ViDoRe không.

**Tiêu chí ĐẶT TRƯỚC (đề xuất của Claude, ghi trước khi chạy; user có thể đổi trước khi chạy, không đổi sau khi xem số).**
Checkpoint chính: `best.pt` cho mọi model (lần train mới). "QT TB 4 seed" = trung bình theo câu của 4 seed.
- **MMDocIR (câu hỏi chính của giai đoạn 2):** QT TB 4 seed − M0, nDCG@10 TB mọi câu: **ĐẠT** khi Δ ≥ +0,5 điểm và cận dưới
  CI95 (theo cụm tài liệu) > 0; **HẠI** khi cận trên CI < 0. Kèm Recall@1/3/5 macro như paper (chỉ mô tả).
- **ViDoRe v3:** Bảng 1, QT TB 4 seed − M0: Δ ≥ +0,5, cận dưới CI theo cụm câu hỏi > 0, thắng ≥ 4/8 corpus.
- Ổn định: ghi số seed có Δ > 0 (mô tả). Kết luận chung cần ≥ 2/3 model.
- So thêm (mô tả): với QT cũ của notebook 18 và QMVU cũ τ0,02 (TB 3 seed). Không có TA nên "ĐẠT" chỉ nói kính hơn M0, không
  tách được phần "riêng từng câu" với một kính chung.

**Chỗ lệch so với QuARI (nêu rõ):** QT bỏ q′; multi-vector (MaxSim); hạng 128; T = I lúc đầu; token U/V không khởi tạo 0;
batch 32 (paper 320); σ = 0,1; L = 4 (giả định); dữ liệu nhỏ hơn paper. **Lệch so với dữ liệu MMDocIR gốc:** ảnh train thu nhỏ
về cạnh dài 1024 px (notebook 27); chỉ 30k/65k câu.

**Chạy với:** GPU **L4 ×4**, **Internet OFF**. Ước lượng **{EST2[model]} giờ** (**chỉ là ước lượng**: encode khoảng 36.000 trang
theo tốc độ đo ở notebook 11, cộng đào negative và train như notebook 18 đo thật 1,44–2,03 giờ). Hết giờ giữa chừng: Save
Version, gắn output này làm input rồi chạy lại (phần encode / train đã xong được dùng lại).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core`, `qb-offline-eval` | wheels{", ColQwen2.5" if model == "colqwen2.5" else ""}, qrels + câu hỏi ViDoRe v3 |
{"| `colpali-colsmol` | trọng số " + LABEL[model] + " |" + chr(10) if model != "colqwen2.5" else ""}| **output notebook 27** | dữ liệu train MMDocIR đã chọn |
| **output notebook 25** | câu hỏi test MMDocIR |
| **output notebook 26 của {LABEL[model]}** | embedding bộ test MMDocIR + điểm QT cũ / QMVU cũ τ0,02 (để so) |
| output notebook 11 | embedding ViDoRe v3 + top-100 của M0n |
| (nên) output notebook 15 bản 2 | cụm câu hỏi ViDoRe (CI theo cụm) + nDCG QMVU cũ τ0,02; thiếu thì CI theo câu (quá hẹp) |
| (nên) output notebook 18 của {LABEL[model]} | điểm ViDoRe của QT cũ để so |

**KHÔNG gắn** output notebook 12 / 13 (dữ liệu train cũ): notebook sẽ dừng nếu thấy.
"""),
        md("## 1. Cấu hình"),
        code(f"""
MODEL = "{model}"
DTYPE = "auto"             # như notebook 11: ColQwen2.5 bf16, ColPali/ColSmol fp16
DEVICES = None             # None = mọi GPU
TIME_BUDGET_HOURS = 11.5
SMOKE = False              # True: ít dữ liệu, 20 bước — chỉ để bắt lỗi, số KHÔNG có ý nghĩa
EVAL_LAST = True
N_BOOT = 2000
T07 = dict(train=dict(tau=0.07))
RUNS = [["QT", s, T07, f"MMD_QT_tau07_s{{s}}"] for s in range(4)]          # chỉ QT (user, 2026-12-12)
QT_RUNS = [r[3] for r in RUNS]
TB = f"MMD_QT_tau07_TB{{len(QT_RUNS)}}"
L_ = f"QT-MMD TB{{len(QT_RUNS)}}"
CK = "best"                # checkpoint chính (đặt trước)

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
T0 = time.time(); DEADLINE = T0 + TIME_BUDGET_HOURS * 3600
SUF = "_smoke" if SMOKE else ""
ENC = f"/kaggle/working/qmvu_enc{{SUF}}/{{MODEL}}"
WORK = f"/kaggle/working/qmvu_runs{{SUF}}/{{MODEL}}"
RD = os.path.join(WORK, "results_mmd")
for d in (ENC, WORK, RD):
    os.makedirs(d, exist_ok=True)
print("MODEL =", MODEL, "| ENC =", ENC, "| WORK =", WORK, "| SMOKE =", SMOKE)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("mmdocir.py", "mmdocir_train.py", "qmvu_analysis.py", "qmvu_why.py", "qmvu_probe.py")),
        code(SETUP + """
import numpy as np, pandas as pd
import mmdocir as mm, mmdocir_train as mt, qmvu_analysis as qa, qmvu_why as qw, qmvu_probe as qp
for mod in (mm, mt, qa, qw, qp):
    importlib.reload(mod)
print(mm.selftest()); print(mt.selftest()); print(qp.selftest())
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
"""),
        md("## 4. Tìm input + dựng manifest dữ liệu train (cùng hàm `build_manifest` của notebook 12)"),
        code("""
CFG = copy.deepcopy(qmvu.CFG)
CFG["data"].update(ct_max_queries=0, vdr_max_queries=30000)          # chỉ MMDocIR (nhãn kỹ thuật "vdr"); max_pages 36000 như cũ
EVAL_CORPORA = list(bl.CORPORA)
if SMOKE:
    CFG["data"].update(vdr_max_queries=120, max_pages=400, query_chunk=32)
    CFG["train"].update(steps=20, eval_every=10, val_q=32, log_every=5)
    EVAL_CORPORA = ["hr"]
CFG["runs"] = RUNS
NAMES = [qmvu.run_spec(r)["name"] for r in RUNS]
SUB = mt.find_subset()
assert SUB, "Thiếu output notebook 27 (mmdocir_train/DONE.json)"
AUD27 = qmvu.read_json(os.path.join(SUB, "audit.json"))
print("dữ liệu train MMDocIR:", SUB, "|", AUD27["n_final"], "câu,", AUD27["n_pages_used"], "trang,", AUD27["blocked_docs"], "tài liệu bị chặn")
MMD = mm.find_data()
assert MMD, "Thiếu output notebook 25 (mmdocir_beir)"
QM = pd.read_pickle(os.path.join(MMD, "questions.pkl"))
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
assert all(V3.values()), "Thiếu ViDoRe v3: gắn qb-offline-core + qb-offline-eval"
REF_Q = set().union(*[{qmvu.norm_query(q["text"]) for q in bl.load_queries(d)} for d in V3.values()])
REF_Q |= {qmvu.norm_query(x) for x in QM["question"]}
rows, FILES = mt.scan_subset(SUB)
MAN = qmvu.build_manifest(rows, FILES, set(), REF_Q, CFG)      # ảnh đã được kiểm gần trùng ở notebook 27
MAN["source_files"] = FILES
del rows
print(json.dumps(MAN["audit"], indent=1, ensure_ascii=False))
print("FINGERPRINT dữ liệu:", MAN["fingerprint"], "  <- 3 notebook 28 (3 model) phải in CÙNG giá trị này")
for p in bl.find_paths(os.path.join("qmvu_enc", MODEL, "train", "manifest.json"), max_depth=5, kind="file"):
    if qmvu.read_json(p).get("fingerprint") != MAN["fingerprint"]:
        raise RuntimeError(f"Đang gắn output encode của dữ liệu KHÁC ({p}) — gỡ output notebook 12/13 ra rồi chạy lại")
spec = bl.MODELS[MODEL]
BASE = bl.find_model_dir(spec["base"], ("config.json",))
ADAPTER = bl.find_model_dir(spec["adapter"], ("adapter_config.json", "adapter_model.safetensors"))
if not (BASE and ADAPTER):                                     # in input đang gắn để biết thiếu gì
    print("KHÔNG THẤY:", [n for n, d in ((spec["base"], BASE), (spec["adapter"], ADAPTER)) if not d])
    for r in sorted(glob.glob("/kaggle/input/*/*/*")) + sorted(glob.glob("/kaggle/input/*/*")):
        print("  input:", r)
    for r in bl.find_paths("bl_models", max_depth=4):
        print("  có bl_models:", r, "->", sorted(os.listdir(r)))
assert BASE and ADAPTER, ("Thiếu model: " + ("ColQwen2.5 trong qb-offline-core" if MODEL == "colqwen2.5" else
                          f"{spec['label']} — gắn dataset colpali-colsmol (Add Input -> Datasets)"))
EMB26 = bl.find_paths(os.path.join("mmdocir_run", MODEL, "emb", MODEL, mm.CORPUS, "pages.safetensors"), max_depth=5, kind="file")
assert EMB26, f"Thiếu embedding MMDocIR của notebook 26 ({MODEL}) — gắn output notebook 26 của model này"
EMB26 = os.path.dirname(EMB26[0])
PQ26 = (bl.find_paths(os.path.join("mmdocir_run", MODEL, "results", "mmdocir_per_query.pkl"), max_depth=5, kind="file") or [None])[0]
print("embedding MMDocIR:", EMB26, "| kết quả notebook 26:", PQ26)
"""),
        md("## 5. Encode trang + câu hỏi train trên mọi GPU (dùng lại nếu đã có)"),
        code("""
t = time.time()
OK = qmvu.run_encode(MODEL, BASE, ADAPTER, MAN, FILES, ENC, DEVICES, DTYPE, deadline=DEADLINE - 6 * 3600)
print(f"encode: {(time.time() - t) / 60:.1f} phút | xong = {OK}")
assert OK, "Encode chưa xong — Save Version, gắn output này làm input rồi chạy lại"
TRAIN_DIR = os.path.dirname(qmvu.find_shard(ENC, os.path.join("train", "DONE.json")))
DONE = qmvu.read_json(os.path.join(TRAIN_DIR, "DONE.json"))
assert DONE["fingerprint"] == MAN["fingerprint"]
if not os.path.isfile(os.path.join(TRAIN_DIR, "manifest.json")):
    qmvu.write_json(os.path.join(TRAIN_DIR, "manifest.json"), MAN)
print(json.dumps(DONE), "| đĩa trống %.1f GB" % (shutil.disk_usage("/kaggle/working").free / 1e9))
"""),
        md("## 6. Tài nguyên train (cơ sở PCA, đào negative trên mọi GPU, trang anh em, semi-positive)"),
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
    print("dùng lại resources.json + pca.pt của phiên trước")
else:
    t = time.time()
    P, cum = qmvu.pca_basis(qmvu.Flat.load(os.path.join(TRAIN_DIR, "pages")))
    torch.save(dict(P=P, cum=cum), os.path.join(WORK, "pca.pt"))
    RES = qmvu.build_resources(TRAIN_DIR, MAN, WORK, DEVICES, CFG)
    qmvu.write_json(os.path.join(WORK, "resources_meta.json"), dict(key=KEY))
    print(f"tài nguyên: {(time.time() - t) / 60:.1f} phút")
print(json.dumps(qmvu.read_json(os.path.join(WORK, "resources.json"))["stats"], indent=1, ensure_ascii=False))
EVAL = qmvu.prepare_eval(MODEL, EVAL_CORPORA, V3, ("/kaggle/input",), WORK, R=CFG["eval"]["R"])
"""),
        md("""
## 7. Train 4 lần QT song song (mỗi GPU một seed) + chấm ViDoRe v3 bằng `best.pt` (+ `last.pt`)

Log in lại khoảng mỗi 30 giây; file đầy đủ ở `WORK/logs/train_<tên>.log`. Cột `val_vdr` trong log = val của dữ liệu MMDocIR
(nhãn kỹ thuật), `val_ct` trống.
"""),
        code("""
t = time.time()
codes = qmvu.run_training(TRAIN_DIR, WORK, DEVICES, CFG, EVAL, deadline=DEADLINE - 40 * 60)
print(f"train + chấm best: {(time.time() - t) / 60:.1f} phút | exit code {codes}")
if EVAL_LAST:
    JOBS = [dict(run=r["name"], kind=r["kind"], name="last", path=os.path.join(WORK, "runs", r["name"], "last.pt"))
            for r in map(qmvu.run_spec, RUNS) if os.path.isfile(os.path.join(WORK, "runs", r["name"], "last.pt"))]
    if JOBS:
        t = time.time()
        print("chấm last.pt: exit code", qmvu.run_eval_checkpoints(WORK, DEVICES, CFG, EVAL, JOBS), f"| {(time.time() - t) / 60:.1f} phút")
assert all(c == 0 for c in codes), "CÓ TIẾN TRÌNH LỖI — xem log ở trên. Chạy lại (gắn output này) để làm tiếp phần còn thiếu."
for n in NAMES:
    b = qmvu.read_json(os.path.join(WORK, "runs", n, "final.json"))["evals"]["best"]
    print(f"  {n}: best.pt = bước {b['step']} | val {json.dumps(b['val'])}")
"""),
        md("""
## 8. MMDocIR test: chấm trong từng tài liệu (M0 + 4 seed QT × best / last), so với QT cũ / QMVU cũ của notebook 26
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
            net, info = mm.load_net(qmvu.run_spec([r for r in RUNS if r[3] == n][0])["kind"], p, CFG["model"])
            NETS[f"{n}@{ck}"], CKI[f"{n}@{ck}"] = net.to(DEV), dict(info, path=p)
SC = mm.doc_scores(NETS, QF, PF, QM, DEV, AMP, raw=False)
del NETS; gc.collect(); torch.cuda.empty_cache() if torch.cuda.is_available() else None
PQ = mm.per_query_table(MODEL, SC, QM)
for ck in ("best", "last"):                                    # TB các seed QT = trung bình thước đo theo câu
    MC = [c for c in PQ.columns if c not in ("model", "method", "qidx")]
    parts = [PQ[PQ.method == f"{n}@{ck}"].set_index("qidx")[MC] for n in QT_RUNS]
    if all(len(p) for p in parts):
        m = (sum(parts) / len(parts)).reset_index()
        m.insert(0, "method", f"{TB}@{ck}"); m.insert(0, "model", MODEL)
        PQ = pd.concat([PQ, m[PQ.columns]], ignore_index=True)
OLD_CK = mm.REF_CK[MODEL]
if PQ26:
    P26 = pd.read_pickle(PQ26)
    a = P26[P26.method == "M0"].set_index("qidx")[mm.METRICS]; b = PQ[PQ.method == "M0"].set_index("qidx")[mm.METRICS]
    gap = float((a - b.loc[a.index]).abs().max().max())
    print(f"M0 notebook này so với notebook 26: lệch lớn nhất {gap:.2e}")
    assert gap < 1e-6, "M0 không khớp notebook 26 — dừng, đừng diễn giải"
    keep = [f"QT_tau07_s0@{ck}" for ck in ("best", "last")] + [f"QMVU_TB3@{OLD_CK}"]
    old = P26[P26.method.isin(keep)].copy(); old["method"] = "OLD_" + old["method"]
    PQ = pd.concat([PQ, old[PQ.columns]], ignore_index=True)
mm.save_scores(os.path.join(RD, "mmdocir_scores_mmd.npz"), SC)
PQ.to_pickle(os.path.join(RD, "mmdocir_per_query_mmd.pkl"))
QM.to_pickle(os.path.join(RD, "questions.pkl"))
print(f"chấm MMDocIR: {time.time() - t:.0f}s | phương pháp: {sorted(PQ.method.unique())}")
"""),
        md("""
### 8a. Bảng kiểu Bảng 5 của paper (Recall@k macro / micro, thang 0–100)
"""),
        code("""
C = lambda n, ck=CK: f"{n}@{ck}"
METH = ["M0", C(TB)] + [C(n) for n in QT_RUNS] + \\
       [m for m in (f"OLD_QT_tau07_s0@{OLD_CK}", f"OLD_QMVU_TB3@{OLD_CK}") if m in set(PQ.method)]
PT = mm.paper_table(PQ, QM, METH)
display(PT.round(1))
"""),
        md("""
### 8b. Δ (thang 0–100): micro có CI95 theo cụm tài liệu, thắng / thua / hoà; macro = TB đều 10 lĩnh vực
"""),
        code("""
PAIRS = [(f"{L_} − M0", C(TB), "M0")] + [(f"QT-MMD s{i} − M0", C(n), "M0") for i, n in enumerate(QT_RUNS)] + \\
        [(f"{L_} − QT cũ (nb18)", C(TB), f"OLD_QT_tau07_s0@{OLD_CK}"), ("QT cũ (nb18) − M0", f"OLD_QT_tau07_s0@{OLD_CK}", "M0"),
         (f"{L_} − QMVU cũ τ0,02 TB3", C(TB), f"OLD_QMVU_TB3@{OLD_CK}"), ("QMVU cũ τ0,02 TB3 − M0", f"OLD_QMVU_TB3@{OLD_CK}", "M0"),
         (f"[last] {L_} − M0", C(TB, "last"), "M0")]
DT = mm.delta_table(PQ, QM, PAIRS, n_boot=N_BOOT)
for lab in DT["so sánh"].unique():
    print("\\n=== " + lab + " ==="); display(DT[DT["so sánh"] == lab].drop(columns=["so sánh", "_lo", "_hi", "_W", "_L"]).round(2))
"""),
        md("""
### 8c. QT-MMD TB 4 seed − M0 theo loại bằng chứng và lĩnh vực (mô tả)
"""),
        code("""
rows = []
for col in ("ev_group", "domain"):
    for v, g in QM.groupby(col):
        sel = QM["qidx"].isin(g["qidx"]).values
        d = mm.delta_table(PQ, QM, [("x", C(TB), "M0")], ("R1", "hit1", "nd10"), N_BOOT, sel=sel)
        for r in d.itertuples():
            rows.append({"theo": col, "nhóm": v, "số câu": r[3], "số tài liệu": int(g["doc_idx"].nunique()), "thước đo": r[2],
                         "M0": r[4], "QT-MMD": r[5], "Δ": r[6], "CI95": r[7] if g["doc_idx"].nunique() > 1 else "(1 tài liệu)",
                         "thắng/thua/hoà": r[9]})
BYG = pd.DataFrame(rows)
for (col, k), g in BYG.groupby(["theo", "thước đo"], sort=False):
    print(f"\\n--- {col} | {k} ---"); display(g.drop(columns=["theo", "thước đo"]).round(2))
"""),
        md("""
## 9. ViDoRe v3: Bảng 1 / 9 / 10 (CI theo cụm câu hỏi nếu có output notebook 15 bản 2)
"""),
        code("""
fb, fl = qp.variant_frame(MODEL, RUNS, EVAL, WORK, "best"), qp.variant_frame(MODEL, RUNS, EVAL, WORK, "last")
D = fb.rename(columns={f"nd_{n}": f"nd_{n}@best" for n in NAMES})
for n in NAMES:
    if f"nd_{n}" in fl:
        D[f"nd_{n}@last"] = fl[f"nd_{n}"].values
for ck in ("best", "last"):
    cols = [f"nd_{n}@{ck}" for n in QT_RUNS]
    if all(c in D for c in cols):
        D[f"nd_{TB}@{ck}"] = D[cols].mean(axis=1)
D["nd_M0"] = D["nd_M0_new"]
old = []                                   # QT cũ của notebook 18 (nếu gắn), cùng thứ tự output notebook 11
for v in ("QT_tau07_s0",):
    fs = [bl.find_paths(os.path.join("qmvu_runs", MODEL, "runs", v, f"ndcg10_{OLD_CK}_{ev['corpus']}.npy"), max_depth=5, kind="file")
          for ev in EVAL]
    if all(fs):
        D[f"nd_OLD_{v}"] = np.concatenate([np.load(f[0]) for f in fs]); old.append(v)
print("kính cũ của notebook 18 tìm thấy:", old or "không (không gắn output notebook 18)")
PQ15 = bl.find_paths(os.path.join("qmvu_analysis", "per_query.pkl"), max_depth=4, kind="file")
NB15 = next((t_ for t_ in (pd.read_pickle(f) for f in PQ15) if {"cluster"} <= set(t_.columns)), None)
if NB15 is not None:
    qcols = [c for c in ("nd_QMVU_s0", "nd_QMVU_s1", "nd_QMVU_s2") if c in NB15]
    D = D.merge(NB15[NB15["model"] == MODEL][["corpus", "qid", "cluster"] + qcols], on=["corpus", "qid"], how="left", validate="one_to_one")
    assert D["cluster"].notna().all(), "không ghép được câu hỏi với per_query.pkl của notebook 15"
    if len(qcols) == 3:
        D["nd_OLD_QMVU_TB3"] = D[qcols].mean(axis=1)                      # QMVU cũ τ0,02, TB 3 seed (số của notebook 15)
    print("CI theo cụm câu hỏi (notebook 15 bản 2) | QMVU cũ τ0,02:", "có" if len(qcols) == 3 else "không có cột")
else:
    D["cluster"] = D["corpus"] + ":" + D["qid"].astype(str)
    print("CẢNH BÁO: không có output notebook 15 bản 2 -> CI theo từng câu (quá hẹp, chỉ để tham khảo)")
c_ = lambda n, ck=CK: f"nd_{n}@{ck}"
COMPS = [(f"{L_} − M0", c_(TB), "nd_M0")] + [(f"QT-MMD s{i} − M0", c_(n), "nd_M0") for i, n in enumerate(QT_RUNS)] + \\
        [(f"{L_} − QT cũ (nb18)", c_(TB), "nd_OLD_QT_tau07_s0"), ("QT cũ (nb18) − M0", "nd_OLD_QT_tau07_s0", "nd_M0"),
         (f"{L_} − QMVU cũ τ0,02 TB3", c_(TB), "nd_OLD_QMVU_TB3"), ("QMVU cũ τ0,02 TB3 − M0", "nd_OLD_QMVU_TB3", "nd_M0"),
         (f"[last] {L_} − M0", c_(TB, "last"), "nd_M0")]
CMP = qp.compare_table(D, COMPS, N_BOOT)
for st in CMP["bảng"].unique():
    print(f"\\n=== {bl.SETTINGS[st]['title']} — Δ nDCG@10 (điểm) ===")
    display(CMP[CMP["bảng"] == st].drop(columns=["bảng", "_lo", "_hi"]).round(2))
D.to_pickle(os.path.join(RD, "vidore_per_query_mmd.pkl"))
"""),
        md("""
## 10. Kết luận theo tiêu chí đặt trước
"""),
        code("""
def _get(tab, lab, **kw):
    r = tab[(tab["so sánh"] == lab)]
    for k, v in kw.items():
        r = r[r[k] == v]
    return r.iloc[0] if len(r) else None

V = {}
r1 = _get(DT, f"{L_} − M0", **{"thước đo": "nd10"})
seeds = [_get(DT, f"QT-MMD s{i} − M0", **{"thước đo": "nd10"}) for i in range(len(QT_RUNS))]
if r1 is not None:
    V["MMDocIR"] = ("ĐẠT" if r1["Δ (micro)"] >= 0.5 and r1["_lo"] > 0 else "HẠI (cận trên CI < 0)" if r1["_hi"] < 0 else "KHÔNG ĐẠT")
    print(f"MMDocIR nDCG@10: {L_} − M0 = {r1['Δ (micro)']:+.2f} {r1['CI95 theo tài liệu']} | "
          f"seed Δ > 0: {sum(x is not None and x['Δ (micro)'] > 0 for x in seeds)}/{len(QT_RUNS)} -> {V['MMDocIR']}")
t1 = CMP[CMP["bảng"] == "table1"]
a = _get(t1, f"{L_} − M0")
if a is not None:
    wins = int(str(a["corpus thắng"]).split("/")[0]) if "/" in str(a["corpus thắng"]) else 0
    V["ViDoRe Bảng 1"] = ("ĐẠT" if a["Δ (điểm)"] >= 0.5 and a["_lo"] > 0 and wins >= 4 else
                          "HẠI (cận trên CI < 0)" if a["_hi"] < 0 else "KHÔNG ĐẠT")
    print(f"ViDoRe Bảng 1: {L_} − M0 = {a['Δ (điểm)']:+.2f} {a['CI95 theo cụm']} (corpus thắng {a['corpus thắng']}) -> {V['ViDoRe Bảng 1']}")
S = dict(model=MODEL, version=dict(mmdocir=mm.VERSION, mmdocir_train=mt.VERSION, qmvu=qmvu.VERSION), smoke=SMOKE, ck=CK,
         fingerprint=MAN["fingerprint"], data_audit=MAN["audit"], nb27=dict(n_final=AUD27["n_final"], blocked_docs=AUD27["blocked_docs"]),
         checkpoints=CKI, verdict=V, paper_table=PT.reset_index().to_dict(orient="records"),
         mmdocir_deltas=DT.drop(columns=["_lo", "_hi"]).to_dict(orient="records"),
         vidore_deltas=CMP.drop(columns=["_lo", "_hi"]).to_dict(orient="records"), hours=(time.time() - T0) / 3600)
qmvu.write_json(os.path.join(RD, "summary.json"), S)
print(f"\\nTổng thời gian {(time.time() - T0) / 3600:.2f} giờ | đĩa trống {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
print("Tải về thư mục", RD, "(mmdocir_per_query_mmd.pkl, vidore_per_query_mmd.pkl, questions.pkl, summary.json).")
"""),
    ]


def main():
    os.makedirs(OUT, exist_ok=True)
    items = [("25_mmdocir_download.ipynb", download_nb())] + \
            [(f"26_mmdocir_eval_{short}.ipynb", eval_nb(model, short)) for short, model in MODELS.items()] + \
            [("27_mmdocir_train_select.ipynb", select_nb())] + \
            [(f"28_mmdocir_train_{short}.ipynb", train_nb(model, short)) for short, model in MODELS.items()]
    for name, cells in items:
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
            json.dump(notebook(cells), fh, ensure_ascii=False, indent=1)
        print("ghi", os.path.join(OUT, name))


if __name__ == "__main__":
    main()
