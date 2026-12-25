"""Sinh 6 notebook QMV-Update (2 notebook cho mỗi model ColQwen2.5 / ColPali / ColSmol):

  notebooks/12_qmvu_encode_<model>.ipynb      — GPU L4 ×4, OFFLINE: kiểm tra + chọn dữ liệu train (ColPali train + VDR en),
                                                encode trang + câu hỏi train bằng model đó trên mọi GPU
  notebooks/13_qmvu_train_eval_<model>.ipynb  — GPU L4 ×4, OFFLINE: đào negative (có trang anh em), train 4 lần song song
                                                (QMV-Update seed 0/1/2 + TA), xếp lại top-100 của M0n trên ViDoRe v3 bằng
                                                best.pt ĐÃ TRAIN (không bao giờ là checkpoint khởi tạo), so với M0
  notebooks/14_qmvu_eval_ckpt_colqwen.ipynb   — CHỈ ColQwen: chấm checkpoint đã train trong output nb13 ColQwen chạy bằng
                                                VERSION 1 (bản đó chọn nhầm checkpoint khởi tạo), không train lại
  notebooks/15_qmvu_winloss_analysis.ipynb    — 3 model: thắng/thua Hit@1 theo câu hỏi, đặc trưng nhóm thắng, luật tìm trên
                                                nửa khám phá và kiểm chứng trên nửa còn lại, ví dụ + bbox (không train)
  notebooks/16_qmvu_why_analysis.ipynb        — 3 model: vì sao đúng / sai — nhiều thước đo, luật hai phía, hồi quy, bật/tắt
                                                q' và T, mảnh từ, tìm trên toàn kho (không train)
  notebooks/17_qmvu_probe_cpu.ipynb           — 3 model, CHỈ CPU: QMVU = a + c·M0 + phần dư và đối chứng "nhiễu cùng cỡ",
                                                mảnh từ sau khi bỏ phần nén, LT2 (khớp vào header/footer) — không train
  notebooks/18_qmvu_tau_qt_<model>.ipynb      — GPU L4 ×4: train 4 biến thể (QMVU τ 0,07; chỉ T τ 0,02 / 0,07; TA τ 0,07)
                                                để kiểm "q′ thay nhiệt độ" và lõi QuARI "chỉ T"
  notebooks/19_qmvu_eval_nb18.ipynb           — CPU (GPU nếu thiếu điểm): đánh giá output notebook 18 của mọi model đã gắn,
                                                nhiều thước đo, theo ngôn ngữ, đối chứng nhiễu, kết luận gộp ≥ 2/3 model
  notebooks/22_qt_subset_3models.ipynb        — CPU: tập con câu hỏi mà QT τ0,07 thắng > thua M0 ở cả 3 model (khám phá,
                                                gộp tham lam 3 mức, đối chứng đổi dấu, xuất queries + qrels)
  notebooks/23_nd10C_themes.ipynb              — CPU: điểm từng nhóm chủ đề của tập nd10_C_all (chỉ cần output nb22)

Nhúng baselines/vidore_bl.py + baselines/qmv_update.py (+ qmvu_analysis.py cho nb15, + qmvu_why.py cho nb16,
+ qmvu_probe.py cho nb17/18). Không sửa .ipynb bằng tay.
Chạy: python build_qmvu_notebooks.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "notebooks")
SRC = {name: open(os.path.join(HERE, "baselines", name), encoding="utf-8").read() for name in ("vidore_bl.py", "qmv_update.py")}
MODELS = {"colqwen": "colqwen2.5", "colpali": "colpali", "colsmol": "colsmol"}
LABEL = {"colqwen2.5": "ColQwen2.5", "colpali": "ColPali v1.3", "colsmol": "ColSmol-256M"}


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def notebook(cells):
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


PIP = """
PINS = {"colpali-engine": "0.3.18", "transformers": "5.14.1", "peft": "0.20.0"}
def _ver(pkg):
    try:
        import importlib.metadata as md
        return md.version(pkg)
    except Exception:
        return None
WHEELS = sorted(set(sum((glob.glob(f"/kaggle/input/{d}wheels") for d in ("", "*/", "*/*/", "*/*/*/", "*/*/*/*/")), [])))
print("thư mục wheels:", WHEELS)
if any(_ver(k) != v for k, v in PINS.items()):
    assert WHEELS, "Không tìm thấy wheels offline — hãy gắn dataset qb-offline-core"
    cmd = [sys.executable, "-m", "pip", "install", "--no-index", "--quiet"]
    for w in WHEELS:
        cmd += ["--find-links", w]
    r = subprocess.run(cmd + [f"{k}=={v}" for k, v in PINS.items()], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-3000:])
    assert r.returncode == 0, "Cài offline thất bại (xem lỗi ở trên)"
importlib.invalidate_caches()
print({k: _ver(k) for k in PINS})
assert all(_ver(k) == v for k, v in PINS.items()), "phiên bản sau khi cài không khớp PINS — Restart kernel rồi chạy lại"
"""

SETUP = """
import torch
sys.path.insert(0, "/kaggle/working/bl_src")
import vidore_bl as bl, qmv_update as qmvu
importlib.reload(bl); importlib.reload(qmvu)
print(bl.selftest()); print(qmvu.selftest())
assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"
for i in range(torch.cuda.device_count()):
    print(f"cuda:{i}", torch.cuda.get_device_name(i), "| VRAM %.0f GB" % (torch.cuda.get_device_properties(i).total_memory / 1e9))
print("torch", torch.__version__, "| CPU:", os.cpu_count(), "| đĩa trống %.1f GB" % (shutil.disk_usage("/kaggle/working").free / 1e9))
if DEVICES is None:
    DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
print("DEVICES =", DEVICES)
"""


def module_cells(extra=()):
    src = dict(SRC)
    for name in extra:
        src[name] = open(os.path.join(HERE, "baselines", name), encoding="utf-8").read()
    return [code("import os\nos.makedirs('/kaggle/working/bl_src', exist_ok=True)")] + \
        [code(f"%%writefile /kaggle/working/bl_src/{name}\n" + s) for name, s in src.items()]


def encode_nb(model):
    return [
        md(f"""
# Notebook 12 — QMV-Update: encode dữ liệu train bằng **{LABEL[model]}**

**Chạy với:** GPU **L4 ×4**, **Internet OFF**. Mỗi GPU một tiến trình, mỗi tiến trình nạp model một lần.
Các file parquet được chia cho 4 GPU để không đọc trùng.

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core` | wheels, ColQwen2.5, `vidore_v3_hr` |
| `qb-offline-eval` | 7 corpus ViDoRe v3 còn lại (để **loại dữ liệu train trùng với bài test**) |
| `qb-offline-train` | ColPali train set (16 shard) |
| dataset VDR tiếng Anh (`qb-offline-vdr`, từ PART `vdr` của notebook 00) | VDR multilingual, phần `en` |
| dataset model của notebook 10 | ColPali, ColSmol (chỉ cần cho 2 model này) |

**Không** gắn output encode/train cũ của QMV (hàng trăm nghìn file nhỏ).

**Làm gì:**
1. Quét ColPali train + VDR en, loại **cả nhóm tài liệu** có ảnh hoặc câu hỏi trùng **khớp chính xác** với 8 corpus
   ViDoRe v3 (cả 6 ngôn ngữ; không bắt near-duplicate). Bỏ câu hỏi trùng nhau nhưng có trang đúng khác nhau.
   Chọn câu hỏi, tối đa 36.000 trang; chia train/val 95/5 theo nhóm tài liệu.
   Bước chọn dữ liệu không phụ thuộc model: **3 notebook encode phải in cùng một `fingerprint`**.
2. Encode trang + câu hỏi train (đủ mọi token, như M0n), lưu vào `/kaggle/working/qmvu_enc/{model}/train/`.

**Sau khi xong:** Save Version, rồi gắn output này vào `13_qmvu_train_eval_{[k for k, v in MODELS.items() if v == model][0]}`.
Nếu hết giờ giữa chừng: gắn output này làm input rồi chạy lại; file parquet nào đã encode xong sẽ được dùng lại.
Thời gian chưa đo trên L4 (ước lượng thô 1–1,5 giờ, **chỉ là ước lượng**).
"""),
        md("## 1. Cấu hình"),
        code(f"""
MODEL = "{model}"
DTYPE = "auto"             # như notebook 11: ColQwen2.5 bf16, ColPali/ColSmol fp16
DEVICES = None             # None = mọi GPU (L4 ×4 -> cuda:0..3)
TIME_BUDGET_HOURS = 11.5
SMOKE = False              # True: chỉ vài chục câu hỏi để bắt lỗi môi trường, KHÔNG dùng để train thật
OVERRIDES = dict()         # ví dụ dict(data=dict(max_pages=30000)) — đổi dữ liệu sẽ đổi fingerprint

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
T0 = time.time(); DEADLINE = T0 + TIME_BUDGET_HOURS * 3600
WORK = f"/kaggle/working/qmvu_enc{{'_smoke' if SMOKE else ''}}/{{MODEL}}"
os.makedirs(WORK, exist_ok=True)
print("MODEL =", MODEL, "| WORK =", WORK, "| SMOKE =", SMOKE)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(),
        code(SETUP),
        md("## 4. Tìm input"),
        code("""
CFG = copy.deepcopy(qmvu.CFG)
for k, v in OVERRIDES.items():
    CFG[k].update(v)
if SMOKE:
    CFG["data"].update(ct_max_queries=40, vdr_max_queries=40, max_pages=120, query_chunk=32)
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
CT_FILES, VDR_FILES = qmvu.find_train_sources()
spec = bl.MODELS[MODEL]
BASE = bl.find_model_dir(spec["base"], ("config.json",))
ADAPTER = bl.find_model_dir(spec["adapter"], ("adapter_config.json", "adapter_model.safetensors"))
print("ViDoRe v3:", {c: bool(p) for c, p in V3.items()})
print(f"ColPali train: {len(CT_FILES)} file | VDR en: {len(VDR_FILES)} file")
print("model:", BASE, "|", ADAPTER)
if not all(V3.values()):
    bl.diagnose_v3()
assert all(V3.values()), "Thiếu corpus ViDoRe v3: gắn qb-offline-core + qb-offline-eval (cần để loại dữ liệu trùng bài test)"
assert CT_FILES and VDR_FILES, "Thiếu dữ liệu train: gắn qb-offline-train (ColPali) và dataset VDR tiếng Anh"
assert BASE and ADAPTER, "Thiếu model: ColQwen2.5 trong qb-offline-core, ColPali/ColSmol trong dataset của notebook 10"
"""),
        md("## 5. Kiểm tra + chọn dữ liệu train (CPU, không phụ thuộc model)"),
        code("""
MAN_PATH = os.path.join(WORK, "train", "manifest.json")
prev = qmvu.find_shard(WORK, os.path.join("train", "manifest.json"))
MAN = qmvu.read_json(prev) if prev else None
if MAN is not None and MAN.get("data_cfg") != CFG["data"]:
    print("manifest cũ khác cấu hình dữ liệu -> quét lại"); MAN = None
if MAN is None:
    t = time.time()
    rows, FILES = qmvu.scan_sources(CT_FILES, VDR_FILES)
    print(f"quét {len(rows)} hàng có ảnh trong {time.time() - t:.0f}s")
    t = time.time()
    REF_H, REF_Q = qmvu.scan_v3_reference(list(V3.values()))
    print(f"tham chiếu ViDoRe v3: {len(REF_H)} ảnh, {len(REF_Q)} câu hỏi (6 ngôn ngữ) trong {time.time() - t:.0f}s")
    MAN = qmvu.build_manifest(rows, FILES, REF_H, REF_Q, CFG)
    MAN["source_files"] = FILES
    del rows
FILES = MAN["source_files"]
if [os.path.basename(f) for f in FILES] != MAN["files"]:
    raise RuntimeError("danh sách file parquet khác lần quét trước")
print(json.dumps(MAN["audit"], indent=1, ensure_ascii=False))
print("FINGERPRINT dữ liệu:", MAN["fingerprint"], "  <- 3 notebook encode (3 model) phải in CÙNG giá trị này")
toks = {"colqwen2.5": 760, "colpali": 1031, "colsmol": 900}[MODEL]
need = len(MAN["pages"]) * toks * 256 / 1e9
print(f"ước lượng dung lượng vector trang: {need:.1f} GB (ước lượng theo số token/trang) | trống {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
"""),
        md("## 6. Encode trên mọi GPU rồi gộp"),
        code("""
t = time.time()
OK = qmvu.run_encode(MODEL, BASE, ADAPTER, MAN, FILES, WORK, DEVICES, DTYPE, deadline=DEADLINE - 15 * 60)
print(f"encode: {(time.time() - t) / 60:.1f} phút | xong = {OK}")
if OK:
    print(json.dumps(qmvu.read_json(os.path.join(WORK, "train", "DONE.json")), indent=1))
    print("Save Version, rồi gắn output này vào notebook 13 của cùng model.")
print(f"Tổng thời gian {(time.time() - T0) / 3600:.2f} giờ | đĩa trống {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
"""),
    ]


def train_nb(model, short):
    return [
        md(f"""
# Notebook 13 — QMV-Update: train + đánh giá với **{LABEL[model]}**

**Chạy với:** GPU **L4 ×4**, **Internet OFF**.

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core` | wheels, `vidore_v3_hr` (qrels) |
| `qb-offline-eval` | qrels của 7 corpus ViDoRe v3 còn lại |
| output `12_qmvu_encode_{short}` | vector dữ liệu train của {LABEL[model]} |
| output notebook 11 | vector 8 corpus ViDoRe v3 + top-100 của M0n (cách chấm MTEB) |

**QMV-Update** (so với QMV_A, xem đầu file `qmv_update.py`):

| # | Sửa | Nguồn phát hiện |
|---|---|---|
| 1 | nhiễu chỉ vào đầu vào hypernetwork, câu hỏi chấm điểm là câu sạch | bạn của bạn (`noise_leak`) |
| 2 | T = U Vᵀ **hạng 128**, khởi tạo U = V = cơ sở trực giao đủ chiều ⇒ T = I, điểm lúc đầu = M0n | notebook 08 (PCA 64 mất 0,0167) |
| 3 | dùng mọi token (cả token prompt) như M0n | notebook 08 (mất 0,0073) |
| 4 | hard negative cùng tài liệu (≤ 3 trang anh em khó nhất), bỏ trang anh em khỏi semi-positive | bạn của bạn (`sib_neg`) |
| 5 | không chạy tiếp checkpoint khác thiết kế/dữ liệu | bạn của bạn |

**Lệch so với paper QuARI (ghi rõ):** hạng 128 thay vì 64; mỗi token câu hỏi có q′ riêng (multi-vector);
khởi tạo T = I thay vì ngẫu nhiên; τ = 0,02 và batch 32 (paper: 0,07 và 320); σ nhiễu 0,1 (paper: 1).

**4 GPU = 4 lần train song song:** QMV-Update seed 0, 1, 2 và **TA** (một T dùng chung cho mọi câu hỏi — đối chứng
mà paper QuARI so trực tiếp). Mỗi lần chạy được chấm bằng checkpoint có val cao nhất **trong các checkpoint đã train**
(`best.pt`). Checkpoint khởi tạo (= model gốc) **không** tham gia chọn, nên số báo cáo luôn là số thật của model đã train.

**Đánh giá:** xếp lại top-100 của M0n (lấy từ notebook 11) trên 8 corpus ViDoRe v3, câu hỏi 6 ngôn ngữ (Bảng 1),
tiếng Anh (Bảng 9), tiếng Pháp (Bảng 10). So với M0 **cùng đường chấm**, CI95 bootstrap theo câu hỏi, trung bình đều
theo corpus. Ngưỡng đặt trước: Δ ≥ +0,5 điểm, thắng ≥ nửa số corpus, cận dưới CI > 0. **Kết quả ở mục 8.**
"""),
        md("## 1. Cấu hình"),
        code(f"""
MODEL = "{model}"
DEVICES = None             # None = mọi GPU
TIME_BUDGET_HOURS = 11.5
SMOKE = False              # True: 20 bước, 1 corpus — chỉ để bắt lỗi, số KHÔNG có ý nghĩa
OVERRIDES = dict()         # ví dụ dict(train=dict(steps=8000))

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
T0 = time.time(); DEADLINE = T0 + TIME_BUDGET_HOURS * 3600
WORK = f"/kaggle/working/qmvu_runs{{'_smoke' if SMOKE else ''}}/{{MODEL}}"
os.makedirs(WORK, exist_ok=True)
print("MODEL =", MODEL, "| WORK =", WORK, "| SMOKE =", SMOKE)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(),
        code(SETUP),
        md("## 4. Tìm input"),
        code("""
CFG = copy.deepcopy(qmvu.CFG)
for k, v in OVERRIDES.items():
    CFG[k].update(v) if isinstance(CFG[k], dict) else CFG.__setitem__(k, v)
EVAL_CORPORA = list(bl.CORPORA)
if SMOKE:
    CFG["train"].update(steps=20, eval_every=10, val_q=32, log_every=5)
    EVAL_CORPORA = ["hr"]
TRAIN_DIRS = [os.path.dirname(p) for p in bl.find_paths(os.path.join("qmvu_enc", MODEL, "train", "DONE.json"), max_depth=4, kind="file")
              + bl.find_paths(os.path.join("qmvu_enc_smoke", MODEL, "train", "DONE.json"), max_depth=4, kind="file")]
assert TRAIN_DIRS, f"Thiếu output notebook 12 của {MODEL} (qmvu_enc/{MODEL}/train/DONE.json)"
TRAIN_DIR = TRAIN_DIRS[0]
MAN = qmvu.read_json(os.path.join(TRAIN_DIR, "manifest.json"))
print("dữ liệu train:", TRAIN_DIR, "| fingerprint", MAN["fingerprint"])
print(json.dumps(qmvu.read_json(os.path.join(TRAIN_DIR, "DONE.json"))), "| audit:", json.dumps(MAN["audit"]["selected_queries"]))
V3 = {c: bl.find_v3_dir(c) for c in EVAL_CORPORA}
if not all(V3.values()):
    bl.diagnose_v3()
assert all(V3.values()), "Thiếu ViDoRe v3 (qrels): gắn qb-offline-core + qb-offline-eval"
"""),
        md("## 5. Tài nguyên train: cơ sở PCA đủ 128 chiều, đào negative (mọi GPU), trang anh em, semi-positive"),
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

meta_p = _reuse("resources_meta.json")
if meta_p and qmvu.read_json(meta_p).get("key") == qmvu.digest([MAN["fingerprint"], CFG["train"]]) and _reuse("resources.json") and _reuse("pca.pt"):
    print("dùng lại resources.json + pca.pt của phiên trước")
else:
    t = time.time()
    P, cum = qmvu.pca_basis(qmvu.Flat.load(os.path.join(TRAIN_DIR, "pages")))
    torch.save(dict(P=P, cum=cum), os.path.join(WORK, "pca.pt"))
    print("năng lượng giữ lại theo số chiều PCA:", {r: round(cum[r - 1], 3) for r in (16, 32, 64, 96, 128)})
    RES = qmvu.build_resources(TRAIN_DIR, MAN, WORK, DEVICES, CFG)
    qmvu.write_json(os.path.join(WORK, "resources_meta.json"), dict(key=qmvu.digest([MAN["fingerprint"], CFG["train"]])))
    print(f"tài nguyên: {(time.time() - t) / 60:.1f} phút")
print(json.dumps(qmvu.read_json(os.path.join(WORK, "resources.json"))["stats"], indent=1, ensure_ascii=False))
"""),
        md("## 6. Chuẩn bị đánh giá từ output notebook 11"),
        code("""
EVAL = qmvu.prepare_eval(MODEL, EVAL_CORPORA, V3, ("/kaggle/input",), WORK, R=CFG["eval"]["R"])
for ev in EVAL:
    print(f"  {ev['corpus']:18s} {len(ev['langs'])} câu hỏi | ứng viên {ev['cand']}")
"""),
        md("""
## 7. Train 4 lần song song (mỗi GPU một lần) + đánh giá

Log các tiến trình in lại ở đây khoảng mỗi 30 giây; file đầy đủ ở `WORK/logs/train_<run>.log`.
"""),
        code("""
t = time.time()
codes = qmvu.run_training(TRAIN_DIR, WORK, DEVICES, CFG, EVAL, deadline=DEADLINE - 10 * 60)
print(f"train + eval: {(time.time() - t) / 60:.1f} phút | exit code {codes}")
if any(c != 0 for c in codes):
    print("CÓ TIẾN TRÌNH LỖI — xem log ở trên. Lần chạy đã xong vẫn được dùng; chạy lại để làm tiếp phần còn thiếu.")
"""),
        md("""
## 8. KẾT QUẢ — số thật của model ĐÃ TRAIN

`QMVU s<seed> best-val` / `TA s0 best-val` = checkpoint **đã train** có nDCG@10 val cao nhất (checkpoint khởi tạo
**không** tham gia chọn). `QMVU best-val (TB 3 seed)` = trung bình theo câu hỏi của 3 seed.

`M0 (cùng đường chấm)` = model gốc (T = I) chấm lại đúng top-100 bằng cùng code: **mốc so sánh chính**.
`M0n (MTEB, nb11)` = số của notebook 11, để đối chiếu; hai mốc phải gần như trùng nhau.
Số là nDCG@10 thang 0–100; `Δ` so với `M0 (cùng đường chấm)`, CI95 bootstrap theo câu hỏi, trung bình đều theo corpus.
"""),
        code(RESULT + """
for k, s in CFG["runs"]:
    f = os.path.join(WORK, "runs", f"{k}_s{s}", "final.json")
    if os.path.isfile(f):
        ev = qmvu.read_json(f)["evals"]
        b = ev["best"]
        print(f"  {k} s{s}: best.pt = bước {b['step']} | val {json.dumps(b['val'])}")
qmvu.write_json(os.path.join(WORK, "results", "summary.json"),
                dict(tables={k: v.round(3).to_dict() for k, v in TABS.items()},
                     deltas={k: v.round(3).to_dict() for k, v in DELTAS.items()}, fingerprint=MAN["fingerprint"], cfg=CFG))
print(f"\\nTổng thời gian {(time.time() - T0) / 3600:.2f} giờ | kết quả: {os.path.join(WORK, 'results')}")
"""),
    ]


RESULT_MD = """
## KẾT QUẢ — số thật của model ĐÃ TRAIN

Mọi dòng QMVU / TA là **model sau khi train**, không dòng nào được phép quay về model gốc:

- `… best-val` = checkpoint đã train có nDCG@10 val cao nhất (checkpoint khởi tạo **không** tham gia chọn);
- `… cuối` = checkpoint bước cuối cùng.

`M0 (cùng đường chấm)` = model gốc (T = I) chấm lại đúng top-100 bằng cùng code: **mốc so sánh chính**.
`M0n (MTEB, nb11)` = số của notebook 11, để đối chiếu; hai mốc phải gần như trùng nhau.
Số là nDCG@10 thang 0–100; `Δ` so với `M0 (cùng đường chấm)`, CI95 bootstrap theo câu hỏi, trung bình đều theo corpus.
"""

RESULT = """
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
PER = qmvu.collect(WORK, EVAL, CFG["runs"])
TABS, DELTAS = qmvu.report(PER, EVAL, CFG["eval"]["bootstrap"])
os.makedirs(os.path.join(WORK, "results"), exist_ok=True)
for st, df in TABS.items():
    print("\\n=== " + bl.SETTINGS[st]["title"] + " — nDCG@10 ===")
    display(df.round(2)); df.to_csv(os.path.join(WORK, "results", f"ndcg_{st}.csv"))
    if st in DELTAS and len(DELTAS[st]):
        print("--- Δ so với M0 (cùng đường chấm) ---"); display(DELTAS[st].round(2))
        DELTAS[st].to_csv(os.path.join(WORK, "results", f"delta_{st}.csv"))
d1 = TABS["table1"]
if "M0 (cùng đường chấm)" in d1.index and "M0n (MTEB, nb11)" in d1.index:
    gap = (d1.loc["M0 (cùng đường chấm)"] - d1.loc["M0n (MTEB, nb11)"]).abs()
    print(f"\\nKiểm tra đường chấm: |M0 − M0n| TB = {gap['TB']:.2f}, lớn nhất một corpus = {gap.drop('TB').max():.2f} điểm",
          "-> OK" if gap["TB"] <= 0.5 and gap.drop("TB").max() <= 1.0 else "-> VƯỢT NGƯỠNG, KHÔNG tin bảng trên")
print("\\n=== So với ngưỡng đặt trước (Bảng 1) ===")
for name in [n for n in PER if "TB" in n or n.startswith("TA")]:
    print(qmvu.outcome(DELTAS, name))
for ta in ("TA s0 cuối", "TA s0 best-val"):
    if ta in PER:
        _, DTA = qmvu.report(PER, EVAL, CFG["eval"]["bootstrap"], ref=ta)
        rows = [n for n in DTA.get("table1", pd.DataFrame()).index if n.startswith("QMVU")]
        if rows:
            print(f"\\n--- QMV-Update so với {ta} (Bảng 1, CI bootstrap ghép cặp theo câu hỏi) ---")
            display(DTA["table1"].loc[rows].round(2))
print("\\n=== Checkpoint đã chấm ===")
"""


def eval_nb(model, short):
    """Notebook 14: CHỈ chấm checkpoint đã train trong output notebook 13 (không train lại)."""
    return [
        md(f"""
# Notebook 14 — QMV-Update: chấm **model đã train** ({LABEL[model]}) trên ViDoRe v3

**Vì sao có notebook này:** notebook 13 bản đầu (`qmv_update.py` VERSION 1) cho checkpoint khởi tạo (= model gốc) tham gia
chọn "best" theo val. Khi train làm val tụt, nó chọn lại model gốc, nên bảng kết quả chỉ in lại M0 và **không có số thật
của model đã train**. Notebook này nạp thẳng các checkpoint đã train (`last.pt` = bước cuối, `best.pt` nếu là checkpoint
đã train) từ output notebook 13 và chấm trên ViDoRe v3 bằng đúng cách chấm của notebook 13. **Không train lại.**

**Chạy với:** GPU **L4 ×4** (1 GPU cũng chạy được, chậm hơn), **Internet OFF**. Ước lượng khoảng 15–25 phút (**chỉ là ước lượng**).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core` | wheels, `vidore_v3_hr` (qrels) |
| `qb-offline-eval` | qrels của 7 corpus ViDoRe v3 còn lại |
| output notebook 11 | vector 8 corpus ViDoRe v3 + top-100 của M0n |
| output notebook 13 `{short}` | checkpoint `qmvu_runs/{model}/runs/<run>/{{last,best,initial}}.pt` |

**Không cần** output notebook 12 (dữ liệu train).
"""),
        md("## 1. Cấu hình"),
        code(f"""
MODEL = "{model}"
DEVICES = None             # None = mọi GPU

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
T0 = time.time()
WORK = f"/kaggle/working/qmvu_eval/{{MODEL}}"
os.makedirs(WORK, exist_ok=True)
print("MODEL =", MODEL, "| WORK =", WORK)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(),
        code(SETUP),
        md("## 4. Tìm checkpoint trong output notebook 13"),
        code("""
CFG = copy.deepcopy(qmvu.CFG)

def find_ckpt(run, name):
    hits = bl.find_paths(os.path.join("qmvu_runs", MODEL, "runs", run, name), ("/kaggle/input",), max_depth=4, kind="file")
    return hits[0] if hits else None

JOBS, INFO = [], {}
for k, s in CFG["runs"]:
    run = f"{k}_s{s}"
    last, best, init = find_ckpt(run, "last.pt"), find_ckpt(run, "best.pt"), find_ckpt(run, "initial.pt")
    INFO[run] = dict(last=last, best=best, init=init)
    if last:
        st = torch.load(last, map_location="cpu", weights_only=False)
        print(f"{run}: last.pt bước {st['step']} | {last}")
        JOBS.append(dict(run=run, kind=k, name="last", path=last))
    if best:
        st = torch.load(best, map_location="cpu", weights_only=False)
        if st["step"] >= 0:
            print(f"{run}: best.pt bước {st['step']} (đã train) val {st.get('val', {}).get('val_ndcg10')}")
            JOBS.append(dict(run=run, kind=k, name="best", path=best))
        else:
            print(f"{run}: best.pt là checkpoint KHỞI TẠO (bước −1, VERSION 1) -> bỏ; checkpoint đã train có val cao nhất "
                  f"không được lưu ở VERSION 1, dùng last.pt làm số của model đã train")
    lj = find_ckpt(run, "log.jsonl")
    if lj:
        vals = [json.loads(l) for l in open(lj, encoding="utf-8") if '"val_ndcg10"' in l]
        print("   val theo bước:", ", ".join(f"{v['step']}:{v['val_ndcg10']:.4f}" for v in vals))
first = next((INFO[r]["init"] for r in INFO if INFO[r]["init"]), None)
assert first, "Không thấy initial.pt — gắn output notebook 13 của " + MODEL
JOBS.append(dict(run=f"{CFG['runs'][0][0]}_s{CFG['runs'][0][1]}", kind=CFG["runs"][0][0], name="init", path=first))
assert any(j["name"] != "init" for j in JOBS), "Không thấy checkpoint đã train (last.pt) trong output notebook 13"
print(f"\\n{len(JOBS)} checkpoint sẽ chấm")
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
if not all(V3.values()):
    bl.diagnose_v3()
assert all(V3.values()), "Thiếu ViDoRe v3 (qrels): gắn qb-offline-core + qb-offline-eval"
"""),
        md("## 5. Chuẩn bị đánh giá từ output notebook 11"),
        code("""
EVAL = qmvu.prepare_eval(MODEL, list(bl.CORPORA), V3, ("/kaggle/input",), WORK, R=CFG["eval"]["R"])
for ev in EVAL:
    print(f"  {ev['corpus']:18s} {len(ev['langs'])} câu hỏi")
"""),
        md("## 6. Chấm các checkpoint (mỗi GPU một tiến trình)"),
        code("""
t = time.time()
codes = qmvu.run_eval_checkpoints(WORK, DEVICES, CFG, EVAL, JOBS)
print(f"chấm: {(time.time() - t) / 60:.1f} phút | exit code {codes}")
assert all(c == 0 for c in codes), "Có tiến trình lỗi — xem log ở trên"
"""),
        md(RESULT_MD),
        code(RESULT + """
for k, s in CFG["runs"]:
    for n in ("best", "last"):
        f = os.path.join(WORK, "runs", f"{k}_s{s}", f"eval_{n}.json")
        if os.path.isfile(f):
            e = qmvu.read_json(f)
            print(f"  {k} s{s} {n}: bước {e['step']} | {e['src']}")
qmvu.write_json(os.path.join(WORK, "results", "summary.json"),
                dict(tables={k: v.round(3).to_dict() for k, v in TABS.items()},
                     deltas={k: v.round(3).to_dict() for k, v in DELTAS.items()}, jobs=JOBS, cfg=CFG))
print(f"\\nTổng thời gian {(time.time() - T0) / 3600:.2f} giờ | kết quả: {os.path.join(WORK, 'results')}")
"""),
    ]


def analysis_nb():
    """Notebook 15 (bản 2): phân tích thắng/thua theo câu hỏi cho cả 3 model (không train, dùng lại điểm của bản 1)."""
    return [
        md("""
# Notebook 15 (bản 2) — QMV-Update: phân tích thắng/thua theo từng câu hỏi (3 model)

**Mục tiêu.** Trên toàn bộ ViDoRe v3, QMV-Update kém M0. Notebook này kiểm tra có **nhóm câu hỏi nào QMV-Update làm tốt
hơn M0** hay không, mô tả đặc điểm các câu thắng/thua, và đối chiếu với động cơ ban đầu (đề cương mục 2.3 "biểu diễn
trang cố định cho mọi câu hỏi", mục 2.5 "khớp giả do lấy max"). **Không train.**

**Bản 2 sửa gì so với bản 1** (điểm số không đổi, nên dùng lại được file điểm của bản 1):

| # | Bản 1 | Bản 2 |
|---|---|---|
| 1 | Chia 2 nửa theo trang đúng do hạng M0n quyết định → bản dịch của một câu có thể rơi vào hai nửa, mỗi model chia một kiểu | Chia theo nhóm câu hỏi dựng từ qrels, giống nhau cho mọi model và mọi ngôn ngữ |
| 2 | CI và McNemar coi 6 bản dịch là 6 câu độc lập → CI nhiều khả năng quá hẹp | Mọi CI và p tính theo **cụm** (bản dịch + câu có cùng tập trang đúng) |
| 3 | So đặc trưng W3 với L3 (vốn khác nhau sẵn ở chỗ M0 sai/đúng) | W3 so với "M0 sai, giữ sai"; L3 so với "M0 đúng, giữ đúng" |
| 4 | Ví dụ lấy từ bộ test đã trượt kiểm chứng, nhiều ví dụ trùng một cặp trang | Ví dụ lấy trên toàn bộ câu hỏi, mỗi cặp trang một lần, loại cặp trang gần trùng |
| 5 | Không kiểm nhãn thiếu | Đếm trường hợp trang "sai" gần trùng chữ với trang đúng, tính lại Hit@1 |
| 6 | Không nói tập val đã dùng để chọn `best.pt` | Ghi rõ ở mục 13 |
| 7 | Đặc trưng nhãn lấy trên trang đúng do M0n chọn; `inbox_M0` được dùng để tìm luật | Đặc trưng nhãn tính trên mọi trang đúng; `inbox_M0` chỉ dùng để mô tả |

**Định nghĩa.**

| Ký hiệu | Nghĩa |
|---|---|
| Hit@1 (đúng) | trang xếp hạng 1 có qrels > 0 |
| New_Wins / New_Loses | M0 sai & QMVU đúng / M0 đúng & QMVU sai |
| W3 / L3 | thắng / thua ở **cả 3 seed** QMVU |
| M0 | `initial.pt` (T = I) chấm bằng cùng code, như notebook 13/14 |
| QMVU s0/s1/s2 | `best.pt` đã train; ColQwen (train bằng VERSION 1) dùng `last.pt`, như notebook 14 |
| nhiễu nền | seed QMVU so với seed QMVU khác |

**Tiêu chí ĐẶT TRƯỚC cho "bộ test nhỏ".** Tìm luật trên nửa khám phá, ghi ra file, rồi mới đo trên nửa kiểm chứng. Luật
**chính** = luật gộp 3 model. Chỉ gọi là **đạt** nếu trên nửa kiểm chứng có đủ cả ba:
(1) cận dưới CI95 theo cụm của ΔHit@1 gộp > 0; (2) ΔnDCG@10 gộp ≥ 0; (3) ΔHit@1 > 0 ở ít nhất 2/3 số model.
Ba luật riêng từng model là **phụ**, đo trên chính model đó với CI 98,3% (chỉnh cho 3 phép thử). Các ô còn lại chỉ mô tả.

**Lưu ý:** đây là lần phân tích **thứ hai** trên cùng dữ liệu (người viết đã xem kết quả bản 1), nên nửa kiểm chứng không
còn là dữ liệu chưa từng thấy. Nếu có luật đạt, vẫn cần xác nhận trên dữ liệu khác.

**Chạy với:** **Internet OFF**. Gắn output bản 1 thì mọi điểm được dùng lại, **không cần chấm bằng GPU**. Để Accelerator
GPU như cũ là chắc nhất (cùng image đã chạy được). Ước lượng 10–20 phút (**chỉ là ước lượng**, chưa đo).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core` | wheels, `vidore_v3_hr`, processor ColQwen2.5 |
| `qb-offline-eval` | 7 corpus ViDoRe v3 còn lại (qrels, bbox, ảnh trang cho hình minh hoạ) |
| `colpali-colsmol` | processor ColPali / ColSmol |
| output notebook 11 | vector 8 corpus ViDoRe v3 + top-100 của M0n |
| output notebook 13 **của từng model** (colqwen, colpali, colsmol) | checkpoint + `resources.json` (ứng viên tập val) |
| output notebook 12 **của từng model** (không bắt buộc) | vector tập val cùng phân phối train |
| **output notebook 15 bản 1** | file điểm `qmvu_analysis/scores/` để khỏi chấm lại |

Chỉ gắn **một** output notebook 13 cho mỗi model (đừng gắn thêm bản chạy lại của người khác).
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]
DEVICES = None             # None = mọi GPU (không có GPU thì "cpu": chỉ dùng được khi mọi điểm đã có sẵn)
ALLOW_CPU_SCORING = False  # chấm điểm trên CPU (chỉ dùng khi mô phỏng)
MIN_N = 150                # cỡ nhóm tối thiểu trên nửa khám phá (mỗi model); luật gộp 3 model dùng 3 x MIN_N
MIN_CL = 30                # số cụm câu hỏi tối thiểu của một luật trên nửa khám phá
N_BOOT = 2000
N_EXAMPLES = 8             # ví dụ thắng điển hình (thêm 4 ví dụ thua để đối chiếu)
CFG_MODEL = None           # None = cấu hình hypernetwork của qmv_update.CFG (đúng cấu hình đã train)

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
WORK = "/kaggle/working/qmvu_analysis"
os.makedirs(WORK, exist_ok=True)
print("WORK =", WORK)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("qmvu_analysis.py",)),
        code("""
import torch, numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/working/bl_src")
import vidore_bl as bl, qmv_update as qmvu, qmvu_analysis as qa
importlib.reload(bl); importlib.reload(qmvu); importlib.reload(qa)
print(bl.selftest()); print(qmvu.selftest()); print(qa.selftest())
print("qmvu_analysis VERSION", qa.VERSION)
for i in range(torch.cuda.device_count()):
    print(f"cuda:{i}", torch.cuda.get_device_name(i), "| VRAM %.0f GB" % (torch.cuda.get_device_properties(i).total_memory / 1e9))
print("torch", torch.__version__, "| CPU:", os.cpu_count(), "| đĩa trống %.1f GB" % (shutil.disk_usage("/kaggle/working").free / 1e9))
if DEVICES is None:
    DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
print("DEVICES =", DEVICES)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 80)
pd.set_option("display.max_rows", 200)
try:
    from IPython.display import Image as _Img
except ImportError:
    _Img = None
"""),
        md("## 4. Tìm input"),
        code("""
CFG = copy.deepcopy(qmvu.CFG)
if CFG_MODEL:
    CFG["model"].update(CFG_MODEL)
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
if not all(V3.values()):
    bl.diagnose_v3()
assert all(V3.values()), "Thiếu ViDoRe v3: gắn qb-offline-core + qb-offline-eval"
CKPTS, VALIN, PROC = {}, {}, {}
for m in MODELS_TO_RUN:
    ck, notes = qa.find_checkpoints(m)
    for n in notes:
        print("  !", n)
    if "M0" not in ck or not all(s in ck for s in qa.SEEDS):
        print(f"{m}: THIẾU checkpoint (thấy {list(ck)}) — gắn output notebook 13 của {m}. BỎ model này.")
        continue
    CKPTS[m] = ck
    for n, c in ck.items():
        print(f"  {m:10s} {n:8s} {c['file']:8s} bước {c['step']:5d} | {c['path']}")
    VALIN[m], PROC[m] = qa.find_val_inputs(m), qa.find_processor_dir(m)
    print(f"  {m:10s} tập val cùng phân phối: {'có' if VALIN[m] else 'KHÔNG (thiếu output nb12 hoặc resources.json)'}"
          f" | processor: {PROC[m]}")
MODELS = list(CKPTS)
assert MODELS, "Không có model nào đủ checkpoint"
"""),
        md("""
## 5. Metadata ViDoRe v3 + nhóm câu hỏi (bản dịch, cụm thống kê, chia 2 nửa)

Nhóm được dựng **chỉ từ qrels/metadata**, chưa dùng kết quả của model nào. Bảng in ra cần xem:
- `% câu thuộc nhóm đủ ngôn ngữ` gần 100 thì nhận ra được bản dịch của cùng một câu;
- `lớn nhất (trang) %` quá to thì câu hỏi dính chùm với nhau, CI theo thành phần trang kém tin cậy.
"""),
        code("""
t = time.time()
with ThreadPoolExecutor(8) as ex:
    META = dict(zip(V3, ex.map(qa.load_v3_meta, V3.values())))
c0 = bl.CORPORA[0]
for s in ("queries", "qrels", "corpus"):
    print(f"cột {s}:", META[c0]["schema"][s])
print("cột nhóm bản dịch:", META[c0]["group_col"], f"| {time.time() - t:.0f}s")
for c, mt in META.items():
    qs = list(mt["Q"].values())
    nb = sum(1 for q in mt["boxes"].values() for b in q.values() if b)
    nr = sum(len(q) for q in mt["rel"].values())
    print(f"  {c:18s} {len(qs)} câu hỏi | có query_types {100 * np.mean([bool(q['qtype']) for q in qs]):.0f}% | "
          f"content_type {100 * np.mean([bool(q['ctype']) for q in qs]):.0f}% | cặp (câu hỏi, trang đúng) có bbox {100 * nb / max(1, nr):.0f}%")
GROUPS, GREP = qa.make_groups(META)
print("\\n--- nhóm câu hỏi và chia 2 nửa (chung cho mọi model) ---"); display(GREP)
"""),
        md("## 6. Điểm của mọi checkpoint (dùng lại của bản 1; thiếu thì chấm bằng GPU)"),
        code("""
UNITS = []
for m in MODELS:
    UNITS += qa.prepare_model(m, V3, META, WORK, val=VALIN[m])
print(len(UNITS), "đơn vị (model x corpus, + tập val) | dùng lại từ phiên trước:", qa.reuse_scores(WORK, UNITS))
miss = [f"{u['model']}/{u['name']}" for u in UNITS if not os.path.isfile(qa.score_file(WORK, u["model"], u["name"]))]
print("cần chấm:", miss or "không có")
assert not miss or ALLOW_CPU_SCORING or torch.cuda.is_available(), \\
    "Thiếu file điểm và không có GPU: gắn output notebook 15 bản 1, hoặc bật Accelerator GPU"
t = time.time()
codes = qa.run_scoring(WORK, DEVICES, UNITS, {m: CKPTS[m] for m in MODELS}, CFG)
print(f"chấm: {(time.time() - t) / 60:.1f} phút | exit code {codes}")
miss = [f"{u['model']}/{u['name']}" for u in UNITS if not os.path.isfile(qa.score_file(WORK, u["model"], u["name"]))]
assert not miss, f"chưa chấm xong: {miss} — xem log ở trên"
"""),
        md("""
## 7. Bảng theo câu hỏi + kiểm tra

- `lift` của M0 phải **lớn hơn 1** và **lớn hơn** bản đối chứng đổi trục x↔y (bản 1: 1,27 / 1,38 / 1,40).
- Điểm chấm lại phải khớp file theo câu hỏi của notebook 13 và Bảng 1 đã báo cáo (−3,25 / −1,32 / −1,66).
"""),
        code("""
t = time.time()
LAY = {}
for m in MODELS:
    try:
        LAY[m] = qa.Layouts(m, PROC[m]) if PROC[m] else None
    except Exception as e:
        print(f"{m}: không nạp được processor ({str(e)[:200]}) -> bỏ phần bbox/token"); LAY[m] = None
need = {c: {p for r in META[c]["rel"].values() for p in r} for c in V3}                 # mọi trang đúng
with ThreadPoolExecutor(8) as ex:
    SIZES = dict(zip(V3, ex.map(lambda c: qa.page_sizes(V3[c], need[c]), V3)))
    SH = dict(zip(V3, ex.map(qa.page_shingles, V3.values())))
print(f"kích thước {sum(len(v) for v in SIZES.values())} trang đúng, chữ của {sum(len(v) for v in SH.values())} trang | {time.time() - t:.0f}s")
DF, MAPST, DFV = {}, {}, {}
for m in MODELS:
    t = time.time()
    DF[m], MAPST[m] = qa.build_v3_table(m, [u for u in UNITS if u["model"] == m], META, WORK, GROUPS, LAY.get(m), SIZES, SH)
    v = [u for u in UNITS if u["model"] == m and u["kind"] == "val"]
    if v:
        DFV[m] = qa.build_val_table(m, v[0], WORK, LAY.get(m))
    ms = MAPST[m]
    print(f"{qa.LABEL[m]}: {len(DF[m])} câu hỏi | token câu hỏi khớp tokenizer {100 * ms['tok_ok']:.1f}% | "
          f"trang đúng ánh xạ được {ms['valid']}/{ms['pages']} | câu hỏi có bbox {ms['q_box']} | "
          f"lift M0 = {ms['lift']:.2f} (đối chứng đổi trục {ms['lift_swap']:.2f}) | {time.time() - t:.0f}s")
    if ms.get("errors"):
        print("   lỗi ánh xạ:", ms["errors"][:3])
    if not (ms["lift"] > 1.2 and ms["lift"] > ms["lift_swap"]):
        print("   CẢNH BÁO: lift không vượt rõ mức ngẫu nhiên / đối chứng -> KHÔNG dùng các đặc trưng bbox của model này")
ALL = pd.concat([DF[m] for m in MODELS], ignore_index=True)
ALL.to_pickle(os.path.join(WORK, "per_query.pkl"))
k = ALL.groupby(["corpus", "qid"])
print("\\nmọi model cùng một cách chia:", bool((k.split.nunique() == 1).all() and (k.cluster.nunique() == 1).all()),
      "| một cụm chỉ ở một nửa:", bool((ALL.groupby("cluster").split.nunique() == 1).all()))
g1 = ALL.groupby(["corpus", "qid"]).gold_pid.nunique()
print(f"câu hỏi có 'trang đúng' gold_best KHÁC nhau giữa các model: {100 * (g1 > 1).mean():.1f}% (đây là nguồn lỗi chia nửa của bản 1)")
print("\\n--- Kiểm tra: khớp notebook 13 + Bảng 1 (nDCG@10, 6 ngôn ngữ) ---")
for m in MODELS:
    d = DF[m]
    tb = {}
    for n in qa.CKPTS:
        if f"nd_{n}" in d:
            tb[n] = 100 * np.mean([bl.lang_mean(d.loc[d.corpus == c, f"nd_{n}"].values, d.loc[d.corpus == c, "lang"].values, bl.LANGS)
                                   for c in bl.CORPORA if (d.corpus == c).any()])
    q = np.mean([tb[s] for s in qa.SEEDS])
    print(f"{qa.LABEL[m]}: " + " | ".join(f"{k_} {v:.2f}" for k_, v in tb.items()) + f" | QMVU TB 3 seed − M0 = {q - tb['M0']:+.2f}")
    for n, ck in CKPTS[m].items():
        run, name = ("QMVU_s0", "init") if n == "M0" else (n, ck["file"])
        diffs = []
        for c in bl.CORPORA:
            h = bl.find_paths(os.path.join("qmvu_runs", m, "runs", run, f"ndcg10_{name}_{c}.npy"), max_depth=4, kind="file")
            if h:
                a, b = np.load(h[0]), d.loc[d.corpus == c, f"nd_{n}"].values
                diffs.append(float(np.abs(a - b).max()) if len(a) == len(b) else float("inf"))
        if diffs:
            print(f"   {n:8s} lệch tối đa theo câu hỏi so với file của notebook 13: {max(diffs):.1e} ({len(diffs)} corpus)")
    print(f"   hạng 1 của M0 trùng hạng 1 của M0n: {100 * (d.top_M0 == d.m0n_top1).mean():.2f}%")
"""),
        md("""
## 8. BƯỚC 1 — Thắng/thua (Hit@1) so với M0, kèm mức nhiễu nền

`CI95` và `p` tính theo cụm; cột `CI95 nếu coi độc lập` là cách tính (sai) của bản 1, in ra để thấy chênh lệch.
`W3 / M0 sai %`: trong các câu M0 sai, QMVU sửa được bao nhiêu (ở cả 3 seed). `L3 / M0 đúng %`: trong các câu M0 đúng,
QMVU làm hỏng bao nhiêu.
"""),
        code("""
WL = {}
os.makedirs(os.path.join(WORK, "lists"), exist_ok=True)
keep = ["model", "corpus", "qid", "qgroup", "cluster", "lang", "text", "qtype", "ctype", "split", "gold_pid", "gold_doc", "n_rel",
        "top_M0", "top_QMVU_s0", "dup_M0", "dup_QMVU_s0", "rank_M0", "rank_QMVU_s0", "rank_QMVU_s1", "rank_QMVU_s2",
        "hit_M0", "hit_QMVU_s0", "hit_QMVU_s1", "hit_QMVU_s2", "hit_TA_s0"]
for m in MODELS:
    d = DF[m]
    print(f"\\n=== {qa.LABEL[m]}: Hit@1 trên {len(d)} câu hỏi, {d.cluster.nunique()} cụm (6 ngôn ngữ, 8 corpus) ===")
    WL[m] = qa.winloss_table(d, N_BOOT)
    display(WL[m].round(3))
    for name, mask in (("W3", d.win3), ("L3", d.loss3), ("New_Wins_s0", ~d.hit_M0 & d.hit_QMVU_s0),
                       ("New_Loses_s0", d.hit_M0 & ~d.hit_QMVU_s0)):
        d.loc[mask, [k for k in keep if k in d]].to_csv(os.path.join(WORK, "lists", f"{name}_{m}.csv"), index=False)
FLIP = pd.DataFrame({qa.LABEL[m]: qa.flip_summary(DF[m]) for m in MODELS}).T
print("\\n--- tỉ lệ đổi kết quả ở cả 3 seed ---"); display(FLIP.round(2))
BY = {}
for m in MODELS:
    for col, multi in (("lang", False), ("corpus", False), ("qtype", True), ("ctype", True)):
        BY[(m, col)] = qa.delta_by(DF[m], col, n_boot=1000, multi=multi)
        print(f"\\n--- {qa.LABEL[m]}: Δ (TB 3 seed − M0) theo {col} ---")
        display(BY[(m, col)].round(2))
"""),
        md("""
### 8b. Bảng 1 / 9 / 10 (nDCG@10) với CI theo cụm — để sửa CI trong báo cáo 3 model

### 8c. Cùng một câu hỏi: bản tiếng Anh so với các bản dịch (dữ liệu train chỉ có tiếng Anh)
"""),
        code("""
MAC = qa.macro_table(ALL, 2 * N_BOOT)
display(MAC.round(2))
LP = {}
for key, d in [(m, DF[m]) for m in MODELS] + [("gộp 3 model", ALL)]:
    LP[key] = qa.language_pairs(d, N_BOOT)
    if LP[key]:
        r = LP[key]
        print(f"{qa.LABEL.get(key, key):14s} bản tiếng Anh − TB 5 bản dịch: " + " | ".join(
            f"{n} {r[c][0]:+.2f} [{r[c][1]:+.2f}; {r[c][2]:+.2f}]" for n, c in
            (("ΔHit@1 (QMVU−M0)", "d_hit"), ("ΔnDCG@10", "d_nd"), ("Hit@1 M0", "hit_M0")))
            + f" | {r['questions']} câu hỏi gốc, phủ {100 * r['share']:.0f}% dữ liệu")
    else:
        print(key, ": không nhận ra được nhóm bản dịch nào -> bỏ phần này")
"""),
        md("""
## 9. BƯỚC 2a — Đặc trưng của câu thắng/thua

- `SMD W`: W3 so với "M0 sai, giữ sai". `SMD L`: L3 so với "M0 đúng, giữ đúng".
- `SMD W − SMD L`: đặc trưng chỉ làm câu hỏi **dễ đổi** (điểm sát nhau) có hai SMD gần bằng nhau, hiệu gần 0. Đặc trưng
  thật sự **có lợi cho QMVU** có hiệu dương rõ (≥ 0,2 là đáng chú ý).
- Dòng `chỉ mô tả = True`: phụ thuộc thứ hạng của M0 hoặc kết quả QMVU, không dùng để định nghĩa bộ test.
- Bảng tứ phân vị: ΔHit@1 theo đặc trưng **không** phụ thuộc đúng/sai của M0, nên không bị vòng luẩn quẩn.
"""),
        code("""
FEAT_NUM = [qa.strip_star(f) for f in qa.RULE_NUM] + ["m0_rank", "m0_margin", "pull_M0", "gm_M0", "inbox_M0", "box_chance", "d_inbox_Q"]
FEAT_BOOL = [qa.strip_star(f) for f in qa.RULE_BOOL] + ["is_en", "m0_sibling_err"]
PROF, QUART, FR = {}, {}, {}
for key, d in [(m, DF[m]) for m in MODELS] + [("gộp 3 model", ALL)]:
    PROF[key] = qa.profile(d, FEAT_NUM, FEAT_BOOL)
    print(f"\\n=== {qa.LABEL.get(key, key)}: W3 = {int(d.win3.sum())}, L3 = {int(d.loss3.sum())}, toàn bộ = {len(d)} ===")
    display(PROF[key].round(3))
for col, multi in (("lang", False), ("qtype", True), ("ctype", True), ("corpus", False), ("fmt", False)):
    FR[col] = qa.flip_rates(ALL, col, multi=multi)
    print(f"\\n--- gộp 3 model: tỉ lệ W3 / L3 theo {col} ---"); display(FR[col].round(2))
for key, d in [(m, DF[m]) for m in MODELS] + [("gộp 3 model", ALL)]:
    QUART[key] = qa.delta_by_quartile(d, [qa.strip_star(f) for f in qa.RULE_NUM], 1000)
    print(f"\\n--- {qa.LABEL.get(key, key)}: ΔHit@1 theo tứ phân vị của từng đặc trưng ---"); display(QUART[key].round(2))
"""),
        md("""
### 9b. Cơ chế (đề cương mục 2.5): QMVU có kéo token câu hỏi về vùng bằng chứng hơn M0 không?

`Δ inbox` > 0: token câu hỏi khớp vào vùng bằng chứng nhiều hơn M0. Dòng "một trang đúng" không phụ thuộc cách chọn
`gold_best`; dòng "bbox ≤ 25% trang" là nơi phép đo có ý nghĩa nhất (bbox to thì khớp đâu cũng trúng).
"""),
        code("""
MECH = {}
for key, d in [(m, DF[m]) for m in MODELS] + [("gộp 3 model", ALL)]:
    MECH[key] = qa.mechanism(d, 1000)
    print(f"\\n--- {qa.LABEL.get(key, key)} ---"); display(MECH[key].round(4))
"""),
        md("""
## 10. Nhãn thiếu: trang "sai" có gần trùng với trang đúng không?

Độ giống = Jaccard của các cụm 3 từ liên tiếp trong cột `markdown`. Bảng **mức nền** cho biết hai trang bất kỳ giống nhau
tới đâu; ngưỡng nào mà mức nền đã cao thì không dùng để kết luận. Giới hạn: chỉ nhìn chữ (slide toàn hình không so được),
và trang giống chữ chưa chắc đã trả lời được câu hỏi.
"""),
        code("""
BG = qa.dup_background(SH, META)
print("--- mức nền ---"); display(BG.round(3))
print("cặp trang pharmaceuticals đã xem bằng mắt ở bản 1:")
for a, b, note in (("2263", "1213", "slide gần giống hệt (ví dụ thắng 1, 3, 5)"), ("2261", "1213", "cùng chủ đề (thắng 6)"),
                   ("225", "1931", "cùng loạt REMS (thắng 4)"), ("226", "1932", "cùng loạt REMS (thắng 8)"),
                   ("243", "1186", "khác nhau rõ (thắng 2)"), ("2040", "2203", "khác nhau rõ (thắng 7)"),
                   ("2278", "1231", "slide gần giống hệt (thua 2)"), ("1275", "1274", "trang liền kề (thua 1)"),
                   ("1934", "20", "khác nhau rõ (thua 3)")):
    s = SH.get("pharmaceuticals", {})
    print(f"   {a} – {b}: {qa.jaccard(s.get(a), s.get(b)):.3f} | {note}")
DUP = {}
for m in MODELS:
    DUP[m] = qa.dup_table(DF[m], 1000)
    print(f"\\n--- {qa.LABEL[m]} ---"); display(DUP[m].round(2))
"""),
        md("""
## 11. BƯỚC 1b — Tìm luật trên nửa KHÁM PHÁ rồi đóng băng

Chọn luật 1–2 điều kiện có **cận dưới CI95 theo cụm** của ΔHit@1 (TB 3 seed − M0) cao nhất, cỡ nhóm ≥ `MIN_N`, ≥ `MIN_CL`
cụm. Ngưỡng `P25/P50/P75` = phân vị trên nửa khám phá, **riêng cho từng model**. `n_tried` = số luật đã thử: càng nhiều
thì luật đứng đầu càng dễ là may mắn, nên chỉ kết luận ở mục 12.
"""),
        code("""
t = time.time()
RULES = {m: qa.search_rules(DF[m], MIN_N, min_cl=MIN_CL) for m in MODELS}
RULES["gộp 3 model"] = qa.search_rules(ALL, MIN_N * len(MODELS), min_cl=MIN_CL)
for k, rs in RULES.items():
    print(f"\\n=== {qa.LABEL.get(k, k)}: 10 luật tốt nhất trên nửa khám phá (điểm %) | đã thử {rs[0]['n_tried'] if rs else 0} luật ===")
    display(pd.DataFrame([{kk: v for kk, v in r.items() if kk not in ("conds", "n_tried")} for r in rs]).round(2))
    if rs and rs[0]["lb95_disc"] <= 0:
        print("   -> KHÔNG có luật nào có cận dưới CI95 > 0 trên nửa khám phá")
FROZEN = {k: qa._json_safe(rs[0]) for k, rs in RULES.items() if rs}
qmvu.write_json(os.path.join(WORK, "rules_frozen.json"), dict(created=time.time(), version=qa.VERSION, min_n=MIN_N, min_cl=MIN_CL,
                                                             primary="gộp 3 model", rules=FROZEN,
                                                             top={k: qa._json_safe(v) for k, v in RULES.items()}))
print(f"\\nĐÃ ĐÓNG BĂNG {len(FROZEN)} luật vào", os.path.join(WORK, "rules_frozen.json"), "| luật CHÍNH = gộp 3 model:",
      FROZEN.get("gộp 3 model", {}).get("rule"), f"| {time.time() - t:.0f}s")
"""),
        md("""
## 12. BƯỚC 1c — Kiểm chứng trên nửa KIỂM CHỨNG

Chỉ dòng **CHÍNH** (luật gộp, đo trên cả 3 model) quyết định đạt hay không. Dòng **phụ** dùng CI 98,3%. Dòng **mô tả** (luật
tìm trên model khác) không được dùng làm bằng chứng.
"""),
        code("""
FROZEN = qmvu.read_json(os.path.join(WORK, "rules_frozen.json"))["rules"]
SUMMARY_VAL, VALTAB = [], {}
for key, rule in FROZEN.items():
    for m in MODELS + (["gộp"] if key == "gộp 3 model" else []):
        role = "CHÍNH" if m == "gộp" else ("phụ" if key == m else "mô tả")
        tab, _ = qa.validate_rule(ALL if m == "gộp" else DF[m], rule, N_BOOT, alpha=0.05 / 3 if role == "phụ" else 0.05)
        VALTAB[(key, m)] = tab
        if "thoả luật" in tab.index:
            r = tab.loc["thoả luật"]
            SUMMARY_VAL.append({"vai trò": role, "luật tìm trên": qa.LABEL.get(key, key), "đo trên": qa.LABEL.get(m, m),
                                "luật": rule["rule"], "Δ khám phá": rule["d_hit_disc"], "n": int(r["n"]), "số cụm": int(r["số cụm"]),
                                "Hit@1 M0": r["Hit@1 M0"], "Hit@1 QMVU": r["Hit@1 QMVU (TB)"], "ΔHit@1": r["ΔHit@1"],
                                "CI": r["CI"], "p": r["p (đổi dấu theo cụm)"], "seed thắng": r["seed thắng"],
                                "ΔnDCG@10": r.get("ΔnDCG@10", np.nan), "CI nDCG": r.get("CI nDCG", "")})
display(pd.DataFrame(SUMMARY_VAL).round(3))
prim = FROZEN.get("gộp 3 model")
os.makedirs(os.path.join(WORK, "subset"), exist_ok=True)
VERDICT = (False, "không có luật gộp nào đủ cỡ nhóm trên nửa khám phá")
if prim:
    for m in MODELS + ["gộp"]:
        print(f"\\n--- LUẬT CHÍNH ({prim['rule']}) đo trên {qa.LABEL.get(m, m)} ---")
        display(VALTAB[("gộp 3 model", m)].round(2))
    for m in MODELS:
        mk = qa.apply_rule(DF[m], prim) & (DF[m].split == qa.HALVES[1]).values
        DF[m].loc[mk, [k for k in keep if k in DF[m]]].to_csv(os.path.join(WORK, "subset", f"subset_{m}.csv"), index=False)
    VERDICT = qa.verdict(VALTAB[("gộp 3 model", "gộp")], {m: VALTAB[("gộp 3 model", m)] for m in MODELS})
print("\\n>>> KẾT LUẬN THEO TIÊU CHÍ ĐẶT TRƯỚC:", "ĐẠT" if VERDICT[0] else "KHÔNG ĐẠT", "|", VERDICT[1])
if not VERDICT[0]:
    print(">>> File trong subset/ chỉ để tra cứu, KHÔNG được trình bày như bộ test mà QMVU thắng.")
"""),
        md("""
## 13. Tập val CÙNG PHÂN PHỐI train (ColPali train + VDR tiếng Anh, tách theo tài liệu, không dùng để train)

**Chú ý: với checkpoint `best.pt`, chính tập này đã được dùng để CHỌN checkpoint**, nên số của QMVU và TA ở đây **lạc quan**.
Chỉ `last.pt` (QMVU của ColQwen) không bị chọn theo val. nDCG@10 phải khớp số val notebook 13 in ra
(M0: ColQwen 0,9010 / ColPali 0,8683 / ColSmol 0,8257). CI ở đây lấy tài liệu làm cụm.
"""),
        code("""
for m, d in DFV.items():
    sel = [n for n in qa.RUNS if n in CKPTS[m] and CKPTS[m][n]["file"] == "best"]
    print(f"\\n=== {qa.LABEL[m]}: tập val, {len(d)} câu hỏi, {d.cluster.nunique()} tài liệu | nDCG@10 " +
          " | ".join(f"{n} {d[f'nd_{n}'].mean():.4f}" for n in qa.CKPTS if f"nd_{n}" in d) + " ===")
    print("   checkpoint đã được CHỌN bằng chính tập này (số lạc quan):", sel or "không có")
    display(qa.winloss_table(d, N_BOOT).round(3))
    for col in ("src", "sub"):
        display(qa.delta_by(d, col, n_boot=1000, min_n=20).round(2))
"""),
        md("""
## 14. BƯỚC 2b — Ví dụ điển hình

Lấy trên toàn bộ câu hỏi, gần trung vị của nhóm W3 (hoặc L3), mỗi cặp trang và mỗi cụm câu hỏi một lần, tối đa 2 ví dụ mỗi
corpus; trang sai **không** gần trùng chữ với trang đúng; bbox ≤ 50% trang. Ví dụ THẮNG: QMVU_s0 xếp hạng 1 đúng trang gold
trong hình. Bảng token: `đổi chênh` > 0 nghĩa là QMVU kéo token đó về phía trang đúng. Hình: x đỏ = ô M0 khớp, o xanh = ô
QMVU s0 khớp, khung xanh lá = vùng bằng chứng. Ví dụ để **minh hoạ**, không phải bằng chứng.
"""),
        code("""
EXAMPLES = []
os.makedirs(os.path.join(WORK, "figs"), exist_ok=True)
for kind, idxs in (("THẮNG", qa.pick_examples(ALL, "win3", k=N_EXAMPLES, per_model=3)),
                   ("THUA", qa.pick_examples(ALL, "loss3", k=4, per_model=2))):
    print(f"\\n{kind}: chọn được {len(idxs)} ví dụ")
    for j, idx in enumerate(idxs):
        r = ALL.loc[idx]
        m = r.model
        tab, args = qa.example_detail(r, WORK, META, LAY.get(m), wrong="m0" if kind == "THẮNG" else "ref")
        gp, wp = META[r.corpus]["P"].get(r.gold_pid, {}), META[r.corpus]["P"].get(args["wrong_pid"], {})
        sh = SH.get(r.corpus, {})
        info = dict(loại=kind, model=qa.LABEL[m], corpus=r.corpus, lang=r.lang, qid=r.qid, text=r.text, qtype=r.qtype,
                    ctype=r.ctype, so_trang_dung_trong_qrels=int(r.n_rel),
                    trang_dung=f"{r.gold_pid} (tài liệu {gp.get('doc')}, trang {gp.get('pno')})",
                    trang_sai=f"{args['wrong_title']}: {args['wrong_pid']} (tài liệu {wp.get('doc')}, trang {wp.get('pno')}, "
                              f"cùng tài liệu với trang đúng: {wp.get('doc') == gp.get('doc')})",
                    giong_chu_voi_trang_dung=round(float(qa.dup_score(args["wrong_pid"], META[r.corpus]["rel"].get(r.qid, {}), sh)), 3),
                    hang_cua_trang_lien_quan_dau_tien={n: int(r[f'rank_{n}']) for n in qa.CKPTS if f'rank_{n}' in r},
                    diem_trang_dung_tru_trang_sai={"M0": round(float(tab["M0 chênh"].mean()), 4),
                                                   qa.REF: round(float(tab["QMVU chênh"].mean()), 4)},
                    inbox={n: None if r[f'inbox_{n}'] != r[f'inbox_{n}'] else round(float(r[f'inbox_{n}']), 3)
                           for n in ("M0", "QMVU_s0", "QMVU_s1", "QMVU_s2")},
                    dien_tich_bbox=None if r.box_chance != r.box_chance else round(float(r.box_chance), 3))
        print(f"\\n##### Ví dụ {kind} {j + 1}: " + json.dumps(info, ensure_ascii=False, indent=1))
        show = tab[tab["loại"] == "nội dung"].reindex(tab[tab["loại"] == "nội dung"]["đổi chênh"].abs().sort_values(ascending=False).index)
        display(show.head(10).round(3))
        info["token_doi_nhieu_nhat"] = show.head(10).round(4).to_dict("records")
        if LAY.get(m) is not None and r.gold_pid in SIZES.get(r.corpus, {}):
            try:
                png = qa.draw_example(r, args, WORK, V3, META, LAY[m], SIZES, os.path.join(WORK, "figs", f"{kind}_{j + 1}_{m}_{r.corpus}_{r.qid}.png"))
                info["hinh"] = png
                if _Img is not None:
                    display(_Img(filename=png))
            except Exception as e:
                print("   không vẽ được hình:", str(e)[:200])
        EXAMPLES.append(info)
"""),
        md("## 15. Lưu tổng hợp"),
        code("""
def _t(df):
    return None if df is None else json.loads(df.to_json(force_ascii=False))
summary = dict(version=qa.VERSION, models=MODELS, ckpts={m: {n: {k: v for k, v in c.items() if k != "val"} for n, c in CKPTS[m].items()} for m in MODELS},
               mapping={m: {k: v for k, v in MAPST[m].items() if k != "errors"} for m in MODELS}, groups=_t(GREP),
               winloss={m: _t(WL[m]) for m in MODELS}, flip=_t(FLIP), by={f"{m}|{c}": _t(t) for (m, c), t in BY.items()},
               macro=json.loads(MAC.to_json(orient="records", force_ascii=False)), language_pairs=LP,
               profile={k: _t(v) for k, v in PROF.items()}, quartile={k: _t(v) for k, v in QUART.items()},
               flip_rates={k: _t(v) for k, v in FR.items()}, mechanism={k: _t(v) for k, v in MECH.items()},
               dup_background=_t(BG), dup={m: _t(v) for m, v in DUP.items()}, rules=FROZEN, verdict=list(VERDICT),
               validation=SUMMARY_VAL, validation_detail={f"{k}|{m}": _t(t) for (k, m), t in VALTAB.items()},
               val_in_distribution={m: _t(qa.winloss_table(d, 500)) for m, d in DFV.items()}, examples=EXAMPLES)
qmvu.write_json(os.path.join(WORK, "summary.json"), qa._json_safe(summary))
with open(os.path.join(WORK, "report_auto.md"), "w", encoding="utf-8") as fh:
    fh.write("# Notebook 15 (bản 2) — tóm tắt tự động\\n\\n")
    for m in MODELS:
        fh.write(f"## {qa.LABEL[m]}: thắng/thua Hit@1\\n\\n" + qa.md_table(WL[m], 3) + "\\n\\n")
    fh.write("## Bảng 1/9/10 với CI theo cụm\\n\\n" + qa.md_table(MAC, 2, index=False) + "\\n\\n")
    fh.write("## Kiểm chứng luật\\n\\n" + qa.md_table(pd.DataFrame(SUMMARY_VAL), 3, index=False) + "\\n\\n")
    fh.write(f"Kết luận theo tiêu chí đặt trước: {'ĐẠT' if VERDICT[0] else 'KHÔNG ĐẠT'} — {VERDICT[1]}\\n")
print("đã lưu:", os.path.join(WORK, "summary.json"), "|", os.path.join(WORK, "report_auto.md"))
print(f"Tổng thời gian {(time.time() - T0) / 3600:.2f} giờ")
"""),
    ]


def why_nb():
    """Notebook 16: vì sao QMVU đúng / sai (3 model, không train)."""
    return [
        md("""
# Notebook 16 — QMV-Update: VÌ SAO ĐÚNG, VÌ SAO SAI (3 model)

**Mục tiêu.** Notebook 15 cho thấy QMV-Update kém M0 và không có nhóm câu hỏi nào nó thắng được kiểm chứng. Notebook này
**không** đi tìm cách thắng nữa, mà tìm hiểu **câu nào QMVU đúng, câu nào sai, và vì sao**. **Không train.**

| Phần | Nội dung | Cần GPU |
|---|---|---|
| 1 | Nhiều thước đo: Hit@1, MRR, nDCG@10, Recall@1/3/5/10/20/50/100, **lấy đủ mọi trang đúng** @5/10/20/100, R-precision, AP | không |
| 2 | Nhãn đúng/sai theo **ΔnDCG@10** (cùng dấu ở cả 3 seed), đối chiếu với Recall@10, Hit@1, lấy-đủ@10 | không |
| 3 | **Luật hai phía**: nhóm QMVU ít hại hơn mức chung, nhóm QMVU hại nặng hơn mức chung (khám phá → đóng băng → kiểm chứng, chỉnh Holm) | không |
| 4 | **Tách nguyên nhân**: hồi quy theo ngôn ngữ, độ dài câu, độ chắc của M0, loại câu…; và so **6 bản dịch của cùng một câu** với nhau | không |
| 5 | **Soi bên trong**: T lệch I bao nhiêu, có đổi theo câu hỏi không; bật riêng q′ / riêng T / q′ + T trung bình; loại mảnh từ nào gây thắng, thua | có |
| 6 | **Tìm trên toàn kho**: QMVU, TA, M0 xếp hạng **mọi** trang của corpus (không chỉ 100 ứng viên của M0n) | có |

**Lưu ý trung thực:**
- Chia khám phá/kiểm chứng giống notebook 15. Nửa kiểm chứng **đã được xem** ở notebook 15, nên luật ở phần 3 là để
  **giải thích**, không phải bằng chứng độc lập.
- Hồi quy (phần 4) cho biết **liên quan**, không chứng minh nhân quả. Phần 5 (bật/tắt q′, T) là **can thiệp trực tiếp**
  vào mô hình nên nói được nguyên nhân chắc hơn.
- QMVU của ColQwen là `last.pt` (VERSION 1), của ColPali/ColSmol là `best.pt`, như notebook 14/15.

**Chạy với:** GPU **L4 ×4**, **Internet OFF**. Ước lượng 40–90 phút (**chỉ là ước lượng**, chưa đo; phần lớn là phần 6).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core`, `qb-offline-eval` | qrels, câu hỏi; processor ColQwen; wheels |
| `colpali-colsmol` | processor ColPali / ColSmol |
| output notebook 11 | vector trang + câu hỏi, top-100 của M0n |
| output notebook 13 **của từng model** (một bản mỗi model) | checkpoint |
| **output notebook 15 bản 2** | file điểm `qmvu_analysis/scores/`, bảng `per_query.pkl` (chia nửa, cụm, đặc trưng) |
| (không bắt buộc) output notebook 16 lần trước | dùng lại kết quả GPU nếu phải chạy lại |
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]
DEVICES = None             # None = mọi GPU
DO_GPU = True              # phần 5 và 6
ALLOW_CPU_SCORING = False  # chỉ dùng khi mô phỏng
MIN_N = 300                # cỡ nhóm tối thiểu (mỗi model) trên nửa khám phá cho luật hai phía; gộp 3 model dùng 3 x MIN_N
MIN_CL = 30
TOP_RULES = 8              # số luật mỗi phía được đóng băng
N_BOOT = 1000
CFG_MODEL = None

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
WORK = "/kaggle/working/qmvu_why"
os.makedirs(WORK, exist_ok=True)
print("WORK =", WORK)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("qmvu_analysis.py", "qmvu_why.py")),
        code("""
import torch, numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/working/bl_src")
import vidore_bl as bl, qmv_update as qmvu, qmvu_analysis as qa, qmvu_why as qw
for mod in (bl, qmvu, qa, qw):
    importlib.reload(mod)
print(bl.selftest()); print(qmvu.selftest()); print(qa.selftest()); print(qw.selftest())
print("qmvu_why VERSION", qw.VERSION, "| qmvu_analysis VERSION", qa.VERSION)
for i in range(torch.cuda.device_count()):
    print(f"cuda:{i}", torch.cuda.get_device_name(i), "| VRAM %.0f GB" % (torch.cuda.get_device_properties(i).total_memory / 1e9))
print("torch", torch.__version__, "| CPU:", os.cpu_count(), "| đĩa trống %.1f GB" % (shutil.disk_usage("/kaggle/working").free / 1e9))
if DEVICES is None:
    DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
print("DEVICES =", DEVICES)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 70)
pd.set_option("display.max_rows", 300)
"""),
        md("## 4. Tìm input"),
        code("""
CFG = copy.deepcopy(qmvu.CFG)
if CFG_MODEL:
    CFG["model"].update(CFG_MODEL)
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
assert all(V3.values()), "Thiếu ViDoRe v3: gắn qb-offline-core + qb-offline-eval"
CKPTS, PROC = {}, {}
for m in MODELS_TO_RUN:
    ck, notes = qa.find_checkpoints(m)
    for n in notes:
        print("  !", n)
    if "M0" not in ck or not all(s in ck for s in qa.SEEDS):
        print(f"{m}: THIẾU checkpoint — gắn output notebook 13 của {m}. BỎ model này."); continue
    CKPTS[m], PROC[m] = ck, qa.find_processor_dir(m)
    print(f"  {m:10s} " + " | ".join(f"{n} {c['file']}@{c['step']}" for n, c in ck.items()))
MODELS = list(CKPTS)
assert MODELS
with ThreadPoolExecutor(8) as ex:
    META = dict(zip(V3, ex.map(qa.load_v3_meta, V3.values())))
PQ = bl.find_paths(os.path.join("qmvu_analysis", "per_query.pkl"), max_depth=4, kind="file")
NB15 = None
for f in PQ:                                   # chỉ nhận bảng của notebook 15 BẢN 2 (có cột qgroup/cluster)
    t_ = pd.read_pickle(f)
    print("thấy", f, "| bản 2" if {"qgroup", "cluster", "split"} <= set(t_.columns) else "| bản 1 -> bỏ qua")
    if NB15 is None and {"qgroup", "cluster", "split"} <= set(t_.columns):
        NB15, PQ_USED = t_, f
assert NB15 is not None, "Thiếu per_query.pkl của notebook 15 BẢN 2 — gắn output notebook 15 bản 2"
print("dùng:", PQ_USED, "|", len(NB15), "hàng |", NB15.groupby("model").size().to_dict())
"""),
        md("## 5. Điểm rerank của notebook 15 (dùng lại) + chuẩn bị đơn vị"),
        code("""
UNITS = []
for m in MODELS:
    UNITS += qa.prepare_model(m, V3, META, WORK)
for u in UNITS:
    u["full_cost"] = len(u["qids"]) * os.path.getsize(u["pages"])
print(len(UNITS), "đơn vị | dùng lại điểm notebook 15:", qa.reuse_scores(WORK, UNITS))
miss = [f"{u['model']}/{u['name']}" for u in UNITS if not os.path.isfile(qa.score_file(WORK, u["model"], u["name"]))]
if miss:
    print("CHẤM LẠI (không thấy điểm notebook 15):", miss)
    assert ALLOW_CPU_SCORING or torch.cuda.is_available(), "thiếu điểm notebook 15 và không có GPU"
    print("exit code", qa.run_scoring(WORK, DEVICES, UNITS, {m: CKPTS[m] for m in MODELS}, CFG))
"""),
        md("""
## 6. GPU: soi bên trong (phần 5) + tìm trên toàn kho (phần 6)

Mỗi GPU một tiến trình. Với mỗi (model, corpus): chẩn đoán T của từng seed, điểm của **mọi trang** cho M0 / 3 seed / TA,
và 3 biến thể trên 100 ứng viên. **Kiểm tra:** điểm toàn kho tại 100 ứng viên phải trùng điểm notebook 15 (lệch ~1e-6).
"""),
        code("""
if DO_GPU:
    print("dùng lại kết quả GPU của lần trước:", qw.reuse_why(WORK, UNITS))
    t = time.time()
    codes = qw.run_why(WORK, DEVICES, UNITS, {m: CKPTS[m] for m in MODELS}, CFG)
    print(f"GPU: {(time.time() - t) / 60:.1f} phút | exit code {codes}")
    miss = [f"{u['model']}/{u['name']}" for u in UNITS if not os.path.isfile(qw.why_file(WORK, u["model"], u["name"]))]
    assert not miss, f"chưa xong: {miss}"
    CHK = {}
    for u in UNITS:
        w = np.load(qw.why_file(WORK, u["model"], u["name"]))
        CHK[(u["model"], u["name"])] = max(float(w[k]) for k in w.files if k.endswith("__check_maxdiff"))
    worst = max(CHK.values())
    print(f"lệch tối đa giữa điểm toàn kho (tại 100 ứng viên) và điểm notebook 15: {worst:.1e}")
    assert worst < 1e-3, "điểm toàn kho KHÔNG khớp cách chấm rerank — dừng, đừng diễn giải phần 5–6"
"""),
        md("## 7. Bảng theo câu hỏi (mọi thước đo) + kiểm tra khớp notebook 15"),
        code("""
t = time.time()
TAB = pd.concat([qw.unit_table(u, META, WORK) for u in UNITS], ignore_index=True)
key = ["model", "corpus", "qid"]
ALL = NB15.merge(TAB, on=key, how="inner", validate="one_to_one")
assert len(ALL) == len(NB15) == len(TAB), (len(ALL), len(NB15), len(TAB))
ALL = qw.add_seed_means(ALL)
for n in qa.CKPTS:
    if f"nd10_{n}" in ALL and f"nd_{n}" in ALL:
        print(f"   {n:8s} nDCG@10 tính lại − notebook 15: lệch tối đa {np.nanmax(np.abs(ALL[f'nd10_{n}'] - ALL[f'nd_{n}'])):.1e}")
        assert np.nanmax(np.abs(ALL[f"nd10_{n}"] - ALL[f"nd_{n}"])) < 1e-9
for k in ("nd10", "rec10", "hit1", "all10"):
    ALL[f"lab_{k}"] = qw.label_by_sign(ALL, k)
ALL.to_pickle(os.path.join(WORK, "why_per_query.pkl"))
print(f"{len(ALL)} hàng | {time.time() - t:.0f}s")
"""),
        md("""
## 8. PHẦN 1 — Nhiều thước đo (rerank 100 ứng viên của M0n)

`rec100` là **trần**: tỉ lệ trang đúng nằm trong 100 ứng viên, giống nhau cho mọi checkpoint vì chỉ xếp lại. `all10`: mọi
trang đúng của câu hỏi đều có trong 10 trang đầu. CI theo cụm câu hỏi.
"""),
        code("""
MT = qw.metric_table(ALL, N_BOOT)
show = ["hit1", "mrr", "nd10", "rec5", "rec10", "rec20", "rec100", "all10", "all20", "rprec", "ap"]
for m in MODELS:
    x = MT[(MT.model == qa.LABEL[m]) & MT["thước đo"].isin(show)]
    print(f"\\n=== {qa.LABEL[m]} ==="); display(x.drop(columns=["model", "cách xếp"]).round(2))
"""),
        md("""
## 9. PHẦN 2 — Nhãn đúng/sai theo nhiều thước đo

Nhãn của mỗi câu: **tốt hơn** = cả 3 seed hơn M0; **tệ hơn** = cả 3 seed kém M0; **không đổi**; **lẫn lộn**.
Bảng chéo cho biết các thước đo có đồng ý với nhau không.
"""),
        code("""
LAB = {}
for m in MODELS:
    d = ALL[ALL.model == m]
    LAB[m] = pd.DataFrame({k: d[f"lab_{k}"].value_counts() for k in ("nd10", "rec10", "hit1", "all10")}).fillna(0).astype(int)
    print(f"\\n=== {qa.LABEL[m]}: số câu theo nhãn ==="); display(LAB[m])
    print("ΔnDCG@10 (hàng) × ΔRecall@10 (cột):"); display(pd.crosstab(d.lab_nd10, d.lab_rec10))
    print("ΔnDCG@10 (hàng) × lấy-đủ@10 (cột):"); display(pd.crosstab(d.lab_nd10, d.lab_all10))
"""),
        md("""
## 10. PHẦN 6 — Tìm trên TOÀN KHO

So với rerank: QMVU có lấy được trang đúng mà M0n **không** đưa vào 100 ứng viên không (`full_new100`)?
M0 toàn kho phải gần như trùng M0n (khác biệt chỉ do cách đệm của MTEB).
"""),
        code("""
if DO_GPU:
    FT = qw.metric_table(ALL, N_BOOT, prefixes=("full_",))
    for m in MODELS:
        x = FT[(FT.model == qa.LABEL[m]) & FT["thước đo"].isin(["hit1", "nd10", "rec10", "rec20", "rec50", "rec100", "all20", "all100"])]
        print(f"\\n=== {qa.LABEL[m]}: toàn kho ==="); display(x.drop(columns=["model", "cách xếp"]).round(2))
        d = ALL[ALL.model == m]
        print("  toàn kho vs rerank (M0): rec100 {:.2f} vs {:.2f} | QMVU TB: rec100 toàn kho {:.2f} | trang đúng mới ngoài 100 ứng viên: "
              "M0 {:.2f}% | QMVU {:.2f}% | TA {:.2f}% (tỉ lệ trên tổng số trang đúng)".format(
              100 * d.full_rec100_M0.mean(), 100 * d.rec100_M0.mean(), 100 * d.full_rec100_Q.mean(),
              100 * d.full_new100_M0.mean(), 100 * d.full_new100_Q.mean(), 100 * d.full_new100_TA_s0.mean()))
"""),
        md("""
## 11. PHẦN 5a — Bật / tắt từng thành phần (can thiệp trực tiếp, trên 100 ứng viên)

| Biến thể | q′ | T |
|---|---|---|
| đầy đủ (QMVU) | của mạng | riêng từng câu |
| chỉ q′ | của mạng | I |
| chỉ T | q gốc | riêng từng câu |
| q′ + T trung bình | của mạng | **trung bình** T trên mọi câu của corpus (bỏ phần riêng-theo-câu) |

Nếu "chỉ T" hại gần bằng "đầy đủ" thì thủ phạm là T; nếu "q′ + T trung bình" tốt hơn "đầy đủ" thì phần **riêng theo câu hỏi** của T đang gây hại.
"""),
        code("""
if DO_GPU:
    rows = []
    for m in MODELS:
        d = ALL[ALL.model == m]
        for k in ("nd10", "rec10", "hit1", "all10"):
            for name, col in [("đầy đủ (QMVU)", f"{k}_Q")] + [(qw.ABL[a], f"abl_{a}_{k}_Q") for a in qw.ABL] + [("TA", f"{k}_TA_s0")]:
                if col not in d:
                    continue
                mu, lo, hi = qa.cluster_ci((d[col] - d[f"{k}_M0"]).values, d.cluster.values, N_BOOT)
                rows.append({"model": qa.LABEL[m], "thước đo": k, "biến thể": name, "Δ so với M0": 100 * mu, "CI95": qa._ci(lo, hi)})
    ABLT = pd.DataFrame(rows)
    display(ABLT.pivot_table(index=["model", "biến thể"], columns="thước đo", values="Δ so với M0", sort=False).round(2))
    display(ABLT[ABLT["thước đo"] == "nd10"].round(2))
"""),
        md("""
## 12. PHẦN 5b — Kính T trông như thế nào?

`tdev` = ‖T − I‖ / ‖I‖ (0 = kính không độ). `spec` = phần **riêng theo câu hỏi** / tổng độ lệch khỏi I (0 = mọi câu dùng
chung một kính, như TA). `erank` = số chiều hiệu dụng (128 = không bỏ chiều nào). `qshift` = 1 − cos(q′, q) trung bình.
Bảng hồi quy: các đặc điểm của kính có đi kèm ΔnDCG không (**liên quan**, đã giữ cố định ngôn ngữ, corpus, độ dài…).
"""),
        code("""
if DO_GPU:
    rows = []
    for m in MODELS:
        d = ALL[ALL.model == m]
        for s in qa.SEEDS:
            rows.append({"model": qa.LABEL[m], "seed": s, **{k: d[f"diag_{k}_{s}"].mean() for k in ("tdev", "spec", "erank", "cond", "qshift")}})
    display(pd.DataFrame(rows).round(3))
    DIAG_REG = {}
    for m in MODELS:
        t_, n_, G_ = qw.regress(ALL[ALL.model == m], extra=[("diag_tdev_Q", "độ lệch T khỏi I"), ("diag_spec_Q", "phần riêng-theo-câu của T"),
                                                           ("diag_qshift_Q", "độ dịch q′")])
        DIAG_REG[m] = t_
        print(f"\\n=== {qa.LABEL[m]}: ΔnDCG@10 (điểm) theo đặc điểm của kính, n = {n_}, {G_} cụm ===")
        display(t_[t_.index.str.contains("T |q′|T khỏi", regex=True)].round(3))
"""),
        md("""
## 13. PHẦN 5c — Mảnh từ nào gây thắng, mảnh từ nào gây thua?

Với mỗi câu W3 (QMVU thắng, so trang đúng với trang M0n xếp đầu) và L3 (QMVU thua, so trang đúng với trang QMVU_s0 xếp
đầu): hiệu điểm "trang đúng − trang đối thủ" thay đổi bao nhiêu khi đổi M0 → QMVU_s0, **tách theo loại mảnh từ**. Tổng
các loại = thay đổi của cả trang. Phân loại mảnh từ là **thô** (danh sách hư từ ngắn cho 6 ngôn ngữ).
Bảng cuối: kính làm điểm khớp của từng loại mảnh trên trang đúng đổi ra sao (mọi câu, mẫu 3.000 câu mỗi model).
"""),
        code("""
LAYS, DEC, SCALE = {}, {}, {}
for m in MODELS:
    try:
        LAYS[m] = qa.Layouts(m, PROC[m]) if PROC[m] else None
    except Exception as e:
        print(m, "không nạp được processor:", str(e)[:150]); LAYS[m] = None
    d = ALL[ALL.model == m]
    for name, mask, col in (("W3 (QMVU thắng)", d.win3.values, 1), ("L3 (QMVU thua)", d.loss3.values, 3)):
        dd = qw.token_decomp(d, WORK, LAYS[m], mask, col)
        DEC[(m, name)] = qw.decomp_table(dd, N_BOOT) if len(dd) else None
        print(f"\\n=== {qa.LABEL[m]} — {name}: {len(dd)} câu; đóng góp vào thay đổi hiệu điểm (đúng − đối thủ), điểm cos × 100 ===")
        if DEC[(m, name)] is not None:
            display(DEC[(m, name)].round(3))
    SCALE[m] = qw.class_scale(d, WORK, LAYS[m])
    print(f"--- {qa.LABEL[m]}: điểm khớp của từng loại mảnh trên trang đúng ---"); display(SCALE[m].round(3))
"""),
        md("""
## 14. PHẦN 3 — Luật HAI PHÍA (ΔnDCG@10, TB 3 seed)

θ = Δ của nhóm − Δ của phần còn lại. **ít hại hơn**: θ > 0 (QMVU đỡ tệ hơn mức chung, hoặc thắng thật nếu `TB nhóm` > 0);
**hại nặng hơn**: θ < 0. Chọn `TOP_RULES` luật mỗi phía trên nửa khám phá theo θ / sai số (theo cụm), ghi file, rồi mới đo
trên nửa kiểm chứng. `xác nhận` = p chỉnh Holm (trên mọi luật của bảng) < 0,05 **và** cùng dấu với lúc khám phá.
"""),
        code("""
RULES2, VAL2 = {}, {}
for key, d in [(m, ALL[ALL.model == m]) for m in MODELS] + [("gộp 3 model", ALL)]:
    RULES2[key] = qw.search_rules_2side(d, "d_nd10", MIN_N * (len(MODELS) if key == "gộp 3 model" else 1), MIN_CL, TOP_RULES)
qmvu.write_json(os.path.join(WORK, "rules2_frozen.json"), dict(created=time.time(), version=qw.VERSION, min_n=MIN_N, min_cl=MIN_CL,
                                                              rules=qa._json_safe(RULES2)))
print("ĐÃ ĐÓNG BĂNG luật hai phía vào", os.path.join(WORK, "rules2_frozen.json"))
FROZEN2 = qmvu.read_json(os.path.join(WORK, "rules2_frozen.json"))["rules"]
for key, d in [(m, ALL[ALL.model == m]) for m in MODELS] + [("gộp 3 model", ALL)]:
    VAL2[key] = qw.validate_rules_2side(d, FROZEN2[key], "d_nd10", n_boot=N_BOOT)
    print(f"\\n=== {qa.LABEL.get(key, key)}: đã thử {FROZEN2[key]['ít hại hơn'][0]['n_tried'] if FROZEN2[key]['ít hại hơn'] else 0} luật ===")
    display(VAL2[key].round(3))
    ok = VAL2[key][VAL2[key]["xác nhận"]] if len(VAL2[key]) else VAL2[key]
    print(f"   -> {len(ok)} luật được xác nhận:", "; ".join(f"[{r['phía']}] {r['luật']} (θ {r['θ kiểm chứng']:+.2f}, nhóm {r['TB nhóm (Δ nDCG@10)']:+.2f})"
                                                      for _, r in ok.iterrows()) or "không có")
"""),
        md("""
## 15. PHẦN 4 — Tách nguyên nhân bằng hồi quy (ΔnDCG@10 TB 3 seed, đơn vị: điểm)

- **Bảng A** (mọi câu): ngôn ngữ, corpus, độ dài câu, độ chắc của M0, số trang đúng, loại câu… cùng lúc. Hệ số = khác biệt
  khi các biến khác giữ nguyên. Đặc trưng số đã chuẩn hoá (hệ số = tác động của +1 độ lệch chuẩn).
- **Bảng B** (trong cùng một câu hỏi): trừ trung bình của 6 bản dịch, nên **nội dung câu hỏi, trang đúng, corpus được giữ cố
  định**; chỉ còn ngôn ngữ, độ dài (token hoá khác nhau theo ngôn ngữ) và độ chắc của M0.
"""),
        code("""
REG = {}
for m in MODELS:
    d = ALL[ALL.model == m]
    REG[(m, "A")] = qw.regress(d)
    REG[(m, "B")] = qw.regress(d, fe=True)
    for k, title in (("A", "mọi câu"), ("B", "trong cùng một câu hỏi (6 bản dịch)")):
        t_, n_, G_ = REG[(m, k)]
        print(f"\\n=== {qa.LABEL[m]} — Bảng {k}: {title} | n = {n_}, {G_} cụm ==="); display(t_.round(3))
"""),
        md("## 16. Lưu tổng hợp"),
        code("""
def _t(df):
    return None if df is None else json.loads(df.to_json(force_ascii=False))
summary = dict(version=qw.VERSION, models=MODELS, metrics=json.loads(MT.to_json(orient="records", force_ascii=False)),
               labels={m: _t(v) for m, v in LAB.items()}, rules=FROZEN2, rules_validation={k: _t(v) for k, v in VAL2.items()},
               regression={f"{m}|{k}": _t(v[0]) for (m, k), v in REG.items()})
if DO_GPU:
    summary.update(full=json.loads(FT.to_json(orient="records", force_ascii=False)),
                   ablation=json.loads(ABLT.to_json(orient="records", force_ascii=False)),
                   check_maxdiff={f"{m}|{c}": v for (m, c), v in CHK.items()},
                   token_decomp={f"{m}|{n}": _t(v) for (m, n), v in DEC.items()}, class_scale={m: _t(v) for m, v in SCALE.items()},
                   diag_regression={m: _t(v) for m, v in DIAG_REG.items()})
qmvu.write_json(os.path.join(WORK, "summary16.json"), qa._json_safe(summary))
print("đã lưu", os.path.join(WORK, "summary16.json"), "|", os.path.join(WORK, "why_per_query.pkl"))
print(f"Tổng thời gian {(time.time() - T0) / 3600:.2f} giờ")
"""),
    ]


ANALYSIS_SETUP = """
import torch, numpy as np, pandas as pd
sys.path.insert(0, "/kaggle/working/bl_src")
import vidore_bl as bl, qmv_update as qmvu, qmvu_analysis as qa, qmvu_why as qw, qmvu_probe as qp
for mod in (bl, qmvu, qa, qw, qp):
    importlib.reload(mod)
print(bl.selftest()); print(qmvu.selftest()); print(qa.selftest()); print(qw.selftest()); print(qp.selftest())
print("qmvu_probe VERSION", qp.VERSION, "| qmvu_analysis VERSION", qa.VERSION)
print("torch", torch.__version__, "| GPU:", torch.cuda.device_count(), "| CPU:", os.cpu_count(),
      "| đĩa trống %.1f GB" % (shutil.disk_usage("/kaggle/working").free / 1e9))
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 80)
pd.set_option("display.max_rows", 300)
"""

FIND_NB15 = """
PQ = bl.find_paths(os.path.join("qmvu_analysis", "per_query.pkl"), max_depth=4, kind="file")
NB15 = None
for f in PQ:                                   # chỉ nhận bảng của notebook 15 BẢN 2 (có cột qgroup/cluster)
    t_ = pd.read_pickle(f)
    print("thấy", f, "| bản 2" if {"qgroup", "cluster", "split"} <= set(t_.columns) else "| bản 1 -> bỏ qua")
    if NB15 is None and {"qgroup", "cluster", "split"} <= set(t_.columns):
        NB15, PQ_USED = t_, f
assert NB15 is not None, "Thiếu per_query.pkl của notebook 15 BẢN 2 — gắn output notebook 15 bản 2"
print("dùng:", PQ_USED, "|", len(NB15), "hàng |", NB15.groupby("model").size().to_dict())
"""


def probe_nb():
    """Notebook 17 (A): soi tiếp, CHỈ CPU, không train, không chấm lại."""
    return [
        md("""
# Notebook 17 — QMV-Update: soi tiếp (A) — chỉ CPU, không train

**Vì sao có notebook này.** Notebook 16 cho thấy: (1) mọi điểm khớp của QMVU bị nén đều còn khoảng cos(q′, q) lần,
(2) QMVU hại nặng nhất ở câu M0 kém chắc, (3) phần 5c (mảnh từ) bị lẫn hiệu ứng nén nên không đọc được, (4) LT2 chưa được
kiểm trực tiếp. Notebook này dùng lại **file điểm của notebook 15** (không chấm lại, **không cần GPU**).

| Phần | Câu hỏi | Cách làm |
|---|---|---|
| A1 | Phần thay đổi của QMVU có mang thông tin về trang đúng không, hay **như nhiễu**? Luật "M0 kém chắc thì hại" có phải chỉ là hiệu ứng chung của mọi thay đổi? | Mỗi câu: điểm QMVU = a + c·(điểm M0) + **phần dư**. Đối chứng: giữ a + c·M0, **xáo** phần dư giữa 100 ứng viên của câu đó ({N_PERM} lần) — cùng độ lớn, nhưng không còn gắn với trang nào |
| A2 | Bỏ phần nén đi rồi, **loại mảnh từ nào** gánh phần thay đổi làm đảo thứ tự? (sửa phần 5c của nb16) | e_i = Δ(trang đúng − đối thủ) của QMVU − c·Δ của M0, cộng theo loại mảnh |
| A3 | **LT2**: QMVU có giảm khớp nhầm vào **header/footer** không? | Tỉ lệ token câu hỏi khớp vào dải 10% trên cùng / dưới cùng của trang, trên trang sai hạng 1 của M0 và trang đúng |

**Tiêu chí ĐẶT TRƯỚC (ghi trước khi chạy, không đổi sau khi xem số):**

- **A1.** "thật − đối chứng" (nDCG@10, CI theo cụm): CI chứa 0 → phần dư của QMVU **như nhiễu**; CI dưới 0 → **tệ hơn
  nhiễu**; CI trên 0 → có thông tin hữu ích nhưng không bù được. Nếu đối chứng **cũng** cho nhóm M0 kém chắc (Q1 của
  điểm hạng 1) hại hơn nhóm chắc (Q4), với CI dưới 0, thì luật của nb16 là **hiệu ứng chung**, không riêng QMVU.
- **A2.** LT1 ("nhấn chiều phân biệt", ví dụ 2023 vs 2021) dự đoán: ở nhóm QMVU thắng (W3), phần dư dồn vào **số và từ
  nội dung**: "mỗi mảnh: nội dung − còn lại" > 0 với CI trên 0. Dấu của **tổng** do cách chọn nhóm W3/L3 quyết định → không đọc.
- **A3 (dải 10%).** LT2 **ĐƯỢC ỦNG HỘ** ở một model khi: (a) trang sai của M0 khớp vào dải đầu/cuối **nhiều hơn** trang đúng;
  (b) QMVU **giảm** khớp vào dải đó trên trang sai, và giảm nhiều hơn trên trang đúng; (c) câu có trang sai dựa vào dải
  đầu/cuối nhiều nhất (25% trên cùng) được QMVU giúp nhiều hơn (ΔnDCG@10). Mọi CI không chứa 0. **BÁC** khi (a) đúng nhưng
  (b) hoặc (c) có CI ở phía ngược. Còn lại: không kết luận. Kết luận chung cần **≥ 2/3 model**.

**Lưu ý trung thực:** các phép so ở đây là **mô tả** trên model đã train, không thay được thí nghiệm train (notebook 18).
QMVU của ColQwen là `last.pt` (VERSION 1), của ColPali/ColSmol là `best.pt`, như notebook 15/16.

**Chạy với:** Accelerator **None (CPU)** là đủ, **Internet OFF**. Ước lượng 20–60 phút (**chỉ là ước lượng**, chưa đo).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core`, `qb-offline-eval` | qrels, câu hỏi, cỡ ảnh trang; processor ColQwen; wheels |
| `colpali-colsmol` | processor ColPali / ColSmol |
| output notebook 11 | top-100 của M0n, số token mỗi trang |
| **output notebook 15 bản 2** | file điểm `qmvu_analysis/scores/` (điểm, token-level), `per_query.pkl` |
""".replace("{N_PERM}", "20")),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]
N_PERM = 20                # số lần xáo phần dư cho mỗi câu (A1)
N_BOOT = 1000
DO_A2, DO_A3 = True, True

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
WORK = "/kaggle/working/qmvu_probe"
os.makedirs(WORK, exist_ok=True)
print("WORK =", WORK)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("qmvu_analysis.py", "qmvu_why.py", "qmvu_probe.py")),
        code(ANALYSIS_SETUP),
        md("## 4. Tìm input"),
        code("""
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
assert all(V3.values()), "Thiếu ViDoRe v3: gắn qb-offline-core + qb-offline-eval"
with ThreadPoolExecutor(8) as ex:
    META = dict(zip(V3, ex.map(qa.load_v3_meta, V3.values())))
""" + FIND_NB15 + """
MODELS = [m for m in MODELS_TO_RUN if m in set(NB15["model"])]
PROC = {m: qa.find_processor_dir(m) for m in MODELS}
print("MODELS =", MODELS, "| processor:", {m: bool(p) for m, p in PROC.items()})
assert MODELS
"""),
        md("## 5. File điểm của notebook 15 (dùng lại, KHÔNG chấm lại)"),
        code("""
UNITS = []
for m in MODELS:
    UNITS += qa.prepare_model(m, V3, META, WORK)
print(len(UNITS), "đơn vị | dùng lại điểm notebook 15:", qa.reuse_scores(WORK, UNITS))
miss = [f"{u['model']}/{u['name']}" for u in UNITS if not os.path.isfile(qa.score_file(WORK, u["model"], u["name"]))]
assert not miss, f"Thiếu file điểm notebook 15 cho {miss} — gắn output notebook 15 bản 2 (notebook này không chấm lại)"
"""),
        md("""
## 6. A1 — QMVU = a + c·M0 + phần dư; đối chứng "nhiễu cùng cỡ"

`c` = độ nén thang điểm của QMVU so với M0 (1 = không nén); `R²` = phần điểm QMVU chỉ là M0 co giãn;
`phần dư / độ trải M0` = độ lớn phần dư đo theo thang của M0. **Δ đối chứng** = M0 cộng phần dư đã xáo (TB {N_PERM} lần).
""".replace("{N_PERM}", "20")),
        code("""
t = time.time()
TAB = qp.add_probe_means(pd.concat([qp.probe_unit(u, META, WORK, N_PERM) for u in UNITS], ignore_index=True))
keep = ["model", "corpus", "qid", "row", "text", "lang", "cluster", "split", "m0_s1", "m0_gap12", "hit_M0", "top_M0",
        "m0n_top1", "gold_pid", "d_nd", "d_hit", "win3", "loss3"]
ALL = TAB.merge(NB15[keep], on=["model", "corpus", "qid"], how="inner", validate="one_to_one", suffixes=("", "_nb15"))
assert len(ALL) == len(TAB) == int(NB15["model"].isin(MODELS).sum()), (len(ALL), len(TAB))
assert (ALL["row"] == ALL["row_nb15"]).all()
dmax = float(np.nanmax(np.abs(ALL["d_nd10"] - ALL["d_nd"])))
print(f"{len(ALL)} câu | ΔnDCG@10 tính lại − notebook 15: lệch tối đa {dmax:.1e} | {time.time() - t:.0f}s")
assert dmax < 1e-9, "không khớp notebook 15 — dừng"
FIT = qp.fit_table(ALL)
print("\\n=== Độ nén c, R², độ lớn phần dư (theo từng câu, trên 100 ứng viên) ==="); display(FIT.round(3))
CTL = qp.control_table(ALL, N_BOOT)
print("\\n=== Thật so với đối chứng 'nhiễu cùng cỡ' (TB 3 seed, đơn vị: điểm) ==="); display(CTL.round(2))
GS1, GG = qp.gradient_test(ALL, "m0_s1", n_boot=N_BOOT), qp.gradient_test(ALL, "m0_gap12", n_boot=N_BOOT)
print("\\n=== Độ dốc theo độ chắc của M0 (Q1 = 25% thấp nhất − Q4 = 25% cao nhất), ΔnDCG@10 ==="); display(GS1.round(2))
print("--- theo khoảng cách hạng 1–2 của M0 ---"); display(GG.round(2))
QS1, QG = qp.by_quartile(ALL, "m0_s1"), qp.by_quartile(ALL, "m0_gap12")
print("\\n=== Theo 4 nhóm điểm hạng 1 của M0 ==="); display(QS1.round(2))
print("=== Theo 4 nhóm khoảng cách hạng 1–2 của M0 ==="); display(QG.round(2))
A1_VERDICT = qp.a1_verdict(CTL, GS1)
print("\\n=== KẾT LUẬN A1 (tiêu chí đặt trước) ===")
for line in A1_VERDICT:
    print(" -", line)
ALL.to_pickle(os.path.join(WORK, "probe_per_query.pkl"))
"""),
        md("""
## 7. A2 — Mảnh từ nào gánh phần dư (đã bỏ phần nén)

W3: QMVU thắng ở cả 3 seed, đối thủ = trang hạng 1 của M0n. L3: QMVU thua ở cả 3 seed, đối thủ = trang hạng 1 của QMVU_s0.
`góp` = phần của loại mảnh trong (phần dư trang đúng − phần dư đối thủ); `mỗi mảnh` = TB trên một mảnh của loại đó.
Dòng `tổng thô (như nb16)` để thấy hiệu ứng nén lớn cỡ nào. **Không đọc dấu của tổng** (do cách chọn nhóm).
"""),
        code("""
LAYS, DEC2 = {}, {}
for m in MODELS:
    try:
        LAYS[m] = qa.Layouts(m, PROC[m]) if PROC[m] else None
    except Exception as e:
        print(m, "không nạp được processor:", str(e)[:150]); LAYS[m] = None
if DO_A2:
    for m in MODELS:
        d = ALL[ALL.model == m]
        for name, mask, col in (("W3 (QMVU thắng)", d.win3.values.astype(bool), 1), ("L3 (QMVU thua)", d.loss3.values.astype(bool), 3)):
            dd = qp.token_decomp_adj(d, WORK, LAYS[m], mask, col)
            DEC2[(m, name)] = qp.decomp_adj_table(dd, N_BOOT) if len(dd) else None
            print(f"\\n=== {qa.LABEL[m]} — {name}: {len(dd)} câu; c TB {dd['c'].mean() if len(dd) else float('nan'):.3f} "
                  "(điểm cos × 100) ===")
            if DEC2[(m, name)] is not None:
                display(DEC2[(m, name)].round(3))
"""),
        md("""
## 8. A3 — LT2: khớp vào dải đầu / cuối trang (header/footer, 10% chiều cao)

Chỉ xét câu M0 **sai** ở hạng 1. `hf` = tỉ lệ token câu hỏi (bỏ tiền tố và token đệm) có ô khớp tốt nhất nằm trong dải;
`token không phải ảnh` = khớp vào token văn bản của trang (cũng là vùng "không liên quan"). Tỉ lệ ngẫu nhiên = phần ô ảnh
nằm trong dải.
"""),
        code("""
if DO_A3:
    t = time.time()
    SIZES = {}
    for c in bl.CORPORA:
        x = ALL[ALL.corpus == c]
        SIZES[c] = qa.page_sizes(V3[c], set(x["gold_pid"].dropna()) | set(x["m0n_top1"].dropna()))
    MG, MST = qp.margin_table(ALL, UNITS, WORK, LAYS, SIZES)
    print(f"ánh xạ ô -> vị trí: {MST['ok']}/{MST['pages']} trang khớp số token | {time.time() - t:.0f}s")
    A3 = ALL.merge(MG, on=["model", "corpus", "qid"], how="left", validate="one_to_one")
    LT2 = qp.lt2_tests(A3, N_BOOT)
    display(LT2[[c for c in LT2.columns if not c.startswith("_")]].set_index("model").T)
    LT2_VERDICT = qp.lt2_verdict(LT2)
    print("\\n=== KẾT LUẬN A3 / LT2 (tiêu chí đặt trước) ===")
    for line in LT2_VERDICT:
        print(" -", line)
    A3.to_pickle(os.path.join(WORK, "probe_per_query.pkl"))
"""),
        md("## 9. Lưu tổng hợp"),
        code("""
def _t(df):
    return None if df is None else json.loads(df.to_json(force_ascii=False))
summary = dict(version=qp.VERSION, models=MODELS, n_perm=N_PERM, band=qp.BAND, fit=_t(FIT), control=_t(CTL),
               gradient_s1=_t(GS1), gradient_gap=_t(GG), quart_s1=_t(QS1), quart_gap=_t(QG), a1_verdict=A1_VERDICT,
               decomp={f"{m}|{n}": _t(v) for (m, n), v in DEC2.items()})
if DO_A3:
    summary.update(lt2=_t(LT2[[c for c in LT2.columns if not c.startswith("_")]]), lt2_verdict=LT2_VERDICT, mapping=MST)
qmvu.write_json(os.path.join(WORK, "summary17.json"), qa._json_safe(summary))
print("đã lưu", os.path.join(WORK, "summary17.json"))
print(f"Tổng thời gian {(time.time() - T0) / 3600:.2f} giờ")
"""),
    ]


REF_NB16 = {"colqwen2.5": dict(qshift=0.544, tdev=0.204, spec=0.116, erank=126.0),
            "colpali": dict(qshift=0.426, tdev=0.212, spec=0.136, erank=125.9),
            "colsmol": dict(qshift=0.207, tdev=0.248, spec=0.226, erank=126.0)}


def tau_nb(model, short):
    """Notebook 18 (B): train 4 biến thể để kiểm giả thuyết "q′ thay nhiệt độ" và lõi QuARI "chỉ T"."""
    ref = REF_NB16[model]
    return [
        md(f"""
# Notebook 18 — QMV-Update: kiểm "q′ thay nhiệt độ" và lõi QuARI "chỉ T" — **{LABEL[model]}**

**Bối cảnh (notebook 16, số đo thật).** Ở bản đã train (τ = 0,02), mạng đẩy q′ lệch xa câu hỏi gốc (cos(q′, q) ≈ 0,46 /
0,58 / 0,80 cho ColQwen / ColPali / ColSmol) rồi dùng T để bù lại; mọi điểm khớp bị nén đều còn khoảng cos(q′, q) lần,
tương đương **tăng nhiệt độ τ** khi train. Phần "T riêng cho từng câu" (lõi QuARI) chỉ chiếm 10–24% độ lệch của T và gần
như không được dùng. **Giả thuyết H_τ (chưa kiểm):** τ = 0,02 (lệch QuARI, QuARI dùng 0,07) khiến mạng đi đường vòng này,
và đường vòng gây hại.

**4 GPU = 4 lần train, đều seed 0** (cùng dữ liệu, cùng thứ tự batch với QMVU_s0 / TA_s0 của notebook 13):

| Lần chạy | q′ | T | τ | Kiểm điều gì |
|---|---|---|---|---|
| `QMVU_tau07_s0` | học (như QMVU) | riêng từng câu | **0,07** (như QuARI) | H_τ |
| `QT_tau02_s0` | **= q** (không học) | riêng từng câu | 0,02 | lõi QuARI, không có đường vòng q′ |
| `QT_tau07_s0` | **= q** | riêng từng câu | **0,07** | lõi QuARI ở τ của QuARI |
| `TA_tau07_s0` | = q | **một T chung** | **0,07** | đối chứng công bằng cho `QT_tau07` |

Đã có sẵn (đọc từ output notebook 15 bản 2, cùng cách chấm): QMVU τ = 0,02 (3 seed) và TA τ = 0,02.

**Tiêu chí ĐẶT TRƯỚC (ghi trước khi chạy, không đổi sau khi xem số).** Mọi Δ là Bảng 1 (6 ngôn ngữ), CI theo cụm câu hỏi.

- **H_τ.** P1 (hết đường vòng): `QMVU_tau07` có c trung vị ≥ 0,85 (c = độ nén điểm so với M0) **và** qshift ≤ 0,5 × qshift
  của QMVU τ = 0,02 (nb16: {f"{ref['qshift']:.3f}".replace('.', ',')}). P2 (hết hại vì thế): Δ(`QMVU_tau07` − QMVU_s0 τ = 0,02) có cận dưới CI > 0.
  P1 + P2 → ủng hộ H_τ; P1 mà không P2 → cái hại không (chỉ) do đường vòng q′; không P1 → bác H_τ.
- **Lõi QuARI (T riêng từng câu).** Với mỗi `QT`: **ĐẠT** khi Δ(QT − M0) ≥ +0,5 điểm, cận dưới CI > 0, thắng ≥ 4/8 corpus
  (ngưỡng gốc của dự án) **và** QT − TA cùng τ có cận dưới CI > 0. Nếu chỉ hơn M0 mà không hơn TA: chưa chứng minh được
  phần "riêng từng câu".
- **Một seed mỗi ô** → so với độ lệch giữa 3 seed cũ (in ra ở mục 8). Kết luận chung về lý thuyết cần **≥ 2/3 model**.

**Chỗ lệch so với QuARI (nêu rõ):** `QT` **bỏ q′** (QuARI có sinh q′) — cố ý, để tách riêng T; τ = 0,07 **khớp** QuARI;
còn lại như QMV-Update: multi-vector (q′ riêng từng token, MaxSim), hạng 128, T = I lúc đầu, token U/V không khởi tạo 0,
batch 32, σ = 0,1, lặp L = 4 (giả định), dữ liệu nhỏ hơn paper nhiều.
**Lệch train / test:** dữ liệu train chỉ tiếng Anh (như 3 model gốc), bài test 6 ngôn ngữ; lĩnh vực tài liệu khác ViDoRe v3;
chưa kiểm trang gần trùng giữa train và test.

**Chạy với:** GPU **L4 ×4**, **Internet OFF**. Ước lượng 45–75 phút nếu dùng lại tài nguyên của notebook 13, thêm khoảng
30 phút nếu không (**chỉ là ước lượng**, chưa đo).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core`, `qb-offline-eval` | wheels, qrels |
| output `12_qmvu_encode_{short}` | vector dữ liệu train của {LABEL[model]} |
| output notebook 11 | vector 8 corpus ViDoRe v3 + top-100 của M0n |
| output `13_qmvu_train_eval_{short}` | dùng lại `resources.json` + `pca.pt` (khỏi đào negative lại), log train cũ |
| **output notebook 15 bản 2** | nDCG theo câu của QMVU / TA cũ, cụm câu hỏi (cho CI), điểm cũ (để tính độ nén c) |
"""),
        md("## 1. Cấu hình"),
        code(f"""
MODEL = "{model}"
DEVICES = None             # None = mọi GPU
TIME_BUDGET_HOURS = 11.5
SMOKE = False              # True: 20 bước, 1 corpus — chỉ để bắt lỗi, số KHÔNG có ý nghĩa
EVAL_LAST = True           # chấm thêm last.pt (ColQwen cũ chỉ có last.pt -> so cùng loại checkpoint)
N_BOOT = 2000
RUNS = [["QMVU", 0, dict(train=dict(tau=0.07)), "QMVU_tau07_s0"],
        ["QT", 0, {{}}, "QT_tau02_s0"],
        ["QT", 0, dict(train=dict(tau=0.07)), "QT_tau07_s0"],
        ["TA", 0, dict(train=dict(tau=0.07)), "TA_tau07_s0"]]
REF_NB16 = {json.dumps(ref)}   # số đo notebook 16 của QMVU_s0 (τ = 0,02), cùng định nghĩa
OVERRIDES = dict()

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
T0 = time.time(); DEADLINE = T0 + TIME_BUDGET_HOURS * 3600
WORK = f"/kaggle/working/qmvu_runs{{'_smoke' if SMOKE else ''}}/{{MODEL}}"
os.makedirs(WORK, exist_ok=True)
print("MODEL =", MODEL, "| WORK =", WORK, "| SMOKE =", SMOKE)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("qmvu_analysis.py", "qmvu_why.py", "qmvu_probe.py")),
        code(SETUP + """
import numpy as np, pandas as pd
import qmvu_analysis as qa, qmvu_why as qw, qmvu_probe as qp
for mod in (qa, qw, qp):
    importlib.reload(mod)
print(qa.selftest()); print(qp.selftest())
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
"""),
        md("## 4. Tìm input"),
        code("""
CFG = copy.deepcopy(qmvu.CFG)
for k, v in OVERRIDES.items():
    CFG[k].update(v)
EVAL_CORPORA = list(bl.CORPORA)
if SMOKE:
    CFG["train"].update(steps=20, eval_every=10, val_q=32, log_every=5)
    EVAL_CORPORA = ["hr"]
CFG["runs"] = RUNS
CFG["eval"]["save_scores"] = True
NAMES = [qmvu.run_spec(r)["name"] for r in RUNS]
TRAIN_DIRS = [os.path.dirname(p) for p in bl.find_paths(os.path.join("qmvu_enc", MODEL, "train", "DONE.json"), max_depth=4, kind="file")
              + bl.find_paths(os.path.join("qmvu_enc_smoke", MODEL, "train", "DONE.json"), max_depth=4, kind="file")]
assert TRAIN_DIRS, f"Thiếu output notebook 12 của {MODEL} (qmvu_enc/{MODEL}/train/DONE.json)"
TRAIN_DIR = TRAIN_DIRS[0]
MAN = qmvu.read_json(os.path.join(TRAIN_DIR, "manifest.json"))
print("dữ liệu train:", TRAIN_DIR, "| fingerprint", MAN["fingerprint"])
V3 = {c: bl.find_v3_dir(c) for c in EVAL_CORPORA}
assert all(V3.values()), "Thiếu ViDoRe v3 (qrels): gắn qb-offline-core + qb-offline-eval"
""" + FIND_NB15 + """
OLD = NB15[NB15["model"] == MODEL].copy()
assert len(OLD), f"per_query.pkl không có {MODEL}"
SC15 = {c: (bl.find_paths(os.path.join("qmvu_analysis", "scores", MODEL, f"{c}.npz"), max_depth=4, kind="file") or [None])[0]
        for c in EVAL_CORPORA}
print("file điểm notebook 15 (để tính độ nén c của bản cũ):", sum(v is not None for v in SC15.values()), "/", len(SC15))
"""),
        md("## 5. Tài nguyên train (dùng lại của notebook 13 nếu có: cơ sở PCA, negative, semi-positive)"),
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

meta_p = _reuse("resources_meta.json")
if meta_p and qmvu.read_json(meta_p).get("key") == qmvu.digest([MAN["fingerprint"], CFG["train"]]) and _reuse("resources.json") and _reuse("pca.pt"):
    print("dùng lại resources.json + pca.pt của notebook 13")
else:
    t = time.time()
    P, cum = qmvu.pca_basis(qmvu.Flat.load(os.path.join(TRAIN_DIR, "pages")))
    torch.save(dict(P=P, cum=cum), os.path.join(WORK, "pca.pt"))
    RES = qmvu.build_resources(TRAIN_DIR, MAN, WORK, DEVICES, CFG)
    qmvu.write_json(os.path.join(WORK, "resources_meta.json"), dict(key=qmvu.digest([MAN["fingerprint"], CFG["train"]])))
    print(f"tài nguyên (tính lại): {(time.time() - t) / 60:.1f} phút")
print(json.dumps(qmvu.read_json(os.path.join(WORK, "resources.json"))["stats"], indent=1, ensure_ascii=False))
EVAL = qmvu.prepare_eval(MODEL, EVAL_CORPORA, V3, ("/kaggle/input",), WORK, R=CFG["eval"]["R"])
"""),
        md("""
## 6. Train 4 biến thể song song (mỗi GPU một lần) + chấm `best.pt` (+ `last.pt`)

Log in lại ở đây khoảng mỗi 30 giây (`qshift` = 1 − cos(q′, q) trên batch train); file đầy đủ ở `WORK/logs/train_<tên>.log`.
"""),
        code("""
t = time.time()
codes = qmvu.run_training(TRAIN_DIR, WORK, DEVICES, CFG, EVAL, deadline=DEADLINE - 10 * 60)
print(f"train + chấm best: {(time.time() - t) / 60:.1f} phút | exit code {codes}")
if EVAL_LAST:
    JOBS = [dict(run=r["name"], kind=r["kind"], name="last", path=os.path.join(WORK, "runs", r["name"], "last.pt"))
            for r in map(qmvu.run_spec, RUNS) if os.path.isfile(os.path.join(WORK, "runs", r["name"], "last.pt"))]
    if JOBS:
        t = time.time()
        print("chấm last.pt: exit code", qmvu.run_eval_checkpoints(WORK, DEVICES, CFG, EVAL, JOBS), f"| {(time.time() - t) / 60:.1f} phút")
if any(c != 0 for c in codes):
    print("CÓ TIẾN TRÌNH LỖI — xem log ở trên. Chạy lại (gắn output này) để làm tiếp phần còn thiếu.")
"""),
        md("""
## 7. Bảng kiểu notebook 13 (đối chiếu; CI ở bảng này bốc theo câu hỏi nên **quá hẹp**, dùng mục 8)
"""),
        code("""
PER = qmvu.collect(WORK, EVAL, CFG["runs"])
TABS, DELTAS = qmvu.report(PER, EVAL, 2000)
for st, df in TABS.items():
    print("\\n=== " + bl.SETTINGS[st]["title"] + " — nDCG@10 ===")
    display(df.round(2))
d1 = TABS["table1"]
if "M0 (cùng đường chấm)" in d1.index and "M0n (MTEB, nb11)" in d1.index:
    gap = (d1.loc["M0 (cùng đường chấm)"] - d1.loc["M0n (MTEB, nb11)"]).abs()
    print(f"\\nKiểm tra đường chấm: |M0 − M0n| TB = {gap['TB']:.2f}, lớn nhất một corpus = {gap.drop('TB').max():.2f} điểm",
          "-> OK" if gap["TB"] <= 0.5 and gap.drop("TB").max() <= 1.0 else "-> VƯỢT NGƯỠNG, KHÔNG tin các bảng")
for n in NAMES:
    f = os.path.join(WORK, "runs", n, "final.json")
    if os.path.isfile(f):
        b = qmvu.read_json(f)["evals"]["best"]
        print(f"  {n}: best.pt = bước {b['step']} | val {json.dumps(b['val'])}")
"""),
        md("""
## 8. So sánh có CI theo cụm (Bảng 1/9/10), cùng M0 và cùng các lần chạy cũ

Checkpoint dùng để so với bản cũ: ColQwen → `last.pt` (bản cũ của ColQwen là `last.pt`), ColPali/ColSmol → `best.pt`.
"""),
        code("""
REF_CK = "last" if MODEL == "colqwen2.5" else "best"
fb, fl = qp.variant_frame(MODEL, RUNS, EVAL, WORK, "best"), qp.variant_frame(MODEL, RUNS, EVAL, WORK, "last")
D = fb.rename(columns={f"nd_{n}": f"nd_{n}@best" for n in NAMES})
for n in NAMES:
    if f"nd_{n}" in fl:
        D[f"nd_{n}@last"] = fl[f"nd_{n}"].values
D = D.merge(OLD[["corpus", "qid", "cluster", "pcomp", "nd_M0", "nd_QMVU_s0", "nd_QMVU_s1", "nd_QMVU_s2", "nd_TA_s0"]],
            on=["corpus", "qid"], how="left", validate="one_to_one")
assert D["cluster"].notna().all(), "không ghép được câu hỏi với per_query.pkl"
D["nd_QMVU_TB3"] = D[["nd_QMVU_s0", "nd_QMVU_s1", "nd_QMVU_s2"]].mean(axis=1)
if "nd_M0_new" in D:
    gap = (D["nd_M0_new"] - D["nd_M0"]).abs()
    print(f"M0 của notebook này so với M0 của notebook 15: lệch tối đa {gap.max():.1e}, TB {gap.mean():.1e}")
    assert gap.mean() < 1e-3, "M0 không khớp notebook 15 — dừng, đừng diễn giải"
c_ = lambda n, ck=REF_CK: f"nd_{n}@{ck}"
COMPS = [("QMVU τ0,07 − M0", c_("QMVU_tau07_s0"), "nd_M0"), ("QT τ0,02 − M0", c_("QT_tau02_s0"), "nd_M0"),
         ("QT τ0,07 − M0", c_("QT_tau07_s0"), "nd_M0"), ("TA τ0,07 − M0", c_("TA_tau07_s0"), "nd_M0"),
         ("[cũ] QMVU_s0 τ0,02 − M0", "nd_QMVU_s0", "nd_M0"), ("[cũ] QMVU TB 3 seed τ0,02 − M0", "nd_QMVU_TB3", "nd_M0"),
         ("[cũ] TA τ0,02 − M0", "nd_TA_s0", "nd_M0"),
         ("QMVU: τ0,07 − τ0,02 (seed 0)", c_("QMVU_tau07_s0"), "nd_QMVU_s0"),
         ("QT τ0,02 − TA τ0,02", c_("QT_tau02_s0"), "nd_TA_s0"), ("QT τ0,07 − TA τ0,07", c_("QT_tau07_s0"), c_("TA_tau07_s0")),
         ("QT: τ0,07 − τ0,02", c_("QT_tau07_s0"), c_("QT_tau02_s0")), ("TA: τ0,07 − τ0,02", c_("TA_tau07_s0"), "nd_TA_s0"),
         ("thêm q′ ở τ0,07: QMVU − QT", c_("QMVU_tau07_s0"), c_("QT_tau07_s0"))]
CMP = qp.compare_table(D, COMPS, N_BOOT)
for st in CMP["bảng"].unique():
    print(f"\\n=== {bl.SETTINGS[st]['title']} — Δ nDCG@10 (điểm), checkpoint mới = {REF_CK} ===")
    display(CMP[CMP["bảng"] == st].drop(columns=["bảng", "_lo", "_hi"]).round(2))
OTHER = "best" if REF_CK == "last" else "last"
CMP2 = qp.compare_table(D, [(f"{n} ({OTHER}) − M0", c_(n, OTHER), "nd_M0") for n in NAMES], N_BOOT)
print(f"\\n--- checkpoint còn lại ({OTHER}), Bảng 1 ---"); display(CMP2[CMP2["bảng"] == "table1"].drop(columns=["bảng", "_lo", "_hi"]).round(2))
SEEDSPREAD = [qp.macro_delta(D, f"nd_{s}", "nd_M0", "table1", 200)[0] * 100 for s in qa.SEEDS]
print(f"\\nĐộ lệch giữa 3 seed cũ (Bảng 1, QMVU τ0,02 − M0): {min(SEEDSPREAD):+.2f} .. {max(SEEDSPREAD):+.2f} điểm "
      f"(khoảng {max(SEEDSPREAD) - min(SEEDSPREAD):.2f}) — mỗi biến thể mới chỉ có 1 seed")
"""),
        md("""
## 9. Chẩn đoán: độ nén c, qshift, T

`c` = độ dốc của điểm biến thể theo điểm M0 trên 100 ứng viên (từng câu, lấy trung vị); `R²` = phần điểm chỉ là M0 co giãn;
`qshift` = 1 − cos(q′, q) trên token văn bản; `tdev` = ‖T − I‖/√128; `spec` = phần riêng-theo-câu của độ lệch T;
`erank` = số chiều hiệu dụng của T. Dòng `[cũ]`: c, R² tính từ file điểm notebook 15; qshift/tdev/spec/erank là số đo notebook 16.
"""),
        code("""
rows = []
S0 = {c: np.load(os.path.join(WORK, "runs", NAMES[0], f"scores_init_{c}.npy")) for c in EVAL_CORPORA
      if os.path.isfile(os.path.join(WORK, "runs", NAMES[0], f"scores_init_{c}.npy"))}
for n in NAMES:
    for ck in ("best", "last"):
        fs = [os.path.join(WORK, "runs", n, f"scores_{ck}_{c}.npy") for c in EVAL_CORPORA]
        gs = [os.path.join(WORK, "runs", n, f"diag_{ck}_{c}.npz") for c in EVAL_CORPORA]
        if len(S0) < len(EVAL_CORPORA) or not all(os.path.isfile(f) for f in fs + gs):
            continue
        cm, r2 = qp.scale_summary(np.concatenate([S0[c] for c in EVAL_CORPORA]), np.concatenate([np.load(f) for f in fs]))
        dg = [np.load(g) for g in gs]
        rows.append({"lần chạy": n, "checkpoint": ck, "c trung vị": cm, "R² trung vị": r2,
                     **{k: float(np.concatenate([z[k] for z in dg]).mean()) for k in ("qshift", "tdev", "spec", "erank")}})
for s in qa.SEEDS + ["TA_s0"]:
    zs = [np.load(SC15[c]) for c in EVAL_CORPORA if SC15[c]]
    if len(zs) == len(EVAL_CORPORA) and all(f"{s}__S" in z.files for z in zs):
        cm, r2 = qp.scale_summary(np.concatenate([z["M0__S"] for z in zs]), np.concatenate([z[f"{s}__S"] for z in zs]))
        rows.append({"lần chạy": f"[cũ] {s} (τ0,02)", "checkpoint": "như nb15", "c trung vị": cm, "R² trung vị": r2,
                     **({k: REF_NB16[k] for k in ("qshift", "tdev", "spec", "erank")} if s == "QMVU_s0" else {})})
DIAG = pd.DataFrame(rows)
display(DIAG.round(3))
"""),
        md("## 10. Đường val và qshift trong lúc train (log)"),
        code("""
def _log(path):
    if not path or not os.path.isfile(path):
        return None
    recs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    v = pd.DataFrame([r for r in recs if "val_ndcg10" in r]).set_index("step")[["val_ndcg10"]] if any("val_ndcg10" in r for r in recs) else None
    tr = pd.DataFrame([r for r in recs if "loss" in r]).set_index("step") if any("loss" in r for r in recs) else None
    dedup = lambda x: None if x is None else x.groupby(level=0).last()        # chạy tiếp (resume) có thể ghi trùng bước
    return dedup(v), dedup(tr)

CURVES = {}
for n in NAMES + ["QMVU_s0", "TA_s0"]:
    lg = _log(qmvu.find_run_file(WORK, n, "log.jsonl"))
    if lg is None:
        continue
    v, tr = lg
    cols = {"val nDCG@10": v["val_ndcg10"]} if v is not None else {}
    if tr is not None:
        for k, lab in (("loss", "loss"), ("T_minus_I", "|T − I|"), ("qshift", "qshift")):
            if k in tr:
                cols[lab] = tr[k]
    CURVES[n] = pd.DataFrame(cols)
    keep = [s for s in CURVES[n].index if s < 0 or (s + 1) % 500 == 0 or s % 500 == 0 or s == CURVES[n].index.max()]
    print(f"\\n=== {n}{' (cũ, τ0,02)' if n in ('QMVU_s0', 'TA_s0') else ''} ===")
    display(CURVES[n].loc[sorted(set(keep))].round(4))
"""),
        md("## 11. KẾT LUẬN theo tiêu chí đặt trước"),
        code("""
def _r(lab):
    x = CMP[(CMP["bảng"] == "table1") & (CMP["so sánh"] == lab)]
    return None if not len(x) else (x.iloc[0]["Δ (điểm)"] / 100, x.iloc[0]["_lo"] / 100, x.iloc[0]["_hi"] / 100, x.iloc[0]["corpus thắng"])
VERDICT = []
d_tau = _r("QMVU: τ0,07 − τ0,02 (seed 0)")
dq = DIAG[(DIAG["lần chạy"] == "QMVU_tau07_s0") & (DIAG["checkpoint"] == REF_CK)]
if d_tau and len(dq):
    VERDICT.append("H_τ: " + qp.verdict_tau(float(dq.iloc[0]["c trung vị"]), float(dq.iloc[0]["qshift"]), REF_NB16["qshift"], d_tau[:3]))
for qt, ta in (("QT τ0,02", "QT τ0,02 − TA τ0,02"), ("QT τ0,07", "QT τ0,07 − TA τ0,07")):
    a, b = _r(f"{qt} − M0"), _r(ta)
    if a:
        VERDICT.append("Lõi QuARI: " + qp.verdict_qt(qt, a[:3], a[3], b[:3] if b else None))
print(f"=== {MODEL} ===")
for v in VERDICT:
    print(" -", v)
print("\\nNhắc lại: 1 seed mỗi biến thể; kết luận chung về lý thuyết cần ≥ 2/3 model.")
qmvu.write_json(os.path.join(WORK, "results", "summary18.json"), qa._json_safe(dict(
    model=MODEL, ref_ck=REF_CK, compare=json.loads(CMP.to_json(orient="records", force_ascii=False)),
    diag=json.loads(DIAG.to_json(orient="records", force_ascii=False)), verdict=VERDICT, seed_spread=SEEDSPREAD,
    cfg_runs=RUNS)))
print(f"\\nđã lưu {os.path.join(WORK, 'results', 'summary18.json')} | Tổng thời gian {(time.time() - T0) / 3600:.2f} giờ")
"""),
    ]


def eval19_nb():
    """Notebook 19: đánh giá đầy đủ + gộp kết luận cho output notebook 18 của MỌI model đã gắn (CPU; GPU chỉ khi thiếu điểm)."""
    return [
        md("""
# Notebook 19 — QMV-Update: đánh giá output notebook 18 (các model có ở input)

**Làm gì.** Đọc output notebook 18 (4 biến thể: `QMVU_tau07_s0`, `QT_tau02_s0`, `QT_tau07_s0`, `TA_tau07_s0`) của **mọi model
đã gắn** (model nào không gắn thì bỏ qua), cùng các lần chạy cũ (output notebook 15 bản 2), rồi:

| Mục | Nội dung |
|---|---|
| 6 | Kiểm tra: nDCG@10 tính lại từ file điểm phải khớp notebook 18 và notebook 15; M0 của nb18 khớp M0 của nb15 |
| 7 | Bảng 1 / 9 / 10 (Δ nDCG@10, CI theo cụm) — các phép so đặt trước của notebook 18 |
| 8 | Nhiều thước đo: Hit@1, MRR, nDCG@10, Recall@5/10/20/100, lấy đủ mọi trang đúng @10/20, R-precision, AP |
| 9 | Theo từng ngôn ngữ câu hỏi; thắng / thua Hit@1 |
| 10 | Độ nén c, qshift, T và đối chứng "xáo phần dư" (như A1 của notebook 17) |
| 11 | Kết luận từng model theo tiêu chí ĐẶT TRƯỚC của notebook 18, và **kết luận chung (cần ≥ 2/3 model)** |

**Tiêu chí:** giữ nguyên tiêu chí đặt trước của notebook 18 (H_τ: P1 + P2; lõi QuARI: ≥ +0,5 điểm, cận dưới CI > 0,
thắng ≥ 4/8, và hơn TA cùng τ). Đối chứng xáo phần dư đọc như A1 của notebook 17. Các bảng mục 8–9 **chỉ để mô tả**, không
dùng để tuyên bố thắng (nhiều phép so → dễ có kết quả "đẹp" do ngẫu nhiên).

**Checkpoint dùng để so với bản cũ:** ColQwen → `last.pt` (bản cũ của ColQwen là `last.pt`), ColPali / ColSmol → `best.pt`.
Mỗi biến thể chỉ có **1 seed**.

**Chạy với:** Accelerator **None (CPU)** là đủ nếu output notebook 18 có đủ file điểm (`scores_*.npy`); nếu thiếu, notebook
sẽ báo và cần **GPU** để chấm lại từ checkpoint. **Internet OFF.** Ước lượng 10–30 phút cho mỗi model (**chỉ là ước lượng**).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core`, `qb-offline-eval` | qrels, câu hỏi; wheels |
| output notebook 11 | top-100 của M0n (và vector, nếu phải chấm lại) |
| **output notebook 15 bản 2** | điểm + nDCG theo câu của M0 / QMVU / TA cũ, cụm câu hỏi (cho CI) |
| **output notebook 18 của từng model đã chạy** (một bản mỗi model) | checkpoint, file điểm, chẩn đoán, nDCG của 4 biến thể |
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]   # model nào KHÔNG có output notebook 18 ở input sẽ tự bỏ qua
DEVICES = None             # chỉ dùng khi phải chấm lại
ALLOW_CPU_SCORING = False  # chỉ dùng khi mô phỏng
N_PERM = 20                # số lần xáo phần dư (mục 10)
N_BOOT = 1000
CFG_MODEL = None

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
WORK = "/kaggle/working/qmvu_eval19"
os.makedirs(WORK, exist_ok=True)
print("WORK =", WORK)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("qmvu_analysis.py", "qmvu_why.py", "qmvu_probe.py")),
        code(ANALYSIS_SETUP + """
if DEVICES is None:
    DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
"""),
        md("## 4. Tìm input (model nào có output notebook 18 thì mới đánh giá)"),
        code("""
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
assert all(V3.values()), "Thiếu ViDoRe v3: gắn qb-offline-core + qb-offline-eval"
""" + FIND_NB15 + """
VDIRS = {}
for m in MODELS_TO_RUN:
    vd, notes = qp.find_nb18(m)
    for n in notes:
        print("  !", n)
    if not vd:
        print(f"{m}: KHÔNG có output notebook 18 ở input -> bỏ qua"); continue
    if m not in set(NB15["model"]):
        print(f"{m}: per_query.pkl không có model này -> bỏ qua"); continue
    VDIRS[m] = vd
    print(f"{m}: {len(vd)}/4 biến thể |", " | ".join(f"{n}: {os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(d)))))}"
                                                  for n, d in vd.items()))
MODELS = list(VDIRS)
assert MODELS, "Không thấy output notebook 18 nào — gắn output notebook 18 (Add Input -> Notebooks)"
with ThreadPoolExecutor(8) as ex:
    META = dict(zip(V3, ex.map(qa.load_v3_meta, V3.values())))
"""),
        md("## 5. Đơn vị (model × corpus), file điểm notebook 15; chấm lại biến thể nào thiếu file điểm"),
        code("""
UNITS = []
for m in MODELS:
    UNITS += qa.prepare_model(m, V3, META, WORK)
print(len(UNITS), "đơn vị | dùng lại điểm notebook 15:", qa.reuse_scores(WORK, UNITS))
miss = [f"{u['model']}/{u['name']}" for u in UNITS if not os.path.isfile(qa.score_file(WORK, u["model"], u["name"]))]
assert not miss, f"Thiếu file điểm notebook 15 cho {miss} — gắn output notebook 15 bản 2"
RESCORE = {m: os.path.join(WORK, "rescore", m) for m in MODELS}
for m in MODELS:
    todo = qp.missing_scores(m, UNITS, VDIRS[m], os.path.join(RESCORE[m], "runs"))
    if not todo:
        print(f"{m}: đủ file điểm của notebook 18 -> không chấm lại"); continue
    print(f"{m}: THIẾU file điểm {todo} -> chấm lại từ checkpoint")
    assert torch.cuda.is_available() or ALLOW_CPU_SCORING, "thiếu file điểm và không có GPU — bật GPU L4 rồi chạy lại"
    cfg = copy.deepcopy(qmvu.CFG)
    cfg["eval"]["save_scores"] = True
    if CFG_MODEL:
        cfg["model"].update(CFG_MODEL)
    spec = qmvu.prepare_eval(m, list(V3), V3, ("/kaggle/input",), RESCORE[m])
    jobs = [dict(run=n, kind=qp.VARIANT_KIND[n], name=ck, path=os.path.join(VDIRS[m][n], f"{ck}.pt")) for n, ck in todo]
    t = time.time()
    print("  exit code", qmvu.run_eval_checkpoints(RESCORE[m], DEVICES, cfg, spec, jobs), f"| {(time.time() - t) / 60:.1f} phút")
    left = qp.missing_scores(m, UNITS, VDIRS[m], os.path.join(RESCORE[m], "runs"))
    assert not left, f"vẫn thiếu {left}"
"""),
        md("## 6. Bảng theo câu hỏi + kiểm tra khớp notebook 18 và notebook 15"),
        code("""
t = time.time()
parts, CHK = [], {}
for u in UNITS:
    df_, chk = qp.eval19_unit(u, META, WORK, VDIRS[u["model"]], os.path.join(RESCORE[u["model"]], "runs"), N_PERM)
    parts.append(df_); CHK[(u["model"], u["name"])] = chk
TAB = pd.concat(parts, ignore_index=True)
keep = ["model", "corpus", "qid", "row", "lang", "cluster", "pcomp", "split", "m0_s1", "nd_M0", "nd_QMVU_s0", "nd_QMVU_s1",
        "nd_QMVU_s2", "nd_TA_s0"]
ALL = TAB.merge(NB15[keep], on=["model", "corpus", "qid"], how="inner", validate="one_to_one", suffixes=("", "_nb15"))
assert len(ALL) == len(TAB) == int(NB15["model"].isin(MODELS).sum()) and (ALL["row"] == ALL["row_nb15"]).all()
for k in qw.METRICS:
    cs = [f"{k}_{s}" for s in qa.SEEDS]
    if all(c in ALL for c in cs):
        ALL[f"{k}_QMVU_TB3"] = ALL[cs].mean(axis=1)
d15 = max(float(np.nanmax(np.abs(ALL[f"nd10_{n}"] - ALL[f"nd_{n}"]))) for n in qp.OLD if f"nd10_{n}" in ALL)
d18 = max(v["nd_vs_nb18"] for v in CHK.values())
m0d = np.nanmax([v["m0_vs_nb15"] for v in CHK.values()])
print(f"{len(ALL)} câu | nDCG@10 bản cũ − notebook 15: lệch tối đa {d15:.1e} | biến thể − file ndcg10 của notebook 18: {d18:.1e} | "
      f"điểm M0 nb18 − nb15: {m0d:.1e} | {time.time() - t:.0f}s")
assert d15 < 1e-9 and d18 < 1e-9, "không khớp — dừng, đừng diễn giải"
assert not (m0d > 1e-3), "M0 của notebook 18 không khớp notebook 15 — dừng"
for m in MODELS:
    have = sorted({c.split("nd10_", 1)[1] for c in ALL.columns if c.startswith("nd10_") and "@" in c and ALL.loc[ALL.model == m, c].notna().any()})
    print(f"  {m}: có {have}")
ALL.to_pickle(os.path.join(WORK, "per_query19.pkl"))
"""),
        md("""
## 7. Bảng 1 / 9 / 10 — Δ nDCG@10 (điểm), TB đều theo corpus, CI theo cụm (các phép so đặt trước của notebook 18)
"""),
        code("""
CMP, CMP2 = {}, {}
for m in MODELS:
    d, ck = ALL[ALL.model == m], qp.ref_ck(m)
    other = "best" if ck == "last" else "last"
    CMP[m] = qp.compare_table(d, qp.nb18_comps(ck), N_BOOT)
    for st in CMP[m]["bảng"].unique():
        print(f"\\n=== {qa.LABEL[m]} — {bl.SETTINGS[st]['title']} — checkpoint mới = {ck} ===")
        display(CMP[m][CMP[m]["bảng"] == st].drop(columns=["bảng", "_lo", "_hi"]).round(2))
    CMP2[m] = qp.compare_table(d, [(f"{n} ({other}) − M0", f"nd10_{n}@{other}", "nd10_M0") for n in qp.VARIANTS], N_BOOT)
    print(f"--- checkpoint còn lại ({other}), Bảng 1 ---")
    display(CMP2[m][CMP2[m]["bảng"] == "table1"].drop(columns=["bảng", "_lo", "_hi"]).round(2))
    sp = [qp.macro_delta(d, f"nd10_{s}", "nd10_M0", "table1", 200)[0] * 100 for s in qa.SEEDS]
    print(f"Độ lệch giữa 3 seed cũ (Bảng 1, QMVU τ0,02 − M0): {min(sp):+.2f} .. {max(sp):+.2f} (khoảng {max(sp) - min(sp):.2f} điểm) "
          "— mỗi biến thể mới chỉ có 1 seed")
"""),
        md("""
## 8. Nhiều thước đo (TB mọi câu, CI theo cụm; đơn vị điểm) — chỉ để mô tả

`rec100` = trần của xếp lại (giống nhau cho mọi checkpoint). `all10` = mọi trang đúng của câu hỏi nằm trong 10 trang đầu.
"""),
        code("""
MULTI = {}
for m in MODELS:
    d, ck = ALL[ALL.model == m], qp.ref_ck(m)
    MULTI[m] = qp.delta_metrics(d, qp.nb18_comps(ck, col=lambda n: n), qp.M19, N_BOOT)
    print(f"\\n=== {qa.LABEL[m]} (checkpoint mới = {ck}) ==="); display(MULTI[m])
"""),
        md("## 9. Theo ngôn ngữ câu hỏi (ΔnDCG@10) và thắng / thua Hit@1 — chỉ để mô tả"),
        code("""
LANGT, WLT = {}, {}
for m in MODELS:
    d, ck = ALL[ALL.model == m], qp.ref_ck(m)
    vs = [(f"{n} − M0", f"{n}@{ck}", "M0") for n in qp.VARIANTS] + [("[cũ] QMVU TB 3 seed τ0,02 − M0", "QMVU_TB3", "M0"),
                                                                     ("[cũ] TA τ0,02 − M0", "TA_s0", "M0")]
    LANGT[m] = qp.lang_delta(d, vs, "nd10", N_BOOT)
    print(f"\\n=== {qa.LABEL[m]}: ΔnDCG@10 theo ngôn ngữ (checkpoint mới = {ck}) ==="); display(LANGT[m])
    WLT[m] = qp.wl_table(d, [x for x in vs if x[1] != "QMVU_TB3"] + [("[cũ] QMVU_s0 τ0,02 − M0", "QMVU_s0", "M0")], N_BOOT)
    print("--- thắng / thua Hit@1 so với M0 ---"); display(WLT[m].round(2))
"""),
        md("""
## 10. Độ nén c, qshift, T và đối chứng "xáo phần dư"

`c` = độ dốc của điểm theo điểm M0 trên 100 ứng viên (trung vị theo câu; 1 = không nén), `R²` = phần điểm chỉ là M0 co giãn.
Đối chứng: giữ a + c·M0, xáo phần dư giữa các ứng viên ({N_PERM} lần). Đọc như A1 của notebook 17: "thật − đối chứng" có CI chứa 0
→ phần thay đổi **như nhiễu**; CI dưới 0 → **tệ hơn nhiễu**; CI trên 0 → **có thông tin hữu ích**.
""".replace("{N_PERM}", "20")),
        code("""
DIAG, CTRL = {}, {}
for m in MODELS:
    d = ALL[ALL.model == m]
    rows = []
    for key in [f"{n}@{ck}" for n in qp.VARIANTS for ck in ("best", "last")] + [s for s in qp.OLD if s != "M0"]:
        if f"c_{key}" not in d:
            continue
        r = {"lần chạy": key, "c trung vị": d[f"c_{key}"].median(), "R² trung vị": d[f"r2_{key}"].median()}
        for k in ("qshift", "tdev", "spec", "erank"):
            r[k] = float(d[f"{k}_{key}"].mean()) if f"{k}_{key}" in d else (qp.REF_NB16[m][k] if key == "QMVU_s0" else np.nan)
        rows.append(r)
    DIAG[m] = pd.DataFrame(rows)
    print(f"\\n=== {qa.LABEL[m]}: chẩn đoán (dòng QMVU_s0: qshift/tdev/spec/erank là số đo notebook 16) ==="); display(DIAG[m].round(3))
    CTRL[m] = qp.control19(d, [f"{n}@{ck}" for n in qp.VARIANTS for ck in ("best", "last")], N_BOOT)
    print("--- thật so với đối chứng xáo phần dư (ΔnDCG@10, TB mọi câu) ---"); display(CTRL[m].round(2))
"""),
        md("## 11. KẾT LUẬN theo tiêu chí đặt trước — từng model, rồi gộp (cần ≥ 2/3 model)"),
        code("""
VERDICT, CATS = {}, {}
for m in MODELS:
    d, ck = ALL[ALL.model == m], qp.ref_ck(m)
    t1 = CMP[m][CMP[m]["bảng"] == "table1"].set_index("so sánh")
    r = lambda lab: None if lab not in t1.index else (t1.loc[lab, "Δ (điểm)"] / 100, t1.loc[lab, "_lo"] / 100, t1.loc[lab, "_hi"] / 100,
                                                       t1.loc[lab, "corpus thắng"])
    V, C = [], {}
    key = f"QMVU_tau07_s0@{ck}"
    if r("QMVU: τ0,07 − τ0,02 (seed 0)") and f"c_{key}" in d and f"qshift_{key}" in d:
        V.append("H_τ: " + qp.verdict_tau(float(d[f"c_{key}"].median()), float(d[f"qshift_{key}"].mean()), qp.REF_NB16[m]["qshift"],
                                           r("QMVU: τ0,07 − τ0,02 (seed 0)")[:3]))
        C["H_τ (q′ thay nhiệt độ)"] = qp.verdict_category(V[-1])
    for qt, ta in (("QT τ0,02", "QT τ0,02 − TA τ0,02"), ("QT τ0,07", "QT τ0,07 − TA τ0,07")):
        a = r(f"{qt} − M0")
        if a:
            V.append("Lõi QuARI: " + qp.verdict_qt(qt, a[:3], a[3], r(ta)[:3] if r(ta) else None))
            C[f"Lõi QuARI — {qt}"] = qp.verdict_category(V[-1])
    VERDICT[m], CATS[m] = V, C
    print(f"\\n=== {qa.LABEL[m]} (checkpoint mới = {ck}, 1 seed) ===")
    for v in V:
        print(" -", v)
POOLED = qp.pooled_verdict(CATS)
print("\\n=== KẾT LUẬN CHUNG (tiêu chí đặt trước: cần ≥ 2/3 model cùng nhãn) ===")
for v in POOLED:
    print(" -", v)
"""),
        md("## 12. Lưu tổng hợp"),
        code("""
def _t(df):
    return None if df is None else json.loads(df.to_json(force_ascii=False))
summary = dict(version=qp.VERSION, models=MODELS, check=dict(d15=d15, d18=d18, m0=float(m0d) if m0d == m0d else None),
               compare={m: _t(v) for m, v in CMP.items()}, multi={m: _t(v) for m, v in MULTI.items()},
               lang={m: _t(v) for m, v in LANGT.items()}, winloss={m: _t(v) for m, v in WLT.items()},
               diag={m: _t(v) for m, v in DIAG.items()}, control={m: _t(v) for m, v in CTRL.items()},
               verdict=VERDICT, categories=CATS, pooled=POOLED)
qmvu.write_json(os.path.join(WORK, "summary19.json"), qa._json_safe(summary))
print("đã lưu", os.path.join(WORK, "summary19.json"), "|", os.path.join(WORK, "per_query19.pkl"))
print(f"Tổng thời gian {(time.time() - T0) / 3600:.2f} giờ")
"""),
    ]


def rules_full_nb():
    """Notebook 20: QMVU cũ (τ = 0,02) — đặc trưng ở các câu thắng + tìm luật trên TOÀN BỘ bộ test (khám phá). Chỉ CPU."""
    return [
        md("""
# Notebook 20 — QMVU cũ (τ = 0,02): QMVU thắng ở đâu? Đặc trưng + luật trên TOÀN BỘ bộ test (khám phá)

**Mục đích.** Dùng **mọi** metadata của ViDoRe v3 để tìm các nhóm câu hỏi mà QMVU **hơn** M0, rồi xem hồ sơ của các nhóm
đó để liên hệ với 2 lý thuyết (LT1: tách trang na ná nhau; LT2: giảm khớp nhầm). Toàn bộ 14.514 câu × 3 model.

**Đặc trưng dùng (tất cả cột của dataset + đặc trưng suy ra):**
- câu hỏi: `language`, `query_types`, `query_format`, `content_type`, **`query_generator`, `query_generation_pipeline`,
  `source_type`, `query_type_for_generation`**, số token / số từ, có chữ số;
- đáp án: độ dài `answer`, số `raw_answers`, đáp án có chữ số;
- qrels: số trang đúng, số tài liệu, mức liên quan khác nhau, số vùng bằng chứng, diện tích, **vị trí dọc** vùng bằng chứng,
  vùng bằng chứng sát đầu/cuối trang;
- trang đúng: corpus, **số thứ tự trang / vị trí trong tài liệu, số trang của tài liệu**, độ dài markdown, **mật độ bảng ('|'),
  tỉ lệ chữ số, số ảnh, số tiêu đề**, **tỉ lệ từ của câu hỏi có trong trang đúng**;
- độ chắc của M0 (điểm hạng 1, khoảng cách hạng 1–2, độ trải).

**Ba bước:** (A) **thống kê đặc trưng ở các câu QMVU thắng** (W3) so với câu M0 sai / câu M0 đúng; (B) **luật 1–2 điều kiện**
mà QMVU hơn M0; (C) **bộ luật khả năng cao**: gộp 3 model, cận dưới CI > 0, dương ở cả 3 seed, dương ở ≥ 2/3 model.

**Đây là phân tích KHÁM PHÁ, không kiểm chứng.** Thử hàng nghìn luật thì chỉ do ngẫu nhiên cũng có nhóm "thắng"; bảng **mức
ngẫu nhiên** (mục 7) cho biết cỡ đó. Khi trình bày nên gọi là **"quan sát"** / **"giả thuyết gợi ý"**, kèm số luật đã thử.

**Chạy với:** Accelerator **None (CPU)**, Internet OFF. Ước lượng 10–30 phút (**chỉ là ước lượng**).

**Gắn input:** `qb-offline-core`, `qb-offline-eval` (ViDoRe v3: metadata, markdown, cỡ ảnh), **output notebook 15 bản 2**
(`per_query.pkl`); nên gắn thêm **output notebook 16** (`why_per_query.pkl`, có Recall@10).
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]
MIN_N = 200                # cỡ nhóm tối thiểu (mỗi model); gộp 3 model dùng 3 x MIN_N
MIN_CL = 30                # số cụm câu hỏi tối thiểu
TOP = 15                   # số luật in ra cho mỗi bảng
N_RAND = 300               # số nhóm ngẫu nhiên cho bảng 'mức ngẫu nhiên'

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
WORK = "/kaggle/working/qmvu_rules20"
os.makedirs(WORK, exist_ok=True)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("qmvu_analysis.py", "qmvu_why.py", "qmvu_probe.py")),
        code(ANALYSIS_SETUP),
        md("## 4. Bảng theo câu (ưu tiên notebook 16, không có thì notebook 15 bản 2) + MỌI metadata của ViDoRe v3"),
        code("""
W16 = bl.find_paths(os.path.join("qmvu_why", "why_per_query.pkl"), max_depth=4, kind="file")
if W16:
    ALL = pd.read_pickle(W16[0]); print("dùng bảng notebook 16:", W16[0])
else:
""" + "\n".join("    " + l for l in FIND_NB15.strip("\n").splitlines()) + """
    ALL = NB15
assert {"cluster", "d_nd", "d_hit", "nd_M0", "win3", "loss3"} <= set(ALL.columns), "bảng thiếu cột — cần output notebook 15 BẢN 2 / 16"
ALL = ALL[ALL["model"].isin(MODELS_TO_RUN)].reset_index(drop=True)
MODELS = [m for m in MODELS_TO_RUN if m in set(ALL["model"])]
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
assert all(V3.values()), "Thiếu ViDoRe v3: gắn qb-offline-core + qb-offline-eval"
t = time.time()
with ThreadPoolExecutor(8) as ex:
    META = dict(zip(V3, ex.map(qa.load_v3_meta, V3.values())))
    EXTRA = dict(zip(V3, ex.map(qp.load_extra_meta, V3.values())))
print("cột queries:", EXTRA[bl.CORPORA[0]]["schema"]["queries"])
print("cột corpus :", EXTRA[bl.CORPORA[0]]["schema"]["corpus"])
SIZES = {}
for c in bl.CORPORA:
    need = {p for q in META[c]["boxes"] for p in META[c]["boxes"][q]}
    SIZES[c] = qa.page_sizes(V3[c], need)
XF = qp.extra_features(ALL[ALL.model == MODELS[0]], EXTRA, META, SIZES)
ALL = ALL.drop(columns=[c for c in XF.columns if c.startswith("x_") and c in ALL]).merge(XF, on=["corpus", "qid"], how="left", validate="many_to_one")
print(f"{len(ALL)} câu | {ALL.groupby('model').size().to_dict()} | metadata {time.time() - t:.0f}s")
for f in qp.X_CAT:
    print(f"  {qp.X_DESC[f]:28s}:", ALL.loc[ALL.model == MODELS[0], f].value_counts().head(12).to_dict())
for f in qp.X_NUM + qp.X_BOOL:
    v = ALL.loc[ALL.model == MODELS[0], f]
    print(f"  {qp.X_DESC[f]:42s}: có giá trị {100 * v.notna().mean():.0f}% | TB {pd.to_numeric(v, errors='coerce').mean():.3f}")
print("Δ toàn bộ (điểm): " + " | ".join(f"{qa.LABEL[m]} nDCG {100 * ALL.loc[ALL.model == m, 'd_nd'].mean():+.2f}, "
                                        f"Hit@1 {100 * ALL.loc[ALL.model == m, 'd_hit'].mean():+.2f}" for m in MODELS))
"""),
        md("""
## 5. (A) Đặc trưng ở các câu QMVU thắng

`sửa được %` = trong các câu **M0 sai**, bao nhiêu % QMVU đúng ở cả 3 seed (W3); `làm hỏng %` = trong các câu **M0 đúng**, bao
nhiêu % QMVU sai ở cả 3 seed (L3). `… / mức chung` > 1 = cao hơn mức chung. So W3 với câu M0 sai (không với mọi câu) để khỏi lẫn
độ khó. Đặc trưng số chia 4 nhóm phân vị trong từng model. Sắp theo ΔnDCG (cao nhất trước).
"""),
        code("""
WS = {}
for key in ["gộp 3 model"] + MODELS:
    d = ALL if key == "gộp 3 model" else ALL[ALL.model == key].reset_index(drop=True)
    WS[key] = qp.winner_stats(d)
    print(f"\\n=== {qa.LABEL.get(key, key)}: 25 nhóm QMVU tốt nhất (ΔnDCG cao nhất) ===")
    display(WS[key].head(25).round(2))
    print(f"--- 25 nhóm sửa được nhiều nhất (sửa / mức chung) có ít nhất 300 câu ---")
    display(WS[key][WS[key]["n"] >= 300].sort_values("sửa / mức chung", ascending=False).head(25).round(2))
"""),
        md("""
## 6. (B) Luật 1–2 điều kiện mà QMVU HƠN M0 (TB Δ > 0), mọi đặc trưng, xếp theo cận dưới CI

Dòng tóm tắt: số luật đã thử, số luật có TB > 0, số luật có cận dưới CI > 0 — so với mức ngẫu nhiên ở mục 7.
"""),
        code("""
RES, TOPR = {}, {}
for y in ("d_nd", "d_hit"):
    for key in ["gộp 3 model"] + MODELS:
        d = ALL if key == "gộp 3 model" else ALL[ALL.model == key].reset_index(drop=True)
        t = time.time()
        conds = qp.feature_conditions(d, qp.ALL_NUM, qp.ALL_BOOL, qp.ALL_CAT, qp.ALL_MULTI)
        tb, tried, npos, nlb, top_ = qp.explore_rules(d, y, MIN_N * (len(MODELS) if key == "gộp 3 model" else 1), MIN_CL, 500,
                                                     conds=conds)
        RES[(y, key)], TOPR[(y, key)] = dict(table=tb, tried=tried, pos=npos, lb=nlb), top_
        print(f"\\n=== {qa.LABEL.get(key, key)} — {y}: đã thử {tried} luật | TB > 0: {npos} | cận dưới CI > 0: {nlb} | {time.time() - t:.0f}s ===")
        if len(tb):
            display(tb.head(TOP).round(2))
"""),
        md("## 7. Mức ngẫu nhiên: nhóm câu chọn bừa (theo cụm), cùng cỡ — bao nhiêu % 'thắng' chỉ do may rủi?"),
        code("""
NULL = {}
for y in ("d_nd", "d_hit"):
    for key in MODELS:
        NULL[(y, key)] = qp.random_null(ALL[ALL.model == key].reset_index(drop=True), y, n_rand=N_RAND)
        r = RES[(y, key)]
        print(f"\\n=== {qa.LABEL[key]} — {y} (thật: {r['pos']}/{r['tried']} luật TB > 0, {r['lb']}/{r['tried']} cận dưới > 0) ===")
        display(NULL[(y, key)].round(1))
"""),
        md("""
## 8. (C) Bộ luật khả năng cao + hồ sơ nhóm (để liên hệ LT1 / LT2)

**Bộ luật khả năng cao** = luật gộp 3 model có cận dưới CI > 0, **dương ở cả 3 seed**, và **dương ở ≥ 2/3 model** riêng lẻ.
Hồ sơ = trung bình đặc trưng của nhóm so với toàn bộ (ví dụ khoảng cách hạng 1–2 nhỏ → khó tách, gần LT1; M0 khớp vào vùng bằng
chứng ít → hay khớp nhầm, gần LT2). Đây là **mô tả**, không chứng minh nhân quả.
"""),
        code("""
STABLE, PROF = {}, {}
prof_feats = qp.PROFILE + [(f, qp.X_DESC[f]) for f in ("x_overlap", "x_box_cy", "x_box_edge", "x_md_pipe", "x_md_digit", "x_relpos")]
for y in ("d_nd", "d_hit"):
    STABLE[y] = qp.stable_rules(ALL, TOPR[(y, "gộp 3 model")], MODELS, y)
    print(f"\\n=== {y}: BỘ LUẬT KHẢ NĂNG CAO ({len(STABLE[y])} luật) ===")
    display(STABLE[y].head(30).round(2))
    keep = [r for r in TOPR[(y, "gộp 3 model")] if r["rule"] in set(STABLE[y]["luật"].head(15))] if len(STABLE[y]) else TOPR[(y, "gộp 3 model")][:10]
    PROF[y] = qp.rule_profile(ALL, keep, prof_feats)
    print(f"--- hồ sơ nhóm ({y}) ---"); display(PROF[y].round(3))
"""),
        md("## 9. Lưu"),
        code("""
def _t(df):
    return None if df is None else json.loads(df.to_json(force_ascii=False))
summary = dict(version=qp.VERSION, models=MODELS, min_n=MIN_N, min_cl=MIN_CL, winner_stats={k: _t(v.head(60)) for k, v in WS.items()},
               rules={f"{y}|{k}": dict(table=_t(v["table"].head(50)), tried=v["tried"], pos=v["pos"], lb=v["lb"]) for (y, k), v in RES.items()},
               null={f"{y}|{k}": _t(v) for (y, k), v in NULL.items()}, stable={y: _t(v) for y, v in STABLE.items()},
               profile={y: _t(v) for y, v in PROF.items()})
qmvu.write_json(os.path.join(WORK, "summary20.json"), qa._json_safe(summary))
for k, v in WS.items():
    v.to_csv(os.path.join(WORK, f"winner_stats_{k.replace(' ', '_')}.csv"), index=False)
for (y, k), v in RES.items():
    v["table"].to_csv(os.path.join(WORK, f"rules_{y}_{k.replace(' ', '_')}.csv"), index=False)
ALL.drop(columns=[c for c in ALL.columns if ALL[c].dtype == object and c not in ("model", "corpus", "qid", "lang", "cluster")], errors="ignore") \\
   .to_pickle(os.path.join(WORK, "per_query20.pkl"))
print("đã lưu", WORK, f"| Tổng thời gian {(time.time() - T0) / 60:.1f} phút")
"""),
    ]


def consensus_nb():
    """Notebook 21: nhóm câu hỏi (luật 1–2 điều kiện) mà ở CẢ 3 model QMVU cũ thắng nhiều hơn thua. Chỉ CPU, khám phá."""
    base = rules_full_nb()
    load = next(c for c in base if c["cell_type"] == "code" and "W16 = bl.find_paths" in "".join(c["source"]))
    setup_cells = [c for c in base if c["cell_type"] == "code" and ("".join(c["source"]).startswith("%%writefile")
                   or "os.makedirs('/kaggle/working/bl_src'" in "".join(c["source"]) or "import torch, numpy as np, pandas as pd" in "".join(c["source"]))]
    return [
        md("""
# Notebook 21 — QMVU cũ (τ = 0,02): nhóm câu hỏi mà CẢ 3 model đều thắng nhiều hơn thua

**Mục đích.** Tìm các nhóm câu hỏi, mô tả bằng luật 1–2 điều kiện trên mọi metadata của ViDoRe v3 (như notebook 20), mà ở **cả
ColQwen2.5, ColPali v1.3 và ColSmol-256M**, số câu QMVU **thắng** nhiều hơn số câu QMVU **thua**.

- **Thắng** = QMVU (trung bình 3 lần train) có nDCG@10 **cao hơn** M0 (MaxSim gốc) ở câu đó; **thua** = thấp hơn; không đổi thì
  không tính (cột `hoà`: số câu không đổi, vẫn nằm trong nhóm và vẫn tính vào `n` và Δ trung bình).
- **Độ trội** của một model = (thắng − thua) / (thắng + thua), từ −1 đến +1; bảng xếp theo độ trội **nhỏ nhất** trong 3 model (nhóm
  đứng đầu là nhóm mà cả 3 model cùng trội rõ nhất).
- Cột `W3 / L3 (Hit@1)`: số câu QMVU đưa đúng trang lên đầu / làm mất trang đúng ở đầu, ở cả 3 lần train (để đối chiếu).

**Đây là phân tích KHÁM PHÁ** trên toàn bộ dữ liệu: hàng chục nghìn luật được thử. Bảng **mức chung** (mục 5) cho biết bình
thường mỗi model thắng / thua bao nhiêu; bảng **mức ngẫu nhiên** (mục 7) cho biết nhóm câu chọn bừa có bao nhiêu % đạt điều kiện
"cả 3 model thắng > thua".

**Chạy với:** Accelerator **None (CPU)**, Internet OFF. Ước lượng 5–20 phút (**chỉ là ước lượng**).
**Gắn input:** như notebook 20: `qb-offline-core`, `qb-offline-eval`, output notebook 15 bản 2, (nên) output notebook 16.
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]
MIN_N = 100                # mỗi model, nhóm phải có ít nhất MIN_N câu
MIN_CL = 20                # và ít nhất MIN_CL cụm câu hỏi khác nhau
TOP = 40
N_RAND = 300

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
WORK = "/kaggle/working/qmvu_consensus21"
os.makedirs(WORK, exist_ok=True)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *setup_cells,
        md("## 4. Bảng theo câu + mọi metadata của ViDoRe v3 (như notebook 20)"),
        load,
        md("## 5. Mức chung: mỗi model thắng / thua bao nhiêu câu (nDCG@10)"),
        code("""
WL0 = qp.overall_wl(ALL, MODELS)
display(WL0.round(3))
"""),
        md("## 6. Nhóm mà CẢ 3 model đều thắng > thua (nDCG@10), xếp theo độ trội nhỏ nhất"),
        code("""
t = time.time()
CONDS = qp.feature_conditions(ALL, qp.ALL_NUM, qp.ALL_BOOL, qp.ALL_CAT, qp.ALL_MULTI)
CONS, TRIED, FOUND = qp.consensus_rules(ALL, MODELS, "d_nd", MIN_N, MIN_CL, top=TOP, conds=CONDS)
print(f"đã thử {TRIED} luật | đạt (cả {len(MODELS)} model thắng > thua): {len(FOUND)} | {time.time() - t:.0f}s")
display(CONS)
CONS_H, TRIED_H, FOUND_H = qp.consensus_rules(ALL, MODELS, "d_hit", MIN_N, MIN_CL, top=TOP, conds=CONDS)
print(); print(f"--- theo Hit@1 (trang đầu): đã thử {TRIED_H} luật | đạt: {len(FOUND_H)} ---")
display(CONS_H)
"""),
        md("## 7. Mức ngẫu nhiên: nhóm câu chọn bừa (cùng các cụm cho cả 3 model) — bao nhiêu % đạt?"),
        code("""
NULLC = qp.consensus_null(ALL, MODELS, "d_nd", n_rand=N_RAND)
display(NULLC.round(1))
"""),
        md("""
## 7b. Thí nghiệm thêm (KHÁM PHÁ): tập gộp các nhóm — con số tốt đến đâu?

Gộp các nhóm (KHÔNG tính trùng một câu hai lần) rồi so với **toàn bộ bộ test**. Tập gộp được chọn **sau khi** xem kết quả
(chính vì QMVU thắng ở đó), nên con số trên tập gộp gần như chắc chắn đẹp hơn toàn bộ; khi trình bày phải nêu kèm kết quả trên
toàn bộ bộ test và ghi rõ "chọn ra sau khi phân tích". Hit@1 / nDCG@10 của QMVU là TB 3 lần train.
"""),
        code("""
SEL6 = [r for r in FOUND_H if r["rule"] in qp.SUBSET6]
print("tìm thấy", len(SEL6), "/", len(qp.SUBSET6), "nhóm của tập 6:", [r["rule"] for r in SEL6])
UNION6, U6 = qp.union_stats(ALL, [r["mask"] for r in SEL6], MODELS)
print(); print("=== Tập gộp 6 nhóm (biểu đồ / hỗn hợp / ảnh / dược) so với toàn bộ bộ test ==="); display(UNION6.round(2))
SELV = [r for r in FOUND_H if r["rule"] in qp.SUBSET_VISUAL]
print("tìm thấy", len(SELV), "/", len(qp.SUBSET_VISUAL), "nhóm chủ đề nội dung trực quan:", [r["rule"] for r in SELV])
UNIONV, UV = qp.union_stats(ALL, [r["mask"] for r in SELV], MODELS)
print(); print("=== Tập gộp chủ đề NỘI DUNG TRỰC QUAN (biểu đồ / hỗn hợp / ảnh / infographic) so với toàn bộ bộ test ==="); display(UNIONV.round(2))
UNION27, U27 = qp.union_stats(ALL, [r["mask"] for r in FOUND_H], MODELS)
print(); print("=== Tập gộp cả", len(FOUND_H), "nhóm Hit@1 so với toàn bộ bộ test ==="); display(UNION27.round(2))
UNIONND, _ = qp.union_stats(ALL, [r["mask"] for r in FOUND], MODELS)
print(); print("=== Tập gộp cả", len(FOUND), "nhóm nDCG@10 so với toàn bộ bộ test ==="); display(UNIONND.round(2))
"""),
        md("""
## 8. Hồ sơ các nhóm đạt (để liên hệ LT1 / LT2) — mô tả, không phải bằng chứng nhân quả
"""),
        code("""
prof_feats = qp.PROFILE + [(f, qp.X_DESC[f]) for f in ("x_overlap", "x_box_cy", "x_box_edge", "x_md_pipe", "x_md_digit", "x_relpos")]
PROFC = qp.rule_profile(ALL, FOUND[:15], prof_feats) if FOUND else None
if PROFC is not None:
    display(PROFC.round(3))
"""),
        md("## 9. Lưu"),
        code("""
def _t(df):
    return None if df is None else json.loads(df.to_json(force_ascii=False))
qmvu.write_json(os.path.join(WORK, "summary21.json"), qa._json_safe(dict(
    version=qp.VERSION, models=MODELS, min_n=MIN_N, min_cl=MIN_CL, overall=_t(WL0), tried=TRIED, n_found=len(FOUND),
    consensus=_t(CONS), tried_hit=TRIED_H, n_found_hit=len(FOUND_H), consensus_hit=_t(CONS_H), null=_t(NULLC), profile=_t(PROFC),
    union6=_t(UNION6), union_visual=_t(UNIONV), union27=_t(UNION27), union_nd=_t(UNIONND))))
CONS.to_csv(os.path.join(WORK, "consensus_nd.csv"), index=False); CONS_H.to_csv(os.path.join(WORK, "consensus_hit.csv"), index=False)
print("đã lưu", WORK, f"| Tổng thời gian {(time.time() - T0) / 60:.1f} phút")
"""),
    ]


def subset_nb():
    """Notebook 22: tập con câu hỏi mà QT τ0,07 thắng > thua M0 ở CẢ 3 model (khám phá), gộp tham lam, đối chứng, xuất. CPU."""
    return [
        md("""
# Notebook 22 — QT τ0,07: tập con câu hỏi mà CẢ 3 model đều thắng nhiều hơn thua M0 (khám phá, chọn SAU khi xem kết quả)

**Mục đích.** Tìm tập con **lớn nhất** của bộ test ViDoRe v3, ghép từ các luật cụ thể, mà ở **cả ColQwen2.5, ColPali v1.3 và
ColSmol-256M**, biến thể **QT τ0,07** (`QT_tau07_s0`: chỉ sinh T riêng từng câu, q′ = q, τ = 0,07, seed 0) thắng nhiều hơn thua
so với **M0** (MaxSim gốc, cùng đường chấm). Rồi xuất tập con đó thành bộ test theo định dạng ViDoRe v3.

**Định nghĩa (như notebook 21).**
- Mỗi câu hỏi (mỗi bản dịch là một câu): **thắng** = Δ = QT − M0 > 0, **thua** = Δ < 0, **hoà** = không đổi (hoà vẫn nằm trong tập,
  vẫn tính vào số câu và Δ trung bình). Làm riêng cho **Hit@1** và cho **nDCG@10**.
- **Luật** = 1–2 điều kiện trên metadata **không phụ thuộc model** (ngôn ngữ, corpus, query_format, query_types, content_type, 4 cột
  sinh câu hỏi, đáp án, số trang đúng / tài liệu, bbox, vị trí trang, markdown của trang đúng, số từ / tỉ lệ trùng từ câu–trang).
  Ngưỡng số = phân vị 25 / 50 / 75 trên mọi câu. **Không dùng** `n_tok` (đổi theo tokenizer) và độ chắc của M0 (`m0_s1`, `m0_gap12`,
  `m0_std`, đổi theo model) để mọi luật chọn **cùng một tập câu cho cả 3 model**. Bỏ `x_md_img`, `x_md_head` (vô dụng, notebook 20).
- Một luật được nhận khi có ≥ `MIN_N` câu, ≥ `MIN_CL` cụm câu hỏi, và ở **mọi** model thắng > thua.
- **Gộp tham lam** (không gộp mọi luật một lúc): bắt đầu từ tập rỗng; mỗi bước thêm luật làm tập lớn thêm **nhiều nhất** mà tập gộp vẫn
  đạt mức đang xét ở **mọi** model. Ba mức chạy song song để thấy tập co lại thế nào khi đòi hỏi chặt hơn:

| Mức | Điều kiện ở mọi model |
|---|---|
| A | thắng > thua (như yêu cầu gốc) |
| B | thắng ≥ 1,5 × thua |
| C | thắng > thua **và** cận dưới CI95 (theo cụm câu hỏi) của Δ > 0 |

- **Theo chủ đề "nội dung trực quan"** (đơn giản, như notebook 21): chỉ gộp các luật có điều kiện `content_type` là Chart / Image /
  Infographic / Mixed. In thêm toàn bộ câu nội dung trực quan (không chọn theo luật) để đối chiếu.
- **Đối chứng ngẫu nhiên:** đổi dấu Δ ngẫu nhiên theo cụm câu hỏi (cùng một dấu cho cả 3 model), rồi chạy **lại toàn bộ** quy trình
  (tìm luật + gộp tham lam) `N_NULL` lần. Nếu dữ liệu thuần nhiễu cũng tạo được tập con cỡ đó thì tập con thật không nói lên gì hơn may rủi.

**Trung thực.** Tập con được **chọn ra sau khi phân tích**, đúng ở chỗ QT τ0,07 thắng, nên con số trên tập con **thiên lệch lên**.
Mọi bảng đều in kèm **toàn bộ bộ test**. QT chỉ có **1 seed**, nên tập con còn bám cả phần nhiễu riêng của lần train này. Hồ sơ
nhóm (mục 11) chỉ là **mô tả**; nếu từ đó rút ra lý thuyết thì vẫn là **giả thuyết**, phải kiểm lại trên seed / dữ liệu mới.
**Lệch QuARI:** QT bỏ q′ (QuARI có sinh q′); còn lại như QMV-Update (multi-vector, hạng 128, T = I lúc đầu, batch 32, …).

**Checkpoint:** ColQwen → `last.pt`, ColPali / ColSmol → `best.pt` (như notebook 19).

**Chạy với:** Accelerator **None (CPU)**, Internet OFF. Ước lượng 5–20 phút (**chỉ là ước lượng**: notebook 20 / 21 cùng kiểu mất
2–4 phút thật; phần tìm luật + gộp + đối chứng đo trên CPU máy local với dữ liệu ngẫu nhiên cỡ thật chỉ vài giây mỗi lần).

**Gắn input:**

| Input | Dùng để |
|---|---|
| `qb-offline-core`, `qb-offline-eval` | ViDoRe v3 (metadata, qrels, markdown, cỡ ảnh; file gốc để xuất), wheels |
| **output notebook 15 bản 2** | điểm M0, bảng theo câu (cụm câu hỏi, đặc trưng) |
| **output notebook 18** của **mỗi** model, **một bản mỗi model**: ColQwen (notebook), ColPali (dataset `hehesdsd`), ColSmol (dataset `colsmol`) | điểm QT τ0,07 |
| (chỉ khi notebook báo thiếu `eval_inputs`) output notebook 11 | mức liên quan của 100 ứng viên |
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]   # cần đủ 3 model
METRICS = ["hit1", "nd10"]  # làm riêng cho Hit@1 và nDCG@10
LEVELS = ["A", "B", "C"]    # A: thắng > thua; B: thắng ≥ B_RATIO × thua; C: thắng > thua và cận dưới CI95 của Δ > 0
B_RATIO = 1.5
MIN_N = 100                 # mỗi luật: ít nhất MIN_N câu (mỗi model)
MIN_CL = 20                 # và ít nhất MIN_CL cụm câu hỏi
VISUAL = ["Chart", "Image", "Infographic", "Mixed"]   # chủ đề "nội dung trực quan"
N_NULL = 20                 # số lần đối chứng đổi dấu (mỗi lần chạy lại toàn bộ quy trình)
N_BOOT = 1000
TOP = 20
EXPORT = True

import os, sys, time, json, glob, gc, shutil, subprocess, importlib, copy
from concurrent.futures import ThreadPoolExecutor
T0 = time.time()
WORK = "/kaggle/working/qmvu_subset22"
os.makedirs(WORK, exist_ok=True)
"""),
        md("## 2. Cài thư viện offline"),
        code(PIP),
        md("## 3. Ghi module (nhúng từ `baselines/`)"),
        *module_cells(extra=("qmvu_analysis.py", "qmvu_why.py", "qmvu_probe.py", "qmvu_subset.py")),
        code(ANALYSIS_SETUP + """
import qmvu_subset as qs
importlib.reload(qs)
print(qs.selftest()); print("qmvu_subset VERSION", qs.VERSION)
YN = qs.YNAME
"""),
        md("## 4. Tìm input: điểm QT τ0,07 (notebook 18), điểm M0 (notebook 15 bản 2), mức liên quan của ứng viên"),
        code("""
V3 = {c: bl.find_v3_dir(c) for c in bl.CORPORA}
assert all(V3.values()), "Thiếu ViDoRe v3: gắn qb-offline-core + qb-offline-eval"
""" + FIND_NB15 + """
PATHS = {}
for m in MODELS_TO_RUN:
    p, notes = qs.find_inputs(m, bl.CORPORA)
    for n in notes:
        print("  !", n)
    if p is None or m not in set(NB15["model"]):
        print(f"{m}: THIẾU output notebook 18 (hoặc per_query.pkl không có model này)"); continue
    PATHS[m] = p
MODELS = list(PATHS)
assert MODELS == MODELS_TO_RUN, f"cần output notebook 18 của cả {MODELS_TO_RUN}, mới có {MODELS}"
for m in MODELS:
    miss = [c for c in bl.CORPORA if "gains" not in PATHS[m][c]]
    if miss:
        print(f"{m}: không thấy eval_inputs trong output notebook 18 / 15 cho {miss} -> lấy từ output notebook 11")
        for ev in qmvu.prepare_eval(m, miss, V3, ("/kaggle/input",), os.path.join(WORK, "inputs", m)):
            PATHS[m][ev["corpus"]].update(gains=ev["gains"], idcg=ev["idcg"], src="notebook 11")
    bad = [(c, k) for c in bl.CORPORA for k in ("qt", "m0", "gains", "idcg") if not (PATHS[m][c].get(k) and os.path.isfile(PATHS[m][c][k]))]
    assert not bad, f"{m}: thiếu file {bad}"
    p0 = PATHS[m][bl.CORPORA[0]]
    print(f"{qa.LABEL[m]}: checkpoint {p0['ck']} | thư mục {p0['dir']} | mức liên quan lấy từ {sorted({PATHS[m][c]['src'] for c in bl.CORPORA})}")
t = time.time()
with ThreadPoolExecutor(8) as ex:
    META = dict(zip(V3, ex.map(qa.load_v3_meta, V3.values())))
    EXTRA = dict(zip(V3, ex.map(qp.load_extra_meta, V3.values())))
print(f"metadata {time.time() - t:.0f}s")
"""),
        md("""
## 5. Thước đo theo câu của M0 và QT τ0,07 + kiểm tra khớp

M0 tính lại phải khớp notebook 15 (nDCG@10 và Hit@1); QT phải khớp file nDCG@10 của notebook 18; thắng / thua Hit@1 trên toàn bộ
bộ test phải khớp notebook 19. Không khớp → notebook dừng, đừng diễn giải.
"""),
        code("""
t = time.time()
parts, CHK = [], {}
for m in MODELS:
    for c in bl.CORPORA:
        df_, CHK[(m, c)] = qs.eval_unit(m, c, NB15[(NB15.model == m) & (NB15.corpus == c)], META, PATHS[m][c])
        parts.append(df_)
PERQ = pd.concat(parts, ignore_index=True)
CK = pd.DataFrame.from_dict(CHK, orient="index").astype(float)
d_m0, h_m0, d_qt, d_init, n_nan = CK["nd_m0"].max(), int(CK["hit_m0"].sum()), CK["nd_qt"].max(), CK["init"].max(), int(CK["nan"].sum())
print(f"{len(PERQ)} câu | nDCG@10 M0 − notebook 15: lệch tối đa {d_m0:.1e} | Hit@1 M0 khác notebook 15: {h_m0} câu | "
      f"nDCG@10 QT − file notebook 18: {d_qt:.1e} | điểm M0 nb18 − nb15: {d_init:.1e} | câu không có trang đúng (NaN): {n_nan} | {time.time() - t:.0f}s")
assert d_m0 < 1e-9 and h_m0 == 0, "M0 tính lại không khớp notebook 15 — dừng"
assert not (d_qt >= 1e-9), "QT không khớp file nDCG@10 của notebook 18 — dừng"
assert not (d_init > 1e-3), "M0 của notebook 18 không khớp notebook 15 — dừng"
for m in MODELS:
    x = PERQ[PERQ.model == m]
    v = (x["hit1_QT"] - x["hit1_M0"]).values
    wl = (int((v > qs.EPS).sum()), int((v < -qs.EPS).sum()))
    print(f"  {qa.LABEL[m]}: thắng / thua Hit@1 toàn bộ = {wl[0]} / {wl[1]} (notebook 19: {qs.NB19_HIT_WL[m][0]} / {qs.NB19_HIT_WL[m][1]})")
    assert wl == qs.NB19_HIT_WL[m], "không khớp notebook 19 — kiểm tra lại output notebook 18 / checkpoint đã gắn"
"""),
        md("## 6. Bảng câu hỏi (không phụ thuộc model) + điều kiện dùng để tìm luật"),
        code("""
t = time.time()
SIZES = {}
for c in bl.CORPORA:
    need = {p for q in META[c]["boxes"] for p in META[c]["boxes"][q]}
    SIZES[c] = qa.page_sizes(V3[c], need)
Q, REP, BAD = qs.question_table(NB15, MODELS, EXTRA, META, SIZES)
print(f"{len(Q)} câu hỏi | các cột phải giống nhau ở mọi model, số câu lệch: "
      + ", ".join(f"{c}: {sum(v for (m, c2), v in REP.items() if c2 == c)}" for c in qs.Q_COLS if any(c2 == c for (_, c2) in REP)))
assert not BAD, f"cột {BAD} khác nhau giữa các model — dừng"
CODES = pd.factorize(Q["cluster"])[0]
CL = Q["cluster"].values
OUT = qs.outcomes(Q, PERQ, MODELS)
DY = {y: qs.deltas(OUT, MODELS, y) for y in METRICS}
CONDS = qs.conditions(Q)
print(f"{len(CONDS)} điều kiện 1 đặc trưng | {time.time() - t:.0f}s")
print("đặc trưng số  :", [f for f in qs.NUM_I if f in Q])
print("đặc trưng đúng/sai:", [f for f in qs.BOOL_I if f in Q], "| phân loại:", [f for f in qs.CAT_I if f in Q], "| nhiều nhãn:", qs.MULTI_I)
print("KHÔNG dùng (phụ thuộc model):", list(qs.MODEL_DEP), "| bỏ (vô dụng):", list(qs.DROP))
print("content_type:", pd.Series([v for xs in Q["ctype"] for v in qa.as_list(xs)]).value_counts().to_dict())
print("số điều kiện theo đặc trưng:", pd.Series([c["feat"] for c, _ in CONDS]).value_counts().to_dict())
"""),
        md("## 7. Toàn bộ bộ test (mốc so sánh): thắng / thua / hoà, Hit@1 và nDCG@10 thật, Δ kèm CI theo cụm"),
        code("""
ALLROWS = qs.subset_report(np.ones(len(Q), bool), OUT, CL, MODELS, n_boot=N_BOOT)
ALLROWS = ALLROWS[ALLROWS["phạm vi"] == "toàn bộ bộ test"].reset_index(drop=True)
display(ALLROWS.round(2))
"""),
        md("""
## 8. Các luật mà ở MỌI model thắng > thua (1–2 điều kiện), xếp theo độ trội nhỏ nhất

Độ trội của một model = (thắng − thua) / (thắng + thua). Đây là "nhóm luật" để gộp ở mục 9.
"""),
        code("""
POOL, TRIED = {}, {}
for y in METRICS:
    t = time.time()
    POOL[y], TRIED[y] = qs.rule_pool(CONDS, DY[y], CODES, MODELS, MIN_N, MIN_CL)
    nv = sum(qs.is_visual_rule(r, VISUAL) for r in POOL[y])
    print(f"\\n=== {YN[y]}: đã thử {TRIED[y]} luật | đạt (mọi model thắng > thua): {len(POOL[y])} | trong đó chủ đề trực quan: {nv} | {time.time() - t:.0f}s ===")
    display(qs.pool_table(POOL[y], DY[y], CODES, MODELS, y, TOP))
"""),
        md("""
## 9. Gộp tham lam — mỗi thước đo × mỗi mức × (mọi luật | chỉ luật chủ đề trực quan)

Mỗi dòng là một bước: luật thêm vào, số câu thêm, cỡ tập con sau bước đó, và ở từng model: thắng / thua / hoà, Δ (điểm) và cận
dưới CI95 (theo cụm, xấp xỉ chuẩn như notebook 20; bảng mục 10 dùng bootstrap).

**Lưu ý:** gộp tham lam (mỗi bước chọn luật thêm được nhiều câu nhất) **không bảo đảm** ra tập lớn nhất tuyệt đối. Một luật lớn chọn
sớm có thể chặn các luật sau, nên đôi khi mức chặt hơn lại ra tập lớn hơn mức lỏng.
"""),
        code("""
RES = {}
for y in METRICS:
    for pn in ("all", "visual"):
        pool = POOL[y] if pn == "all" else [r for r in POOL[y] if qs.is_visual_rule(r, VISUAL)]
        for lv in LEVELS:
            t = time.time()
            U, st = qs.greedy_union(pool, DY[y], CODES, MODELS, lv, B_RATIO)
            name = f"{y}_{lv}_{pn}"
            RES[name] = dict(y=y, level=lv, pool=pn, U=U, steps=st, n_pool=len(pool))
            print(f"\\n=== {name}: chọn theo {YN[y]}, mức {lv} ({qs.LEVELS[lv]}), nhóm luật {'mọi luật' if pn == 'all' else 'chủ đề trực quan'} "
                  f"({len(pool)} luật) -> {len(st)} luật, {int(U.sum())} câu ({100 * U.mean():.1f}% bộ test), "
                  f"{len(set(CL[U]))} cụm | {time.time() - t:.0f}s ===")
            if st:
                display(qs.steps_table(st, MODELS, y))
rows = []
for name, r in RES.items():
    U = r["U"]
    row = {"tập con": name, "chọn theo": YN[r["y"]], "mức": r["level"], "nhóm luật": r["pool"], "số luật": len(r["steps"]),
           "số câu (mỗi model)": int(U.sum()), "% bộ test": 100 * U.mean(), "số cụm": len(set(CL[U]))}
    for m in MODELS:
        for k in ("hit1", "nd10"):
            a, b = OUT[m][k]
            row[f"{qa.LABEL[m]}: Δ{YN[k]}"] = 100 * float(np.nanmean((b - a)[U])) if U.any() else np.nan
    rows.append(row)
SUMM = pd.DataFrame(rows)
print("\\n=== TÓM TẮT (Δ = TB mọi câu trong tập con, điểm; toàn bộ bộ test ở mục 7) ===")
display(SUMM.round(2))
"""),
        md("""
## 10. Từng tập con so với toàn bộ bộ test (CI95 bootstrap theo cụm câu hỏi) — CHỌN RA SAU KHI PHÂN TÍCH

Dòng cuối: toàn bộ câu "nội dung trực quan" (không chọn theo luật), để đối chiếu.
"""),
        code("""
REPORT = {}
for name, r in RES.items():
    if not r["U"].any():
        print(f"\\n=== {name}: tập rỗng (không có luật nào đạt mức) ==="); continue
    REPORT[name] = qs.subset_report(r["U"], OUT, CL, MODELS, label=name, n_boot=N_BOOT)
    print(f"\\n=== {name} ==="); display(REPORT[name].round(2))
VIS = qs.visual_mask(Q, VISUAL)
REPORT["visual_all_questions"] = qs.subset_report(VIS, OUT, CL, MODELS, label="mọi câu nội dung trực quan", n_boot=N_BOOT)
print(f"\\n=== Mọi câu có content_type thuộc {VISUAL} (không chọn theo luật): {int(VIS.sum())} câu ===")
display(REPORT["visual_all_questions"].round(2))
"""),
        md("""
## 10b. Mức ngẫu nhiên: đổi dấu Δ theo cụm rồi chạy LẠI toàn bộ quy trình (chỉ nhóm "mọi luật")

`số lần ngẫu nhiên ≥ thật` lớn → dữ liệu thuần nhiễu cũng tạo được tập con cỡ đó, tức là tập con thật **không** nói lên gì hơn may
rủi. Lưu ý: đổi dấu làm dữ liệu cân bằng thắng / thua; nếu toàn bộ bộ test của QT nghiêng về thua (xem mục 7) thì ngẫu nhiên **dễ**
tạo tập lớn hơn thật hơn một chút, nên phép so này hơi nghiêng về phía "không hơn may rủi". Ngược lại, tập con thật **lớn hơn** hầu
hết các lần ngẫu nhiên mới là dấu hiệu có nhóm thật.
"""),
        code("""
t = time.time()
REAL = {(y, lv): dict(pool=len(POOL[y]), size=int(RES[f"{y}_{lv}_all"]["U"].sum()), rules=len(RES[f"{y}_{lv}_all"]["steps"]))
        for y in METRICS for lv in LEVELS}
NULL = qs.null_runs(CONDS, DY, CODES, MODELS, METRICS, LEVELS, N_NULL, MIN_N, MIN_CL, B_RATIO, seed=0) if N_NULL else None
NULLC = qs.null_compare(REAL, NULL) if NULL is not None else None
if NULLC is not None:
    display(NULLC.round(3))
print(f"{(time.time() - t) / 60:.1f} phút")
"""),
        md("""
## 11. Hồ sơ các tập con (MÔ TẢ, để liên hệ LT1 / LT2 hoặc gợi ý giả thuyết mới — không phải bằng chứng nhân quả)

Cột theo model (độ chắc của M0, M0 sai vì trang anh em, M0 khớp vào vùng bằng chứng…) là của **từng model**; cột metadata giống
nhau ở mọi model.
"""),
        code("""
SUBS = {name: r["U"] for name, r in RES.items() if r["U"].any()}
SUBS["mọi câu nội dung trực quan"] = VIS
PROF = qs.profile22(NB15, Q, SUBS, MODELS)
for m in MODELS:
    print(f"\\n=== {qa.LABEL[m]} ==="); display(PROF[m].round(3))
"""),
        md("""
## 12. Xuất các tập con theo định dạng ViDoRe v3 (queries + qrels; corpus trang giữ nguyên, không chép)

Mỗi tập con không rỗng: `WORK/subsets/<tên>/vidore_v3_<corpus>/{queries,qrels}/*.parquet`, `subset_questions.csv`, `rules.json`,
`README.md`. Kiểm tra: áp lại luật đã đóng băng (ngưỡng số) phải ra đúng tập con; số hàng queries = số câu.
"""),
        code("""
EXP = os.path.join(WORK, "subsets")
CKTXT = ", ".join(f"{qa.LABEL[m]} {PATHS[m][bl.CORPORA[0]]['ck']}.pt" for m in MODELS)
INDEX = []
if EXPORT:
    for name, r in RES.items():
        U = r["U"]
        if not U.any():
            continue
        step_of = np.zeros(len(Q), int)
        acc = np.zeros(len(Q), bool)
        for s in r["steps"]:
            mk = qs.apply_conds(Q, s["conds"])
            step_of[mk & (step_of == 0)] = s["step"]
            acc |= mk
        assert (acc == U).all(), f"{name}: áp lại luật đã đóng băng không ra đúng tập con"
        d = os.path.join(EXP, name)
        cnt = qs.export_subset(d, U, Q, V3)
        assert all(v["queries"] == v["expected"] for v in cnt.values()), cnt
        pd.DataFrame(dict(corpus=Q["corpus"], query_id=Q["qid"], language=Q["lang"], cluster=Q["cluster"], step=step_of))[U] \\
          .to_csv(os.path.join(d, "subset_questions.csv"), index=False)
        qmvu.write_json(os.path.join(d, "rules.json"), dict(variant=qs.VARIANT, checkpoints=CKTXT, metric=r["y"], level=r["level"],
                                                            level_text=qs.LEVELS[r["level"]], pool=r["pool"], min_n=MIN_N, min_cl=MIN_CL,
                                                            rules=qs.rules_json(r["steps"])))
        if r["pool"] == "all" and NULLC is not None:
            x = NULLC[(NULLC["thước đo"] == YN[r["y"]]) & NULLC["mức"].str.startswith(r["level"])].iloc[0]
            null_line = (f"tập con thật {x['tập con thật (câu)']} câu; {N_NULL} lần đổi dấu: trung vị {x['ngẫu nhiên: trung vị']:.0f}, "
                         f"lớn nhất {x['ngẫu nhiên: lớn nhất']} câu; số lần ngẫu nhiên ≥ thật {x['số lần ngẫu nhiên ≥ thật']}.")
        else:
            null_line = "không chạy đối chứng riêng cho nhóm luật chủ đề trực quan."
        with open(os.path.join(d, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(qs.readme(name, r["y"], r["level"], "mọi luật" if r["pool"] == "all" else f"chỉ luật có content_type ∈ {VISUAL}",
                               r["steps"], qa.md_table(REPORT[name].round(2), index=False), null_line,
                               dict(ck=CKTXT, min_n=MIN_N, min_cl=MIN_CL)))
        INDEX.append({"tập con": name, "số câu": int(U.sum()), "số luật": len(r["steps"]),
                      "corpus có câu": len(cnt), "hàng queries": sum(v["queries"] for v in cnt.values()),
                      "hàng qrels": sum(v["qrels"] for v in cnt.values())})
    INDEX = pd.DataFrame(INDEX)
    with open(os.path.join(EXP, "INDEX.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Các tập con của notebook 22 (CHỌN RA SAU KHI PHÂN TÍCH; biến thể {qs.VLABEL}, {CKTXT})\\n\\n"
                 + qa.md_table(INDEX, index=False) + "\\n")
    display(INDEX)
    print("đã xuất vào", EXP)
"""),
        md("## 13. Lưu tổng hợp"),
        code("""
def _t(df):
    return None if df is None else json.loads(df.to_json(force_ascii=False))
qmvu.write_json(os.path.join(WORK, "summary22.json"), qa._json_safe(dict(
    version=qs.VERSION, variant=qs.VARIANT, models=MODELS, checkpoints=CKTXT, min_n=MIN_N, min_cl=MIN_CL, b_ratio=B_RATIO,
    visual=VISUAL, n_null=N_NULL, check=dict(d_m0=float(d_m0), h_m0=h_m0, d_qt=float(d_qt), d_init=float(d_init)),
    full=_t(ALLROWS), tried={y: TRIED[y] for y in METRICS}, pool={y: len(POOL[y]) for y in METRICS}, summary=_t(SUMM),
    reports={k: _t(v) for k, v in REPORT.items()}, null=_t(NULLC), profile={m: _t(v) for m, v in PROF.items()},
    steps={k: qs.rules_json(r["steps"]) for k, r in RES.items()})))
PERQ.to_pickle(os.path.join(WORK, "per_query22.pkl"))
Q.drop(columns=["text"]).to_pickle(os.path.join(WORK, "questions22.pkl"))
print("đã lưu", WORK, f"| Tổng thời gian {(time.time() - T0) / 60:.1f} phút")
"""),
    ]


def theme_nb():
    """Notebook 23 (CPU, chỉ cần output notebook 22): điểm của từng nhóm chủ đề trong tập nd10_C_all."""
    return [
        md("""
# Notebook 23 — tập nDCG mức C (`nd10_C_all`) của notebook 22: điểm của từng nhóm chủ đề

**Mục đích.** Tập `nd10_C_all` (8.661 câu, QT τ0,07 thắng > thua M0 ở cả 3 model) được ghép từ 30 luật. Báo cáo
`BAO_CAO_NB22_LY_THUYET.md` chia 30 luật thành 4 nhóm chủ đề: **con số / bảng** (8 luật), **nội dung không phải chữ** (8 luật),
**vùng bằng chứng sát mép trên / dưới** (4 luật), **khác** (10 luật). Mỗi câu thuộc đúng **một** nhóm: nhóm của luật đầu tiên
(theo thứ tự gộp) chứa câu đó. Notebook này tính, cho từng nhóm và cho **2 nhóm cuối gộp lại**:
- số câu, số cụm; thắng / thua / hoà, tỉ lệ thắng : thua;
- Hit@1 và nDCG@10 thật (thang 0–100) của M0 và QT τ0,07, Δ kèm CI95 bootstrap theo cụm câu hỏi (2.000 lần);
- nhóm có đạt mức A / B / C của notebook 22 ở cả 3 model không (C ở đây dùng cận dưới CI **bootstrap**; notebook 22 lúc chọn dùng SE
  giải tích, nên có thể lệch nhẹ).

**Trung thực.** Các nhóm là **chia nhỏ một tập đã chọn sau khi phân tích**. Số trên từng nhóm chỉ để mô tả, không phải bằng chứng
mới. Luôn đọc kèm dòng "toàn bộ bộ test".

**Input:** chỉ output notebook 22 (Add Input → tab Notebooks). **Chạy:** CPU, Internet OFF, không cần cài thư viện.
Ước lượng 1–3 phút (chỉ là ước lượng).

**Tự kiểm (dừng nếu sai):** cả tập khớp notebook 22 (8.661 câu; thắng / thua nDCG 1799/1641 · 1597/1537 · 1662/1588); thắng / thua
nDCG của từng nhóm khớp số tính tay từ bảng gộp của notebook 22; toàn bộ bộ test khớp (Hit@1 266/296 · 259/292 · 333/317).
"""),
        code(r"""
import os, json, time
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
T0 = time.time()
SUBSET = "nd10_C_all"
N_BOOT = 2000
B_RATIO = 1.5
WORK = "/kaggle/working/nb23_themes"
os.makedirs(WORK, exist_ok=True)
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
GROUPS = list(THEMES) + ["Mép + khác (2 nhóm cuối gộp)"]
# thắng / thua nDCG@10 của từng nhóm, tính tay từ bảng gộp tham lam của notebook 22 (hiệu giữa các bước) — dùng để tự kiểm
EXP_ND = {"Con số / bảng": [(1055, 888), (847, 833), (960, 836)],
          "Nội dung không phải chữ": [(359, 336), (344, 315), (332, 321)],
          "Vùng bằng chứng sát mép trên / dưới": [(65, 90), (72, 83), (67, 86)],
          "Khác": [(320, 327), (334, 306), (303, 345)],
          "Mép + khác (2 nhóm cuối gộp)": [(385, 417), (406, 389), (370, 431)],
          "Cả tập nDCG mức C": [(1799, 1641), (1597, 1537), (1662, 1588)]}
EXP_FULL_HIT = [(266, 296), (259, 292), (333, 317)]
"""),
        md("## 1. Tìm output notebook 22"),
        code(r"""
def find_dir(name, root="/kaggle/input", max_depth=6):
    hits, level = [], [root]
    for _ in range(max_depth):
        nxt = []
        for d in level:
            try:
                for e in os.scandir(d):
                    if e.is_dir():
                        (hits if e.name == name else nxt).append(e.path)
            except (PermissionError, FileNotFoundError):
                pass
        if hits:
            break
        level = nxt
    return sorted(hits)
HITS = [h for h in find_dir("qmvu_subset22") if os.path.exists(os.path.join(h, "per_query22.pkl"))]
assert HITS, "Không thấy output notebook 22 (thư mục qmvu_subset22 có per_query22.pkl): gắn output notebook 22 qua Add Input → Notebooks"
if len(HITS) > 1:
    print("CHÚ Ý: thấy nhiều bản output notebook 22, dùng bản đầu:", HITS)
D22 = HITS[0]
SUBDIR = os.path.join(D22, "subsets", SUBSET)
print("dùng", D22)
PERQ = pd.read_pickle(os.path.join(D22, "per_query22.pkl"))
Q = pd.read_pickle(os.path.join(D22, "questions22.pkl"))
SQ = pd.read_csv(os.path.join(SUBDIR, "subset_questions.csv"))
RJ = json.load(open(os.path.join(SUBDIR, "rules.json"), encoding="utf-8"))
print(f"PERQ {len(PERQ)} hàng | Q {len(Q)} câu | tập {SUBSET}: {len(SQ)} câu, {len(RJ['rules'])} luật | biến thể {RJ['variant']} | {RJ['checkpoints']}")
"""),
        md("## 2. Gán mỗi câu vào nhóm chủ đề (theo luật đầu tiên chứa nó) + kiểm tra"),
        code(r"""
rule_of_step = {r["step"]: r["rule"] for r in RJ["rules"]}
all_rules = [x for v in THEMES.values() for x in v]
assert sorted(all_rules) == sorted(rule_of_step.values()), (
    "danh sách luật khác notebook 22: " + str(sorted(set(all_rules) ^ set(rule_of_step.values()))))
theme_of_rule = {x: t for t, v in THEMES.items() for x in v}
SQ["theme"] = SQ["step"].map(lambda s: theme_of_rule[rule_of_step[int(s)]])
assert (SQ["step"] > 0).all()
key = lambda c, q: list(zip(c.astype(str), q.astype(str)))
Q = Q.reset_index(drop=True)
Q["_k"] = key(Q["corpus"], Q["qid"])
SQ["_k"] = key(SQ["corpus"], SQ["query_id"])
th = dict(zip(SQ["_k"], SQ["theme"]))
Q["theme"] = Q["_k"].map(th)
assert Q["theme"].notna().sum() == len(SQ) == 8661, (Q["theme"].notna().sum(), len(SQ))
print(Q["theme"].value_counts().to_string())

# kết quả theo câu, xếp đúng thứ tự của Q
OUT = {}
for m in MODELS:
    x = PERQ[PERQ["model"] == m].copy()
    x["_k"] = key(x["corpus"], x["qid"])
    x = x.set_index("_k").reindex(Q["_k"])
    assert x["hit1_M0"].notna().all() and len(x) == len(Q), m
    OUT[m] = {k: (x[f"{k}_M0"].values.astype(float), x[f"{k}_QT"].values.astype(float)) for k in ("hit1", "nd10")}
CL = Q["cluster"].astype(str).values
"""),
        md("## 3. Điểm của từng nhóm"),
        code(r"""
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

def group_rows(name, sel):
    rows = []
    for m in MODELS:
        r = {"nhóm": name, "model": LABEL[m], "số câu": int(sel.sum()), "số cụm": len(set(CL[sel]))}
        for k, nm in (("hit1", "Hit@1"), ("nd10", "nDCG@10")):
            a, b = OUT[m][k]
            d = (b - a)[sel]
            W, L = int((d > 1e-9).sum()), int((d < -1e-9).sum())
            mu, lo, hi = cluster_ci(d, CL[sel])
            r.update({f"{nm} thắng/thua/hoà": f"{W}/{L}/{len(d) - W - L}", f"{nm} thắng:thua": round(W / L, 2) if L else np.inf,
                      f"{nm} M0": 100 * a[sel].mean(), f"{nm} QT": 100 * b[sel].mean(), f"Δ{nm}": 100 * mu,
                      f"CI Δ{nm}": f"[{100 * lo:+.2f}; {100 * hi:+.2f}]", f"_{k}_W": W, f"_{k}_L": L, f"_{k}_lo": lo})
        rows.append(r)
    return rows

SEL = {t: (Q["theme"] == t).values for t in THEMES}
SEL["Mép + khác (2 nhóm cuối gộp)"] = SEL["Vùng bằng chứng sát mép trên / dưới"] | SEL["Khác"]
SEL["Cả tập nDCG mức C"] = Q["theme"].notna().values
SEL["Toàn bộ bộ test"] = np.ones(len(Q), bool)
RES = pd.DataFrame([r for name, sel in SEL.items() for r in group_rows(name, sel)])

# tự kiểm
for name, exp in EXP_ND.items():
    got = [(int(r["_nd10_W"]), int(r["_nd10_L"])) for _, r in RES[RES["nhóm"] == name].iterrows()]
    assert got == exp, f"{name}: thắng/thua nDCG {got} khác số tính từ notebook 22 {exp}"
got = [(int(r["_hit1_W"]), int(r["_hit1_L"])) for _, r in RES[RES["nhóm"] == "Toàn bộ bộ test"].iterrows()]
assert got == EXP_FULL_HIT, got
print("tự kiểm OK: thắng/thua nDCG từng nhóm và cả tập khớp notebook 22; Hit@1 toàn bộ khớp notebook 19")

SHOW = [c for c in RES.columns if not c.startswith("_")]
for name in SEL:
    print(f"\n=== {name} ===")
    display(RES[RES["nhóm"] == name][SHOW].drop(columns="nhóm").round(2).set_index("model"))
"""),
        md("## 4. Nhóm có đạt mức A / B / C ở cả 3 model không"),
        code(r"""
def level(g, k):
    W, L, lo = g[f"_{k}_W"].values, g[f"_{k}_L"].values, g[f"_{k}_lo"].values
    A = bool((W > L).all())
    B = bool(A and (W >= B_RATIO * L).all())
    C = bool(A and (lo > 0).all())
    return ", ".join(x for x, ok in (("A", A), ("B", B), ("C", C)) if ok) or "—"

LV = []
for name in SEL:
    g = RES[RES["nhóm"] == name]
    LV.append({"nhóm": name, "số câu": int(g["số câu"].iloc[0]),
               "mức đạt ở cả 3 model — Hit@1": level(g, "hit1"), "mức đạt ở cả 3 model — nDCG@10": level(g, "nd10"),
               "ΔHit@1 (3 model)": " · ".join(f"{v:+.2f}" for v in g["ΔHit@1"]),
               "ΔnDCG@10 (3 model)": " · ".join(f"{v:+.2f}" for v in g["ΔnDCG@10"])})
LV = pd.DataFrame(LV)
display(LV)
print("A: thắng > thua; B: thắng ≥ 1,5 × thua; C: thắng > thua và cận dưới CI95 bootstrap > 0; '—': không đạt cả A")
"""),
        md("## 5. Lưu"),
        code(r"""
RES[SHOW].round(4).to_csv(os.path.join(WORK, "themes_nd10C.csv"), index=False)
LV.to_csv(os.path.join(WORK, "themes_levels.csv"), index=False)
with open(os.path.join(WORK, "themes_nd10C.md"), "w", encoding="utf-8") as fh:
    fh.write("# Điểm từng nhóm chủ đề của nd10_C_all (CHỌN RA SAU KHI PHÂN TÍCH)\n\n")
    for df in (LV, RES[SHOW].round(2)):
        fh.write("| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n")
        for row in df.itertuples(index=False):
            fh.write("| " + " | ".join(map(str, row)) + " |\n")
        fh.write("\n")
print("đã lưu", WORK, f"| {(time.time() - T0) / 60:.1f} phút")
"""),
    ]


def clean_nb():
    """Notebook 24 (CPU, chỉ cần output notebook 22): bỏ khỏi nd10_C_all các câu QT thua M0 (nDCG@10) ở cả 3 model, tính lại điểm
    success (2 nhóm đầu) / research gap (mép + khác), xuất tập đã lọc."""
    return [
        md("""
# Notebook 24 — tập `nd10_C_all` đã lọc: bỏ các câu QT thua ở cả 3 model, điểm success / research gap

**Mục đích.** Từ tập `nd10_C_all` của notebook 22 (8.661 câu, QT τ0,07):
1. Gán mỗi câu vào nhóm chủ đề như notebook 23 (nhóm của luật đầu tiên chứa câu đó).
2. **Success** = 2 nhóm đầu (*con số / bảng* + *nội dung không phải chữ*, liên quan LT1 / LT2). **Research gap** = *vùng bằng
   chứng sát mép* + *khác*.
3. **Lọc:** bỏ các câu mà QT thua M0 theo nDCG@10 ở **cả 3 model** (ColQwen2.5, ColPali v1.3, ColSmol-256M).
4. Tính Hit@1, nDCG@10 (M0, QT, Δ, CI95 bootstrap theo cụm, thắng / thua / hoà, mức A / B / C) **trước và sau lọc** cho từng nhóm.
5. Xuất tập đã lọc (queries + qrels theo định dạng ViDoRe v3, danh sách câu kèm nhóm, danh sách câu đã bỏ, README).

**Input:** chỉ output notebook 22 (Add Input → tab Notebooks). **Chạy:** CPU, Internet OFF. Ước lượng 1–3 phút (chỉ là ước lượng).

**Tự kiểm (dừng nếu sai):** trước lọc khớp notebook 22 / 23 (thắng / thua nDCG từng nhóm); sau lọc số câu thắng không đổi và số câu
thua của mỗi model giảm đúng bằng số câu đã bỏ; số câu trong file queries xuất ra khớp số câu giữ lại.
"""),
        code(r"""
import os, json, time, shutil
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
T0 = time.time()
SUBSET = "nd10_C_all"
N_BOOT = 2000
B_RATIO = 1.5
WORK = "/kaggle/working/nb24_clean"
os.makedirs(WORK, exist_ok=True)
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
# thắng / thua nDCG@10 trước lọc (notebook 22 / 23) — để tự kiểm
EXP_ND = {"Con số / bảng": [(1055, 888), (847, 833), (960, 836)],
          "Nội dung không phải chữ": [(359, 336), (344, 315), (332, 321)],
          "Research gap (mép + khác)": [(385, 417), (406, 389), (370, 431)],
          "Cả tập nDCG mức C": [(1799, 1641), (1597, 1537), (1662, 1588)]}
N_SUBSET = 8661
"""),
        md("## 1. Tìm output notebook 22"),
        code(r"""
def find_dir(name, root="/kaggle/input", max_depth=6):
    hits, level = [], [root]
    for _ in range(max_depth):
        nxt = []
        for d in level:
            try:
                for e in os.scandir(d):
                    if e.is_dir():
                        (hits if e.name == name else nxt).append(e.path)
            except (PermissionError, FileNotFoundError):
                pass
        if hits:
            break
        level = nxt
    return sorted(hits)
HITS = [h for h in find_dir("qmvu_subset22") if os.path.exists(os.path.join(h, "per_query22.pkl"))]
assert HITS, "Không thấy output notebook 22 (thư mục qmvu_subset22 có per_query22.pkl): gắn output notebook 22 qua Add Input → Notebooks"
if len(HITS) > 1:
    print("CHÚ Ý: thấy nhiều bản output notebook 22, dùng bản đầu:", HITS)
D22 = HITS[0]
SUBDIR = os.path.join(D22, "subsets", SUBSET)
print("dùng", D22)
PERQ = pd.read_pickle(os.path.join(D22, "per_query22.pkl"))
Q = pd.read_pickle(os.path.join(D22, "questions22.pkl")).reset_index(drop=True)
SQ = pd.read_csv(os.path.join(SUBDIR, "subset_questions.csv"))
RJ = json.load(open(os.path.join(SUBDIR, "rules.json"), encoding="utf-8"))
print(f"PERQ {len(PERQ)} hàng | Q {len(Q)} câu | tập {SUBSET}: {len(SQ)} câu, {len(RJ['rules'])} luật | biến thể {RJ['variant']} | {RJ['checkpoints']}")
"""),
        md("## 2. Gán nhóm, tìm các câu QT thua ở cả 3 model"),
        code(r"""
rule_of_step = {r["step"]: r["rule"] for r in RJ["rules"]}
all_rules = [x for v in THEMES.values() for x in v]
assert sorted(all_rules) == sorted(rule_of_step.values()), (
    "danh sách luật khác notebook 22: " + str(sorted(set(all_rules) ^ set(rule_of_step.values()))))
theme_of_rule = {x: t for t, v in THEMES.items() for x in v}
SQ["theme"] = SQ["step"].map(lambda s: theme_of_rule[rule_of_step[int(s)]])
key = lambda c, q: list(zip(c.astype(str), q.astype(str)))
Q["_k"] = key(Q["corpus"], Q["qid"])
SQ["_k"] = key(SQ["corpus"], SQ["query_id"])
Q["theme"] = Q["_k"].map(dict(zip(SQ["_k"], SQ["theme"])))
IN = Q["theme"].notna().values
assert IN.sum() == len(SQ) == N_SUBSET, (IN.sum(), len(SQ))

OUT = {}
for m in MODELS:
    x = PERQ[PERQ["model"] == m].copy()
    x["_k"] = key(x["corpus"], x["qid"])
    x = x.set_index("_k").reindex(Q["_k"])
    assert x["hit1_M0"].notna().all() and len(x) == len(Q), m
    OUT[m] = {k: (x[f"{k}_M0"].values.astype(float), x[f"{k}_QT"].values.astype(float)) for k in ("hit1", "nd10")}
CL = Q["cluster"].astype(str).values
D_ND = np.stack([OUT[m]["nd10"][1] - OUT[m]["nd10"][0] for m in MODELS])      # (3, câu)
D_HIT = np.stack([OUT[m]["hit1"][1] - OUT[m]["hit1"][0] for m in MODELS])
LOSE3 = IN & (D_ND < -1e-9).all(0)
KEEP = IN & ~LOSE3
print(f"câu QT thua M0 (nDCG@10) ở cả 3 model, trong tập {SUBSET}: {LOSE3.sum()} / {IN.sum()} "
      f"→ giữ lại {KEEP.sum()} câu")
print(f"(tham khảo) câu QT thua M0 theo Hit@1 ở cả 3 model trong tập: {(IN & (D_HIT < -1e-9).all(0)).sum()}")
print("số câu bỏ theo nhóm:"); print(Q.loc[LOSE3, "theme"].value_counts().to_string())
"""),
        md("## 3. Điểm trước và sau lọc"),
        code(r"""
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

def group_rows(name, stage, sel):
    rows = []
    for m in MODELS:
        r = {"nhóm": name, "bước": stage, "model": LABEL[m], "số câu": int(sel.sum()), "số cụm": len(set(CL[sel]))}
        for k, nm in (("hit1", "Hit@1"), ("nd10", "nDCG@10")):
            a, b = OUT[m][k]
            d = (b - a)[sel]
            W, L = int((d > 1e-9).sum()), int((d < -1e-9).sum())
            mu, lo, hi = cluster_ci(d, CL[sel])
            r.update({f"{nm} thắng/thua/hoà": f"{W}/{L}/{len(d) - W - L}", f"{nm} thắng:thua": round(W / L, 2) if L else np.inf,
                      f"{nm} M0": 100 * a[sel].mean(), f"{nm} QT": 100 * b[sel].mean(), f"Δ{nm}": 100 * mu,
                      f"CI Δ{nm}": f"[{100 * lo:+.2f}; {100 * hi:+.2f}]", f"_{k}_W": W, f"_{k}_L": L, f"_{k}_lo": lo})
        rows.append(r)
    return rows

TH = Q["theme"].values
BASE = {"Con số / bảng": TH == "Con số / bảng",
        "Nội dung không phải chữ": TH == "Nội dung không phải chữ",
        "Success (2 nhóm đầu gộp)": np.isin(TH, SUCCESS),
        "Research gap (mép + khác)": np.isin(TH, GAP),
        "Cả tập nDCG mức C": IN}
rows = []
for name, sel in BASE.items():
    rows += group_rows(name, "trước lọc", sel)
    rows += group_rows(name, "sau lọc", sel & KEEP)
rows += group_rows("Toàn bộ bộ test (không lọc)", "—", np.ones(len(Q), bool))
RES = pd.DataFrame(rows)

# tự kiểm
for name, exp in EXP_ND.items():
    g = RES[(RES["nhóm"] == name) & (RES["bước"] == "trước lọc")]
    got = [(int(r["_nd10_W"]), int(r["_nd10_L"])) for _, r in g.iterrows()]
    assert got == exp, f"{name}: thắng/thua nDCG trước lọc {got} khác notebook 22 / 23 {exp}"
for name, sel in BASE.items():
    nb = int((sel & LOSE3).sum())
    g0 = RES[(RES["nhóm"] == name) & (RES["bước"] == "trước lọc")].reset_index(drop=True)
    g1 = RES[(RES["nhóm"] == name) & (RES["bước"] == "sau lọc")].reset_index(drop=True)
    assert (g0["_nd10_W"] == g1["_nd10_W"]).all() and (g0["_nd10_L"] - g1["_nd10_L"] == nb).all(), name
print("tự kiểm OK: trước lọc khớp notebook 22 / 23; sau lọc số thắng giữ nguyên, số thua giảm đúng bằng số câu bỏ")

SHOW = [c for c in RES.columns if not c.startswith("_")]
for name in list(BASE) + ["Toàn bộ bộ test (không lọc)"]:
    print(f"\n=== {name} ===")
    display(RES[RES["nhóm"] == name][SHOW].drop(columns="nhóm").round(2).set_index(["bước", "model"]))
"""),
        md("## 4. Bảng tóm tắt và mức A / B / C ở cả 3 model"),
        code(r"""
def level(g, k):
    W, L, lo = g[f"_{k}_W"].values, g[f"_{k}_L"].values, g[f"_{k}_lo"].values
    A = bool((W > L).all())
    B = bool(A and (W >= B_RATIO * L).all())
    C = bool(A and (lo > 0).all())
    return ", ".join(x for x, ok in (("A", A), ("B", B), ("C", C)) if ok) or "—"

SUM = []
for (name, stage), g in RES.groupby(["nhóm", "bước"], sort=False):
    SUM.append({"nhóm": name, "bước": stage, "số câu": int(g["số câu"].iloc[0]),
                "nDCG thắng/thua (3 model)": " · ".join(f"{w}/{l}" for w, l in zip(g["_nd10_W"], g["_nd10_L"])),
                "ΔnDCG@10 (3 model)": " · ".join(f"{v:+.2f}" for v in g["ΔnDCG@10"]),
                "CI ΔnDCG@10": " · ".join(g["CI ΔnDCG@10"]),
                "Hit@1 thắng/thua (3 model)": " · ".join(f"{w}/{l}" for w, l in zip(g["_hit1_W"], g["_hit1_L"])),
                "ΔHit@1 (3 model)": " · ".join(f"{v:+.2f}" for v in g["ΔHit@1"]),
                "mức nDCG": level(g, "nd10"), "mức Hit@1": level(g, "hit1")})
SUM = pd.DataFrame(SUM)
display(SUM)
print("A: thắng > thua; B: thắng ≥ 1,5 × thua; C: thắng > thua và cận dưới CI95 bootstrap > 0; '—': không đạt cả A. "
      "Mỗi ô: ColQwen2.5 · ColPali v1.3 · ColSmol-256M")
"""),
        md("## 5. Xuất tập đã lọc"),
        code(r"""
import pyarrow as pa, pyarrow.compute as pc, pyarrow.parquet as pq
OUTDIR = os.path.join(WORK, "nd10_C_clean")
if os.path.exists(OUTDIR):
    shutil.rmtree(OUTDIR)
os.makedirs(OUTDIR)
keep_k = set(Q.loc[KEEP, "_k"])
SQ["kept"] = SQ["_k"].map(lambda k: k in keep_k)
SQ.loc[SQ["kept"]].drop(columns=["_k", "kept"]).to_csv(os.path.join(OUTDIR, "subset_questions.csv"), index=False)
RM = Q.loc[LOSE3, ["corpus", "qid", "theme"] + [c for c in ("lang", "cluster", "text") if c in Q.columns]].copy()
for i, m in enumerate(MODELS):
    RM[f"ΔnDCG@10 {LABEL[m]}"] = 100 * D_ND[i][LOSE3]
RM.to_csv(os.path.join(OUTDIR, "removed_questions.csv"), index=False)

n_q = 0
for cdir in sorted(d for d in os.listdir(SUBDIR) if os.path.isdir(os.path.join(SUBDIR, d))):
    corpus = cdir.replace("vidore_v3_", "", 1)
    ids = sorted(str(q) for c, q in keep_k if c == corpus)
    for sub in ("queries", "qrels"):
        src = os.path.join(SUBDIR, cdir, sub)
        if not os.path.isdir(src):
            continue
        od = os.path.join(OUTDIR, cdir, sub)
        os.makedirs(od, exist_ok=True)
        for f in sorted(os.listdir(src)):
            if not f.endswith(".parquet"):
                continue
            t = pq.read_table(os.path.join(src, f))
            col = t.column("query_id")
            vs = pa.array([int(q) for q in ids], type=col.type) if pa.types.is_integer(col.type) else pa.array(ids).cast(col.type)
            t2 = t.filter(pc.is_in(col, value_set=vs))
            pq.write_table(t2, os.path.join(od, f))
            if sub == "queries":
                n_q += t2.num_rows
assert n_q == KEEP.sum(), f"số câu trong queries xuất ra ({n_q}) khác số câu giữ lại ({KEEP.sum()})"
print(f"đã xuất {n_q} câu (queries) vào {OUTDIR}")

def md_table(df):
    s = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return s + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False))

n_rm = int(LOSE3.sum())
VAR_, CK_ = RJ["variant"], RJ["checkpoints"]
with open(os.path.join(OUTDIR, "README.md"), "w", encoding="utf-8") as fh:
    fh.write(f'''# Tập `nd10_C_clean` (notebook 24)

## Cách tạo
1. Tập `{SUBSET}` của notebook 22: {N_SUBSET} câu, ghép tham lam từ 30 luật 1–2 điều kiện mà ở cả 3 model QT τ0,07 thắng > thua
   M0 theo nDCG@10 và cận dưới CI > 0 (chọn sau khi xem kết quả).
2. Gán nhóm: mỗi câu thuộc nhóm của luật đầu tiên chứa nó. Success = con số / bảng + nội dung không phải chữ; research gap =
   vùng bằng chứng sát mép + khác.
3. Lọc: bỏ {n_rm} câu mà QT thua M0 theo nDCG@10 ở cả 3 model (danh sách trong `removed_questions.csv`). Còn {int(KEEP.sum())} câu.

Biến thể: {VAR_}; checkpoint: {CK_}. Δ = QT − M0, thang 0–100, CI95 bootstrap theo cụm câu hỏi.

## Kết quả
{md_table(SUM)}
Mỗi ô: ColQwen2.5 · ColPali v1.3 · ColSmol-256M.
''')
SUM.to_csv(os.path.join(WORK, "summary_nb24.csv"), index=False)
RES[SHOW].round(4).to_csv(os.path.join(WORK, "detail_nb24.csv"), index=False)
print("đã lưu", WORK, f"| {(time.time() - T0) / 60:.1f} phút")
"""),
    ]


def main():
    os.makedirs(OUT, exist_ok=True)
    for short, model in MODELS.items():
        for name, cells in [(f"12_qmvu_encode_{short}.ipynb", encode_nb(model)),
                            (f"13_qmvu_train_eval_{short}.ipynb", train_nb(model, short))] + \
                           ([(f"14_qmvu_eval_ckpt_{short}.ipynb", eval_nb(model, short))] if short == "colqwen" else []):
            with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
                json.dump(notebook(cells), fh, ensure_ascii=False, indent=1)
            print("ghi", os.path.join(OUT, name))
    name = "15_qmvu_winloss_analysis.ipynb"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        json.dump(notebook(analysis_nb()), fh, ensure_ascii=False, indent=1)
    print("ghi", os.path.join(OUT, name))
    name = "16_qmvu_why_analysis.ipynb"
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
        json.dump(notebook(why_nb()), fh, ensure_ascii=False, indent=1)
    print("ghi", os.path.join(OUT, name))
    extra = [("17_qmvu_probe_cpu.ipynb", probe_nb())] + \
            [(f"18_qmvu_tau_qt_{short}.ipynb", tau_nb(model, short)) for short, model in MODELS.items()] + \
            [("19_qmvu_eval_nb18.ipynb", eval19_nb()), ("20_qmvu_rules_fulldata.ipynb", rules_full_nb()),
             ("21_qmvu_consensus_3models.ipynb", consensus_nb()), ("22_qt_subset_3models.ipynb", subset_nb()),
             ("23_nd10C_themes.ipynb", theme_nb()), ("24_nd10C_clean.ipynb", clean_nb())]
    for name, cells in extra:
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
            json.dump(notebook(cells), fh, ensure_ascii=False, indent=1)
        print("ghi", os.path.join(OUT, name))


if __name__ == "__main__":
    main()
