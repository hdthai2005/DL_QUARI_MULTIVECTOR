"""Sinh 2 notebook đối chiếu baseline ViDoRe v3 (không đụng tới build_notebooks.py của QuARI):

  notebooks/10_vidore_v3_models_download_online.ipynb  — CPU, Internet ON: tải ColPali + ColSmol (base + adapter, pin revision)
  notebooks/11_vidore_v3_baselines_offline.ipynb       — GPU, OFFLINE: chạy ColQwen2.5 / ColPali / ColSmol nguyên bản,
                                                          chấm theo MTEB, so với Bảng 1/9/10 của paper ViDoRe v3

Source của notebook 11 nhúng từ baselines/vidore_bl.py (không sửa .ipynb bằng tay).
Chạy: python build_baseline_notebooks.py
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "notebooks")
SRC = os.path.join(HERE, "baselines", "vidore_bl.py")


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


def notebook(cells):
    return {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}}


# Revision đã kiểm tra trên Hugging Face (2026-11-19). Adapter colpali-v1.3 và colSmol-256M ở các revision này có
# file adapter_model.safetensors GIỐNG HỆT revision MTEB dùng (cùng sha256).
DL_SPECS = {
    "colpali-v1.3": ("vidore/colpali-v1.3", "b5c6dd62125326e6f0b540c1f7b36e901cdc0a11"),
    "colpaligemma-3b-pt-448-base": ("vidore/colpaligemma-3b-pt-448-base", "30ab955d073de4a91dc5a288e8c97226647e3e5a"),
    "colSmol-256M": ("vidore/colSmol-256M", "c79b633e17e060cc109b11aa2bf92a1517d3bd6f"),
    "ColSmolVLM-Instruct-256M-base": ("vidore/ColSmolVLM-Instruct-256M-base", "99ca96f1f6b95b3a69e6abef74a2416cb738fed0"),
}

# =============================================================================
# Notebook 10 — tải model
# =============================================================================
NB10 = [
    md("""
# Notebook 10 — tải ColPali và ColSmol để chạy OFFLINE

**Chạy với:** Accelerator **None (CPU)**, **Internet ON**. Không cần gắn input nào.

Notebook tải 4 thư mục model (đúng revision đã kiểm tra), kiểm tra sha256 từng file lớn, ghi `bl_models.json`.
Tổng khoảng **6,6 GB** (ước lượng từ kích thước file trên Hugging Face).

| Thư mục | Repo | Vai trò |
|---|---|---|
| `colpaligemma-3b-pt-448-base` | vidore/colpaligemma-3b-pt-448-base | model gốc của ColPali |
| `colpali-v1.3` | vidore/colpali-v1.3 | adapter LoRA của ColPali (bản trong paper) |
| `ColSmolVLM-Instruct-256M-base` | vidore/ColSmolVLM-Instruct-256M-base | model gốc của ColSmol |
| `colSmol-256M` | vidore/colSmol-256M | adapter LoRA của ColSmol (bản trong paper) |

ColQwen2.5 **không** tải ở đây: notebook 11 dùng bản đã có trong dataset `qb-offline-core`.

**Sau khi chạy xong:**
1. Bấm **Save Version** (Save & Run All).
2. Mở tab **Output** của version vừa chạy, chọn **New Dataset**, đặt tên ví dụ `vidore-v3-baseline-models`.
3. Gắn dataset này vào notebook 11.
"""),
    code("""
import os, json, hashlib, shutil, time
from huggingface_hub import snapshot_download, HfApi

OUT = "/kaggle/working/bl_models"
SPECS = %s

def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

api = HfApi()
manifest = {}
t0 = time.time()
for name, (repo, rev) in SPECS.items():
    dest = os.path.join(OUT, name)
    snapshot_download(repo, revision=rev, local_dir=dest)
    shutil.rmtree(os.path.join(dest, ".cache"), ignore_errors=True)
    info = api.model_info(repo, revision=rev, files_metadata=True)
    files = {}
    for s in info.siblings:
        p = os.path.join(dest, s.rfilename)
        assert os.path.isfile(p), f"thiếu file {p}"
        if s.lfs is not None:
            h = sha256_file(p)
            assert h == s.lfs.sha256, f"sha256 sai: {p}"
        files[s.rfilename] = os.path.getsize(p)
    manifest[name] = dict(repo=repo, revision=rev, sha=info.sha, files=files)
    print(f"{name:32s} {sum(files.values()) / 1e9:6.2f} GB  ({len(files)} file, sha256 OK)  {time.time() - t0:.0f}s")

with open(os.path.join(OUT, "bl_models.json"), "w") as fh:
    json.dump(manifest, fh, indent=1)
tot = sum(sum(v["files"].values()) for v in manifest.values())
print(f"\\nXONG: {tot / 1e9:.2f} GB trong {OUT}. Giờ Save Version rồi tạo Dataset từ Output.")
""" % json.dumps(DL_SPECS, indent=1)),
]


# =============================================================================
# Notebook 11 — chạy baseline
# =============================================================================
def nb11():
    with open(SRC, encoding="utf-8") as fh:
        src = fh.read()
    return [
        md("""
# Notebook 11 — ColQwen2.5 / ColPali / ColSmol nguyên bản trên ViDoRe v3, đối chiếu paper

**Mục đích:** chạy 3 model **không sửa gì**, chấm điểm **đúng cách MTEB**, rồi so với paper ViDoRe v3
(arXiv 2601.08620) trước khi gắn QuARI.

**Chạy với:** Accelerator **GPU L4 ×4** (4 card, mỗi card 24 GB), **Internet OFF**. Notebook tự dùng **mọi GPU**:
mỗi model được nạp một lần trên mỗi GPU (4 tiến trình song song). Trang và câu hỏi của mỗi corpus được chia đều
cho 4 GPU. Tiến trình chính gộp lại theo đúng thứ tự gốc rồi chấm toàn kho. Model nào cũng vừa một card 24 GB.

Gắn 3 input:

| Input | Dùng để |
|---|---|
| `qb-offline-core` | wheels (colpali-engine 0.3.18, transformers 5.14.1, peft 0.20.0), ColQwen2.5 (base + adapter), `vidore_v3_hr` |
| `qb-offline-eval` | 7 corpus ViDoRe v3 còn lại |
| dataset tạo từ output notebook 10 | ColPali + ColSmol (base + adapter) |

**Không** gắn các output encode/train cũ (hàng trăm nghìn file nhỏ làm bước tìm input rất chậm).

**Ba thiết lập trong paper (notebook tính cả ba):**

| Thiết lập | Câu hỏi | Corpus | Model có số trong paper |
|---|---|---|---|
| Bảng 1 (ảnh bạn gửi) | cả 6 ngôn ngữ (cross-lingual) | 8 corpus công khai | ColQwen2.5, ColPali |
| Bảng 9 | tiếng Anh | 5 corpus tiếng Anh | ColQwen2.5, ColPali, **ColSmol** |
| Bảng 10 | tiếng Pháp | 3 corpus tiếng Pháp | ColQwen2.5, ColPali |

Nuclear và Telecom là tập riêng của tác giả, nên **cột "Avg." của paper không tái lập được**; notebook so từng corpus.

**Cách chấm (theo mã MTEB):** fp16; câu hỏi = `"Query: " + câu hỏi + 10 token augmentation`; giữ mọi token của trang;
MaxSim trên toàn kho; nDCG@10 gain tuyến tính (như `pytrec_eval`); điểm đa ngôn ngữ = trung bình đều theo ngôn ngữ.

**Kết quả:** mục 6 (bảng so với paper). Thời gian chưa đo trên L4 ×4; ước lượng thô 1–2 giờ (**chỉ là ước lượng**).
Log tốc độ của từng GPU in ra trong mục 5 (`trang/s trên GPU này`).
Nếu hết giờ giữa chừng: Save Version, gắn output đó làm input rồi chạy lại; đơn vị (model, corpus) đã xong được dùng lại.
"""),
        md("## 1. Cấu hình"),
        code("""
MODELS_TO_RUN = ["colqwen2.5", "colpali", "colsmol"]
CORPORA = ["computer_science", "finance_en", "pharmaceuticals", "hr", "industrial", "physics", "energy", "finance_fr"]
DTYPE = "auto"             # auto: ColQwen2.5 bf16 (fp16 bị NaN/Inf), ColPali/ColSmol fp16 như MTEB. Có thể ép "bfloat16"/"float16"
SAVE_EMBEDDINGS = True     # lưu vector trang + câu hỏi của cả 3 model cho bước QuARI (khoảng 13 GB, ước lượng)
TIME_BUDGET_HOURS = 11.5
SMOKE = False              # True: mỗi model chỉ 32 trang của HR để bắt lỗi nhanh. Số KHÔNG dùng để so paper.
DEVICES = None             # None = dùng mọi GPU thấy được (L4 ×4 -> cuda:0..3). Ví dụ ["cuda:0"] để chỉ dùng 1 GPU.
WORK = "/kaggle/working/bl_smoke" if SMOKE else "/kaggle/working/bl"

import os, sys, time, json, glob, gc, subprocess, importlib
T0 = time.time()
DEADLINE = T0 + TIME_BUDGET_HOURS * 3600
os.makedirs(WORK, exist_ok=True)
print("WORK =", WORK, "| SMOKE =", SMOKE, "| DTYPE =", DTYPE, "| models =", MODELS_TO_RUN)
"""),
        md("## 2. Cài thư viện offline (đúng bộ phiên bản đã dùng cho QuARI)"),
        code("""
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
"""),
        md("## 3. Ghi module đánh giá (nhúng từ `baselines/vidore_bl.py`)"),
        code("import os\nos.makedirs('/kaggle/working/bl_src', exist_ok=True)"),
        code("%%writefile /kaggle/working/bl_src/vidore_bl.py\n" + src),
        code("""
import torch
sys.path.insert(0, "/kaggle/working/bl_src")
import vidore_bl as bl
importlib.reload(bl)
print(bl.selftest())
assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"
for i in range(torch.cuda.device_count()):
    print(f"cuda:{i}", torch.cuda.get_device_name(i), "| VRAM %.0f GB" % (torch.cuda.get_device_properties(i).total_memory / 1e9))
print("torch", torch.__version__, "| bf16:", torch.cuda.is_bf16_supported(), "| CPU:", os.cpu_count())
if DEVICES is None:
    DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
print("DEVICES =", DEVICES)
"""),
        md("## 4. Tìm dữ liệu và model trong input"),
        code("""
DATA = {c: bl.find_v3_dir(c) for c in CORPORA}
for c, p in DATA.items():
    print(f"  {c:18s} {p}")
miss = [c for c, p in DATA.items() if p is None]
if miss:
    print("CHẨN ĐOÁN — thư mục ViDoRe v3 nhìn thấy trong /kaggle/input:"); bl.diagnose_v3()
assert not miss, f"Thiếu corpus {miss}: gắn qb-offline-core (hr) và qb-offline-eval (7 corpus còn lại)"

MODEL_DIRS = {}
for m in MODELS_TO_RUN:
    spec = bl.MODELS[m]
    base = bl.find_model_dir(spec["base"], ("config.json",))
    adapter = bl.find_model_dir(spec["adapter"], ("adapter_config.json", "adapter_model.safetensors"))
    MODEL_DIRS[m] = (base, adapter)
    print(f"  {m:11s} base={base}\\n  {'':11s} adapter={adapter}")
    assert base and adapter, (f"Thiếu model {m}. ColQwen2.5 nằm trong qb-offline-core; "
                              "ColPali/ColSmol nằm trong dataset tạo từ output notebook 10")

MANIFEST = dict(dtype=DTYPE, query_prefix=bl.QUERY_PREFIX, smoke=SMOKE,
                versions={k: _ver(k) for k in ["colpali-engine", "transformers", "peft", "torch"]},
                gpus=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], devices=DEVICES,
                data=DATA, dataset_revs=bl.dataset_revisions(),
                models={m: dict(base=b, adapter=a, adapter_sha256=bl.sha256_file(os.path.join(a, "adapter_model.safetensors")))
                        for m, (b, a) in MODEL_DIRS.items()})
json.dump(MANIFEST, open(os.path.join(WORK, "manifest.json"), "w", encoding="utf-8"), indent=1)
print("revision dataset (từ qb_part_*.json):", json.dumps(MANIFEST["dataset_revs"], indent=0)[:600])
"""),
        md("""
## 5. Chạy: mỗi model × mỗi corpus (encode trang + câu hỏi 6 ngôn ngữ trên mọi GPU, chấm toàn kho, lưu)

Log các tiến trình GPU được in lại ở đây khoảng mỗi 20 giây; file đầy đủ nằm ở `WORK/logs/<model>_r<GPU>.log`.
"""),
        code("""
import shutil
run_corpora = ["hr"] if SMOKE else CORPORA

def unit_done(m, c):
    p = bl.find_result(WORK, m, c)
    if not p:
        return False
    r = json.load(open(p, encoding="utf-8"))
    if r.get("page_limit") != (32 if SMOKE else None):
        return False
    dst = os.path.join(WORK, "results", "units")
    if not p.startswith(WORK):          # kết quả từ output phiên trước: chép file nhỏ sang working cho đủ bộ
        os.makedirs(dst, exist_ok=True)
        for ext in (".json", ".npz"):
            src = p[:-5] + ext
            if os.path.isfile(src):
                shutil.copy2(src, dst)
    return True

STOPPED = False
for m in MODELS_TO_RUN:
    todo = [c for c in run_corpora if not unit_done(m, c)]
    if not todo:
        print(f"[{m}] đã đủ {len(run_corpora)} corpus, bỏ qua")
        continue
    if time.time() > DEADLINE - 20 * 60:
        STOPPED = True
        break
    t_m = time.time()
    print(f"\\n===== {m}: {len(todo)} corpus trên {len(DEVICES)} thiết bị {DEVICES} =====", flush=True)
    done = bl.run_model(m, *MODEL_DIRS[m], [(c, DATA[c]) for c in todo], WORK, DEVICES, DTYPE,
                        deadline=DEADLINE - 15 * 60, save_embeddings=SAVE_EMBEDDINGS and not SMOKE,
                        page_limit=32 if SMOKE else None)
    MANIFEST["models"][m].update(n_devices=len(DEVICES), minutes=round((time.time() - t_m) / 60, 1))
    json.dump(MANIFEST, open(os.path.join(WORK, "manifest.json"), "w", encoding="utf-8"), indent=1)
    print(f"===== {m}: xong {len(done)}/{len(todo)} corpus trong {(time.time() - t_m) / 60:.1f} phút =====", flush=True)
    gc.collect()
    if len(done) < len(todo):
        STOPPED = True
        break
if STOPPED:
    print("HẾT NGÂN SÁCH THỜI GIAN: Save Version, gắn output này làm input rồi chạy lại để làm tiếp phần còn thiếu.")
print(f"Thời gian: {(time.time() - T0) / 3600:.2f} giờ")
"""),
        md("""
## 6. KẾT QUẢ: so với paper

`ta` = số đo trong notebook này, `paper` = số trong paper, `Δ = ta − paper` (điểm nDCG@10, thang 0–100).
Cột `TB` là trung bình **các corpus công khai trong bảng**, không phải cột "Avg." của paper (paper tính cả 2 tập riêng).
"""),
        code("""
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
UNITS = bl.load_units(WORK, MODELS_TO_RUN, CORPORA)
if SMOKE:
    print("SMOKE: số dưới đây chỉ là chạy thử 32 trang, KHÔNG so với paper.")
    for f in sorted(glob.glob(os.path.join(WORK, "results", "units", "*.json"))):
        r = json.load(open(f, encoding="utf-8"))
        print(f"  {r['model']:11s} {r['corpus']:10s} trang={r['n_pages']} câu hỏi={r['n_queries']} "
              f"token trang TB={r['page_tokens_mean']:.0f} token câu hỏi TB={r['query_tokens_mean']:.1f} | {r['seconds']}")
else:
    have = sorted({m for m, _ in UNITS}); print("đơn vị đã có:", len(UNITS), "/", len(MODELS_TO_RUN) * len(CORPORA))
    TABS = bl.compare_tables(UNITS, MODELS_TO_RUN)
    for st, df in TABS.items():
        print("\\n=== " + bl.SETTINGS[st]["title"] + " ===")
        display(df.round(1))
        df.to_csv(os.path.join(WORK, "results", f"compare_{st}.csv"))
    V1 = bl.table1_variants(UNITS, MODELS_TO_RUN)
    if V1 is not None:
        print("\\n=== Kiểm tra cách tính Bảng 1: 6 ngôn ngữ (MTEB, cách chính) hay bỏ ngôn ngữ gốc của tài liệu? ===")
        print("(paper không ghi rõ; cách nào có |Δ| nhỏ hơn thì sát paper hơn)")
        display(V1.round(1)); V1.to_csv(os.path.join(WORK, "results", "table1_variants.csv"))
    lines, n_ok, n_all = bl.verdict(UNITS, MODELS_TO_RUN)
    print("\\n" + "\\n".join(lines))
    print(f"Chênh lớn nhất giữa cách chấm 'mteb' (có đệm 0) và 'raw' (Bảng 1): {bl.raw_vs_mteb(UNITS):.2f} điểm")
    print("\\n=== nDCG@10 theo NGÔN NGỮ câu hỏi (mọi corpus) ===")
    LT = bl.lang_table(UNITS, MODELS_TO_RUN); display(LT.round(1)); LT.to_csv(os.path.join(WORK, "results", "by_language.csv"))
    print("\\n=== Thông tin từng đơn vị ===")
    INFO = pd.DataFrame([dict(model=m, corpus=c, pages=u["n_pages"], queries=u["n_queries"],
                              tok_trang=round(u["page_tokens_mean"]), tok_cauhoi=round(u["query_tokens_mean"], 1),
                              gpu=u.get("n_gpu"), dtype=u.get("dtype"), phut_encode=round(u["seconds"]["pages_wall"] / 60, 1),
                              giay_cham=round(u["seconds"]["score"]), merge_lora=u["merge"]["n_lora"],
                              cos_merge=round(u["merge"]["cos_base_vs_merged"], 3), attn=u.get("attn"),
                              emb_GB=u.get("embeddings_saved_gb")) for (m, c), u in sorted(UNITS.items())])
    display(INFO)
    json.dump(dict(verdict=lines, n_ok=n_ok, n_all=n_all, tables={k: v.round(2).reset_index(names=["model", "row"]).to_dict(orient="records") for k, v in TABS.items()}),
              open(os.path.join(WORK, "results", "summary.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
print(f"\\nTổng thời gian: {(time.time() - T0) / 3600:.2f} giờ | đĩa trống: {shutil.disk_usage('/kaggle/working').free / 1e9:.1f} GB")
print("Kết quả:", os.path.join(WORK, "results"), "| embedding:", os.path.join(WORK, "emb"))
"""),
    ]


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, cells in [("10_vidore_v3_models_download_online.ipynb", NB10),
                        ("11_vidore_v3_baselines_offline.ipynb", nb11())]:
        path = os.path.join(OUT, name)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(notebook(cells), fh, ensure_ascii=False, indent=1)
        print("ghi", path)


if __name__ == "__main__":
    main()
