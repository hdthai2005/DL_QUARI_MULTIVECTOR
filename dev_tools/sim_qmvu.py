"""Mô phỏng chuỗi notebook 11 -> 12 (encode) -> 13 (train + eval) của QMV-Update cho ColSmol trên CPU.

Chạy ĐÚNG các cell của notebook đã sinh, thay /kaggle/... bằng thư mục tạm, "cuda" -> "cpu", 2 tiến trình CPU giả lập
nhiều GPU. Dữ liệu GIẢ có: tài liệu nhiều trang (trang anh em), ảnh trùng bài test (phải bị loại cả nhóm), câu hỏi trùng
nhưng khác trang (phải bị loại), dòng VDR không có câu hỏi (chỉ làm negative). Số đo KHÔNG có ý nghĩa nghiên cứu.

Chạy: SIM_TMP=<thư mục ngắn> PYTHONPATH=<colpali-engine 0.3.18 + peft + torchvision> python dev_tools/sim_qmvu.py <thư mục model>
  <thư mục model> chứa smolb/ (ColSmolVLM-Instruct-256M-base) và smol/ (colSmol-256M)
"""
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "dev_tools"))
from sim_notebook11 import CORPORA, fake_corpus  # noqa: E402

NB = lambda name: os.path.join(HERE, "notebooks", name)


def png(text, w=420, h=594):
    im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).text((20, 40), text, fill="black")
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def fake_train(root, v3_page_bytes):
    ct = os.path.join(root, "datasets", "u", "qb-offline-train", "data", "colpali_train_set", "data")
    vd = os.path.join(root, "datasets", "u", "qb-offline-vdr", "data", "vdr_multilingual_en", "en")
    os.makedirs(ct, exist_ok=True)
    os.makedirs(vd, exist_ok=True)
    rows = []
    for d in range(3):                                   # 3 tài liệu pdf x 3 trang -> trang anh em
        for p in range(3):
            rows.append(dict(query=f"what is in pdf {d} section {p}?", image=dict(bytes=png(f"pdf {d} page {p}"), path=None),
                             image_filename=f"x/doc{d}.pdf/page_{p}.jpg", source="pdf", page=str(p)))
    for p in range(2):
        rows.append(dict(query=f"arxiv figure {p}", image=dict(bytes=png(f"arxiv {p}"), path=None),
                         image_filename=f"images/1234.5678_{p}.jpg", source="arxiv_qa", page=""))
    for p in range(3):
        rows.append(dict(query=f"docvqa q{p}\nYour answer should be very brief.", image=dict(bytes=png(f"docvqa {p}"), path=None),
                         image_filename=f"dv{p}.png", source="docvqa", page=""))
    rows.append(dict(query="leaked test page", image=dict(bytes=v3_page_bytes, path=None),        # trùng ảnh bài test
                     image_filename="x/doc0.pdf/page_9.jpg", source="pdf", page="9"))
    rows.append(dict(query="same text two pages", image=dict(bytes=png("conflict A"), path=None),
                     image_filename="ca.png", source="docvqa", page=""))
    rows.append(dict(query="same text two pages", image=dict(bytes=png("conflict B"), path=None),
                     image_filename="cb.png", source="docvqa", page=""))
    pq.write_table(pa.Table.from_pylist(rows), os.path.join(ct, "train-00000-of-00082.parquet"))
    pq.write_table(pa.Table.from_pylist(rows[:2]), os.path.join(ct, "test-00000-of-00001.parquet"))   # không được dùng
    vrows = []
    for d in range(5):
        hx = hashlib.sha1(f"doc{d}".encode()).hexdigest()
        for p in range(2):
            vid = f"en_{p}_{hx}"
            q = f"vdr question doc {d} page {p}" if not (d == 4 and p == 1) else ""
            neg = [f"en_0_{hashlib.sha1(f'doc{(d + 1) % 5}'.encode()).hexdigest()}"]
            vrows.append(dict(id=vid, query=q, image=dict(bytes=png(f"vdr {d} {p}"), path=None), negatives=neg, language="en"))
    pq.write_table(pa.Table.from_pylist(vrows), os.path.join(vd, "train-00000-of-00019.parquet"))


def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run_nb(path, tmp, overrides):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    for src in cells(path):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/"))
               .replace('"cuda"', '"cpu"'))
        src = src.replace('assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"', "")
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            with open(head.split(None, 1)[1].strip(), "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("MODELS_TO_RUN") or src.lstrip().startswith("MODEL ="):
            src += "\n" + overrides
        exec(compile(src, "<cell>", "exec"), g)
    return g


def main():
    model_root = sys.argv[1]
    tmp = tempfile.mkdtemp(prefix="simq_", dir=os.environ.get("SIM_TMP"))
    print("tmp =", tmp)
    inp = os.path.join(tmp, "input")
    core = os.path.join(inp, "datasets", "u", "qb-offline-core")
    evald = os.path.join(inp, "datasets", "u", "qb-offline-eval")
    fake_corpus(os.path.join(core, "data"), "hr")
    for c in CORPORA:
        if c != "hr":
            fake_corpus(os.path.join(evald, "data"), c)
    os.makedirs(os.path.join(core, "wheels"), exist_ok=True)
    blm = os.path.join(inp, "datasets", "u", "vidore-v3-baseline-models", "bl_models")
    os.makedirs(blm, exist_ok=True)
    shutil.copytree(os.path.join(model_root, "smolb"), os.path.join(blm, "ColSmolVLM-Instruct-256M-base"))
    shutil.copytree(os.path.join(model_root, "smol"), os.path.join(blm, "colSmol-256M"))
    v3_page = pq.read_table(os.path.join(core, "data", "vidore_v3_hr", "corpus", "test-00000-of-00001.parquet")).column("image")[0].as_py()["bytes"]
    fake_train(inp, v3_page)

    print("\n######## notebook 11 (baseline, tạo vector ViDoRe v3 + top-100 M0n) ########")
    run_nb(NB("11_vidore_v3_baselines_offline.ipynb"), tmp, 'MODELS_TO_RUN = ["colsmol"]; DTYPE = "float32"; DEVICES = ["cpu", "cpu"]')
    shutil.move(os.path.join(tmp, "working", "bl"), os.path.join(inp, "notebooks", "u", "nb11", "bl"))

    print("\n######## notebook 12 (encode, ColSmol) ########")
    ov12 = 'DTYPE = "float32"; DEVICES = ["cpu", "cpu"]; OVERRIDES = dict(data=dict(val_frac=0.3, query_chunk=8))'
    g = run_nb(NB("12_qmvu_encode_colsmol.ipynb"), tmp, ov12)
    man, audit = g["MAN"], g["MAN"]["audit"]
    assert g["OK"], "encode chưa xong"
    assert audit["blocked_groups"] == 1 and audit["test_match_rows"] == 1, audit          # ảnh trùng bài test -> chặn cả nhóm doc0
    assert audit["conflicting_queries"] == 1, audit
    assert not any("doc0.pdf" in str(p) for p in man["pages"]) and not any("pdf 0" in q["text"] for q in man["queries"])
    assert all("\n" not in q["text"] for q in man["queries"])
    assert audit["docs_with_siblings"] >= 2, audit
    done = json.load(open(os.path.join(tmp, "working", "qmvu_enc", "colsmol", "train", "DONE.json")))
    assert done["pages"] == len(man["pages"]) and done["queries"] == len(man["queries"])
    assert not [f for f in os.listdir(os.path.join(tmp, "working", "qmvu_enc", "colsmol", "shards")) if f.endswith(".npy")]
    fp1 = man["fingerprint"]

    print("\n######## notebook 12 chạy lại (dùng lại shard trong working) ########")
    g2 = run_nb(NB("12_qmvu_encode_colsmol.ipynb"), tmp, ov12)
    assert g2["MAN"]["fingerprint"] == fp1
    shutil.move(os.path.join(tmp, "working", "qmvu_enc"), os.path.join(inp, "notebooks", "u", "nb12", "qmvu_enc"))

    print("\n######## notebook 13 (train 4 lần trên 2 tiến trình + eval) ########")
    ov13 = ('DEVICES = ["cpu", "cpu"]; OVERRIDES = dict(model=dict(d=32, layers=1, heads=4, ffn=64, L=2), '
            'train=dict(steps=6, eval_every=3, batch=4, val_q=8, log_every=2), eval=dict(R=100, bootstrap=200))')
    g3 = run_nb(NB("13_qmvu_train_eval_colsmol.ipynb"), tmp, ov13)
    per, tabs = g3["PER"], g3["TABS"]
    assert {"QMVU s0", "QMVU s1", "QMVU s2", "TA s0", "QMVU (TB 3 seed)", "M0 (cùng đường chấm)", "M0n (MTEB, nb11)"} <= set(per), set(per)
    t1 = tabs["table1"]
    d0 = abs(t1.loc["M0 (cùng đường chấm)", "TB"] - t1.loc["M0n (MTEB, nb11)", "TB"])
    assert d0 < 0.5, f"M0 cùng đường chấm lệch notebook 11: {d0}"
    st = g3["qmvu"].read_json(os.path.join(tmp, "working", "qmvu_runs", "colsmol", "resources.json"))["stats"]
    assert st["sibling_negatives"] > 0, st
    print("\n######## notebook 13 chạy lại -> mọi lần chạy đã xong phải được bỏ qua ########")
    g4 = run_nb(NB("13_qmvu_train_eval_colsmol.ipynb"), tmp, ov13)
    assert set(g4["PER"]) == set(per)
    print(f"\nSIM QMV-UPDATE OK (M0 cùng đường chấm lệch nb11 {d0:.4f} điểm; số đo giả, không có ý nghĩa nghiên cứu)")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
