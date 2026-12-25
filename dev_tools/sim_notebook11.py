"""Mô phỏng notebook 11 trên CPU: chạy ĐÚNG các cell của notebook đã sinh, thay /kaggle/... bằng thư mục tạm,
"cuda" -> "cpu", dữ liệu ViDoRe v3 GIẢ (8 corpus nhỏ, đủ 6 ngôn ngữ, qrels mức 1/2) và ColSmol thật.
Kiểm tra: tìm input, selftest, chạy hết đơn vị, chạy lại (dùng lại kết quả), dùng kết quả từ "output phiên trước",
bảng so paper. Số đo ở đây KHÔNG có ý nghĩa nghiên cứu.

Mô phỏng nhiều GPU bằng 2 tiến trình CPU (DEVICES = ['cpu', 'cpu']).
Chạy: PYTHONPATH=<colpali-engine 0.3.18 + peft + torchvision> python dev_tools/sim_notebook11.py <thư mục model ColSmol>
  <thư mục model> chứa smolb/ (ColSmolVLM-Instruct-256M-base) và smol/ (colSmol-256M)
"""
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
NB = os.path.join(HERE, "notebooks", "11_vidore_v3_baselines_offline.ipynb")
LANGS = ["english", "french", "spanish", "german", "italian", "portuguese"]
CORPORA = ["computer_science", "finance_en", "pharmaceuticals", "hr", "industrial", "physics", "energy", "finance_fr"]


def fake_corpus(root, name, n_pages=4, n_q=2):
    d = os.path.join(root, f"vidore_v3_{name}")
    for s in ("corpus", "queries", "qrels"):
        os.makedirs(os.path.join(d, s), exist_ok=True)
    imgs = []
    for i in range(n_pages):
        im = Image.new("RGB", (420, 594), "white")
        dr = ImageDraw.Draw(im)
        dr.text((20, 20 + 30 * i), f"{name} page {i} revenue 20{i}{i}", fill="black")
        b = io.BytesIO()
        im.save(b, format="PNG")
        imgs.append({"bytes": b.getvalue(), "path": f"{i}.png"})
    pq.write_table(pa.table({"corpus_id": list(range(n_pages)), "image": imgs, "doc_id": ["d"] * n_pages,
                             "markdown": [""] * n_pages, "page_number_in_doc": list(range(n_pages))}),
                   os.path.join(d, "corpus", "test-00000-of-00001.parquet"))
    qid, qrows, rrows = 0, [], []
    for li, lang in enumerate(LANGS):
        for k in range(n_q):
            qrows.append(dict(query_id=qid, query=f"{lang} question {k} about page {k}", language=lang))
            rrows.append(dict(query_id=qid, corpus_id=k, score=2))
            rrows.append(dict(query_id=qid, corpus_id=(k + 1) % n_pages, score=1))
            qid += 1
    pq.write_table(pa.Table.from_pylist(qrows), os.path.join(d, "queries", "test-00000-of-00001.parquet"))
    pq.write_table(pa.Table.from_pylist(rrows), os.path.join(d, "qrels", "test-00000-of-00001.parquet"))


def cells():
    nb = json.load(open(NB, encoding="utf-8"))
    return [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]


def run_notebook(tmp, overrides):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    for src in cells():
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/"))
               .replace('"cuda"', '"cpu"'))
        src = src.replace('assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"', "")
        src = src.replace("torch.cuda.get_device_name(0)", "'CPU-sim'")
        src = src.replace('torch.cuda.get_device_properties(0).total_memory', '0')
        src = src.replace("torch.cuda.is_bf16_supported()", "False")
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            path = head.split(None, 1)[1].strip()
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("MODELS_TO_RUN"):
            src += "\n" + overrides
        exec(compile(src, "<cell>", "exec"), g)
    return g


def main():
    model_root = sys.argv[1]
    tmp = tempfile.mkdtemp(prefix="sim11_", dir=os.environ.get("SIM_TMP"))
    print("tmp =", tmp)
    core = os.path.join(tmp, "input", "datasets", "u", "qb-offline-core")
    evald = os.path.join(tmp, "input", "datasets", "u", "qb-offline-eval")
    blm = os.path.join(tmp, "input", "datasets", "u", "vidore-v3-baseline-models", "bl_models")
    fake_corpus(os.path.join(core, "data"), "hr")
    for c in CORPORA:
        if c != "hr":
            fake_corpus(os.path.join(evald, "data"), c)
    os.makedirs(os.path.join(core, "wheels"), exist_ok=True)
    json.dump({"dataset_revs": {"vidore/vidore_v3_hr": "sim"}}, open(os.path.join(core, "qb_part_core.json"), "w"))
    os.makedirs(blm, exist_ok=True)
    shutil.copytree(os.path.join(model_root, "smolb"), os.path.join(blm, "ColSmolVLM-Instruct-256M-base"))
    shutil.copytree(os.path.join(model_root, "smol"), os.path.join(blm, "colSmol-256M"))
    ov = 'MODELS_TO_RUN = ["colsmol"]; DTYPE = "float32"; DEVICES = ["cpu", "cpu"]   # 2 tiến trình = giả lập 2 GPU'

    print("\n######## LẦN 1: chạy đủ 8 corpus ########")
    g = run_notebook(tmp, ov)
    units = g["UNITS"]
    assert len(units) == 8, len(units)
    assert set(g["TABS"]) == {"table1", "table9", "table10"}, set(g["TABS"])
    assert "paper" in set(g["TABS"]["table9"].index.get_level_values(1))         # Bảng 9 có số ColSmol của paper
    assert "paper" not in set(g["TABS"]["table10"].index.get_level_values(1))    # Bảng 10 không có ColSmol: chỉ in số đo
    emb = os.path.join(tmp, "working", "bl", "emb", "colsmol", "hr", "pages.safetensors")
    assert os.path.isfile(emb), "chưa lưu embedding"
    for u in units.values():
        assert u["n_queries"] == 12 and set(u["ndcg10_by_lang"]) == set(LANGS), u
        assert u["n_gpu"] == 2 and u["merge"]["n_lora"] == 210, u
    assert not [f for f in os.listdir(os.path.join(tmp, "working", "bl", "shards")) if f.endswith(".safetensors")],         "shard chưa được xoá sau khi gộp"
    from safetensors.torch import load_file
    meta = json.load(open(emb.replace(".safetensors", ".json"), encoding="utf-8"))
    assert meta["ids"] == ["0", "1", "2", "3"], meta["ids"]          # gộp shard đúng thứ tự trang gốc

    print("\n######## LẦN 2: chạy lại cùng working -> phải bỏ qua mọi đơn vị ########")
    g2 = run_notebook(tmp, ov)
    assert g2["UNITS"].keys() == units.keys()

    print("\n######## LẦN 3: working mới, output cũ gắn làm input -> dùng lại kết quả ########")
    prev = os.path.join(tmp, "input", "notebooks", "u", "nb11-prev")
    os.makedirs(prev, exist_ok=True)
    shutil.move(os.path.join(tmp, "working", "bl"), os.path.join(prev, "bl"))
    g3 = run_notebook(tmp, ov)
    assert len(g3["UNITS"]) == 8
    copied = os.listdir(os.path.join(tmp, "working", "bl", "results", "units"))
    assert len([f for f in copied if f.endswith(".json")]) == 8, copied
    for k, u in units.items():
        assert abs(g3["UNITS"][k]["ndcg10_by_lang"]["english"] - u["ndcg10_by_lang"]["english"]) < 1e-12

    print("\n######## LẦN 4: SMOKE ########")
    g4 = run_notebook(tmp, ov + "\nSMOKE = True; WORK = '%s'; os.makedirs(WORK, exist_ok=True)"
                      % os.path.join(tmp, "working", "bl_smoke").replace("\\", "/"))
    assert os.path.isdir(os.path.join(tmp, "working", "bl_smoke", "results", "units"))
    print("\nSIM NOTEBOOK 11 OK  (số đo giả, không có ý nghĩa nghiên cứu)")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
