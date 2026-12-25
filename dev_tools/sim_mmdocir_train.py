"""Mô phỏng MMDocIR giai đoạn 2 trên CPU: ViDoRe v3 mô phỏng -> nb11 -> nb25 -> nb26 (2 tài liệu MMDocIR thật) -> nb27 (HF mô
phỏng: 7 nguồn nhỏ) -> nb28 (ColSmol thật, model kính thu nhỏ, vài bước train) -> nb28 chạy lại (phải dùng lại encode + train).

Chạy ĐÚNG các cell của notebook đã sinh, thay /kaggle/... bằng thư mục tạm, "cuda" -> "cpu", 2 tiến trình CPU mô phỏng 4 GPU.
Dữ liệu train mô phỏng có: trang gần trùng một trang test MMDocIR (ảnh test phóng to + PNG -> phải chặn cả tài liệu), trang
trùng byte một trang ViDoRe v3 (phải chặn), câu trùng chữ câu test MMDocIR (phải bỏ), câu cùng chữ khác trang ở 2 nguồn (phải
bỏ). Số đo KHÔNG có ý nghĩa nghiên cứu.

Chạy: SIM_TMP=<thư mục ngắn> PYTHONPATH=<colpali-engine 0.3.18 + peft + torchvision>
      python -X utf8 dev_tools/sim_mmdocir_train.py <thư mục model (smolb/, smol/)> <thư mục có MMDocIR_pages.parquet + annotations>
"""
import io
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
sys.path.insert(0, os.path.join(HERE, "dev_tools"))
from sim_mmdocir import fake_nb18, mini_raw  # noqa: E402
from sim_notebook11 import CORPORA, fake_corpus  # noqa: E402
from sim_qmvu import run_nb as run_nb11  # noqa: E402

NB = lambda name: os.path.join(HERE, "notebooks", name)
SOURCES = ["ArxivQA", "DUDE", "MP-DocVQA", "SciQAG", "SlideVQA", "TAT-DQA", "Wiki-ss"]


def run_nb(path, tmp, overrides, repl=()):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    first = True
    for src in ("".join(c["source"]) for c in json.load(open(path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/"))
               .replace("/kaggle/temp", os.path.join(tmp, "ktemp").replace("\\", "/"))
               .replace("/tmp/mmdocir_raw", os.path.join(tmp, "raw").replace("\\", "/"))
               .replace("/tmp/mmdocir_train_raw", os.path.join(tmp, "trainraw").replace("\\", "/"))
               .replace('"cuda"', '"cpu"')
               .replace("from huggingface_hub import hf_hub_download, HfApi", "from simhf import hf_hub_download, HfApi"))
        src = src.replace('assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"', "")
        for a, b in repl:
            src = src.replace(a, b)
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            body = body.replace('page_bs=16, label="ColSmol-256M"', 'page_bs=2, label="ColSmol-256M"')   # RAM CPU
            with open(head.split(None, 1)[1].strip(), "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("PINS") or "pip" in src.split("\n", 1)[0]:
            continue
        if first:
            src += "\n" + overrides
            first = False
        exec(compile(src, "<cell>", "exec"), g)
    return g


def page_png(seed, w=900, h=1160):
    r = np.random.default_rng(seed)
    im = Image.new("RGB", (w, h), "white")
    dr = ImageDraw.Draw(im)
    for _ in range(60):
        x, y, L = r.uniform(0.03, 0.8), r.uniform(0.03, 0.97), r.uniform(0.05, 0.18)
        dr.rectangle([int(x * w), int(y * h), int((x + L) * w), int(y * h + 0.01 * h)], fill=(0, 0, 0))
    dr.text((40, 40), f"page {seed}", fill="black")
    o = io.BytesIO()
    im.save(o, "PNG")
    return o.getvalue()


def upscale_png(b, long_edge=1500):
    im = Image.open(io.BytesIO(b)).convert("RGB")
    w, h = im.size
    s = long_edge / max(w, h)
    o = io.BytesIO()
    im.resize((round(w * s), round(h * s)), Image.BICUBIC).save(o, "PNG")
    return o.getvalue()


def fake_hf(repo, test_page, vidore_page, test_question):
    """7 nguồn: mỗi nguồn 3 tài liệu × 3 trang (Wiki-ss: 6 tài liệu × 1 trang), 2 câu / tài liệu (Wiki-ss: 1)."""
    os.makedirs(os.path.join(repo, "parquet"), exist_ok=True)
    os.makedirs(os.path.join(repo, "annotations_top1_negative"), exist_ok=True)
    seed = 0
    for si, s in enumerate(SOURCES):
        fn, pg, im, ann = [], [], [], []
        wiki = s == "Wiki-ss"
        docs = [(f"{s.lower()}_doc{d}", 1 if wiki else 3) for d in range(6 if wiki else 3)]
        for d, (doc, n) in enumerate(docs):
            for p in range(n):
                seed += 1
                b = page_png(seed)
                if s == "DUDE" and d == 0 and p == 2:
                    b = test_page                                          # gần trùng trang test MMDocIR (chỉ là trang anh em)
                if s == "SlideVQA" and d == 1 and p == 1:
                    b = vidore_page                                        # trùng byte trang ViDoRe
                fn.append(doc)
                pg.append(str(p) if wiki else p)
                im.append(b)
        for d, (doc, n) in enumerate(docs):
            for k in range(1 if wiki else 2):
                pos = (doc, k % n)
                neg = (docs[(d + 1) % len(docs)][0], 0) if wiki else (doc, (k + 1) % n)
                q = f"{s} question about {doc} part {k}?"
                if s == "ArxivQA" and d == 0 and k == 0:
                    q = test_question                                      # trùng chữ câu test -> bỏ
                if s in ("SciQAG", "TAT-DQA") and d == 2 and k == 1:
                    q = "What is the total revenue shown?"                 # cùng chữ, khác trang ở 2 nguồn -> bỏ
                pid = (lambda x: str(x)) if wiki else int
                ann.append(dict(query_id=f"{s}_{d}_{k}", query=q,
                                positive_passages=[dict(doc_name=pos[0], page_id=pid(pos[1]))],
                                negative_passages=[dict(doc_name=neg[0], page_id=pid(neg[1]))]))
        pq.write_table(pa.table({"file_name": fn, "page": pg, "domain": [s] * len(fn), "image": im}),
                       os.path.join(repo, "parquet", f"{s}_filter.parquet"))
        with open(os.path.join(repo, "annotations_top1_negative", f"{s}_train.jsonl"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(a) for a in ann))


SIMHF = '''
import os, shutil
REPO = {repo!r}
def hf_hub_download(repo_id, filename, repo_type=None, local_dir=None):
    dst = os.path.join(local_dir, filename)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(os.path.join(REPO, filename), dst)
    return dst
class _F:
    def __init__(self, path, size):
        self.path, self.size = path, size
class HfApi:
    def list_repo_tree(self, repo_id, repo_type=None, path_in_repo=""):
        d = os.path.join(REPO, path_in_repo)
        return [_F(path_in_repo + "/" + f, os.path.getsize(os.path.join(d, f))) for f in sorted(os.listdir(d))]
'''


def main():
    model_root, src_dir = sys.argv[1], sys.argv[2]
    tmp = tempfile.mkdtemp(prefix="simt_", dir=os.environ.get("SIM_TMP"))
    print("tmp =", tmp)
    inp = os.path.join(tmp, "input")
    core = os.path.join(inp, "datasets", "u", "qb-offline-core")
    evald = os.path.join(inp, "datasets", "u", "qb-offline-eval")
    fake_corpus(os.path.join(core, "data"), "hr")
    for c in CORPORA:
        if c != "hr":
            fake_corpus(os.path.join(evald, "data"), c)
    os.makedirs(os.path.join(core, "wheels"), exist_ok=True)
    blm = os.path.join(inp, "datasets", "u", "colpali-colsmol", "bl_models")
    os.makedirs(blm, exist_ok=True)
    shutil.copytree(os.path.join(model_root, "smolb"), os.path.join(blm, "ColSmolVLM-Instruct-256M-base"))
    shutil.copytree(os.path.join(model_root, "smol"), os.path.join(blm, "colSmol-256M"))

    print("\n######## notebook 11 (ViDoRe v3 mô phỏng, ColSmol) ########")
    run_nb11(NB("11_vidore_v3_baselines_offline.ipynb"), tmp, 'MODELS_TO_RUN = ["colsmol"]; DTYPE = "float32"; DEVICES = ["cpu", "cpu"]')
    shutil.move(os.path.join(tmp, "working", "bl"), os.path.join(inp, "notebooks", "u", "nb11", "bl"))

    docs, limit, t = mini_raw(src_dir, os.path.join(tmp, "raw"), 2)
    nq = sum(len(d["questions"]) for d in docs)
    fake_nb18(inp)
    print("\n######## notebook 25 ########")
    run_nb(NB("25_mmdocir_download.ipynb"), tmp, "EXPECT = None")
    shutil.move(os.path.join(tmp, "working", "mmdocir_beir"), os.path.join(inp, "notebooks", "u", "nb25", "mmdocir_beir"))
    print("\n######## notebook 26 (ColSmol) ########")
    run_nb(NB("26_mmdocir_eval_colsmol.ipynb"), tmp, 'DTYPE = "float32"; DEVICES = ["cpu", "cpu"]; N_BOOT = 200')
    shutil.move(os.path.join(tmp, "working", "mmdocir_run"), os.path.join(inp, "notebooks", "u", "nb26", "mmdocir_run"))
    # điểm ViDoRe mô phỏng của QT cũ (notebook 18) + per_query.pkl của notebook 15 (cụm, nDCG QMVU cũ τ0,02) để kiểm nhánh so sánh
    rng = np.random.default_rng(0)
    import pandas as pd
    rows = []
    for c in CORPORA:
        ids = json.load(open(os.path.join(inp, "notebooks", "u", "nb11", "bl", "emb", "colsmol", c, "queries.json"), encoding="utf-8"))["ids"]
        np.save(os.path.join(inp, "notebooks", "u", "nb18", "qmvu_runs", "colsmol", "runs", "QT_tau07_s0", f"ndcg10_best_{c}.npy"),
                rng.random(len(ids)))
        for i, q in enumerate(ids):
            rows.append(dict(model="colsmol", corpus=c, qid=q, cluster=f"{c}:{i // 2}", **{f"nd_QMVU_s{k}": float(rng.random()) for k in range(3)}))
    d15 = os.path.join(inp, "notebooks", "u", "nb15", "qmvu_analysis")
    os.makedirs(d15, exist_ok=True)
    pd.DataFrame(rows).to_pickle(os.path.join(d15, "per_query.pkl"))

    import mmdocir_train as mt
    test_pages = t.column("image_binary").to_pylist()
    tp = next(b for b in test_pages if mt.thumb(b)[1] >= 10)               # trang test không trắng
    vid = pq.read_table(os.path.join(core, "data", "vidore_v3_hr", "corpus", "test-00000-of-00001.parquet")).column("image")[0].as_py()["bytes"]
    repo = os.path.join(tmp, "hfrepo")
    fake_hf(repo, upscale_png(tp), vid, docs[0]["questions"][0]["Q"])
    with open(os.path.join(tmp, "simhf.py"), "w", encoding="utf-8") as fh:
        fh.write(SIMHF.format(repo=repo))
    sys.path.insert(0, tmp)

    print("\n######## notebook 27 (HF mô phỏng) ########")
    g = run_nb(NB("27_mmdocir_train_select.ipynb"), tmp, "",
               repl=[("CFG = dict(mt.CFG)", "CFG = dict(mt.CFG, max_queries=30, pages_per_file=5)")])
    A, SST = g["AUDIT"], g["SST"]
    assert A["selection"]["test_text_match"] == 1 and A["selection"]["conflicting"] == 2, A["selection"]
    assert set(SST["DUDE"]["blocked_docs"]) == {"DUDE|dude_doc0"}, SST["DUDE"]["blocked_docs"]
    assert set(SST["SlideVQA"]["blocked_docs"]) == {"SlideVQA|slidevqa_doc1"}, SST["SlideVQA"]["blocked_docs"]
    assert sum(len(v["blocked_docs"]) for v in SST.values()) == 2
    FINAL = g["FINAL"]
    assert not any(r["pos"].startswith(("DUDE|dude_doc0|", "SlideVQA|slidevqa_doc1|")) for r in FINAL)
    assert len(FINAL) == A["n_final"] <= 30 and len(FINAL) >= 25, len(FINAL)
    assert len(os.listdir(os.path.join(tmp, "working", "mmdocir_train", "pages"))) > 7      # chia nhiều file
    shutil.move(os.path.join(tmp, "working", "mmdocir_train"), os.path.join(inp, "notebooks", "u", "nb27", "mmdocir_train"))

    print("\n######## notebook 28 (ColSmol) ########")
    ov = 'DTYPE = "float32"; DEVICES = ["cpu", "cpu"]; N_BOOT = 200'
    small = ('CFG["data"].update(ct_max_queries=0, vdr_max_queries=30000)',
             'CFG["data"].update(ct_max_queries=0, vdr_max_queries=30000, val_frac=0.3, query_chunk=8); '
             'CFG["model"].update(d=32, layers=1, heads=4, ffn=64, L=2); '
             'CFG["train"].update(steps=6, eval_every=3, batch=4, val_q=8, log_every=2)')
    g = run_nb(NB("28_mmdocir_train_colsmol.ipynb"), tmp, ov, repl=[small])
    MAN, PQ, D, V = g["MAN"], g["PQ"], g["D"], g["V"]
    assert MAN["audit"]["selected_queries"]["vdr"] == len(FINAL), MAN["audit"]
    assert MAN["audit"]["conflicting_queries"] == 0 and MAN["audit"]["blocked_groups"] == 0
    assert not any("dude_doc0" in p["doc"] or "slidevqa_doc1" in p["doc"] for p in MAN["pages"])
    meth = set(PQ.method)
    need = {"M0", "MMD_QT_tau07_TB4@best", "MMD_QT_tau07_TB4@last", "OLD_QT_tau07_s0@best", "OLD_QMVU_TB3@best"} | \
           {f"MMD_QT_tau07_s{i}@{ck}" for i in range(4) for ck in ("best", "last")}
    assert need <= meth, need - meth
    assert not any("TA" in m_ for m_ in meth), meth                       # user chỉ chạy QT
    assert len(PQ[PQ.method == "M0"]) == nq
    assert {"nd_OLD_QT_tau07_s0", "nd_OLD_QMVU_TB3", "nd_MMD_QT_tau07_TB4@best"} <= set(D.columns)
    labs = set(g["DT"]["so sánh"]) | set(g["CMP"]["so sánh"])
    assert {"QT-MMD TB4 − M0", "QT-MMD TB4 − QMVU cũ τ0,02 TB3", "QT-MMD TB4 − QT cũ (nb18)"} <= labs, labs
    assert set(V) == {"MMDocIR", "ViDoRe Bảng 1"}, V
    st = g["qmvu"].read_json(os.path.join(tmp, "working", "qmvu_runs", "colsmol", "resources.json"))["stats"]
    assert st["vdr_negatives"] > 0, st                                    # negative có sẵn của MMDocIR được dùng
    S = json.load(open(os.path.join(g["RD"], "summary.json"), encoding="utf-8"))
    assert S["fingerprint"] == MAN["fingerprint"] and not S["smoke"]

    print("\n######## notebook 28 chạy lại -> dùng lại encode, tài nguyên, lần train ########")
    g2 = run_nb(NB("28_mmdocir_train_colsmol.ipynb"), tmp, ov, repl=[small])
    assert g2["MAN"]["fingerprint"] == MAN["fingerprint"]
    a = PQ.set_index(["method", "qidx"]).sort_index()
    b = g2["PQ"].set_index(["method", "qidx"]).sort_index()
    assert np.allclose(a["nd10"].values, b.loc[a.index, "nd10"].values)
    print(f"\nSIM MMDOCIR TRAIN OK | kết luận (số mô phỏng): {V}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
