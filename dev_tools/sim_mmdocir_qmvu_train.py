"""Mô phỏng notebook 30 (train QMVU τ0,07 trên MMDocIR, 4 seed) trên CPU: chạy ĐÚNG các cell của notebook đã sinh, thay
/kaggle/... bằng thư mục tạm, "cuda" -> "cpu". Số đo KHÔNG có ý nghĩa nghiên cứu.

Output notebook 28 mô phỏng: qmvu_enc/<model>/train (embedding ngẫu nhiên, manifest đủ trường) + resources.json / pca.pt /
resources_meta.json (dựng bằng chính qmvu.build_resources, cùng khoá) + results_mmd/mmdocir_per_query_mmd.pkl (M0 + QT-MMD).
Output notebook 26 mô phỏng: embedding test + questions.pkl + per_query (M0 tính bằng chính mm.doc_scores).
Phải thấy: dùng lại encode + tài nguyên (không encode), 4 lần train QMVU, M0 khớp nb26 / nb28, bảng so với QT-MMD có số.
Bỏ bl.selftest (cần colpali-engine). Train rút còn 20 bước bằng cách thay dòng cấu hình.

Chạy: python -X utf8 dev_tools/sim_mmdocir_qmvu_train.py [thư mục tạm]
"""
import copy
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))

import numpy as np
import pandas as pd
import torch

import vidore_bl as bl
import qmv_update as qmvu
import mmdocir as mm

MODEL = "colsmol"
NB = os.path.join(HERE, "notebooks", "30_mmdocir_train_qmvu_colsmol.ipynb")
FP = "simfp"
TRAIN_OVR = dict(steps=20, eval_every=10, val_q=32, log_every=5)


def unit(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    return x / x.norm(dim=-1, keepdim=True)


def run_nb(path, tmp):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    for src in ("".join(c["source"]) for c in json.load(open(path, encoding="utf-8"))["cells"] if c["cell_type"] == "code"):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/")))
        src = src.replace('assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"', "")
        src = src.replace("print(bl.selftest()); ", "")
        src = src.replace('DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())]', 'DEVICES = ["cpu"]')        # 1 thiết bị như RTX 6000
        src = src.replace('EXPECTED_FP = "', f'EXPECTED_FP = "{FP}"  # sim, gốc: "')
        src = src.replace('CFG["runs"] = RUNS\n', f'CFG["train"].update({TRAIN_OVR!r})\nCFG["runs"] = RUNS\n')
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            with open(head.split(None, 1)[1].strip(), "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("PINS"):
            continue
        exec(compile(src, "<cell>", "exec"), g)
    return g


def fake_nb28_train(root, rng, n_pages=80, n_q=70):
    out = os.path.join(root, "qmvu_enc", MODEL, "train")
    os.makedirs(out, exist_ok=True)
    docs = [f"vdr:doc{d}" for d in range(10)]
    pages = [dict(hash=f"h{i}", src="vdr", file=0, row=i, doc=docs[i % 10], split="val" if i % 10 == 3 else "train")
             for i in range(n_pages)]
    pe = [unit(rng.standard_normal((int(rng.integers(20, 40)), 128))) for _ in range(n_pages)]
    Q, qe = [], []
    for k in range(n_q):
        p = int(rng.integers(0, n_pages))
        m = int(rng.integers(14, 22))
        e = unit(rng.standard_normal((m, 128)))
        e[:m - 10] = unit(pe[p][:m - 10] + 0.6 * torch.randn(m - 10, 128))
        qe.append(e)
        neg = int((p + 1) % n_pages)
        Q.append(dict(qid=f"q{k}", src="vdr", text=f"question {k}", page=p, split=pages[p]["split"], negs=[neg]))
    qmvu.save_flat(os.path.join(out, "pages"), [x.half() for x in pe])
    qmvu.save_flat(os.path.join(out, "queries"), [x.half() for x in qe],
                   dict(types=np.concatenate([np.r_[np.zeros(len(x) - 10), np.ones(10)].astype(np.uint8) for x in qe])))
    man = dict(fingerprint=FP, pages=pages, queries=Q, data_cfg={})
    qmvu.write_json(os.path.join(out, "manifest.json"), man)
    qmvu.write_json(os.path.join(out, "DONE.json"), dict(fingerprint=FP, pages=n_pages, queries=n_q))
    return out, man


def fake_test(rng):
    rows, start = [], 0
    for d in range(10):
        n = int(rng.integers(3, 12))
        for j in range(int(rng.integers(1, 4))):
            gold = sorted(set(rng.integers(0, n, size=int(rng.integers(1, 3))).tolist()))
            rows.append(dict(doc_idx=d, page_start=start, page_end=start + n - 1, gold=gold, domain=mm.DOMAINS[d],
                             ev_group=["Bảng", "Chữ", "Biểu đồ / hình"][j % 3]))
        start += n
    Q = pd.DataFrame(rows)
    Q.insert(0, "qidx", np.arange(len(Q)))
    pembs = [unit(rng.standard_normal((int(rng.integers(20, 40)), 128))) for _ in range(start)]
    qembs = [unit(rng.standard_normal((int(rng.integers(14, 22)), 128))) for _ in range(len(Q))]
    return Q, pembs, qembs


def main():
    tmp = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="sim30_")
    shutil.rmtree(tmp, ignore_errors=True)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    inp = os.path.join(tmp, "input")
    # ---- output notebook 28: dữ liệu train đã encode + tài nguyên cùng khoá + điểm QT-MMD
    nb28 = os.path.join(inp, "notebooks", "u", "nb28-colsmol")
    train_dir, man = fake_nb28_train(nb28, rng)
    work28 = os.path.join(nb28, "qmvu_runs", MODEL)
    os.makedirs(work28, exist_ok=True)
    cfg = copy.deepcopy(qmvu.CFG)
    cfg["data"].update(ct_max_queries=0, vdr_max_queries=30000)
    cfg["train"].update(TRAIN_OVR)
    P, cum = qmvu.pca_basis(qmvu.Flat.load(os.path.join(train_dir, "pages")))
    torch.save(dict(P=P, cum=cum), os.path.join(work28, "pca.pt"))
    qmvu.build_resources(train_dir, man, work28, ["cpu"], cfg)
    qmvu.write_json(os.path.join(work28, "resources_meta.json"), dict(key=qmvu.digest([FP, cfg["train"]])))
    # ---- output notebook 26: bộ test MMDocIR
    Q, pembs, qembs = fake_test(rng)
    base26 = os.path.join(inp, "notebooks", "u", "nb26-colsmol", "mmdocir_run", MODEL)
    emb = os.path.join(base26, "emb", MODEL, mm.CORPUS)
    bl.save_emb(os.path.join(emb, "pages.safetensors"), pembs, dict(ids=[str(i) for i in range(len(pembs))]))
    bl.save_emb(os.path.join(emb, "queries.safetensors"), qembs, dict(ids=[str(i) for i in Q["qidx"]]))
    PF, QF = qmvu.Flat.from_list(pembs), qmvu.Flat.from_list(qembs, qmvu.last10_types(qembs))
    SC = mm.doc_scores({"M0": mm.identity_net(qmvu.CFG["model"])}, QF, PF, Q, "cpu", None, raw=False)
    P26 = mm.per_query_table(MODEL, SC, Q)
    os.makedirs(os.path.join(base26, "results"), exist_ok=True)
    P26.to_pickle(os.path.join(base26, "results", "mmdocir_per_query.pkl"))
    Q.to_pickle(os.path.join(base26, "results", "questions.pkl"))
    # checkpoint QT-MMD (decoder U/V nhiễu) + điểm của chúng như notebook 28 đã lưu
    nets = {"M0": mm.identity_net(qmvu.CFG["model"])}
    for s_ in range(4):
        for i, ck in enumerate(("best", "last")):
            torch.manual_seed(100 + 10 * s_ + i)
            net = qmvu.build_net("QT", P, qmvu.CFG["model"])
            with torch.no_grad():
                for k, v in net.named_parameters():
                    if k.startswith(("dec_u", "dec_v")) and "fc2" in k:
                        v.add_(0.05 * torch.randn_like(v))
            d = os.path.join(work28, "runs", f"MMD_QT_tau07_s{s_}")
            os.makedirs(d, exist_ok=True)
            torch.save(dict(model=net.state_dict(), step=999, val=dict(val_ndcg10=0.5)), os.path.join(d, f"{ck}.pt"))
            nets[f"MMD_QT_tau07_s{s_}@{ck}"] = net
    P28 = mm.per_query_table(MODEL, mm.doc_scores(nets, QF, PF, Q, "cpu", None, raw=False), Q)
    os.makedirs(os.path.join(work28, "results_mmd"), exist_ok=True)
    P28.to_pickle(os.path.join(work28, "results_mmd", "mmdocir_per_query_mmd.pkl"))

    g = run_nb(NB, tmp)
    assert g["REUSE"] is True and g["TRAIN_DIR"].startswith(inp.replace("\\", "/")) or g["TRAIN_DIR"].startswith(inp), g["TRAIN_DIR"]
    assert not os.path.isdir(os.path.join(tmp, "working", "qmvu_enc", MODEL, "shards")), "không được encode lại"
    assert g["DEVICES"] == ["cpu"] * 4, g["DEVICES"]
    assert "notebook 26 | M0" in g["CHECK"] and "notebook 28 | MMD_QT_tau07_s3@last" in g["CHECK"], g["CHECK"].keys()
    assert all(v["n_questions_differ"] == 0 for v in g["CHECK"].values()), g["CHECK"]
    PQ = g["PQ"]
    need = {"M0", "MMD_QMVU_tau07_TB4@best", "MMD_QMVU_tau07_TB4@last", "MMD_QT_tau07_TB4@best", "MMD_QT_tau07_s2@best"} | \
           {f"MMD_QMVU_tau07_s{s}@{ck}" for s in range(4) for ck in ("best", "last")}
    assert need <= set(PQ.method), need - set(PQ.method)
    for s in range(4):
        st = torch.load(os.path.join(tmp, "working", "qmvu_runs", MODEL, "runs", f"MMD_QMVU_tau07_s{s}", "best.pt"),
                        map_location="cpu", weights_only=False)
        assert st["step"] >= 0
        w = [v for k, v in st["model"].items() if k.startswith("dec_q") and "fc2.weight" in k]
        assert w and float(w[0].abs().sum()) > 0, "dec_q vẫn = 0 -> không phải QMVU (QT giữ q′ = q)"
    labs = set(g["DT"]["so sánh"])
    assert "QMVU-MMD TB4 − QT-MMD TB4" in labs and "QMVU-MMD s0 − QT-MMD s0" in labs, labs
    S = json.load(open(os.path.join(tmp, "working", "qmvu_runs", MODEL, "results_mmd_qmvu", "summary.json"), encoding="utf-8"))
    print("verdict (ngẫu nhiên):", S["verdict"], "| reuse:", S["reuse_nb28"])
    print("MÔ PHỎNG NOTEBOOK 30: OK |", tmp)


if __name__ == "__main__":
    main()
