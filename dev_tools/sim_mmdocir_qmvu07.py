"""Mô phỏng notebook 29 (chấm QMVU τ0,07 của notebook 18 trên MMDocIR) trên CPU: chạy ĐÚNG các cell của notebook đã sinh,
thay /kaggle/... bằng thư mục tạm, "cuda" -> "cpu". Dữ liệu ngẫu nhiên (số KHÔNG có ý nghĩa):
  - colsmol, colpali: có output notebook 26 mô phỏng (embedding ngẫu nhiên, questions.pkl, per_query tính bằng chính mm.doc_scores)
    và output notebook 18 mô phỏng (QMVU_tau07_s0, QT_tau07_s0 có decoder nhiễu, best + last);
  - colqwen2.5: không gắn gì -> phải bị bỏ qua.
Bỏ bl.selftest (cần colpali-engine) khi mô phỏng.

Chạy: python -X utf8 dev_tools/sim_mmdocir_qmvu07.py [thư mục tạm]
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
NB = os.path.join(HERE, "notebooks", "29_mmdocir_eval_qmvu07.ipynb")

import numpy as np
import pandas as pd
import torch

import vidore_bl as bl
import qmv_update as qmvu
import mmdocir as mm


def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run_nb(path, tmp):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    for src in cells(path):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/")))
        src = src.replace('assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"', "")
        src = src.replace("print(bl.selftest()); ", "")
        src = src.replace('DEVICES = [f"cuda:{i}" for i in range(torch.cuda.device_count())]', 'DEVICES = ["cpu"]')
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            with open(head.split(None, 1)[1].strip(), "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("PINS"):
            continue
        exec(compile(src, "<cell>", "exec"), g)
    return g


def noisy(kind, scale, seed):
    torch.manual_seed(seed)
    P, _ = torch.linalg.qr(torch.randn(128, 128))
    net = qmvu.build_net(kind, P, qmvu.CFG["model"])
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "fc2" in name:
                p.add_(scale * torch.randn_like(p))
    return net


def fake_model(inp, m, seed):
    rng = np.random.default_rng(seed)
    n_docs, rows, start = 12, [], 0
    for d in range(n_docs):
        n = int(rng.integers(3, 15))
        for j in range(int(rng.integers(1, 5))):
            gold = sorted(set(rng.integers(0, n, size=int(rng.integers(1, 3))).tolist()))
            rows.append(dict(doc_idx=d, page_start=start, page_end=start + n - 1, gold=gold,
                             domain=mm.DOMAINS[d % len(mm.DOMAINS)], ev_group=["Bảng", "Chữ", "Biểu đồ / hình"][j % 3]))
        start += n
    Q = pd.DataFrame(rows)
    Q.insert(0, "qidx", np.arange(len(Q)))
    def vecs(k, lo, hi):
        out = []
        for _ in range(k):
            e = torch.randn(int(rng.integers(lo, hi)), 128)
            out.append(e / e.norm(dim=-1, keepdim=True))
        return out
    pembs, qembs = vecs(start, 20, 40), vecs(len(Q), 14, 22)
    base = os.path.join(inp, "notebooks", "u", f"nb26-{m}", "mmdocir_run", m)
    emb = os.path.join(base, "emb", m, mm.CORPUS)
    bl.save_emb(os.path.join(emb, "pages.safetensors"), pembs, dict(ids=[str(i) for i in range(start)]))
    bl.save_emb(os.path.join(emb, "queries.safetensors"), qembs, dict(ids=[str(i) for i in Q["qidx"]]))
    # output notebook 18
    runs = os.path.join(inp, "datasets", "u", f"nb18-{m}", "qmvu_runs", m, "runs")
    nets = {"M0": mm.identity_net(qmvu.CFG["model"])}
    for n, kind in (("QMVU_tau07_s0", "QMVU"), ("QT_tau07_s0", "QT")):
        os.makedirs(os.path.join(runs, n), exist_ok=True)
        for i, ck in enumerate(("best", "last")):
            net = noisy(kind, 0.05, seed * 10 + i + (5 if kind == "QT" else 0))
            torch.save(dict(model=net.state_dict(), step=999 * (i + 1), val=dict(all=0.5)), os.path.join(runs, n, f"{ck}.pt"))
            if kind == "QT":
                nets[f"{n}@{ck}"] = net
    # kết quả notebook 26: M0 + QT + QMVU_TB3 (lấy QT@last làm thay, chỉ để có cột)
    PF, QF = qmvu.Flat.from_list(pembs), qmvu.Flat.from_list(qembs, qmvu.last10_types(qembs))
    SC = mm.doc_scores(nets, QF, PF, Q, "cpu", None)
    PQ = mm.per_query_table(m, SC, Q)
    t = PQ[PQ.method == "QT_tau07_s0@last"].copy(); t["method"] = f"QMVU_TB3@{mm.REF_CK[m]}"
    PQ = pd.concat([PQ, t], ignore_index=True)
    os.makedirs(os.path.join(base, "results"), exist_ok=True)
    PQ.to_pickle(os.path.join(base, "results", "mmdocir_per_query.pkl"))
    Q.to_pickle(os.path.join(base, "results", "questions.pkl"))
    return SC, Q


def main():
    tmp = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="sim29_")
    shutil.rmtree(tmp, ignore_errors=True)
    inp = os.path.join(tmp, "input")
    ref = {m: fake_model(inp, m, s) for s, m in enumerate(("colsmol", "colpali"), 1)}
    g = run_nb(NB, tmp)
    assert sorted(g["PQS"]) == ["colpali", "colsmol"], g["PQS"].keys()
    for m in ref:
        PQ = g["PQS"][m]
        need = {"M0", "QMVU_tau07_s0@best", "QMVU_tau07_s0@last", "QT_tau07_s0@best", "QT_tau07_s0@last", "OLD_QMVU_tau02_TB3"}
        assert need <= set(PQ.method), set(PQ.method)
        assert g["CHECK"][m]["M0 lệch lớn nhất"] == 0.0
        assert all(g["CHECK"][m][k]["n_questions_differ"] == 0 for k in ("QT_tau07_s0@best", "QT_tau07_s0@last"))
        d = PQ[PQ.method == "QMVU_tau07_s0@best"].set_index("qidx")["nd10"] - PQ[PQ.method == "M0"].set_index("qidx")["nd10"]
        print(m, "QMVU@best − M0 (ngẫu nhiên):", round(100 * d.mean(), 2), "| câu khác M0:", int((d.abs() > 1e-9).sum()))
    S = json.load(open(os.path.join(tmp, "working", "mmdocir_qmvu07", "summary_qmvu07.json"), encoding="utf-8"))
    assert set(S["verdict"]) == {"colpali", "colsmol"}
    for m in ref:
        for f in ("mmdocir_per_query_qmvu07.pkl", "mmdocir_scores_qmvu07.npz", "questions.pkl"):
            assert os.path.isfile(os.path.join(tmp, "working", "mmdocir_qmvu07", m, f)), (m, f)
    print("MÔ PHỎNG NOTEBOOK 29: OK |", tmp)


if __name__ == "__main__":
    main()
