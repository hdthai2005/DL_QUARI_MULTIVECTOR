"""Mô phỏng notebook 31 trên CPU: chạy ĐÚNG các cell code của notebook đã sinh, thay /kaggle/... bằng thư mục tạm.
Output notebook 30 mô phỏng (số ngẫu nhiên, KHÔNG có ý nghĩa):
  - colqwen2.5: hợp lệ, gắn dạng notebook (qmvu_runs/<model>/results_mmd_qmvu/);
  - colpali: hợp lệ, gắn dạng dataset (chỉ thư mục results_mmd_qmvu/ ở nông hơn);
  - colsmol: bản SMOKE -> phải bị loại; kết luận chung phải là "CHƯA ĐỦ".
Chạy: python -X utf8 dev_tools/sim_mmdocir_qmvu_summary.py [thư mục tạm]
"""
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
sys.path.insert(0, os.path.join(HERE, "dev_tools"))
NB = os.path.join(HERE, "notebooks", "31_mmdocir_qmvu_mmd_summary.ipynb")

import numpy as np
import pandas as pd

import mmdocir as mm
from sim_mmdocir_qmvu07 import run_nb

FP = "190c3b8c9cd89da102c3ae8ebd9fa49a86423efd9304e82747f9ee8a8df21a97"


def fake_nb30(rd, m, seed, smoke=False):
    rng = np.random.default_rng(seed)
    n = 1658
    doc = np.sort(rng.integers(0, 313, n))
    Q = pd.DataFrame(dict(qidx=np.arange(n), doc_idx=doc, domain=[mm.DOMAINS[d % 10] for d in doc],
                          ev_group=rng.choice(["Bảng", "Chữ", "Biểu đồ / hình", "meta-data"], n)))
    base = rng.random((n, 7))
    rows = []
    meths = ["M0"] + [f"MMD_QMVU_tau07_s{s}@{ck}" for s in range(4) for ck in ("best", "last")] + \
        [f"MMD_QT_tau07_s{s}@{ck}" for s in range(4) for ck in ("best", "last")]
    for meth in meths:
        x = base if meth == "M0" else np.clip(base + rng.normal(0.01, 0.1, base.shape), 0, 1)
        d = pd.DataFrame(x, columns=mm.METRICS)
        d.insert(0, "qidx", Q.qidx); d.insert(0, "method", meth); d.insert(0, "model", m)
        rows.append(d)
    PQ = pd.concat(rows, ignore_index=True)
    MC = mm.METRICS
    for runs, tb in (([f"MMD_QMVU_tau07_s{s}" for s in range(4)], "MMD_QMVU_tau07_TB4"),
                     ([f"MMD_QT_tau07_s{s}" for s in range(4)], "MMD_QT_tau07_TB4")):
        for ck in ("best", "last"):
            parts = [PQ[PQ.method == f"{r}@{ck}"].set_index("qidx")[MC] for r in runs]
            t = (sum(parts) / 4).reset_index(); t.insert(0, "method", f"{tb}@{ck}"); t.insert(0, "model", m)
            PQ = pd.concat([PQ, t[PQ.columns]], ignore_index=True)
    os.makedirs(rd, exist_ok=True)
    PQ.to_pickle(os.path.join(rd, "mmdocir_per_query_mmd_qmvu.pkl"))
    Q.to_pickle(os.path.join(rd, "questions.pkl"))
    S = dict(model=m, notebook=30, smoke=smoke, ck="best", fingerprint=FP, reuse_nb28=True, hours=1.2,
             m0_check={"notebook 26 | M0": dict(nd10_micro_gap=0.0, n_questions_differ=0)},
             checkpoints={f"MMD_QMVU_tau07_s{s}@{ck}": dict(step=1999 + 500 * s, val=dict(all=0.8))
                          for s in range(4) for ck in ("best", "last")})
    json.dump(S, open(os.path.join(rd, "summary.json"), "w", encoding="utf-8"))


def main():
    tmp = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="sim31_")
    shutil.rmtree(tmp, ignore_errors=True)
    inp = os.path.join(tmp, "input")
    fake_nb30(os.path.join(inp, "notebooks", "u", "nb30-colqwen", "qmvu_runs", "colqwen2.5", "results_mmd_qmvu"), "colqwen2.5", 1)
    fake_nb30(os.path.join(inp, "datasets", "u", "nb30-colpali", "results_mmd_qmvu"), "colpali", 2)
    fake_nb30(os.path.join(inp, "notebooks", "u", "nb30-colsmol", "qmvu_runs", "colsmol", "results_mmd_qmvu"), "colsmol", 3,
              smoke=True)
    g = run_nb(NB, tmp)
    assert sorted(g["PQS"]) == ["colpali", "colqwen2.5"], list(g["PQS"])
    assert not all(g["VALID"]["colsmol"].values())
    assert g["ALLV"].startswith("CHƯA ĐỦ"), g["ALLV"]
    for m in g["PQS"]:
        labs = set(g["DTS"][m]["so sánh"])
        assert {"QMVU-MMD TB4 − M0", "QMVU-MMD TB4 − QT-MMD TB4", "QMVU-MMD s3 − QT-MMD s3", "[last] QMVU-MMD TB4 − M0"} <= labs
    # TB4 trong bảng gộp = TB của 4 seed
    PQ = g["PQS"]["colpali"]
    tb = PQ[PQ.method == "MMD_QMVU_tau07_TB4@best"]["nd10"].mean()
    sd = np.mean([PQ[PQ.method == f"MMD_QMVU_tau07_s{s}@best"]["nd10"].mean() for s in range(4)])
    assert abs(tb - sd) < 1e-12
    assert len(g["SEEDS"]) == 16
    S = json.load(open(os.path.join(tmp, "working", "mmdocir_qmvu_mmd_summary", "summary_31.json"), encoding="utf-8"))
    assert set(S["verdict"]) == {"colpali", "colqwen2.5"}
    for f in ("micro_3models.csv", "seeds_3models.csv", "deltas_3models.csv"):
        assert os.path.isfile(os.path.join(tmp, "working", "mmdocir_qmvu_mmd_summary", f)), f
    print("MÔ PHỎNG NOTEBOOK 31: OK |", tmp, "| verdict", {m: v["verdict"] for m, v in S["verdict"].items()})


if __name__ == "__main__":
    main()
