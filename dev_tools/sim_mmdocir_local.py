"""Chạy thử local_tools/mmdocir_local.py trên toàn bộ 1.658 câu thật của MMDocIR với ĐIỂM NGẪU NHIÊN (số không có ý nghĩa).

Cách chạy: python -X utf8 dev_tools/sim_mmdocir_local.py <MMDocIR_annotations.jsonl> <thư mục tạm> [phase2]
"""
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
import mmdocir as mm  # noqa: E402


def main():
    ann, tmp = sys.argv[1], sys.argv[2]
    phase2 = len(sys.argv) > 3 and sys.argv[3] == "phase2"
    docs, Q = mm.load_annotations(ann)
    rng = np.random.default_rng(0)
    for mi, (m, ref) in enumerate([("colqwen2.5", "last"), ("colpali", "best"), ("colsmol", "best")]):
        d = os.path.join(tmp, "data", m)
        os.makedirs(d, exist_ok=True)
        base = [rng.normal(size=r.n_pages) + 2.0 * np.isin(np.arange(r.n_pages), r.gold) for r in Q.itertuples()]
        sc = {"M0": base}
        names = [f"MMD_QT_tau07_s{i}" for i in range(4)] if phase2 else ["QT_tau07_s0"]
        for n in names:
            for ck in ("best", "last"):
                sc[f"{n}@{ck}"] = [b + rng.normal(scale=0.3 + 0.1 * mi, size=len(b)) for b in base]
        old = [f"OLD_QT_tau07_s0@{ref}"] + [f"OLD_QMVU_s{i}@{ref}" for i in range(3)] if phase2 else [f"QMVU_s{i}@{ref}" for i in range(3)]
        for n in old:
            sc[n] = [b + rng.normal(scale=0.5, size=len(b)) for b in base]
        PQ = mm.per_query_table(m, sc, Q)
        MC = [c for c in PQ.columns if c not in ("model", "method", "qidx")]   # như notebook 26 / 28: TB seed = TB thước đo theo câu
        avg = [("MMD_QT_tau07_TB4@best", [f"MMD_QT_tau07_s{i}@best" for i in range(4)]),
               (f"OLD_QMVU_TB3@{ref}", [f"OLD_QMVU_s{i}@{ref}" for i in range(3)])] if phase2 else \
              [(f"QMVU_TB3@{ref}", [f"QMVU_s{i}@{ref}" for i in range(3)])]
        for name, src in avg:
            parts = [PQ[PQ.method == x].set_index("qidx")[MC] for x in src]
            x = (sum(parts) / len(parts)).reset_index()
            x.insert(0, "method", name); x.insert(0, "model", m)
            PQ = __import__("pandas").concat([PQ, x[PQ.columns]], ignore_index=True)
        PQ.to_pickle(os.path.join(d, "mmdocir_per_query_mmd.pkl" if phase2 else "mmdocir_per_query.pkl"))
        Q.to_pickle(os.path.join(d, "questions.pkl"))
        json.dump(dict(ref_ck=ref, smoke=False, m0_vs_raw=dict(same_top1=1.0), ck="best", fingerprint="f" * 64, verdict={}),
                  open(os.path.join(d, "summary.json"), "w"))
    out = os.path.join(tmp, "out")
    r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "local_tools", "mmdocir_local.py"),
                        "--data", os.path.join(tmp, "data"), "--out", out, "--n-boot", "200"] + (["--phase2"] if phase2 else []), capture_output=True, text=True,
                       encoding="utf-8")
    print(r.stdout[-6000:], r.stderr[-3000:])
    assert r.returncode == 0
    pre = "MMD2_" if phase2 else "MMD_"
    for f in ("paper_table.csv", "deltas.csv", "groups.csv", "summary.md"):
        assert os.path.isfile(os.path.join(out, pre + f)), pre + f
    print("SIM MMDOCIR LOCAL OK")


if __name__ == "__main__":
    main()
