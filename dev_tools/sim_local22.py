"""Chạy thử local_tools/nb22_local.py bằng dữ liệu mô phỏng có cùng cấu trúc output notebook 22 (số không có ý nghĩa).
Chạy: SIM_TMP=<thư mục tạm> python -X utf8 dev_tools/sim_local22.py"""
import json, os, subprocess, sys
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "local_tools"))
import nb22_local as L

TMP = os.environ["SIM_TMP"]
D = os.path.join(TMP, "data"); SUB = os.path.join(D, "subsets", "nd10_C_all"); OUTD = os.path.join(TMP, "out")
os.makedirs(SUB, exist_ok=True)
rng = np.random.default_rng(3)
rules = [r for v in L.THEMES.values() for r in v]
order = rng.permutation(len(rules))
NQ = 3000
corp = rng.choice(["hr", "finance_en", "physics"], NQ)
Q = pd.DataFrame(dict(corpus=corp, qid=np.arange(NQ) + 1, cluster=[f"c{i // 6}" for i in range(NQ)], lang="english"))
for j in range(len(rules)):                     # mỗi luật = một cột đặc trưng mô phỏng
    Q[f"f{j}"] = rng.random(NQ)
RJ = []
for s, j in enumerate(order, 1):
    RJ.append(dict(step=s, rule=rules[j], conds=[dict(feat=f"f{j}", op=">", thr=0.97)]))
masks = [L.apply_conds(Q, r["conds"]) for r in RJ]
U = np.any(masks, axis=0)
step = np.where(U, np.argmax(np.stack(masks), axis=0) + 1, 0)
rows = []
for m in L.MODELS:
    h0 = (rng.random(NQ) < 0.5).astype(float); h1 = h0.copy()
    flip = rng.random(NQ) < 0.06; h1[flip] = 1 - h1[flip]
    n0 = rng.random(NQ); n1 = np.clip(n0 + rng.normal(0, 0.05, NQ) * (rng.random(NQ) < 0.6), 0, 1)
    rows.append(pd.DataFrame(dict(model=m, corpus=corp, qid=Q["qid"], hit1_M0=h0, hit1_QT=h1, nd10_M0=n0, nd10_QT=n1)))
PERQ = pd.concat(rows, ignore_index=True)
PERQ.to_pickle(os.path.join(D, "per_query22.pkl")); Q.to_pickle(os.path.join(D, "questions22.pkl"))
pd.DataFrame(dict(corpus=Q.corpus[U], query_id=Q.qid[U], language="english", cluster=Q.cluster[U], step=step[U])) \
  .to_csv(os.path.join(SUB, "subset_questions.csv"), index=False)
json.dump(dict(variant="QT_tau07_s0", checkpoints="mô phỏng", rules=RJ), open(os.path.join(SUB, "rules.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
for c in ["hr", "finance_en", "physics"]:
    ids = Q.qid[U & (Q.corpus == c)].astype(np.int64).values
    for sub, t in (("queries", pa.table({"query_id": ids, "query": [f"q{i}" for i in ids]})),
                   ("qrels", pa.table({"query_id": np.repeat(ids, 2), "corpus_id": np.arange(2 * len(ids)), "score": np.ones(2 * len(ids))}))):
        od = os.path.join(SUB, f"vidore_v3_{c}", sub); os.makedirs(od, exist_ok=True)
        pq.write_table(t, os.path.join(od, "test-00000-of-00001.parquet"))

r = subprocess.run([sys.executable, "-X", "utf8", os.path.join(HERE, "..", "local_tools", "nb22_local.py"), "--data", D, "--out", OUTD,
                    "--no-expect"], capture_output=True, text=True, encoding="utf-8")
print(r.stdout[-3000:]); print(r.stderr[-3000:])
assert r.returncode == 0

# kiểm độc lập
dnd = np.stack([(lambda x: x.nd10_QT.values - x.nd10_M0.values)(PERQ[PERQ.model == m]) for m in L.MODELS])
lose = np.where(U & (dnd < -1e-9).all(0))[0]
n_rm = int(round(0.2 * len(lose)))
worst = set(lose[np.argsort(dnd[:, lose].mean(0), kind="stable")[:n_rm]])
out = os.path.join(OUTD, "nd10_C_clean20")
rm = pd.read_csv(os.path.join(out, "removed_questions.csv"))
assert len(rm) == n_rm and set(rm.qid - 1) == worst, "sai tập câu bỏ"
assert len(pd.read_csv(os.path.join(out, "subset_questions.csv"))) == U.sum() - n_rm
g1 = np.any([masks[k] for k, rr in enumerate(RJ) if rr["rule"] in L.THEMES["Con số / bảng"]], axis=0)
B = pd.read_csv(os.path.join(OUTD, "B_full14k_detail.csv"))
got = B[(B["nhóm"].str.startswith("Con số")) & (B["model"] == "ColQwen2.5")]["ΔnDCG@10"].iloc[0]
assert abs(got - 100 * dnd[0][g1].mean()) < 1e-3 and B[B["nhóm"].str.startswith("Con số")]["số câu"].iloc[0] == g1.sum()
print(f"[sim] nb22_local: OK (bỏ {n_rm}/{len(lose)} câu thua cả 3 model; nhóm số/bảng toàn bộ {g1.sum()} câu)")
