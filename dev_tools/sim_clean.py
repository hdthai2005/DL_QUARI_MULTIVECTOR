"""Mô phỏng notebook 24 trên CPU bằng output notebook 22 giả (không có ý nghĩa nghiên cứu).
Chạy: SIM_TMP=<thư mục tạm> python -X utf8 dev_tools/sim_clean.py"""
import json, os
import numpy as np, pandas as pd
import pyarrow as pa, pyarrow.parquet as pq

TMP = os.environ["SIM_TMP"]
NB = os.environ.get("SIM_NB", os.path.join(os.path.dirname(__file__), "..", "notebooks", "24_nd10C_clean.ipynb"))
cells = [c for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
src = ["".join(c["source"]) for c in cells]

ns = {"display": lambda df: print(df.to_string())}
exec(src[0].replace("/kaggle/working", os.path.join(TMP, "working").replace(os.sep, "/")), ns)
THEMES = ns["THEMES"]
rules = [r for v in THEMES.values() for r in v]
rng = np.random.default_rng(2)
order = rng.permutation(len(rules))
D = os.path.join(TMP, "input", "notebooks", "x", "nb22", "qmvu_subset22")
SUB = os.path.join(D, "subsets", "nd10_C_all")
os.makedirs(SUB, exist_ok=True)
NQ, NS = 3000, 1800
corp = rng.choice(["hr", "finance_en", "physics"], NQ)
Q = pd.DataFrame(dict(corpus=corp, qid=np.arange(NQ) + 1, cluster=[f"c{i // 6}" for i in range(NQ)], lang="english",
                      text=[f"câu {i}" for i in range(NQ)]))
step = np.zeros(NQ, int)
idx = rng.choice(NQ, NS, replace=False)
step[idx] = rng.integers(1, len(rules) + 1, NS)
for s in range(1, len(rules) + 1):
    step[idx[s - 1]] = s
rows = []
for m in ns["MODELS"]:
    h0 = (rng.random(NQ) < 0.5).astype(float); h1 = h0.copy()
    flip = rng.random(NQ) < 0.06; h1[flip] = 1 - h1[flip]
    n0 = rng.random(NQ); n1 = np.clip(n0 + rng.normal(0, 0.05, NQ) * (rng.random(NQ) < 0.6), 0, 1)
    rows.append(pd.DataFrame(dict(model=m, corpus=corp, qid=Q["qid"], hit1_M0=h0, hit1_QT=h1, nd10_M0=n0, nd10_QT=n1)))
PERQ = pd.concat(rows, ignore_index=True)
PERQ.to_pickle(os.path.join(D, "per_query22.pkl")); Q.to_pickle(os.path.join(D, "questions22.pkl"))
sel = step > 0
pd.DataFrame(dict(corpus=Q.corpus[sel], query_id=Q.qid[sel], language="english", cluster=Q.cluster[sel], step=step[sel])) \
  .to_csv(os.path.join(SUB, "subset_questions.csv"), index=False)
json.dump(dict(variant="QT_tau07_s0", checkpoints="giả", rules=[dict(step=i + 1, rule=rules[order[i]]) for i in range(len(rules))]),
          open(os.path.join(SUB, "rules.json"), "w", encoding="utf-8"), ensure_ascii=False)
for c in ["hr", "finance_en", "physics"]:                    # queries / qrels giả như export của notebook 22
    ids = Q.qid[sel & (Q.corpus == c)].astype(np.int64).values
    for sub, t in (("queries", pa.table({"query_id": ids, "query": [f"q{i}" for i in ids]})),
                   ("qrels", pa.table({"query_id": np.repeat(ids, 2), "corpus_id": np.arange(2 * len(ids)), "score": np.ones(2 * len(ids))}))):
        od = os.path.join(SUB, f"vidore_v3_{c}", sub); os.makedirs(od, exist_ok=True)
        pq.write_table(t, os.path.join(od, "test-00000-of-00001.parquet"))

# số kỳ vọng tính độc lập
theme_of = {r: t for t, v in THEMES.items() for r in v}
th = np.array([theme_of[rules[order[s - 1]]] if s else "" for s in step], dtype=object)
dnd = {m: (lambda x: x.nd10_QT.values - x.nd10_M0.values)(PERQ[PERQ.model == m]) for m in ns["MODELS"]}
def wl(m, mask):
    d = dnd[m][mask]; return int((d > 1e-9).sum()), int((d < -1e-9).sum())
groups = {"Con số / bảng": th == "Con số / bảng", "Nội dung không phải chữ": th == "Nội dung không phải chữ",
          "Research gap (mép + khác)": np.isin(th, ns["GAP"]), "Cả tập nDCG mức C": sel}
ns["EXP_ND"] = {g: [wl(m, mk) for m in ns["MODELS"]] for g, mk in groups.items()}
ns["N_SUBSET"] = NS
lose3 = sel & np.all([dnd[m] < -1e-9 for m in ns["MODELS"]], axis=0)

for s in src[1:]:
    exec(s.replace('"/kaggle/input"', repr(os.path.join(TMP, "input"))), ns)
assert ns["LOSE3"].sum() == lose3.sum() > 0, (ns["LOSE3"].sum(), lose3.sum())
R = ns["RES"]
for g, mk in groups.items():                               # Δ sau lọc tính lại độc lập
    for m in ns["MODELS"]:
        d = 100 * dnd[m][mk & ~lose3].mean()
        got = R[(R["nhóm"] == g) & (R["bước"] == "sau lọc") & (R["model"] == ns["LABEL"][m])]["ΔnDCG@10"].iloc[0]
        assert abs(got - d) < 1e-9, (g, m, got, d)
out = os.path.join(TMP, "working", "nb24_clean", "nd10_C_clean")
assert len(pd.read_csv(os.path.join(out, "subset_questions.csv"))) == NS - lose3.sum()
assert len(pd.read_csv(os.path.join(out, "removed_questions.csv"))) == lose3.sum()
assert os.path.exists(os.path.join(out, "README.md"))
print(f"[sim] notebook 24: OK (bỏ {lose3.sum()} / {NS} câu giả)")
