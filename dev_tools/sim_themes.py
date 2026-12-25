"""Mô phỏng notebook 23 trên CPU bằng output notebook 22 giả (không có ý nghĩa nghiên cứu).
Chạy: SIM_TMP=<thư mục tạm> SIM_NB=<đường dẫn notebook 23> python -X utf8 dev_tools/sim_themes.py"""
import json, os, re, sys
import numpy as np, pandas as pd

TMP = os.environ["SIM_TMP"]
NB = os.environ.get("SIM_NB", os.path.join(os.path.dirname(__file__), "..", "notebooks", "23_nd10C_themes.ipynb"))
cells = [c for c in json.load(open(NB, encoding="utf-8"))["cells"] if c["cell_type"] == "code"]
src = ["".join(c["source"]) for c in cells]

ns = {"display": lambda df: print(df.to_string())}
exec(src[0].replace("/kaggle/working", os.path.join(TMP, "working").replace(os.sep, "/")), ns)
THEMES = ns["THEMES"]
rules = [r for v in THEMES.values() for r in v]
rng = np.random.default_rng(1)
order = rng.permutation(len(rules))                       # thứ tự gộp giả
D = os.path.join(TMP, "input", "notebooks", "x", "nb22", "qmvu_subset22")
SUB = os.path.join(D, "subsets", "nd10_C_all")
os.makedirs(SUB, exist_ok=True)
NQ, NS = 14514, 8661
corp = rng.choice(["hr", "energy", "physics"], NQ)
Q = pd.DataFrame(dict(corpus=corp, qid=np.arange(NQ) + 1, cluster=[f"c{i // 6}" for i in range(NQ)]))
step = np.zeros(NQ, int)
idx = rng.choice(NQ, NS, replace=False)
step[idx] = rng.integers(1, len(rules) + 1, NS)
for s in range(1, len(rules) + 1):                         # mỗi bước có ít nhất 1 câu
    step[idx[s - 1]] = s
rows = []
for m in ns["MODELS"]:
    h0 = (rng.random(NQ) < 0.5).astype(float); h1 = h0.copy()
    flip = rng.random(NQ) < 0.04; h1[flip] = 1 - h1[flip]
    n0 = rng.random(NQ); n1 = np.clip(n0 + rng.normal(0, 0.05, NQ) * (rng.random(NQ) < 0.4), 0, 1)
    rows.append(pd.DataFrame(dict(model=m, corpus=corp, qid=Q["qid"], hit1_M0=h0, hit1_QT=h1, nd10_M0=n0, nd10_QT=n1)))
PERQ = pd.concat(rows, ignore_index=True)
PERQ.to_pickle(os.path.join(D, "per_query22.pkl")); Q.to_pickle(os.path.join(D, "questions22.pkl"))
sel = step > 0
pd.DataFrame(dict(corpus=Q.corpus[sel], query_id=Q.qid[sel], language="english", cluster=Q.cluster[sel], step=step[sel])) \
  .to_csv(os.path.join(SUB, "subset_questions.csv"), index=False)
json.dump(dict(variant="QT_tau07_s0", checkpoints="giả", rules=[dict(step=i + 1, rule=rules[order[i]]) for i in range(len(rules))]),
          open(os.path.join(SUB, "rules.json"), "w", encoding="utf-8"), ensure_ascii=False)

# số kỳ vọng tính độc lập
theme_of = {r: t for t, v in THEMES.items() for r in v}
th = np.array([theme_of[rules[order[s - 1]]] if s else "" for s in step], dtype=object)
def wl(m, mask, k):
    x = PERQ[PERQ.model == m]; d = (x[f"{k}_QT"].values - x[f"{k}_M0"].values)[mask]
    return int((d > 1e-9).sum()), int((d < -1e-9).sum())
groups = {t: th == t for t in THEMES}
groups["Mép + khác (2 nhóm cuối gộp)"] = (th == "Vùng bằng chứng sát mép trên / dưới") | (th == "Khác")
groups["Cả tập nDCG mức C"] = sel
EXP = {g: [wl(m, mk, "nd10") for m in ns["MODELS"]] for g, mk in groups.items()}
FULL = [wl(m, np.ones(NQ, bool), "hit1") for m in ns["MODELS"]]
ns["EXP_ND"], ns["EXP_FULL_HIT"] = EXP, FULL

for s in src[1:]:
    s = s.replace('"/kaggle/input"', repr(os.path.join(TMP, "input"))).replace("== 8661", f"== {NS}")
    exec(s, ns)
R = ns["RES"]
assert set(R["nhóm"]) == set(groups) | {"Toàn bộ bộ test"}
for g, mk in groups.items():                               # Δ tính lại độc lập
    for m in ns["MODELS"]:
        x = PERQ[PERQ.model == m]
        d = 100 * (x.nd10_QT.values - x.nd10_M0.values)[mk].mean()
        got = R[(R["nhóm"] == g) & (R["model"] == ns["LABEL"][m])]["ΔnDCG@10"].iloc[0]
        assert abs(got - d) < 1e-9, (g, m, got, d)
assert os.path.exists(os.path.join(TMP, "working", "nb23_themes", "themes_nd10C.md"))
print("[sim] notebook 23: OK")
