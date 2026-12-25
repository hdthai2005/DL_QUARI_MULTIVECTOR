"""Notebook 22: tập con câu hỏi mà QT τ0,07 (chỉ T riêng từng câu, q′ = q) thắng NHIỀU HƠN thua M0 ở CẢ 3 model.

ĐÂY LÀ PHÂN TÍCH KHÁM PHÁ. Tập con được CHỌN SAU KHI xem kết quả của chính biến thể này, nên con số trên tập con thiên lệch
lên; luôn báo kèm kết quả trên toàn bộ bộ test và ghi rõ "chọn ra sau khi phân tích".

- Chỉ dùng đặc trưng KHÔNG phụ thuộc model (metadata ViDoRe v3, nhãn qrels / bbox, markdown của trang đúng). Vì vậy một luật
  chọn đúng cùng một tập câu hỏi ở cả 3 model, và tập con xuất ra được thành MỘT bộ test chung.
- Luật 1–2 điều kiện (như notebook 20/21): mỗi luật có ≥ MIN_N câu, ≥ MIN_CL cụm câu hỏi, và ở MỌI model số câu thắng > thua.
- Gộp tham lam: mỗi bước thêm luật làm tập con lớn thêm nhiều nhất mà tập gộp vẫn đạt mức đang xét ở MỌI model:
    A  thắng > thua;   B  thắng ≥ 1,5 × thua (và > thua);   C  thắng > thua và cận dưới CI95 (theo cụm) của Δ > 0.
- Đối chứng: đổi dấu Δ ngẫu nhiên theo cụm câu hỏi (cùng một dấu cho cả 3 model), rồi chạy LẠI toàn bộ quy trình
  (tìm luật + gộp tham lam). Cho biết dữ liệu thuần nhiễu tạo được tập con cỡ nào.
"""
import datetime
import hashlib
import json
import os

import numpy as np

import qmvu_analysis as qa
import qmvu_probe as qp
import qmvu_why as qw
import vidore_bl as bl

VERSION = 1
VARIANT = "QT_tau07_s0"
VLABEL = "QT τ0,07"
EPS = 1e-9
MET = ("hit1", "nd10", "mrr", "rec10")
YNAME = {"hit1": "Hit@1", "nd10": "nDCG@10"}
LEVELS = {"A": "thắng > thua", "B": "thắng ≥ 1,5 × thua", "C": "thắng > thua và cận dưới CI95 của Δ > 0"}
B_RATIO = 1.5
DROP = ("x_md_img", "x_md_head")                       # notebook 20: luôn (gần như) bằng 0 -> vô dụng
MODEL_DEP = ("n_tok", "m0_gap12", "m0_std", "m0_s1")   # đổi theo model (tokenizer / điểm M0) -> KHÔNG dùng để tìm luật
NUM_I = [f for f in qp.ALL_NUM if f not in MODEL_DEP + DROP]
BOOL_I = list(qp.ALL_BOOL)
CAT_I = list(qp.ALL_CAT)
MULTI_I = list(qp.ALL_MULTI)
Q_COLS = ["lang", "cluster", "split", "text", "qtype", "ctype", "fmt", "has_digit", "n_rel", "n_rel_docs", "box_area",
          "n_boxes", "md_len", "multi_rel"]
VISUAL = ("Chart", "Image", "Infographic", "Mixed")   # chủ đề "nội dung trực quan" (như notebook 21)
NB19_HIT_WL = {"colqwen2.5": (266, 296), "colpali": (259, 292), "colsmol": (333, 317)}   # thắng / thua Hit@1 notebook 19
PROFILE22 = qp.PROFILE + [(f, qp.X_DESC[f]) for f in ("x_overlap", "x_box_cy", "x_box_edge", "x_md_pipe", "x_md_digit",
                                                      "x_relpos", "x_qwords")]


# ===========================================================================
# 1. Input và thước đo theo câu
# ===========================================================================
def _one(tail, roots):
    h = bl.find_paths(tail, roots, max_depth=4, kind="file")
    return (h[0] if h else None), len(h)


def find_inputs(model, corpora, roots=("/kaggle/input",), variant=VARIANT):
    """Đường dẫn cho từng corpus: điểm của biến thể (output notebook 18, checkpoint qp.ref_ck), điểm M0 (notebook 15 bản 2),
    mức liên quan của 100 ứng viên + IDCG (eval_inputs của notebook 18, không có thì của notebook 15). Trả về (dict | None, ghi chú)."""
    ck = qp.ref_ck(model)
    vd, notes = qp.find_nb18(model, roots)
    if variant not in vd:
        return None, notes + [f"{model}: không thấy {variant}/best.pt trong output notebook 18"]
    d = vd[variant]
    ev18 = os.path.join(os.path.dirname(os.path.dirname(d)), "eval_inputs")
    out = {}
    for c in corpora:
        p = dict(ck=ck, dir=d, qt=os.path.join(d, f"scores_{ck}_{c}.npy"), qt_nd=os.path.join(d, f"ndcg10_{ck}_{c}.npy"),
                 init=next((os.path.join(x, f"scores_init_{c}.npy") for x in vd.values()
                            if os.path.isfile(os.path.join(x, f"scores_init_{c}.npy"))), None))
        p["m0"], k = _one(os.path.join("qmvu_analysis", "scores", model, f"{c}.npz"), roots)
        if k > 1:
            notes.append(f"{model}/{c}: thấy {k} file điểm notebook 15, dùng {p['m0']}")
        if os.path.isfile(os.path.join(ev18, f"{c}_gains.npy")) and os.path.isfile(os.path.join(ev18, f"{c}_idcg.npy")):
            p.update(gains=os.path.join(ev18, f"{c}_gains.npy"), idcg=os.path.join(ev18, f"{c}_idcg.npy"), src="notebook 18")
        else:
            tail = os.path.join("qmvu_analysis", "inputs", model, "eval_inputs")
            g, _ = _one(os.path.join(tail, f"{c}_gains.npy"), roots)
            i, _ = _one(os.path.join(tail, f"{c}_idcg.npy"), roots)
            if g and i:
                p.update(gains=g, idcg=i, src="notebook 15")
        out[c] = p
    return out, notes


def metrics_gains(S, gains, n_rel, idcg):
    """Thước đo theo câu từ điểm S [Q,R] trên R ứng viên và mức liên quan của ứng viên gains [Q,R] (= qw.metrics_from_order)."""
    o = np.argsort(np.where(np.isnan(S), np.inf, -S), axis=1, kind="stable")
    return qw.metrics_from_order(o, None, n_rel, idcg, relmat=np.asarray(gains, np.float64))


def eval_unit(model, corpus, rows, META, p):
    """rows = các hàng notebook 15 bản 2 của (model, corpus). Trả về (bảng theo câu: M0 và biến thể, kiểm tra khớp)."""
    import pandas as pd
    rows = rows.sort_values("row")
    assert rows["row"].tolist() == list(range(len(rows))), f"{model}/{corpus}: số hàng notebook 15 không liên tục"
    qids = rows["qid"].astype(str).tolist()
    gains, idcg = np.load(p["gains"]).astype(np.float64), np.load(p["idcg"]).astype(np.float64)
    S0 = np.load(p["m0"])["M0__S"].astype(np.float64)
    SQ = np.load(p["qt"]).astype(np.float64)
    assert gains.shape == S0.shape == SQ.shape and gains.shape[0] == len(qids), \
        f"{model}/{corpus}: kích thước lệch {gains.shape} {S0.shape} {SQ.shape} {len(qids)}"
    rel, P = META[corpus]["rel"], META[corpus]["P"]
    n_rel = np.array([sum(1 for x in rel.get(q, {}) if x in P) for q in qids], np.float64)
    m0, mq = metrics_gains(S0, gains, n_rel, idcg), metrics_gains(SQ, gains, n_rel, idcg)
    chk = dict(nd_m0=float(np.nanmax(np.abs(m0["nd10"] - rows["nd_M0"].values.astype(float)))),
               hit_m0=int(((m0["hit1"] > 0.5) != rows["hit_M0"].astype(bool).values).sum()),
               nd_qt=np.nan, init=np.nan, nan=int(np.isnan(m0["nd10"]).sum() + np.isnan(mq["nd10"]).sum()))
    if os.path.isfile(p["qt_nd"]):
        chk["nd_qt"] = float(np.nanmax(np.abs(np.load(p["qt_nd"]) - mq["nd10"])))
    if p.get("init"):
        chk["init"] = float(np.nanmax(np.abs(np.load(p["init"]) - S0)))
    cols = dict(model=model, corpus=corpus, qid=qids)
    cols.update({f"{k}_M0": m0[k] for k in MET})
    cols.update({f"{k}_QT": mq[k] for k in MET})
    return pd.DataFrame(cols), chk


# ===========================================================================
# 2. Bảng câu hỏi (không phụ thuộc model) và kết quả xếp theo bảng đó
# ===========================================================================
def _norm(v):
    if isinstance(v, (list, tuple, np.ndarray)):
        return tuple(qa.as_list(v))
    if isinstance(v, (float, np.floating)) and v != v:
        return "nan"
    if isinstance(v, (float, np.floating, int, np.integer)) and not isinstance(v, (bool, np.bool_)):
        return round(float(v), 9)
    return v


def question_table(NB15, models, EXTRA, META, SIZES):
    """Một hàng cho mỗi (corpus, câu hỏi): cột không phụ thuộc model của notebook 15 + đặc trưng x_* (qp.extra_features).
    Kiểm tra: các cột này phải giống hệt nhau ở mọi model. Trả về (bảng, {(model, cột): số câu lệch}, [cột bị lệch])."""
    import pandas as pd
    base = NB15[NB15["model"] == models[0]].reset_index(drop=True)
    cols = [c for c in Q_COLS if c in base]
    key = pd.MultiIndex.from_frame(base[["corpus", "qid"]])
    rep = {}
    for m in models[1:]:
        o = NB15[NB15["model"] == m].set_index(["corpus", "qid"])
        assert len(o) == len(base) and o.index.isin(key).all(), f"{m}: tập câu hỏi khác {models[0]}"
        o = o.reindex(key)
        for c in cols:
            rep[(m, c)] = int(sum(_norm(a) != _norm(b) for a, b in zip(base[c].values, o[c].values)))
    bad = sorted({c for (m, c), v in rep.items() if v > 0})
    XF = qp.extra_features(base, EXTRA, META, SIZES)
    Q = base[["corpus", "qid"] + cols].merge(XF, on=["corpus", "qid"], how="left", validate="one_to_one")
    Q["model"] = "all"
    return Q.reset_index(drop=True), rep, bad


def outcomes(Q, PERQ, models):
    """{model: {thước đo: (M0, biến thể)}} — mảng xếp đúng thứ tự hàng của Q."""
    import pandas as pd
    key = pd.MultiIndex.from_frame(Q[["corpus", "qid"]])
    out = {}
    for m in models:
        x = PERQ[PERQ["model"] == m].set_index(["corpus", "qid"])
        assert len(x) == len(Q) and x.index.isin(key).all(), f"{m}: bảng kết quả không khớp bảng câu hỏi"
        x = x.reindex(key)
        out[m] = {k: (x[f"{k}_M0"].values.astype(float), x[f"{k}_QT"].values.astype(float)) for k in MET}
    return out


def deltas(OUT, models, y):
    return {m: OUT[m][y][1] - OUT[m][y][0] for m in models}


# ===========================================================================
# 3. Điều kiện, luật, gộp tham lam
# ===========================================================================
def conditions(Q):
    """Điều kiện 1 đặc trưng (như notebook 20/21) trên đặc trưng KHÔNG phụ thuộc model; ngưỡng phân vị tính trên mọi câu hỏi
    và được ghi lại (c['thr']) để xuất luật. Bỏ điều kiện đúng với mọi câu."""
    conds = qp.feature_conditions(Q, NUM_I, BOOL_I, CAT_I, MULTI_I)
    out = []
    for c, m in conds:
        if m.all() or not m.any():
            continue
        c = dict(c)
        if c["op"] in ("<=", ">"):
            c["thr"] = float(np.nanquantile(Q[c["feat"]].astype(float).values, c["q"]))
        out.append((c, m))
    return out


def apply_conds(Q, conds):
    """Áp lại một luật đã đóng băng (ngưỡng số c['thr']) lên bảng câu hỏi Q. Dùng để kiểm và để dùng lại tập con."""
    m = np.ones(len(Q), bool)
    for c in conds:
        if c["op"] in ("<=", ">"):
            x = Q[c["feat"]].astype(float).values
            ok = np.isfinite(x)
            m &= ok & ((x <= c["thr"]) if c["op"] == "<=" else (x > c["thr"]))
        elif c["op"] == "==":
            m &= (Q[c["feat"]].astype(object) == c["val"]).values
        elif c["op"] == "!=":
            m &= (Q[c["feat"]] != c["val"]).values
        else:
            has = Q[c["feat"]].apply(lambda xs, v=c["val"]: v in xs).values
            m &= has if c["op"] == "has" else ~has
    return m


def _key(mask):
    return hashlib.md5(np.packbits(mask).tobytes()).hexdigest()


def rule_pool(conds, D, codes, models, min_n=100, min_cl=20, eps=EPS):
    """Mọi luật 1–2 điều kiện (2 đặc trưng khác nhau) có ≥ min_n câu, ≥ min_cl cụm, và ở MỌI model số câu thắng (Δ > 0)
    nhiều hơn số câu thua (Δ < 0). D = {model: Δ theo câu}. Luật trùng mask chỉ giữ một. Trả về (luật, số luật đã thử)."""
    C = len(conds)
    if C == 0:
        return [], 0
    A = np.stack([m for _, m in conds]).astype(np.float32)
    n = A @ A.T
    ok = n >= min_n
    for m in models:
        d = np.nan_to_num(np.asarray(D[m], float))
        ok &= ((A * (d > eps)) @ A.T) > ((A * (d < -eps)) @ A.T)
    feats = np.array([c["feat"] for c, _ in conds])
    same = feats[:, None] == feats[None, :]
    iu = np.triu_indices(C, 1)
    tried = int((np.diag(n) >= min_n).sum()) + int(((n[iu] >= min_n) & ~same[iu]).sum())
    cand = [(i,) for i in range(C) if ok[i, i]] + [(int(i), int(j)) for i, j in zip(*iu) if ok[i, j] and not same[i, j]]
    pool, seen = [], set()
    for t in cand:
        mask = conds[t[0]][1] if len(t) == 1 else conds[t[0]][1] & conds[t[1]][1]
        k = _key(mask)
        if k in seen:
            continue
        seen.add(k)
        G = len(np.unique(codes[mask]))
        if G < min_cl:
            continue
        cs = [conds[i][0] for i in t]
        pool.append(dict(rule=" & ".join(sorted(qa.cond_text(c) for c in cs)), conds=cs, mask=mask, n=int(mask.sum()), G=G))
    return pool, tried


def set_stats(U, D, codes, models, eps=EPS):
    """Mỗi model: thắng / thua / hoà, Δ TB (mọi câu trong U) và cận dưới CI95 = Δ − 1,96·SE (SE theo cụm, như notebook 20)."""
    G_all = int(codes.max()) + 1
    per = {}
    for m in models:
        d = np.asarray(D[m], float)
        v = d[U]
        W, L = int((v > eps).sum()), int((v < -eps).sum())
        mu, se, _, _ = qp._group_stats(d, U, codes, G_all)
        per[m] = dict(W=W, L=L, T=int(U.sum()) - W - L, d=mu, lb=mu - 1.96 * se if np.isfinite(se) else np.nan)
    return per


def meets(per, level, b_ratio=B_RATIO):
    """Tập có đạt mức A / B / C ở MỌI model không (per = set_stats)."""
    for p in per.values():
        if not p["W"] > p["L"]:
            return False
        if level == "B" and not p["W"] >= b_ratio * p["L"]:
            return False
        if level == "C" and not (p["lb"] == p["lb"] and p["lb"] > 0):
            return False
    return True


def greedy_union(pool, D, codes, models, level="A", b_ratio=B_RATIO, eps=EPS, max_steps=1000):
    """Gộp tham lam: bắt đầu từ tập rỗng; mỗi bước thêm luật (trong pool) làm tập gộp LỚN THÊM nhiều nhất mà tập gộp vẫn đạt
    mức `level` ở mọi model (hoà: ưu tiên độ trội nhỏ nhất (thắng − thua)/(thắng + thua) cao hơn). Dừng khi không còn luật nào
    thêm được. Trả về (mask tập gộp, các bước)."""
    N = len(codes)
    U, steps = np.zeros(N, bool), []
    if not pool:
        return U, steps
    M = np.stack([r["mask"] for r in pool]).astype(np.float32)
    dd = {m: np.nan_to_num(np.asarray(D[m], float)) for m in models}
    V = np.column_stack([np.ones(N)] + sum(([dd[m] > eps, dd[m] < -eps, dd[m]] for m in models), [])).astype(np.float32)
    active = np.ones(len(pool), bool)
    base = {m: (0, 0, 0.0) for m in models}
    for _ in range(max_steps):
        idx = np.flatnonzero(active)
        if not len(idx):
            break
        R = M[idx] @ (V * (~U)[:, None])
        gain = R[:, 0]
        live = gain > 0.5
        active[idx[~live]] = False
        ok = live.copy()
        doms = []
        for k, m in enumerate(models):
            W, L, S = base[m][0] + R[:, 1 + 3 * k], base[m][1] + R[:, 2 + 3 * k], base[m][2] + R[:, 3 + 3 * k]
            ok &= W > L
            if level == "B":
                ok &= W >= b_ratio * L
            if level == "C":
                ok &= S > -1e-3                                  # lọc thô (float32); kiểm chính xác ở dưới
            doms.append((W - L) / np.maximum(W + L, 1))
        dom = np.min(doms, axis=0)
        pick = None
        for i in np.lexsort((-dom, -gain)):
            if not ok[i]:
                continue
            if level == "C" and not meets(set_stats(U | pool[idx[i]]["mask"], D, codes, models, eps), "C", b_ratio):
                continue
            pick = i
            break
        if pick is None:
            break
        r = pool[idx[pick]]
        U = U | r["mask"]
        active[idx[pick]] = False
        per = set_stats(U, D, codes, models, eps)
        assert meets(per, level, b_ratio), "lỗi gộp tham lam: tập gộp không đạt mức"
        base = {m: (per[m]["W"], per[m]["L"], float(dd[m][U].sum())) for m in models}
        steps.append(dict(step=len(steps) + 1, rule=r["rule"], conds=r["conds"], gain=int(round(float(gain[pick]))),
                          n=int(U.sum()), G=int(len(np.unique(codes[U]))), per=per))
    return U, steps


def steps_table(steps, models, y):
    import pandas as pd
    rows = []
    for s in steps:
        r = {"bước": s["step"], "luật thêm vào": s["rule"], "thêm (câu)": s["gain"], "tập con (câu)": s["n"], "số cụm": s["G"]}
        for m in models:
            p, lab = s["per"][m], qa.LABEL.get(m, m)
            r[f"{lab}: thắng / thua / hoà"] = f"{p['W']} / {p['L']} / {p['T']}"
            r[f"{lab}: Δ{YNAME.get(y, y)}"] = round(100 * p["d"], 2)
            r[f"{lab}: cận dưới"] = round(100 * p["lb"], 2) if p["lb"] == p["lb"] else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def pool_table(pool, D, codes, models, y, top=20):
    """Các luật trong pool, xếp theo độ trội nhỏ nhất qua các model (như notebook 21)."""
    import pandas as pd
    rows = []
    for r in pool:
        per = set_stats(r["mask"], D, codes, models)
        dom = min((p["W"] - p["L"]) / max(1, p["W"] + p["L"]) for p in per.values())
        row = {"luật": r["rule"], "n (mỗi model)": r["n"], "số cụm": r["G"], "độ trội nhỏ nhất": round(dom, 3)}
        for m in models:
            p, lab = per[m], qa.LABEL.get(m, m)
            row[f"{lab}: thắng / thua / hoà"] = f"{p['W']} / {p['L']} / {p['T']}"
            row[f"{lab}: Δ{YNAME.get(y, y)}"] = round(100 * p["d"], 2)
        rows.append(row)
    t = pd.DataFrame(rows)
    return t.sort_values(["độ trội nhỏ nhất", "n (mỗi model)"], ascending=False).head(top).reset_index(drop=True) if len(t) else t


def is_visual_rule(r, visual=VISUAL):
    return any(c["feat"] == "ctype" and c["op"] == "has" and c["val"] in visual for c in r["conds"])


def visual_mask(Q, visual=VISUAL):
    return Q["ctype"].apply(lambda xs: any(v in qa.as_list(xs) for v in visual)).values


# ===========================================================================
# 4. Báo cáo tập con so với toàn bộ, đối chứng, hồ sơ
# ===========================================================================
def subset_report(U, OUT, cl, models, label="tập con", n_boot=1000, eps=EPS):
    """Mỗi model: tập con và toàn bộ bộ test — số câu, số cụm, thắng / thua / hoà, Hit@1 và nDCG@10 thật (thang 0–100) của M0
    và biến thể, Δ kèm CI95 bootstrap theo cụm (như qp.union_stats)."""
    import pandas as pd
    cl = np.asarray(cl, dtype=object)
    rows = []
    for m in models:
        for lab, sel in ((label, U), ("toàn bộ bộ test", np.ones(len(U), bool))):
            if not sel.any():
                continue
            r = {"model": qa.LABEL.get(m, m), "phạm vi": lab, "số câu": int(sel.sum()), "số cụm": int(len(set(cl[sel])))}
            for k in ("hit1", "nd10"):
                a, b = OUT[m][k]
                nm = YNAME[k]
                v = (b - a)[sel]
                r[f"{nm}: thắng / thua / hoà"] = f"{int((v > eps).sum())} / {int((v < -eps).sum())} / {int((np.abs(v) <= eps).sum())}"
                r[f"{nm} M0"] = 100 * float(np.nanmean(a[sel]))
                r[f"{nm} {VLABEL}"] = 100 * float(np.nanmean(b[sel]))
                mu, lo, hi = qa.cluster_ci(v, cl[sel], n_boot)
                r[f"Δ{nm}"], r[f"CI Δ{nm}"] = 100 * mu, qa._ci(lo, hi)
            rows.append(r)
    return pd.DataFrame(rows)


def null_runs(conds, DY, codes, models, metrics, levels, n_rep=20, min_n=100, min_cl=20, b_ratio=B_RATIO, seed=0, log=print):
    """Đối chứng: đổi dấu Δ ngẫu nhiên theo CỤM (cùng một dấu cho mọi model và mọi thước đo trong một lần), rồi chạy LẠI
    toàn bộ quy trình (tìm luật + gộp tham lam). DY = {thước đo: {model: Δ}}. Trả về bảng mỗi lần × thước đo × mức."""
    import time
    import pandas as pd
    rng = np.random.default_rng(seed)
    K = int(codes.max()) + 1
    rows = []
    for r in range(n_rep):
        t = time.time()
        s = rng.choice([-1.0, 1.0], size=K)[codes]
        for y in metrics:
            Dn = {m: np.asarray(DY[y][m], float) * s for m in models}
            pool, _ = rule_pool(conds, Dn, codes, models, min_n, min_cl)
            for lv in levels:
                U, st = greedy_union(pool, Dn, codes, models, lv, b_ratio)
                rows.append(dict(lần=r, metric=y, level=lv, pool=len(pool), size=int(U.sum()), rules=len(st)))
        if log:
            log(f"  đối chứng {r + 1}/{n_rep}: {time.time() - t:.0f}s")
    return pd.DataFrame(rows)


def null_compare(real, null):
    """real = {(thước đo, mức): dict(pool, size, rules)}. So tập con thật với các lần đổi dấu ngẫu nhiên."""
    import pandas as pd
    rows = []
    for (y, lv), rv in real.items():
        x = null[(null["metric"] == y) & (null["level"] == lv)]
        if not len(x):
            continue
        ge = int((x["size"] >= rv["size"]).sum())
        rows.append({"thước đo": YNAME.get(y, y), "mức": f"{lv}: {LEVELS[lv]}", "số luật đạt (thật)": rv["pool"],
                     "số luật đạt (ngẫu nhiên, trung vị)": float(x["pool"].median()),
                     "tập con thật (câu)": rv["size"], "ngẫu nhiên: trung vị": float(x["size"].median()),
                     "ngẫu nhiên: P90": float(x["size"].quantile(0.9)), "ngẫu nhiên: lớn nhất": int(x["size"].max()),
                     "số lần ngẫu nhiên ≥ thật": f"{ge}/{len(x)}", "p ≈ (1 + số lần) / (1 + N)": (1 + ge) / (1 + len(x))})
    return pd.DataFrame(rows)


def profile22(NB15, Q, subsets, models, feats=PROFILE22, visual=VISUAL):
    """Hồ sơ (MÔ TẢ, không phải bằng chứng nhân quả): TB đặc trưng trên toàn bộ và trên từng tập con, riêng từng model
    (độ chắc của M0, khớp vào vùng bằng chứng… đổi theo model). subsets = {tên: mask theo Q}."""
    import pandas as pd
    key = pd.MultiIndex.from_frame(Q[["corpus", "qid"]])
    vis = visual_mask(Q, visual).astype(float)
    out = {}
    for m in models:
        x = NB15[NB15["model"] == m].set_index(["corpus", "qid"]).reindex(key)
        cols = {}
        for f, lab in feats:
            src = Q[f] if f in Q and f not in x else (x[f] if f in x else None)
            if src is not None:
                cols[lab] = pd.to_numeric(src.astype(object).where(src.notna(), np.nan), errors="coerce").values.astype(float)
        cols["nội dung trực quan (" + "/".join(visual) + ")"] = vis
        rows = {"(toàn bộ)": {k: float(np.nanmean(v)) for k, v in cols.items()}}
        for name, U in subsets.items():
            if U.any():
                rows[name] = {k: float(np.nanmean(v[U])) if np.isfinite(v[U]).any() else np.nan for k, v in cols.items()}
        out[m] = pd.DataFrame(rows).T
    return out


# ===========================================================================
# 5. Xuất tập con theo định dạng ViDoRe v3 (chỉ queries + qrels; corpus trang giữ nguyên, không chép)
# ===========================================================================
def export_subset(out_dir, U, Q, V3):
    """Ghi queries/ và qrels/ của các câu trong U, đúng cột và đúng tên file parquet gốc, vào out_dir/vidore_v3_<corpus>/.
    Trả về {corpus: dict(queries=số hàng, qrels=số hàng, expected=số câu)}."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    counts = {}
    for c in sorted(set(Q.loc[U, "corpus"])):
        ids = sorted(set(Q.loc[U & (Q["corpus"] == c).values, "qid"].astype(str)), key=int)
        root = V3[c]
        cnt = dict(queries=0, qrels=0, expected=len(ids))
        for sub in ("queries", "qrels"):
            for f in bl._parquets(root, sub):
                t = pq.read_table(f)
                col = t.column("query_id")
                vs = pa.array([int(q) for q in ids], type=col.type) if pa.types.is_integer(col.type) else pa.array(ids).cast(col.type)
                t2 = t.filter(pc.is_in(col, value_set=vs))
                od = os.path.join(out_dir, os.path.basename(root.rstrip("/\\")), sub)
                os.makedirs(od, exist_ok=True)
                pq.write_table(t2, os.path.join(od, os.path.basename(f)))
                cnt[sub] += t2.num_rows
        counts[c] = cnt
    return counts


def rules_json(steps):
    return [dict(step=s["step"], rule=s["rule"], conds=qa._json_safe([dict(c) for c in s["conds"]]), added=s["gain"], size=s["n"],
                 clusters=s["G"], per_model=qa._json_safe(s["per"])) for s in steps]


def readme(name, y, level, pool_name, steps, report_md, null_line, info):
    """README ngắn cho một tập con đã xuất."""
    today = datetime.date.today().isoformat()
    rl = "\n".join(f"{s['step']}. `{s['rule']}` (+{s['gain']} câu → {s['n']} câu, {s['G']} cụm)" for s in steps)
    return f"""# Tập con `{name}` — CHỌN RA SAU KHI PHÂN TÍCH (khám phá)

Ngày tạo: {today} (ngày chạy notebook 22, VERSION {VERSION}).

**Cảnh báo.** Tập con này được chọn **sau khi** xem kết quả của chính biến thể {VLABEL} (`{VARIANT}`, 1 seed), đúng ở chỗ biến
thể này thắng. Vì vậy con số trên tập con **thiên lệch lên**. Khi trình bày phải luôn nêu kèm kết quả trên **toàn bộ bộ test** (bảng
dưới) và ghi rõ "chọn ra sau khi phân tích". Chỉ có số không thiên lệch khi chấm một lần train MỚI (seed khác hoặc biến thể chưa
tham gia chọn tập con) trên tập con đã đóng băng này.

## Cách chọn

- Biến thể: {VLABEL} = chỉ sinh T riêng từng câu, q′ = q (lệch QuARI: QuARI có sinh q′), τ = 0,07. Checkpoint: {info['ck']}.
- So với M0 (MaxSim gốc, cùng đường chấm). Thắng / thua / hoà theo dấu Δ{YNAME.get(y, y)} của từng câu (mỗi bản dịch là một câu);
  hoà vẫn nằm trong tập.
- Luật 1–2 điều kiện trên metadata **không phụ thuộc model** (ngưỡng phân vị tính trên mọi câu và ghi trong `rules.json`); mỗi
  luật ≥ {info['min_n']} câu, ≥ {info['min_cl']} cụm câu hỏi, và ở mọi model thắng > thua. Nhóm luật dùng: {pool_name}.
- Gộp tham lam theo mức **{level}: {LEVELS[level]}** (ở mọi model): mỗi bước thêm luật làm tập lớn thêm nhiều nhất mà tập gộp vẫn đạt mức.
- Đối chứng đổi dấu ngẫu nhiên theo cụm: {null_line}

## Các luật (theo thứ tự thêm vào)

{rl}

## Kết quả: tập con so với toàn bộ bộ test (Δ = {VLABEL} − M0, điểm 0–100, CI95 bootstrap theo cụm câu hỏi)

{report_md}

## Cách dùng

- `vidore_v3_<corpus>/queries/*.parquet` và `qrels/*.parquet`: các hàng của câu hỏi trong tập con, giữ nguyên cột và tên file gốc.
- **Corpus trang KHÔNG chép.** Dùng nguyên `vidore_v3_<corpus>/corpus/` của bộ gốc (không đổi), nên độ khó tìm kiếm giữ nguyên:
  vẫn tìm trên toàn bộ trang của corpus.
- Corpus không có câu nào trong tập con thì không có thư mục.
- `subset_questions.csv`: (corpus, query_id, language, cluster, bước luật đầu tiên chứa câu đó). `rules.json`: luật kèm ngưỡng số.
"""


# ===========================================================================
# Selftest (CPU, dữ liệu giả)
# ===========================================================================
def selftest():
    import tempfile
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq
    rng = np.random.default_rng(0)
    # (a) thước đo từ gains
    S = np.array([[0.9, 0.5, 0.7], [0.1, 0.8, 0.3]])
    g = np.array([[0, 2, 1], [0, 0, 1]], float)
    idcg = np.array([2 + 1 / np.log2(3), 1.0])
    mt = metrics_gains(S, g, np.array([2.0, 1.0]), idcg)
    assert mt["hit1"].tolist() == [0.0, 0.0] and abs(mt["nd10"][1] - 1 / np.log2(3)) < 1e-12
    assert abs(mt["nd10"][0] - (1 / np.log2(3) + 2 / np.log2(4)) / idcg[0]) < 1e-12
    # (b) bảng câu hỏi giả, nhóm cài sẵn: ctype Chart & tiếng Anh -> cả 3 model thắng; còn lại thua nhẹ
    n = 3000
    Q = pd.DataFrame(dict(corpus=rng.choice(["c1", "c2"], n), qid=[str(i) for i in range(n)],
                          lang=rng.choice(["english", "french"], n), cluster=[f"k{i // 3}" for i in range(n)],
                          ctype=[["Chart"] if i % 4 == 0 else ["Text"] for i in range(n)], qtype=[["x"]] * n,
                          x_overlap=rng.random(n), has_digit=rng.random(n) < 0.5, model="all"))
    codes = pd.factorize(Q["cluster"])[0]
    plant = ((Q["lang"] == "english") & (np.arange(n) % 4 == 0)).values
    D = {}
    for m in ("a", "b", "c"):
        u = rng.random(n)
        D[m] = np.where(plant, np.where(u < 0.5, 1.0, np.where(u < 0.6, -1.0, 0.0)),
                        np.where(u < 0.05, 1.0, np.where(u < 0.20 + 0.02 * (m == "b"), -1.0, 0.0)))
    models = ["a", "b", "c"]
    conds = [(c, mk) for c, mk in qp.feature_conditions(Q, ["x_overlap"], ["has_digit"], ["lang"], ["ctype"]) if not mk.all()]
    for c, mk in conds:
        if c["op"] in ("<=", ">"):
            c["thr"] = float(np.nanquantile(Q[c["feat"]].astype(float).values, c["q"]))
        assert (apply_conds(Q, [c]) == mk).all(), c
    pool, tried = rule_pool(conds, D, codes, models, 100, 20)
    assert tried > len(pool) > 0 and any(r["rule"] == "ctype has Chart & lang == english" for r in pool), [r["rule"] for r in pool]
    for r in pool:
        per = set_stats(r["mask"], D, codes, models)
        assert r["n"] >= 100 and r["G"] >= 20 and all(p["W"] > p["L"] for p in per.values())
    sizes = {}
    for lv in ("A", "B", "C"):
        U, st = greedy_union(pool, D, codes, models, lv)
        assert len(st) >= 1 and meets(set_stats(U, D, codes, models), lv) and (U & plant).sum() >= 0.9 * plant.sum(), lv
        acc = np.zeros(n, bool)
        for s in st:                                           # mỗi bước: tập gộp đạt mức, cỡ tăng đúng bằng 'thêm'
            m_ = next(r["mask"] for r in pool if r["rule"] == s["rule"])
            assert (acc | m_).sum() - acc.sum() == s["gain"] and meets(set_stats(acc | m_, D, codes, models), lv)
            acc |= m_
        assert (acc == U).all()
        sizes[lv] = int(U.sum())
    assert n > sizes["A"] >= sizes["C"] >= plant.sum() * 0.9, sizes
    t = steps_table(st, models, "hit1")
    assert len(t) == len(st) and len(pool_table(pool, D, codes, models, "hit1", 5)) <= 5
    OUT = {m: {k: (np.zeros(n), D[m].clip(0, 1)) for k in ("hit1", "nd10")} for m in models}
    rep = subset_report(U, OUT, Q["cluster"].values, models, n_boot=100)
    assert len(rep) == 6 and rep.iloc[0]["số câu"] == U.sum()
    nl = null_runs(conds, {"hit1": D}, codes, models, ["hit1"], ["A", "C"], n_rep=2, log=None)
    assert len(nl) == 4 and set(nl["level"]) == {"A", "C"}
    nc = null_compare({("hit1", "A"): dict(pool=len(pool), size=sizes["A"], rules=1)}, nl)
    assert len(nc) == 1
    # (c) xuất: lọc đúng hàng, giữ cột
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, "vidore_v3_c1")
        for sub, rows in (("queries", [dict(query_id=i, query=f"q{i}", language="english") for i in range(10)]),
                          ("qrels", [dict(query_id=i % 10, corpus_id=i, score=1) for i in range(20)])):
            os.makedirs(os.path.join(root, sub))
            pq.write_table(pa.Table.from_pylist(rows), os.path.join(root, sub, "test-00000-of-00001.parquet"))
        Qx = pd.DataFrame(dict(corpus="c1", qid=[str(i) for i in range(10)]))
        cnt = export_subset(os.path.join(tmp, "out"), np.arange(10) % 3 == 0, Qx, {"c1": root})
        assert cnt == {"c1": dict(queries=4, qrels=8, expected=4)}, cnt
        back = pq.read_table(os.path.join(tmp, "out", "vidore_v3_c1", "queries", "test-00000-of-00001.parquet"))
        assert back.column_names == ["query_id", "query", "language"] and back.column("query_id").to_pylist() == [0, 3, 6, 9]
    assert "CHỌN RA SAU KHI PHÂN TÍCH" in readme("x", "hit1", "A", "mọi luật", st, "", "", dict(ck="best", min_n=100, min_cl=20))
    assert not set(MODEL_DEP) & set(NUM_I) and not set(DROP) & set(NUM_I)
    return (f"QMVU subset selftest OK (thước đo từ gains, luật cả 3 model thắng > thua, gộp tham lam mức A/B/C, báo cáo, "
            f"đối chứng đổi dấu, xuất queries/qrels) | cỡ tập gộp giả A/B/C = {sizes}")
