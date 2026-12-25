"""QMV-Update — notebook 17 (A: soi tiếp, CHỈ CPU, không train) và phần đọc kết quả của notebook 18 (B: train biến thể).

(A) Đầu vào: output notebook 15 bản 2 (file điểm `qmvu_analysis/scores/`, `per_query.pkl`) + output notebook 11 + ViDoRe v3.
  A1. Theo từng câu hỏi, trên 100 ứng viên: điểm QMVU = a + c·(điểm M0) + PHẦN DƯ. c = độ nén thang điểm, R² = phần QMVU
      "chỉ là M0 co giãn". Đối chứng "M0 + nhiễu cùng cỡ": giữ nguyên a + c·M0, HOÁN VỊ phần dư giữa các ứng viên của cùng
      câu (cùng độ lớn, nhưng không còn gắn với trang nào). Δ thật − Δ đối chứng cho biết phần dư có mang thông tin về độ
      liên quan không; so theo nhóm độ chắc của M0 để biết luật "M0 kém chắc thì hại" có phải hiệu ứng chung của mọi nhiễu.
  A2. Tách theo loại mảnh từ SAU KHI bỏ phần nén (sửa phần 5c của notebook 16): với trang đúng g và trang đối thủ r,
      e_i = [t_Q(i,g) − t_Q(i,r)] − c·[t_M0(i,g) − t_M0(i,r)]. Tổng các e_i / m = phần dư(g) − phần dư(r).
      Dấu của tổng do cách chọn nhóm (W3/L3) quyết định -> CHỈ đọc cơ cấu: loại mảnh nào gánh phần dư.
  A3. LT2 ("QMVU giảm khớp nhầm vào vùng không liên quan") kiểm trực tiếp: tỉ lệ token câu hỏi khớp (argmax) vào DẢI ĐẦU /
      CUỐI trang (header/footer, 10% chiều cao) trên trang sai hạng 1 của M0 và trên trang đúng, cho M0 và QMVU.
(B) Hàm đọc kết quả notebook 18 (QMVU τ = 0,07; chỉ T với τ 0,02 / 0,07; TA τ = 0,07): bảng Δ có CI theo cụm, độ nén c,
    và các kết luận theo tiêu chí ĐẶT TRƯỚC (xem notebook 18).
Module này không train và không sửa các module khác.
"""
from __future__ import annotations

import json
import math
import os
import re
import zlib

import numpy as np

import qmvu_analysis as qa
import qmvu_why as qw
import vidore_bl as bl

VERSION = 4                    # 2: nb19; 3: luật toàn bộ dữ liệu (nb20); 4: nhóm cả 3 model thắng > thua (nb21)
SEEDS, REF, HALVES, N_AUG = qa.SEEDS, qa.REF, qa.HALVES, qa.N_AUG
BAND = 0.10                    # dải đầu / cuối trang = 10% chiều cao (đặt trước, không dò)
N_PERM = 20                    # số lần hoán vị phần dư cho mỗi câu
MET = ("nd10", "hit1", "rec10")
CONTENT = ("số", "từ nội dung")


# ===========================================================================
# A1. QMVU = a + c·M0 + phần dư ; đối chứng hoán vị phần dư
# ===========================================================================
def affine_fit(S0, SQ):
    """OLS theo từng hàng: SQ = a + c·S0 trên các ô không NaN. Trả về a [Q], c [Q], R² [Q], phần dư [Q,R] (NaN ở ô trống).
    Hàng có < 3 ô hoặc S0 không đổi -> c = NaN."""
    S0, SQ = np.asarray(S0, np.float64), np.asarray(SQ, np.float64)
    ok = ~np.isnan(S0) & ~np.isnan(SQ)
    n = ok.sum(1).astype(np.float64)
    nn = np.maximum(n, 1.0)
    mx, my = np.where(ok, S0, 0.0).sum(1) / nn, np.where(ok, SQ, 0.0).sum(1) / nn
    dx, dy = np.where(ok, S0 - mx[:, None], 0.0), np.where(ok, SQ - my[:, None], 0.0)
    sxx, sxy, syy = (dx * dx).sum(1), (dx * dy).sum(1), (dy * dy).sum(1)
    good = (n >= 3) & (sxx > 1e-14)
    c = np.where(good, sxy / np.where(good, sxx, 1.0), np.nan)
    a = my - c * mx
    resid = np.where(ok & good[:, None], SQ - a[:, None] - c[:, None] * S0, np.nan)
    r2 = np.where(good & (syy > 1e-14), 1.0 - np.nansum(resid ** 2, 1) / np.where(syy > 1e-14, syy, 1.0), np.nan)
    return a, c, r2, resid


def perm_scores(a, c, S0, resid, rng):
    """a + c·S0 + (phần dư HOÁN VỊ ngẫu nhiên giữa các ô hợp lệ của cùng hàng). Ô trống giữ NaN."""
    ok = ~np.isnan(resid)
    Q, R = resid.shape
    P = np.argsort(np.where(ok, rng.random((Q, R)), np.inf), 1, kind="stable")       # ô hợp lệ (thứ tự ngẫu nhiên) trước
    V = np.argsort(np.where(ok, 0, 1), 1, kind="stable")                             # ô hợp lệ (thứ tự gốc) trước
    newr = np.full((Q, R), np.nan)
    np.put_along_axis(newr, V, np.take_along_axis(resid, P, 1), 1)
    return a[:, None] + c[:, None] * np.asarray(S0, np.float64) + newr


def unit_rel(u, META):
    relg, n_rel = qw.rel_lists(u, META)
    relmat = np.zeros((len(relg), len(u["pids"])), np.float32)
    for i, r in enumerate(relg):
        for p, g in r.items():
            relmat[i, p] = g
    return relmat, n_rel, np.load(u["idcg"])


def probe_unit(u, META, work, n_perm=N_PERM, seed=0):
    """Một (model, corpus): thước đo của M0, từng seed QMVU, và đối chứng hoán vị (TB n_perm lần); c, R², độ lớn phần dư."""
    import pandas as pd
    z = np.load(qa.score_file(work, u["model"], u["name"]))
    cand = np.load(u["inputs"])["cand"]
    relmat, n_rel, idcg = unit_rel(u, META)

    def met(S):
        m = qw.metrics_from_order(qw.order_from_scores(S, cand), None, n_rel, idcg, relmat)
        return {k: m[k] for k in MET}

    S0 = z["M0__S"].astype(np.float64)
    cols = dict(model=u["model"], corpus=u["name"], qid=list(u["qids"]), row=np.arange(len(cand)),
                s0_sd=np.nanstd(S0, 1))
    cols.update({f"{k}_M0": v for k, v in met(S0).items()})
    rng = np.random.default_rng([seed, zlib.crc32(f"{u['model']}|{u['name']}".encode())])
    for s in SEEDS:
        if f"{s}__S" not in z.files:
            continue
        SQ = z[f"{s}__S"].astype(np.float64)
        a, c, r2, resid = affine_fit(S0, SQ)
        cols[f"c_{s}"], cols[f"r2_{s}"], cols[f"rsd_{s}"] = c, r2, np.nanstd(resid, 1)
        cols.update({f"{k}_{s}": v for k, v in met(SQ).items()})
        acc = {k: np.zeros(len(cand)) for k in MET}
        for _ in range(n_perm):
            Sc = perm_scores(a, c, S0, resid, rng)
            Sc = np.where(np.isnan(c)[:, None], SQ, Sc)                    # hàng không khớp được: giữ nguyên QMVU
            for k, v in met(Sc).items():
                acc[k] += v
        cols.update({f"{k}_ctrl_{s}": acc[k] / n_perm for k in MET})
    return pd.DataFrame(cols)


def add_probe_means(df):
    """TB 3 seed: {k}_Q, {k}_ctrl_Q; d_{k} = thật − M0, dc_{k} = đối chứng − M0, dd_{k} = thật − đối chứng; c_Q, r2_Q;
    noise = độ lệch chuẩn phần dư / (|c| · độ lệch chuẩn điểm M0) (phần dư đo theo thang của M0)."""
    import pandas as pd
    seeds = [s for s in SEEDS if f"c_{s}" in df]
    new = {}
    for k in MET:
        new[f"{k}_Q"] = df[[f"{k}_{s}" for s in seeds]].mean(axis=1)
        new[f"{k}_ctrl_Q"] = df[[f"{k}_ctrl_{s}" for s in seeds]].mean(axis=1)
        new[f"d_{k}"] = new[f"{k}_Q"] - df[f"{k}_M0"]
        new[f"dc_{k}"] = new[f"{k}_ctrl_Q"] - df[f"{k}_M0"]
        new[f"dd_{k}"] = new[f"{k}_Q"] - new[f"{k}_ctrl_Q"]
    for s in seeds:
        new[f"noise_{s}"] = df[f"rsd_{s}"] / (df[f"c_{s}"].abs() * df["s0_sd"]).replace(0, np.nan)
    new["c_Q"] = df[[f"c_{s}" for s in seeds]].mean(axis=1)
    new["r2_Q"] = df[[f"r2_{s}" for s in seeds]].mean(axis=1)
    new["noise_Q"] = pd.DataFrame({s: new[f"noise_{s}"] for s in seeds}).mean(axis=1)
    return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


def fit_table(df):
    import pandas as pd
    rows = []
    for m in df["model"].unique():
        x = df[df["model"] == m]
        for s in [s for s in SEEDS if f"c_{s}" in x]:
            c = x[f"c_{s}"]
            rows.append({"model": qa.LABEL.get(m, m), "seed": s, "c trung vị": c.median(), "c P25": c.quantile(0.25),
                         "c P75": c.quantile(0.75), "% câu c ≤ 0": 100 * (c <= 0).mean(), "R² trung vị": x[f"r2_{s}"].median(),
                         "phần dư / độ trải M0 (trung vị)": x[f"noise_{s}"].median()})
    return pd.DataFrame(rows)


def control_table(df, n_boot=1000):
    """Δ thật, Δ đối chứng, thật − đối chứng (TB 3 seed, mọi câu), CI theo cụm; kèm số câu thắng/thua Hit@1."""
    import pandas as pd
    rows = []
    groups = [(qa.LABEL.get(m, m), df[df["model"] == m]) for m in df["model"].unique()] + [("gộp 3 model", df)]
    for name, x in groups:
        cl = x["cluster"].values
        for k in MET:
            r = {"model": name, "thước đo": k}
            for lab, col in (("Δ thật", f"d_{k}"), ("Δ đối chứng", f"dc_{k}"), ("thật − đối chứng", f"dd_{k}")):
                mu, lo, hi = qa.cluster_ci(x[col].values, cl, n_boot)
                r[lab], r[f"CI {lab}"] = 100 * mu, qa._ci(lo, hi)
            rows.append(r)
        h0 = x["hit1_M0"].values > 0.5
        seeds = [s for s in SEEDS if f"hit1_{s}" in x]
        W = np.mean([((x[f"hit1_{s}"].values > 0.5) & ~h0).sum() for s in seeds])
        L = np.mean([(~(x[f"hit1_{s}"].values > 0.5) & h0).sum() for s in seeds])
        Wc = np.mean([x.loc[~h0, f"hit1_ctrl_{s}"].sum() for s in seeds])
        Lc = np.mean([(1 - x.loc[h0, f"hit1_ctrl_{s}"]).sum() for s in seeds])
        rows.append({"model": name, "thước đo": "Hit@1 thắng / thua (số câu, TB seed)",
                     "Δ thật": f"{W:.0f} / {L:.0f}", "Δ đối chứng": f"{Wc:.0f} / {Lc:.0f}"})
    return pd.DataFrame(rows)


def by_quartile(df, feat, k="nd10", n_boot=500):
    """Δ thật và Δ đối chứng theo 4 nhóm của `feat` (chia trong từng model)."""
    import pandas as pd
    rows = []
    for m in df["model"].unique():
        x = df[df["model"] == m].copy()
        x["_q"] = pd.qcut(x[feat].rank(method="first"), 4, labels=["Q1 (thấp)", "Q2", "Q3", "Q4 (cao)"])
        for qn, g in x.groupby("_q", observed=True):
            r = {"model": qa.LABEL.get(m, m), "nhóm": f"{feat} {qn}", "n": len(g)}
            for lab, col in (("Δ thật", f"d_{k}"), ("Δ đối chứng", f"dc_{k}"), ("thật − đối chứng", f"dd_{k}")):
                mu, lo, hi = qa.cluster_ci(g[col].values, g["cluster"].values, n_boot)
                r[lab], r[f"CI {lab}"] = 100 * mu, qa._ci(lo, hi)
            rows.append(r)
    return pd.DataFrame(rows)


def gradient_test(df, feat="m0_s1", k="nd10", n_boot=1000):
    """Độ dốc theo `feat`: (Δ của nhóm Q1 − Δ của nhóm Q4), cho thật và cho đối chứng, CI theo cụm (bốc mẫu cụm chung)."""
    import pandas as pd
    rows = []
    for m in df["model"].unique():
        x = df[df["model"] == m]
        lo_q, hi_q = x[feat].quantile(0.25), x[feat].quantile(0.75)
        mid = ((x[feat] > lo_q) & (x[feat] < hi_q)).values                   # bỏ hai nhóm giữa: so Q1 với Q4
        r = {"model": qa.LABEL.get(m, m)}
        for lab, col in (("thật", f"d_{k}"), ("đối chứng", f"dc_{k}")):
            th, se, _, _, _ = qw.contrast_stats(np.where(mid, np.nan, x[col].values.astype(float)),
                                                (x[feat] <= lo_q).values, pd.factorize(x["cluster"])[0])
            r[f"Q1 − Q4 ({lab})"] = 100 * th
            r[f"CI ({lab})"] = qa._ci(th - 1.96 * se, th + 1.96 * se)
        r["đối chứng / thật"] = r["Q1 − Q4 (đối chứng)"] / r["Q1 − Q4 (thật)"] if abs(r["Q1 − Q4 (thật)"]) > 1e-9 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def a1_verdict(ct, gt):
    """Đọc A1 theo tiêu chí đặt trước. ct = control_table, gt = gradient_test."""
    out = []
    for name in ct["model"].unique():
        r = ct[(ct["model"] == name) & (ct["thước đo"] == "nd10")].iloc[0]
        lo, hi = (float(v) for v in re.findall(r"[-+]\d+\.\d+", r["CI thật − đối chứng"]))
        if lo <= 0 <= hi:
            v = "phần dư của QMVU KHÔNG mang thông tin về độ liên quan (như nhiễu cùng cỡ)"
        elif hi < 0:
            v = "phần dư của QMVU TỆ HƠN nhiễu (ngược với độ liên quan)"
        else:
            v = "phần dư có thông tin hữu ích, nhưng không bù được"
        out.append(f"{name}: thật − đối chứng (nDCG@10) {r['thật − đối chứng']:+.2f} {r['CI thật − đối chứng']} -> {v}")
    for _, r in gt.iterrows():
        lo, hi = (float(v) for v in re.findall(r"[-+]\d+\.\d+", r["CI (đối chứng)"]))
        gen = hi < 0
        out.append(f"{r['model']}: nhóm M0 kém chắc (Q1) − nhóm chắc (Q4): thật {r['Q1 − Q4 (thật)']:+.2f} {r['CI (thật)']}, "
                   f"đối chứng {r['Q1 − Q4 (đối chứng)']:+.2f} {r['CI (đối chứng)']} (đối chứng tái tạo "
                   f"{100 * r['đối chứng / thật']:.0f}% độ dốc) -> "
                   + ("nhiễu cùng cỡ CŨNG hại nặng hơn ở câu M0 kém chắc: luật này là hiệu ứng chung" if gen else
                      "đối chứng KHÔNG cho cùng độ dốc rõ: luật này không chỉ là hiệu ứng chung"))
    return out


# ===========================================================================
# A2. Mảnh từ sau khi bỏ phần nén
# ===========================================================================
def token_decomp_adj(df, work, lay, sel, rival_col, seed=REF):
    """df phải có cột row, text, cluster, c_<seed>. Mỗi câu một hàng (đơn vị: điểm cos × 100)."""
    import pandas as pd
    npre = lay.n_prefix() if lay else 0
    rows, cache = [], {}
    for (m, c), g in df[sel].groupby(["model", "corpus"], sort=False):
        z = cache.setdefault((m, c), np.load(qa.score_file(work, m, c)))
        qoff = np.concatenate([[0], np.cumsum(z["q_len"])])
        toks = lay.query_tokens(list(g["text"])) if lay else [None] * len(g)
        for (_, r), tk in zip(g.iterrows(), toks):
            a, b = int(qoff[r["row"]]), int(qoff[r["row"] + 1])
            mm, cc = b - a, float(r[f"c_{seed}"])
            if not np.isfinite(cc):
                continue
            t0, tq = z["M0__tmax"][a:b].astype(float), z[f"{seed}__tmax"][a:b].astype(float)
            d0, dq = t0[:, 0] - t0[:, rival_col], tq[:, 0] - tq[:, rival_col]
            e = dq - cc * d0
            cls = np.array([qw.token_class(tk[i], i, mm, npre) if tk is not None and len(tk) == mm else
                            ("đệm (aug)" if i >= mm - N_AUG else "từ nội dung") for i in range(mm)])
            row = {"model": m, "cluster": r["cluster"], "tổng thô (như nb16)": 100 * (dq - d0).mean(),
                   "tổng đã bỏ nén": 100 * e.mean(), "c": cc}
            for k in qw.TOK_CLASSES:
                msk = cls == k
                row[f"góp: {k}"] = 100 * e[msk].sum() / mm
                row[f"mỗi mảnh: {k}"] = 100 * e[msk].mean() if msk.any() else np.nan
                row[f"tỉ lệ mảnh: {k}"] = msk.mean()
            ct = np.isin(cls, CONTENT)
            row["mỗi mảnh: nội dung − còn lại"] = (100 * (e[ct].mean() - e[~ct].mean())) if ct.any() and (~ct).any() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def decomp_adj_table(dd, n_boot=1000):
    import pandas as pd
    rows = {}
    for k in qw.TOK_CLASSES:
        mu, lo, hi = qa.cluster_ci(dd[f"góp: {k}"].values, dd["cluster"].values, n_boot)
        mu2, lo2, hi2 = qa.cluster_ci(dd[f"mỗi mảnh: {k}"].values, dd["cluster"].values, n_boot)
        rows[k] = {"góp vào phần dư (×100)": mu, "CI góp": qa._ci(lo / 100, hi / 100), "mỗi mảnh (×100)": mu2,
                   "CI mỗi mảnh": qa._ci(lo2 / 100, hi2 / 100), "tỉ lệ mảnh": dd[f"tỉ lệ mảnh: {k}"].mean()}
    for k in ("tổng đã bỏ nén", "tổng thô (như nb16)", "mỗi mảnh: nội dung − còn lại"):
        mu, lo, hi = qa.cluster_ci(dd[k].values, dd["cluster"].values, n_boot)
        rows[k] = {"góp vào phần dư (×100)": mu, "CI góp": qa._ci(lo / 100, hi / 100)}
    return pd.DataFrame(rows).T


# ===========================================================================
# A3. LT2: khớp vào dải đầu / cuối trang
# ===========================================================================
def band_mask(box, kind, band=BAND):
    cy = (box[:, 1] + box[:, 3]) / 2
    return (kind > 0) & ((cy < band) | (cy > 1 - band))


def margin_table(df, units, work, lays, sizes, band=BAND):
    """Mỗi câu một hàng: hf_<ckpt>_<cột> = tỉ lệ token câu hỏi (bỏ tiền tố + đệm) khớp vào dải đầu/cuối trang;
    ni_<ckpt>_<cột> = tỉ lệ khớp vào token KHÔNG phải ảnh; cột 0 = trang đúng (gold_best), 1 = hạng 1 của M0n."""
    import pandas as pd
    rows, stat = [], dict(pages=0, ok=0)
    names = ["M0"] + list(SEEDS)
    for u in units:
        m, c = u["model"], u["name"]
        lay = lays.get(m)
        if lay is None:
            continue
        z = np.load(qa.score_file(work, m, c))
        qoff = np.concatenate([[0], np.cumsum(z["q_len"])])
        plen = qa._page_lens(u["pages"])
        pidx = {p: i for i, p in enumerate(u["pids"])}
        npre = lay.n_prefix()
        sub = df[(df["model"] == m) & (df["corpus"] == c)]
        for _, r in sub.iterrows():
            i = int(r["row"])
            a, b = int(qoff[i]), int(qoff[i + 1])
            mq = b - a
            lo, hi = min(npre, mq), max(min(npre, mq), mq - N_AUG)
            cont = np.arange(lo, hi) if hi > lo else np.arange(mq)
            out = {"model": m, "corpus": c, "qid": r["qid"]}
            for col, pid in ((0, r["gold_pid"]), (1, r["m0n_top1"])):
                if pid is None or pid not in sizes.get(c, {}) or pid not in pidx:
                    continue
                stat["pages"] += 1
                box, kind = lay.get(*sizes[c][pid])
                if len(kind) != int(plen[pidx[pid]]):
                    continue
                stat["ok"] += 1
                bm = band_mask(box, kind, band)
                out[f"chance_{col}"] = float(bm[kind > 0].mean())
                for n in names:
                    if f"{n}__targ" not in z.files:
                        continue
                    ag = z[f"{n}__targ"][a:b, col].astype(np.int64)[cont]
                    out[f"hf_{n}_{col}"] = float(bm[ag].mean())
                    out[f"ni_{n}_{col}"] = float((kind[ag] == 0).mean())
            rows.append(out)
    return pd.DataFrame(rows), stat


def lt2_tests(df, n_boot=1000):
    """df = bảng theo câu (per_query của nb15 + margin_table). Chỉ xét câu M0 SAI ở hạng 1 (trang hạng 1 của M0 = của M0n).
    (a) tiền đề: trang sai của M0 dựa vào dải đầu/cuối NHIỀU hơn trang đúng: hf_M0(sai) − hf_M0(đúng) > 0;
    (b) cơ chế: QMVU giảm khớp vào dải đầu/cuối trên trang sai: Δ(sai) < 0 và Δ(sai) − Δ(đúng) < 0;
    (c) hệ quả: câu có trang sai dựa vào dải đầu/cuối nhiều nhất (25% trên cùng của (a)) được QMVU giúp nhiều hơn: θ > 0."""
    import pandas as pd
    rows = []
    groups = [(qa.LABEL.get(m, m), df[df["model"] == m]) for m in df["model"].unique()]
    for name, x in groups:
        seeds = [s for s in SEEDS if f"hf_{s}_1" in x]
        w = x[(~x["hit_M0"].astype(bool)) & (x["top_M0"] == x["m0n_top1"]) & x["hf_M0_1"].notna() & x["hf_M0_0"].notna()].copy()
        if not len(w) or not seeds:
            continue
        cl = w["cluster"].values
        res = {"model": name, "n câu M0 sai": len(w)}
        for pre, lab in (("hf", "dải đầu/cuối"), ("ni", "token không phải ảnh")):
            prem = w[f"{pre}_M0_1"] - w[f"{pre}_M0_0"]
            dW = w[[f"{pre}_{s}_1" for s in seeds]].mean(axis=1) - w[f"{pre}_M0_1"]
            dG = w[[f"{pre}_{s}_0" for s in seeds]].mean(axis=1) - w[f"{pre}_M0_0"]
            for key, v in ((f"(a) {lab}: M0 trang sai − trang đúng", prem), (f"(b) {lab}: Δ QMVU trên trang sai", dW),
                           (f"(b) {lab}: Δ(sai) − Δ(đúng)", dW - dG)):
                mu, lo, hi = qa.cluster_ci(v.values, cl, n_boot)
                res[key] = f"{100 * mu:+.2f} {qa._ci(lo, hi)}"
                res[f"_{key}"] = (mu, lo, hi)
            if pre == "hf":
                g = (prem >= prem.quantile(0.75)).values
                codes = pd.factorize(w["cluster"])[0]
                for yk, ylab in (("d_nd", "ΔnDCG@10"), ("d_hit", "ΔHit@1")):
                    th, se, gm, n1, _ = qw.contrast_stats(w[yk].values.astype(float), g, codes)
                    res[f"(c) {ylab}: 25% dựa dải đầu/cuối nhất − còn lại"] = \
                        f"{100 * th:+.2f} {qa._ci(th - 1.96 * se, th + 1.96 * se)} (nhóm {100 * gm:+.2f}, n {n1})"
                    res[f"_(c) {ylab}"] = (th, th - 1.96 * se, th + 1.96 * se)
                res["tỉ lệ ngẫu nhiên (dải / ảnh)"] = f"{100 * w['chance_1'].mean():.1f}%"
                res["M0 trang sai: % khớp dải"] = f"{100 * w['hf_M0_1'].mean():.1f}%"
                res["M0 trang đúng: % khớp dải"] = f"{100 * w['hf_M0_0'].mean():.1f}%"
        rows.append(res)
    return pd.DataFrame(rows)


def lt2_verdict(t):
    """Theo tiêu chí đặt trước: LT2 ĐƯỢC ỦNG HỘ ở một model khi (a) > 0, (b) Δ(sai) < 0 VÀ Δ(sai) − Δ(đúng) < 0, (c) θ > 0
    (ΔnDCG@10), mọi CI không chứa 0. BỊ BÁC khi tiền đề (a) đúng nhưng (b) hoặc (c) có CI ở phía ngược. Còn lại: không kết luận.
    Kết luận chung cần ≥ 2/3 model."""
    out, votes = [], []
    for _, r in t.iterrows():
        a = r["_(a) dải đầu/cuối: M0 trang sai − trang đúng"]
        b1, b2 = r["_(b) dải đầu/cuối: Δ QMVU trên trang sai"], r["_(b) dải đầu/cuối: Δ(sai) − Δ(đúng)"]
        cc = r["_(c) ΔnDCG@10"]
        prem = a[1] > 0
        mech = b1[2] < 0 and b2[2] < 0
        cons = cc[1] > 0
        anti = prem and (b1[1] > 0 or b2[1] > 0 or cc[2] < 0)
        v = "ỦNG HỘ" if prem and mech and cons else ("BÁC" if anti else "KHÔNG KẾT LUẬN")
        votes.append(v)
        out.append(f"{r['model']}: tiền đề (a) {'đúng' if prem else 'KHÔNG đúng'}; cơ chế (b) {'có' if mech else 'không'}; "
                   f"hệ quả (c) {'có' if cons else 'không'} -> LT2 {v}")
    for v in ("ỦNG HỘ", "BÁC"):
        if votes.count(v) >= 2:
            out.append(f"KẾT LUẬN CHUNG (≥ 2/3 model): LT2 {v}")
            break
    else:
        out.append("KẾT LUẬN CHUNG: không đủ 2/3 model cùng một hướng -> không kết luận")
    return out


# ===========================================================================
# B. Đọc kết quả notebook 18
# ===========================================================================
def variant_frame(model, runs, eval_spec, work, ck="best"):
    """Bảng theo câu (thứ tự output notebook 11) với nd_<tên lần chạy> của checkpoint `ck` và nd_M0_new (initial.pt)."""
    import pandas as pd
    import qmv_update as qmvu
    parts = []
    for ev in eval_spec:
        ids = json.load(open(ev["queries"].replace(".safetensors", ".json"), encoding="utf-8"))["ids"]
        d = dict(model=model, corpus=ev["corpus"], qid=ids, lang=ev["langs"])
        for r in (qmvu.run_spec(x) for x in runs):
            f = os.path.join(work, "runs", r["name"], f"ndcg10_{ck}_{ev['corpus']}.npy")
            if os.path.isfile(f):
                d[f"nd_{r['name']}"] = np.load(f)
            f0 = os.path.join(work, "runs", r["name"], f"ndcg10_init_{ev['corpus']}.npy")
            if os.path.isfile(f0):
                d["nd_M0_new"] = np.load(f0)
        parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True)


def macro_delta(df, a, b, setting="table1", n_boot=2000, seed=0):
    """Δ = TB đều theo corpus của TB(a − b) (như Bảng 1/9/10), CI bốc mẫu theo CỤM trong từng corpus, số corpus thắng."""
    spec = bl.SETTINGS[setting]
    x = df[df["corpus"].isin(spec["corpora"]) & df["lang"].isin(spec["langs"])]
    parts = [((g[a] - g[b]).values.astype(float), g["cluster"].values) for _, g in x.groupby("corpus", sort=False)]
    if not parts or any(np.isnan(d).all() for d, _ in parts):
        return np.nan, np.nan, np.nan, "–"
    rng = np.random.default_rng(seed)
    tot = np.zeros(n_boot)
    for d, cl in parts:
        s_, n_ = qa._cl_sums(d, cl)
        for k in range(0, n_boot, 250):
            idx = rng.integers(0, len(s_), size=(min(250, n_boot - k), len(s_)))
            tot[k:k + len(idx)] += s_[idx].sum(1) / n_[idx].sum(1)
    tot /= len(parts)
    ds = [float(np.nanmean(d)) for d, _ in parts]
    return float(np.mean(ds)), float(np.quantile(tot, 0.025)), float(np.quantile(tot, 0.975)), f"{sum(v > 1e-8 for v in ds)}/{len(ds)}"


def compare_table(df, comps, n_boot=2000):
    import pandas as pd
    rows = []
    for st in bl.SETTINGS:
        for lab, a, b in comps:
            if a not in df or b not in df:
                continue
            mu, lo, hi, w = macro_delta(df, a, b, st, n_boot)
            rows.append({"bảng": st, "so sánh": lab, "Δ (điểm)": 100 * mu, "CI95 theo cụm": qa._ci(lo, hi), "corpus thắng": w,
                         "_lo": 100 * lo, "_hi": 100 * hi})
    return pd.DataFrame(rows)


REF_NB16 = {"colqwen2.5": dict(qshift=0.544, tdev=0.204, spec=0.116, erank=126.0),     # số đo nb16, QMVU_s0 (τ = 0,02)
            "colpali": dict(qshift=0.426, tdev=0.212, spec=0.136, erank=125.9),
            "colsmol": dict(qshift=0.207, tdev=0.248, spec=0.226, erank=126.0)}
VARIANTS = ("QMVU_tau07_s0", "QT_tau02_s0", "QT_tau07_s0", "TA_tau07_s0")
VARIANT_KIND = {"QMVU_tau07_s0": "QMVU", "QT_tau02_s0": "QT", "QT_tau07_s0": "QT", "TA_tau07_s0": "TA"}   # last.pt không lưu kind
OLD = ("M0", "QMVU_s0", "QMVU_s1", "QMVU_s2", "TA_s0")
M19 = ["hit1", "mrr", "nd10", "rec5", "rec10", "rec20", "rec100", "all10", "all20", "rprec", "ap"]


def ref_ck(model):
    """Checkpoint của biến thể mới dùng để so với bản cũ: ColQwen cũ là last.pt (VERSION 1), ColPali/ColSmol là best.pt."""
    return "last" if model == "colqwen2.5" else "best"


def nb18_comps(ck, col=lambda n: f"nd10_{n}"):
    """Các phép so ĐẶT TRƯỚC của notebook 18 (cùng nhãn), theo tên cột."""
    v = lambda n: col(f"{n}@{ck}")
    o = lambda n: col(n)
    return [("QMVU τ0,07 − M0", v("QMVU_tau07_s0"), o("M0")), ("QT τ0,02 − M0", v("QT_tau02_s0"), o("M0")),
            ("QT τ0,07 − M0", v("QT_tau07_s0"), o("M0")), ("TA τ0,07 − M0", v("TA_tau07_s0"), o("M0")),
            ("[cũ] QMVU_s0 τ0,02 − M0", o("QMVU_s0"), o("M0")), ("[cũ] QMVU TB 3 seed τ0,02 − M0", o("QMVU_TB3"), o("M0")),
            ("[cũ] TA τ0,02 − M0", o("TA_s0"), o("M0")),
            ("QMVU: τ0,07 − τ0,02 (seed 0)", v("QMVU_tau07_s0"), o("QMVU_s0")),
            ("QT τ0,02 − TA τ0,02", v("QT_tau02_s0"), o("TA_s0")), ("QT τ0,07 − TA τ0,07", v("QT_tau07_s0"), v("TA_tau07_s0")),
            ("QT: τ0,07 − τ0,02", v("QT_tau07_s0"), v("QT_tau02_s0")), ("TA: τ0,07 − τ0,02", v("TA_tau07_s0"), o("TA_s0")),
            ("thêm q′ ở τ0,07: QMVU − QT", v("QMVU_tau07_s0"), v("QT_tau07_s0"))]


def find_nb18(model, roots=("/kaggle/input",)):
    """{tên biến thể: thư mục qmvu_runs/<model>/runs/<tên> trong output notebook 18 đã gắn} (chỉ biến thể có best.pt)."""
    out, notes = {}, []
    for n in VARIANTS:
        hits = bl.find_paths(os.path.join("qmvu_runs", model, "runs", n, "best.pt"), roots, max_depth=4, kind="file")
        if len(hits) > 1:
            notes.append(f"{model}/{n}: thấy {len(hits)} bản, dùng {hits[0]} (chỉ nên gắn MỘT output notebook 18 mỗi model)")
        if hits:
            out[n] = os.path.dirname(hits[0])
    return out, notes


def _find_file(name, dirs):
    for d in dirs:
        f = os.path.join(d, name)
        if os.path.isfile(f):
            return f
    return None


def missing_scores(model, units, vdirs, extra_root=None):
    """[(biến thể, checkpoint)] thiếu file điểm ở ít nhất một corpus (cần chấm lại bằng checkpoint)."""
    out = []
    for n, d in vdirs.items():
        dirs = [d] + ([os.path.join(extra_root, n)] if extra_root else [])
        for ck in ("best", "last"):
            if not os.path.isfile(os.path.join(d, f"{ck}.pt")):
                continue
            if any(_find_file(f"scores_{ck}_{u['name']}.npy", dirs) is None for u in units if u["model"] == model):
                out.append((n, ck))
    return out


def eval19_unit(u, META, work15, vdirs, extra_root=None, n_perm=N_PERM, seed=0):
    """Một (model, corpus): mọi thước đo cho M0 + bản cũ (file điểm notebook 15) và cho 4 biến thể × {best, last} (file điểm
    notebook 18, hoặc file chấm lại ở extra_root/<tên>); với mỗi biến thể thêm c, R², đối chứng xáo phần dư và chẩn đoán.
    Trả về (DataFrame, kiểm tra) với kiểm tra = dict(nd_vs_nb18 = lệch nDCG@10 lớn nhất so với file ndcg10 của nb18,
    m0_vs_nb15 = lệch điểm M0 của nb18 so với nb15)."""
    import pandas as pd
    z = np.load(qa.score_file(work15, u["model"], u["name"]))
    cand = np.load(u["inputs"])["cand"]
    relmat, n_rel, idcg = unit_rel(u, META)

    def met(S):
        return qw.metrics_from_order(qw.order_from_scores(S, cand), None, n_rel, idcg, relmat)

    cols = dict(model=u["model"], corpus=u["name"], qid=list(u["qids"]), row=np.arange(len(cand)))
    S0 = z["M0__S"].astype(np.float64)
    for n in OLD:
        if f"{n}__S" in z.files:
            cols.update({f"{k}_{n}": v for k, v in met(z[f"{n}__S"]).items()})
            if n != "M0":
                _, c_, r2_, _ = affine_fit(S0, z[f"{n}__S"])
                cols[f"c_{n}"], cols[f"r2_{n}"] = c_, r2_
    chk = dict(nd_vs_nb18=0.0, m0_vs_nb15=np.nan)
    rng = np.random.default_rng([seed, zlib.crc32(f"{u['model']}|{u['name']}".encode())])
    for n, d in vdirs.items():
        dirs = [d] + ([os.path.join(extra_root, n)] if extra_root else [])
        fi = _find_file(f"scores_init_{u['name']}.npy", dirs)
        if fi is not None:
            chk["m0_vs_nb15"] = float(np.nanmax(np.abs(np.load(fi) - S0)))
        for ck in ("best", "last"):
            f = _find_file(f"scores_{ck}_{u['name']}.npy", dirs)
            if f is None:
                continue
            S, key = np.load(f).astype(np.float64), f"{n}@{ck}"
            m = met(S)
            cols.update({f"{k}_{key}": v for k, v in m.items()})
            fn = _find_file(f"ndcg10_{ck}_{u['name']}.npy", dirs)
            if fn is not None:
                chk["nd_vs_nb18"] = max(chk["nd_vs_nb18"], float(np.nanmax(np.abs(np.load(fn) - m["nd10"]))))
            a, c, r2, resid = affine_fit(S0, S)
            cols[f"c_{key}"], cols[f"r2_{key}"] = c, r2
            acc = {k: np.zeros(len(cand)) for k in MET}
            for _ in range(n_perm):
                Sc = np.where(np.isnan(c)[:, None], S, perm_scores(a, c, S0, resid, rng))
                mc = met(Sc)
                for k in MET:
                    acc[k] += mc[k]
            cols.update({f"{k}_ctrl_{key}": acc[k] / n_perm for k in MET})
            fd = _find_file(f"diag_{ck}_{u['name']}.npz", dirs)
            if fd is not None:
                dg = np.load(fd)
                cols.update({f"{k}_{key}": dg[k] for k in ("qshift", "tdev", "spec", "erank") if k in dg.files})
    return pd.DataFrame(cols), chk


def delta_metrics(df, comps, metrics=M19, n_boot=1000):
    """Δ = TB mọi câu của (A − B) cho nhiều thước đo (KHÔNG phải TB đều theo corpus như Bảng 1), CI theo cụm.
    comps: [(nhãn, hậu tố cột A, hậu tố cột B)], ví dụ ('QT τ0,07 − M0', 'QT_tau07_s0@last', 'M0')."""
    import pandas as pd
    rows = []
    for lab, a, b in comps:
        r = {"so sánh": lab}
        for k in metrics:
            ca, cb = f"{k}_{a}", f"{k}_{b}"
            if ca in df and cb in df:
                mu, lo, hi = qa.cluster_ci((df[ca] - df[cb]).values.astype(float), df["cluster"].values, n_boot)
                r[k] = f"{100 * mu:+.2f} {qa._ci(lo, hi)}"
        rows.append(r)
    return pd.DataFrame(rows).set_index("so sánh")


def lang_delta(df, comps, k="nd10", n_boot=1000):
    """Δ theo từng ngôn ngữ câu hỏi (mọi corpus), CI theo cụm. Chỉ để mô tả."""
    import pandas as pd
    rows = {}
    for lab, a, b in comps:
        ca, cb = f"{k}_{a}", f"{k}_{b}"
        if ca not in df or cb not in df:
            continue
        r = {}
        for lg in bl.LANGS:
            x = df[df["lang"] == lg]
            mu, lo, hi = qa.cluster_ci((x[ca] - x[cb]).values.astype(float), x["cluster"].values, n_boot)
            r[lg] = f"{100 * mu:+.2f} {qa._ci(lo, hi)}"
        rows[lab] = r
    return pd.DataFrame(rows).T


def wl_table(df, comps, n_boot=1000):
    """Thắng / thua Hit@1 so với B (như notebook 15), CI theo cụm."""
    import pandas as pd
    rows = []
    for lab, a, b in comps:
        ca, cb = f"hit1_{a}", f"hit1_{b}"
        if ca in df and cb in df:
            r = qa.contingency((df[cb] > 0.5).values, (df[ca] > 0.5).values, df["cluster"].values, n_boot)
            rows.append({"so sánh": lab, **{k: r[k] for k in ("Δ", "CI95", "New_Wins", "New_Loses", "W−L", "p (đổi dấu theo cụm)")}})
    return pd.DataFrame(rows)


def control19(df, keys, n_boot=1000):
    """Mỗi biến thể: độ nén c, R², Δ thật / Δ đối chứng 'xáo phần dư' / thật − đối chứng (nDCG@10, TB mọi câu), CI theo cụm."""
    import pandas as pd
    rows = []
    for key in keys:
        if f"nd10_{key}" not in df:
            continue
        cl = df["cluster"].values
        r = {"biến thể": key, "c trung vị": df[f"c_{key}"].median(), "R² trung vị": df[f"r2_{key}"].median()}
        for lab, v in (("Δ thật", df[f"nd10_{key}"] - df["nd10_M0"]), ("Δ đối chứng", df[f"nd10_ctrl_{key}"] - df["nd10_M0"]),
                       ("thật − đối chứng", df[f"nd10_{key}"] - df[f"nd10_ctrl_{key}"])):
            mu, lo, hi = qa.cluster_ci(v.values.astype(float), cl, n_boot)
            r[lab], r[f"CI {lab}"] = 100 * mu, qa._ci(lo, hi)
        r["đọc (tiêu chí A1)"] = ("như nhiễu" if lo <= 0 <= hi else "tệ hơn nhiễu" if hi < 0 else "có thông tin hữu ích")
        rows.append(r)
    return pd.DataFrame(rows)


def verdict_category(text):
    """Nhãn ngắn của một dòng kết luận (để gộp qua các model)."""
    for pat, cat in (("ỦNG HỘ H_τ", "ủng hộ"), ("BÁC H_τ", "bác"), ("đường vòng q′ biến mất nhưng", "P1 không P2"),
                     ("-> ĐẠT", "đạt"), ("HẠI", "hại"), ("không khác M0", "không khác M0"),
                     ("hơn M0 nhưng KHÔNG hơn", "hơn M0, không hơn TA"), ("dưới ngưỡng", "hơn M0, dưới ngưỡng")):
        if pat in text:
            return cat
    return "?"


def pooled_verdict(per_model, n_all=3):
    """per_model = {model: {giả thuyết: nhãn}}. Kết luận chung (tiêu chí đặt trước): cần ≥ 2/3 model CÙNG một nhãn."""
    hyps = sorted({h for v in per_model.values() for h in v})
    out = []
    for h in hyps:
        cats = {m: v[h] for m, v in per_model.items() if h in v}
        counts = {c: list(cats.values()).count(c) for c in set(cats.values())}
        best = max(counts, key=counts.get) if counts else None
        if len(cats) < 2:
            out.append(f"{h}: mới có {len(cats)}/{n_all} model ({cats}) -> CHƯA ĐỦ để kết luận chung (cần ≥ 2/3 model)")
        elif counts[best] >= 2:
            out.append(f"{h}: {counts[best]}/{len(cats)} model đã chạy cùng nhãn '{best}' ({cats}) -> KẾT LUẬN CHUNG: {best}")
        else:
            out.append(f"{h}: các model không cùng nhãn ({cats}) -> không kết luận chung")
    return out


# ===========================================================================
# Notebook 20: tìm luật trên TOÀN BỘ bộ test (khám phá, KHÔNG kiểm chứng) — QMVU cũ (τ = 0,02)
# ===========================================================================
PROFILE = [("m0_gap12", "khoảng cách hạng 1–2 của M0 (nhỏ = khó tách, LT1)"),
           ("m0_s1", "điểm hạng 1 của M0"),
           ("m0_sibling_err", "M0 sai vì trang anh em cùng tài liệu (LT1)"),
           ("inbox_M0", "M0: tỉ lệ token khớp vào vùng bằng chứng (LT2)"),
           ("nonimg_M0", "M0: tỉ lệ token khớp vào token không phải ảnh (LT2)"),
           ("box_area", "diện tích vùng bằng chứng"), ("n_rel", "số trang đúng"), ("n_tok", "số token câu hỏi"),
           ("has_digit", "câu có chữ số"), ("is_en", "câu tiếng Anh")]


def _group_stats(y, m, codes, G_all):
    """TB của y trong nhóm m và SE theo cụm (ước lượng tỉ số)."""
    ok = m & ~np.isnan(y)
    if ok.sum() < 2:
        return np.nan, np.nan, 0, 0
    s = np.bincount(codes[ok], y[ok], minlength=G_all)
    n = np.bincount(codes[ok], minlength=G_all).astype(float)
    keep = n > 0
    s, n = s[keep], n[keep]
    N, G = n.sum(), len(n)
    mu = s.sum() / N
    se = math.sqrt(((s - mu * n) ** 2).sum() * G / max(1, G - 1)) / N if G > 1 else np.nan
    return mu, se, int(N), G


X_NUM = ["x_ans_len", "x_ans_n", "x_pno", "x_relpos", "x_docpages", "x_md_pipe", "x_md_digit", "x_md_img", "x_md_head",
         "x_overlap", "x_box_cy", "x_qwords"]
X_BOOL = ["x_ans_digit", "x_first_page", "x_box_edge", "x_multi_grade"]
X_CAT = ["x_gen", "x_pipe", "x_src", "x_qtg"]
X_DESC = {"x_gen": "query_generator", "x_pipe": "query_generation_pipeline", "x_src": "source_type",
          "x_qtg": "query_type_for_generation", "x_ans_len": "độ dài đáp án (ký tự)", "x_ans_n": "số đáp án (raw_answers)",
          "x_ans_digit": "đáp án có chữ số", "x_pno": "số thứ tự trang đúng trong tài liệu", "x_relpos": "vị trí tương đối (0 = đầu)",
          "x_first_page": "trang đúng là trang đầu", "x_docpages": "số trang của tài liệu", "x_md_pipe": "mật độ ký tự bảng '|' (/1000)",
          "x_md_digit": "tỉ lệ chữ số trong trang", "x_md_img": "số ảnh trong markdown", "x_md_head": "số tiêu đề '#'",
          "x_overlap": "tỉ lệ từ của câu hỏi có trong trang đúng", "x_box_cy": "tâm dọc vùng bằng chứng (0 = đỉnh)",
          "x_box_edge": "vùng bằng chứng sát đầu/cuối trang (10%)", "x_qwords": "số từ của câu hỏi",
          "x_multi_grade": "các trang đúng có mức liên quan khác nhau"}
_W = re.compile(r"\w{3,}")


def _str(v):
    if v is None:
        return "?"
    if isinstance(v, (list, tuple, np.ndarray)):
        return ",".join(sorted(str(x) for x in v)) or "?"
    return str(v)


def load_extra_meta(root):
    """Metadata ViDoRe v3 mà notebook 15 chưa dùng: 4 cột sinh câu hỏi, đáp án, và đặc trưng trang (vị trí, markdown, từ)."""
    import pyarrow.parquet as pq
    from collections import Counter
    sch = {s: pq.ParquetFile(bl._parquets(root, s)[0]).schema_arrow.names for s in ("queries", "corpus")}
    qc = [c for c in ("query_id", "query_generator", "query_generation_pipeline", "source_type", "query_type_for_generation",
                      "answer", "raw_answers") if c in sch["queries"]]
    Q = {}
    for f in bl._parquets(root, "queries"):
        for r in pq.read_table(f, columns=qc).to_pylist():
            ans = str(r.get("answer") or "")
            Q[str(int(r["query_id"]))] = dict(x_gen=_str(r.get("query_generator")), x_pipe=_str(r.get("query_generation_pipeline")),
                                              x_src=_str(r.get("source_type")), x_qtg=_str(r.get("query_type_for_generation")),
                                              x_ans_len=len(ans), x_ans_digit=any(ch.isdigit() for ch in ans),
                                              x_ans_n=len(qa.as_list(r.get("raw_answers"))))
    P, docs = {}, Counter()
    pc = [c for c in ("corpus_id", "doc_id", "page_number_in_doc", "markdown") if c in sch["corpus"]]
    for f in bl._parquets(root, "corpus"):
        for r in pq.read_table(f, columns=pc).to_pylist():
            md = r.get("markdown") or ""
            L = max(1, len(md))
            doc = str(r.get("doc_id"))
            docs[doc] += 1
            P[str(int(r["corpus_id"]))] = dict(doc=doc, pno=r.get("page_number_in_doc"), md_pipe=1000 * md.count("|") / L,
                                               md_digit=sum(ch.isdigit() for ch in md) / L,
                                               md_img=md.count("![") + md.lower().count("<img"),
                                               md_head=sum(1 for ln in md.splitlines() if ln.lstrip().startswith("#")),
                                               words=frozenset(w.lower() for w in _W.findall(md)))
    return dict(Q=Q, P=P, doc_pages=dict(docs), schema=sch)


def extra_features(df, EXTRA, META, sizes=None):
    """Đặc trưng x_* cho mỗi (corpus, câu hỏi), tính trên MỌI trang đúng (không dùng thứ hạng của M0). Trả về DataFrame để ghép."""
    import pandas as pd
    rows = []
    for (c, q), g in df.groupby(["corpus", "qid"], sort=False):
        ex, meta = EXTRA[c], META[c]
        r = dict(corpus=c, qid=q, **ex["Q"].get(q, {}))
        rel = meta["rel"].get(q, {})
        pg = [ex["P"][p] for p in rel if p in ex["P"]]
        if pg:
            pn = [float(p["pno"]) for p in pg if p["pno"] is not None]
            dp = [ex["doc_pages"].get(p["doc"], 1) for p in pg]
            r.update(x_pno=float(np.mean(pn)) if pn else np.nan,
                     x_relpos=float(np.mean([float(p["pno"]) / max(1, d - 1) for p, d in zip(pg, dp) if p["pno"] is not None])) if pn else np.nan,
                     x_first_page=any(v == 0 for v in pn), x_docpages=float(np.mean(dp)),
                     x_md_pipe=float(np.mean([p["md_pipe"] for p in pg])), x_md_digit=float(np.mean([p["md_digit"] for p in pg])),
                     x_md_img=float(np.mean([p["md_img"] for p in pg])), x_md_head=float(np.mean([p["md_head"] for p in pg])),
                     x_multi_grade=len(set(rel.values())) > 1)
            qw_ = {w.lower() for w in _W.findall(str(g["text"].iloc[0]))} - qw.STOP
            r["x_qwords"] = len(qw_)
            r["x_overlap"] = max(len(qw_ & p["words"]) / len(qw_) for p in pg) if qw_ else np.nan
        cy, edge = [], False
        for p, bb in meta["boxes"].get(q, {}).items():
            if sizes and p in sizes.get(c, {}):
                h = sizes[c][p][1]
                for b in bb:
                    y = (b[1] + b[3]) / 2 / max(1, h)
                    cy.append(y)
                    edge |= y < BAND or y > 1 - BAND
        r["x_box_cy"] = float(np.mean(cy)) if cy else np.nan
        r["x_box_edge"] = edge if cy else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def feature_conditions(df, num, boolf, cat, multi, min_share=0.0):
    """Như qa.conditions nhưng cho danh sách đặc trưng tuỳ chọn; ngưỡng phân vị tính trên TOÀN BỘ df, riêng từng model."""
    conds = []
    for f in [f for f in num if f in df and df[f].notna().mean() > 0.5]:
        x = df[f].astype(float).values
        for q in (0.25, 0.5, 0.75):
            thr = np.full(len(df), np.nan)
            for m in df["model"].unique():
                mm = (df["model"] == m).values
                if np.isfinite(x[mm]).sum() >= 20:
                    thr[mm] = np.nanquantile(x[mm], q)
            ok = np.isfinite(x) & np.isfinite(thr)
            conds.append((dict(feat=f, op="<=", q=q), ok & (x <= thr)))
            conds.append((dict(feat=f, op=">", q=q), ok & (x > thr)))
    for f in [f for f in boolf if f in df]:
        v = df[f].astype(object)
        t, fa = (v == True).values, (v == False).values  # noqa: E712
        conds += [(dict(feat=f, op="==", val=True), t), (dict(feat=f, op="==", val=False), fa)]
    for f in [f for f in cat if f in df and df[f].nunique() > 1]:
        for val in df[f].dropna().unique():
            conds.append((dict(feat=f, op="==", val=val), (df[f] == val).values))
        if f == "lang":
            conds.append((dict(feat=f, op="!=", val="english"), (df[f] != "english").values))
    for f in [f for f in multi if f in df]:
        for val in sorted({v for xs in df[f] for v in xs}):
            has = df[f].apply(lambda xs, v=val: v in xs).values
            conds += [(dict(feat=f, op="has", val=val), has), (dict(feat=f, op="not has", val=val), ~has)]
    return [(c, m) for c, m in conds if m.mean() >= min_share]


ALL_NUM = [qa.strip_star(f) for f in qa.RULE_NUM] + X_NUM
ALL_BOOL = [qa.strip_star(f) for f in qa.RULE_BOOL] + X_BOOL
ALL_CAT = list(qa.RULE_CAT) + X_CAT
ALL_MULTI = list(qa.RULE_MULTI)


def winner_stats(df, num=ALL_NUM, boolf=ALL_BOOL, cat=ALL_CAT, multi=ALL_MULTI):
    """Đặc trưng ở các câu QMVU thắng / thua. Mỗi giá trị (số: theo 4 nhóm phân vị trong từng model):
    'sửa được %' = W3 / câu M0 sai, 'làm hỏng %' = L3 / câu M0 đúng (so với mức chung), ΔnDCG, ΔHit@1, và tỉ trọng trong W3
    so với tỉ trọng trong mọi câu. So W3 với 'câu M0 sai' (không với mọi câu) để khỏi lẫn độ khó."""
    import pandas as pd
    w, l, h0 = df["win3"].astype(bool).values, df["loss3"].astype(bool).values, df["hit_M0"].astype(bool).values
    fix0, brk0 = w.sum() / max(1, (~h0).sum()), l.sum() / max(1, h0.sum())
    rows = []
    for c, m in feature_conditions(df, num, boolf, cat, multi):
        if c["op"] in ("<=", ">"):
            continue
        rows.append(_ws_row(f"{c['feat']} {c['op']} {c['val']}", c["feat"], m, df, w, l, h0, fix0, brk0))
    for f in [f for f in num if f in df and df[f].notna().mean() > 0.5]:
        q = pd.Series(np.nan, index=df.index)
        for mo in df["model"].unique():
            mm = df["model"] == mo
            q[mm] = pd.qcut(df.loc[mm, f].astype(float).rank(method="first"), 4, labels=False)
        for k in range(4):
            rows.append(_ws_row(f"{f} Q{k + 1}{' (thấp)' if k == 0 else ' (cao)' if k == 3 else ''}", f, (q == k).values,
                                df, w, l, h0, fix0, brk0))
    t = pd.DataFrame(rows)
    t["mô tả"] = t["đặc trưng"].map(lambda f: X_DESC.get(f, ""))
    return t.sort_values("ΔnDCG (điểm)", ascending=False).reset_index(drop=True)


def _ws_row(lab, feat, m, df, w, l, h0, fix0, brk0):
    n0, n1 = int((m & ~h0).sum()), int((m & h0).sum())
    fix = (m & w).sum() / max(1, n0)
    brk = (m & l).sum() / max(1, n1)
    return {"nhóm": lab, "đặc trưng": feat, "n": int(m.sum()), "% trong mọi câu": 100 * m.mean(),
            "% trong W3": 100 * (m & w).sum() / max(1, w.sum()), "sửa được %": 100 * fix, "sửa / mức chung": fix / max(1e-9, fix0),
            "làm hỏng %": 100 * brk, "hỏng / mức chung": brk / max(1e-9, brk0),
            "ΔnDCG (điểm)": 100 * np.nanmean(df.loc[m, "d_nd"].values.astype(float)) if m.any() else np.nan,
            "ΔHit@1 (điểm)": 100 * np.nanmean(df.loc[m, "d_hit"].values.astype(float)) if m.any() else np.nan}


def stable_rules(df_all, pooled_top, models, y="d_nd"):
    """'Bộ luật khả năng cao': luật gộp 3 model có cận dưới CI > 0, dương ở CẢ 3 seed, và Δ > 0 ở ≥ 2 model riêng lẻ."""
    import pandas as pd
    out = []
    for r in pooled_top:
        if not (r["mu"] - 1.96 * r["se"] > 0):
            continue
        m = r["mask"]
        seeds = [np.nanmean(df_all.loc[m, f"nd_{s}"].values - df_all.loc[m, "nd_M0"].values) for s in SEEDS if f"nd_{s}" in df_all]
        per = {mo: np.nanmean(df_all.loc[m & (df_all["model"] == mo).values, y].values.astype(float)) for mo in models}
        if sum(v > 0 for v in seeds) == len(seeds) and sum(v > 0 for v in per.values() if v == v) >= 2:
            out.append({"luật": r["rule"], "n": r["n"], "số cụm": r["cl"], f"Δ {y} gộp": 100 * r["mu"],
                        "CI95": qa._ci(r["mu"] - 1.96 * r["se"], r["mu"] + 1.96 * r["se"]),
                        **{f"{qa.LABEL.get(mo, mo)}": 100 * v for mo, v in per.items()}})
    return pd.DataFrame(out)


def explore_rules(df, y="d_nd", min_n=200, min_cl=30, top=15, seeds=SEEDS, extra=("d_hit", "d_nd", "d_rec10"), conds=None):
    """Mọi luật 1–2 điều kiện trên TOÀN BỘ df (ngưỡng phân vị theo từng model). Giữ nhóm có TB(y) > 0 (QMVU hơn M0), xếp theo
    cận dưới CI95 = TB − 1,96·SE (SE theo cụm câu hỏi). Trả về (bảng top, số luật đã thử, số luật có TB > 0, số luật có cận dưới > 0).
    conds: danh sách (điều kiện, mask) tự chọn (mặc định: đặc trưng của notebook 15)."""
    import pandas as pd
    allm = np.ones(len(df), bool)
    conds = [(c, m) for c, m in (qa.conditions(df, allm) if conds is None else conds) if min_n <= m.sum() <= len(df) - min_n]
    codes = pd.factorize(df["cluster"])[0]
    G_all = codes.max() + 1
    yv = df[y].values.astype(float)
    cand, seen = [], set()

    def add(cs, m):
        if m.sum() < min_n:
            return
        mu, se, n, G = _group_stats(yv, m, codes, G_all)
        if G < min_cl or not np.isfinite(mu):
            return
        sig = (n, round(mu, 12))
        if sig in seen:
            return
        seen.add(sig)
        cand.append(dict(rule=" & ".join(sorted(qa.cond_text(c) for c in cs)), conds=cs, mask=m, n=n, cl=G, mu=mu, se=se))

    for i, (c, m) in enumerate(conds):
        add([c], m)
        for c2, m2 in conds[i + 1:]:
            if c["feat"] != c2["feat"]:
                add([c, c2], m & m2)
    n_tried = len(cand)
    pos = [r for r in cand if r["mu"] > 0]
    lbpos = [r for r in pos if r["mu"] - 1.96 * r["se"] > 0]
    pos.sort(key=lambda r: -(r["mu"] - 1.96 * (r["se"] if np.isfinite(r["se"]) else 1e9)))
    rows = []
    for r in pos[:top]:
        m = r["mask"]
        row = {"luật": r["rule"], "n câu": r["n"], "số cụm": r["cl"], f"Δ {y} (điểm)": 100 * r["mu"],
               "CI95 (theo cụm)": qa._ci(r["mu"] - 1.96 * r["se"], r["mu"] + 1.96 * r["se"])}
        sd = [np.nanmean(df.loc[m, f"nd_{s}"].values - df.loc[m, "nd_M0"].values) for s in seeds if f"nd_{s}" in df]
        row["seed dương (nDCG)"] = f"{sum(v > 0 for v in sd)}/{len(sd)}"
        for e in extra:
            if e in df and e != y:
                row[f"Δ {e}"] = 100 * np.nanmean(df.loc[m, e].values.astype(float))
        if "win3" in df and "loss3" in df:
            row["W3 / L3"] = f"{int(df.loc[m, 'win3'].sum())} / {int(df.loc[m, 'loss3'].sum())}"
        rows.append(row)
    return pd.DataFrame(rows), n_tried, len(pos), len(lbpos), pos[:top]


def random_null(df, y="d_nd", sizes=(300, 1000, 3000), n_rand=300, seed=0):
    """Mức 'trúng do may rủi': lấy ngẫu nhiên các nhóm CỤM (không theo đặc trưng nào) có cỡ tương tự; tỉ lệ nhóm có TB > 0 và
    có cận dưới CI > 0. Nhân với số luật đã thử để ra số luật 'thắng' dự kiến chỉ do ngẫu nhiên (xấp xỉ, luật trùng nhau nhiều)."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    codes = pd.factorize(df["cluster"])[0]
    G_all = codes.max() + 1
    yv = df[y].values.astype(float)
    size_per_cl = np.bincount(codes, minlength=G_all)
    out = []
    for sz in sizes:
        k = max(2, int(round(sz / max(1.0, size_per_cl.mean()))))
        pos = lb = 0
        for _ in range(n_rand):
            pick = np.zeros(G_all, bool)
            pick[rng.choice(G_all, size=min(k, G_all), replace=False)] = True
            mu, se, _, _ = _group_stats(yv, pick[codes], codes, G_all)
            pos += mu > 0
            lb += (mu - 1.96 * se) > 0
        out.append({"cỡ nhóm (câu)": sz, "% nhóm ngẫu nhiên có TB > 0": 100 * pos / n_rand,
                    "% có cận dưới CI > 0": 100 * lb / n_rand})
    return pd.DataFrame(out)


def rule_profile(df, rules, feats=PROFILE):
    """Hồ sơ của nhóm theo từng luật so với toàn bộ (để liên hệ với LT1 / LT2 — MÔ TẢ, không phải bằng chứng nhân quả)."""
    import pandas as pd
    rows = {}
    base = {f: float(np.nanmean(df[f].astype(float))) for f, _ in feats if f in df}
    rows["(toàn bộ)"] = base
    for r in rules:
        rows[r["rule"][:70]] = {f: float(np.nanmean(df.loc[r["mask"], f].astype(float))) for f, _ in feats if f in df}
    t = pd.DataFrame(rows).T
    t.columns = [dict(feats).get(c, c) for c in t.columns]
    return t


def _cons_eval(mask, models, mi, win, los, w3, l3, yv, hv, cl, min_n, min_cl):
    """Một nhóm: số câu thắng / thua (theo dấu Δ) ở TỪNG model. Trả về None nếu có model không thắng > thua (hoặc nhóm quá nhỏ)."""
    per = {}
    for m in models:
        mm = mask & mi[m]
        n = int(mm.sum())
        if n < min_n:
            return None
        W, L = int((mm & win).sum()), int((mm & los).sum())
        if W <= L:
            return None
        per[m] = dict(n=n, W=W, L=L, W3=int((mm & w3).sum()), L3=int((mm & l3).sum()),
                      d=float(np.nanmean(yv[mm])), dh=float(np.nanmean(hv[mm])))
    G = len(np.unique(cl[mask & mi[models[0]]]))
    return (per, G) if G >= min_cl else None


def consensus_rules(df, models, y="d_nd", min_n=100, min_cl=20, eps=1e-9, top=40, conds=None):
    """Nhóm 1–2 điều kiện mà ở CẢ các model, số câu QMVU thắng (Δy > 0, TB 3 seed) NHIỀU HƠN số câu thua (Δy < 0).
    Xếp theo 'độ trội' nhỏ nhất qua các model: (thắng − thua) / (thắng + thua). Khám phá, không kiểm chứng.
    Trả về (bảng, số luật đã thử, danh sách luật đạt kèm mask)."""
    import pandas as pd
    conds = conds if conds is not None else feature_conditions(df, ALL_NUM, ALL_BOOL, ALL_CAT, ALL_MULTI)
    conds = [(c, m) for c, m in conds if m.sum() >= min_n * len(models)]
    mi = {m: (df["model"] == m).values for m in models}
    yv = df[y].values.astype(float)
    hv = df["d_hit"].values.astype(float)
    win, los = yv > eps, yv < -eps
    w3, l3 = df["win3"].values.astype(bool), df["loss3"].values.astype(bool)
    cl = df["cluster"].values
    found, seen, tried = [], set(), 0

    def add(cs, m):
        nonlocal tried
        tried += 1
        r = _cons_eval(m, models, mi, win, los, w3, l3, yv, hv, cl, min_n, min_cl)
        if r is None:
            return
        per, G = r
        sig = tuple(per[x]["n"] for x in models) + tuple(per[x]["W"] for x in models)
        if sig in seen:
            return
        seen.add(sig)
        dom = min((p["W"] - p["L"]) / (p["W"] + p["L"]) for p in per.values())
        found.append(dict(rule=" & ".join(sorted(qa.cond_text(c) for c in cs)), conds=cs, mask=m, per=per, G=G, dom=dom))

    for i, (c, m) in enumerate(conds):
        add([c], m)
        for c2, m2 in conds[i + 1:]:
            if c["feat"] != c2["feat"]:
                mm = m & m2
                if mm.sum() >= min_n * len(models):
                    add([c, c2], mm)
    found.sort(key=lambda r: (-r["dom"], -sum(p["n"] for p in r["per"].values())))
    rows = []
    for r in found[:top]:
        row = {"luật": r["rule"], "số cụm câu hỏi": r["G"], "độ trội nhỏ nhất": round(r["dom"], 3)}
        for m in models:
            p = r["per"][m]
            lab = qa.LABEL.get(m, m)
            row[f"{lab}: n"] = p["n"]
            row[f"{lab}: thắng / thua / hoà"] = f"{p['W']} / {p['L']} / {p['n'] - p['W'] - p['L']}"
            row[f"{lab}: Δ{y[2:]}"] = round(100 * p["d"], 2)
            row[f"{lab}: W3 / L3 (Hit@1)"] = f"{p['W3']} / {p['L3']}"
        rows.append(row)
    return pd.DataFrame(rows), tried, found


def consensus_null(df, models, y="d_nd", sizes=(150, 300, 600), n_rand=300, eps=1e-9, seed=0):
    """Mức ngẫu nhiên: chọn bừa các CỤM câu hỏi (cùng các cụm cho cả 3 model, như một luật thật), cỡ tương tự; tỉ lệ nhóm mà
    cả 3 model đều thắng > thua."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    cl = df["cluster"].values
    ucl = np.unique(cl)
    yv = df[y].values.astype(float)
    mi = {m: (df["model"] == m).values for m in models}
    per_cl = np.mean([len(df[(df["model"] == models[0]) & (df["cluster"] == c)]) for c in ucl[:200]])
    out = []
    for sz in sizes:
        k = max(2, int(round(sz / max(1.0, per_cl))))
        ok = 0
        for _ in range(n_rand):
            pick = np.isin(cl, rng.choice(ucl, size=min(k, len(ucl)), replace=False))
            ok += all(((pick & mi[m]) & (yv > eps)).sum() > ((pick & mi[m]) & (yv < -eps)).sum() for m in models)
        out.append({"cỡ nhóm (câu / model)": sz, "% nhóm ngẫu nhiên mà cả 3 model thắng > thua": 100 * ok / n_rand})
    return pd.DataFrame(out)


def overall_wl(df, models, y="d_nd", eps=1e-9):
    """Mức chung của từng model: số câu thắng / thua / không đổi."""
    import pandas as pd
    rows = []
    for m in models:
        v = df.loc[df["model"] == m, y].values.astype(float)
        rows.append({"model": qa.LABEL.get(m, m), "thắng": int((v > eps).sum()), "thua": int((v < -eps).sum()),
                     "không đổi": int((np.abs(v) <= eps).sum()), "thắng / thua": (v > eps).sum() / max(1, (v < -eps).sum())})
    return pd.DataFrame(rows)


SUBSET6 = ["ctype has Chart & x_md_digit <= P25", "ctype has Mixed & qtype has numerical", "ctype has Image & x_qtg == extractive",
           "corpus == pharmaceuticals & ctype has Infographic", "corpus == pharmaceuticals & n_tok <= P25",
           "corpus == pharmaceuticals & m0_s1 > P75"]          # 6 nhóm Hit@1 tiêu biểu của notebook 21 (chọn SAU khi xem kết quả)
SUBSET_VISUAL = ["ctype has Chart & x_md_digit <= P25", "ctype has Mixed & qtype has numerical",
                 "ctype has Image & x_qtg == extractive", "corpus == pharmaceuticals & ctype has Infographic"]
# chủ đề "nội dung trực quan" (biểu đồ / hỗn hợp / ảnh / infographic) -> để liên hệ vấn đề 2.3 ("hỏi về nội dung biểu đồ")


def union_stats(df, masks, models, n_boot=1000, eps=1e-9):
    """Tập gộp (KHÔNG trùng lặp) của các nhóm, so với toàn bộ bộ test, cho từng model. masks: list mask trên df.
    Thắng / thua / hoà theo dấu Δ (TB 3 seed); Hit@1, nDCG@10 tuyệt đối của M0 và QMVU (TB 3 seed); Δ kèm CI theo cụm."""
    import pandas as pd
    U = np.zeros(len(df), bool)
    for m in masks:
        U |= m
    rows = []
    for mo in models:
        mm = (df["model"] == mo).values
        for lab, sel in (("tập gộp", U & mm), ("toàn bộ bộ test", mm)):
            x = df[sel]
            r = {"model": qa.LABEL.get(mo, mo), "phạm vi": lab, "số câu": int(sel.sum()), "số cụm": int(x["cluster"].nunique())}
            for y, nm, a, b in (("d_hit", "Hit@1", "hit_M0", "hit_Q"), ("d_nd", "nDCG@10", "nd_M0", "nd_Q")):
                v = x[y].values.astype(float)
                r[f"{nm}: thắng / thua / hoà"] = f"{int((v > eps).sum())} / {int((v < -eps).sum())} / {int((np.abs(v) <= eps).sum())}"
                r[f"{nm} MaxSim"] = 100 * float(np.nanmean(x[a].astype(float)))
                r[f"{nm} QMVU"] = 100 * float(np.nanmean(x[b].astype(float)))
                mu, lo, hi = qa.cluster_ci(v, x["cluster"].values, n_boot)
                r[f"Δ{nm}"], r[f"CI Δ{nm}"] = 100 * mu, qa._ci(lo, hi)
            rows.append(r)
    return pd.DataFrame(rows), U


def scale_summary(S0, S):
    """c trung vị, R² trung vị của S theo S0 (từng câu, trên các ứng viên)."""
    _, c, r2, _ = affine_fit(S0, S)
    return float(np.nanmedian(c)), float(np.nanmedian(r2))


def verdict_tau(c_med, qshift_new, qshift_ref, d_tau):
    """H_τ ('q′ thay nhiệt độ'), tiêu chí đặt trước:
    P1 (đường vòng biến mất): QMVU τ=0,07 có c trung vị ≥ 0,85 VÀ qshift ≤ 0,5 × qshift của QMVU τ=0,02;
    P2 (hết hại vì thế): Δ(QMVU τ=0,07 − QMVU τ=0,02, cùng seed 0, Bảng 1) có cận dưới CI > 0."""
    p1 = c_med >= 0.85 and qshift_new <= 0.5 * qshift_ref
    p2 = d_tau[1] > 0
    if p1 and p2:
        v = "ỦNG HỘ H_τ: bỏ được đường vòng q′ và bớt hại"
    elif p1:
        v = "đường vòng q′ biến mất nhưng KHÔNG bớt hại rõ: cái hại không (chỉ) do đường vòng q′"
    else:
        v = "BÁC H_τ: ở τ = 0,07 mạng vẫn đẩy q′ đi xa / vẫn nén điểm"
    return (f"P1: c trung vị {c_med:.3f} (cần ≥ 0,85), qshift {qshift_new:.3f} (cần ≤ {0.5 * qshift_ref:.3f}) -> "
            f"{'ĐẠT' if p1 else 'KHÔNG đạt'} | P2: Δ(τ 0,07 − τ 0,02) {100 * d_tau[0]:+.2f} [{100 * d_tau[1]:+.2f}; "
            f"{100 * d_tau[2]:+.2f}] -> {'ĐẠT' if p2 else 'KHÔNG đạt'} | {v}")


def verdict_qt(name, d_m0, wins, d_ta):
    """Lõi QuARI (T riêng từng câu, q' = q), tiêu chí đặt trước (ngưỡng gốc của dự án):
    ĐẠT khi Δ(QT − M0, Bảng 1) ≥ +0,5 điểm, cận dưới CI > 0, thắng ≥ 4/8 corpus; VÀ QT − TA (cùng τ) có cận dưới CI > 0."""
    w, n = (int(v) for v in str(wins).split("/")) if "/" in str(wins) else (0, 8)
    ok = 100 * d_m0[0] >= 0.5 and d_m0[1] > 0 and w >= (n + 1) // 2
    beat_ta = d_ta is not None and d_ta[1] > 0
    if ok and beat_ta:
        v = "ĐẠT: T riêng từng câu giúp MaxSim, và hơn T dùng chung"
    elif ok:
        v = "hơn M0 nhưng KHÔNG hơn T dùng chung (TA) rõ: chưa chứng minh được phần 'riêng từng câu'"
    elif d_m0[2] < 0:
        v = "HẠI (CI dưới 0)"
    elif d_m0[1] <= 0 <= d_m0[2]:
        v = "không khác M0 (CI chứa 0)"
    else:
        v = "hơn M0 nhưng dưới ngưỡng đặt trước"
    s = f"{name}: Δ − M0 {100 * d_m0[0]:+.2f} [{100 * d_m0[1]:+.2f}; {100 * d_m0[2]:+.2f}], thắng {wins}"
    if d_ta is not None:
        s += f" | − TA cùng τ {100 * d_ta[0]:+.2f} [{100 * d_ta[1]:+.2f}; {100 * d_ta[2]:+.2f}]"
    return s + " -> " + v


# ===========================================================================
# Selftest (CPU)
# ===========================================================================
def selftest():
    import pandas as pd
    rng = np.random.default_rng(0)
    # (a) khớp a + c·S0 đúng; phần dư trực giao với S0
    S0 = rng.normal(0.5, 0.05, (50, 100))
    S0[3, 90:] = np.nan
    noise = rng.normal(0, 0.002, S0.shape)
    SQ = 0.1 + 0.47 * S0 + noise
    a, c, r2, res = affine_fit(S0, SQ)
    assert np.allclose(c, 0.47, atol=0.03) and np.nanmin(r2) > 0.5 and np.isnan(res[3, 90:]).all()
    ok = ~np.isnan(res[0])
    assert abs(np.sum(res[0, ok] * (S0[0, ok] - S0[0, ok].mean()))) < 1e-10
    # (b) hoán vị giữ nguyên tập phần dư của mỗi hàng, ô trống giữ NaN; phần dư = 0 -> đối chứng = thật
    Sp = perm_scores(a, c, S0, res, rng)
    back = Sp - a[:, None] - c[:, None] * S0
    for i in (0, 3):
        o = ~np.isnan(res[i])
        assert np.allclose(np.sort(back[i, o]), np.sort(res[i, o])) and np.isnan(Sp[i, ~o]).all()
    z0 = np.where(np.isnan(res), np.nan, 0.0)
    assert np.allclose(perm_scores(a, c, S0, z0, rng), a[:, None] + c[:, None] * S0, equal_nan=True)
    # (c) dải đầu/cuối
    box = np.array([[0, 0, 1, 0.05], [0, 0.5, 1, 0.55], [0, 0.95, 1, 1.0], [np.nan] * 4], np.float32)
    kind = np.array([1, 1, 1, 0], np.int8)
    assert band_mask(box, kind).tolist() == [True, False, True, False]
    # (d) Δ Bảng 1 = TB đều theo corpus; CI chứa Δ
    df = pd.DataFrame(dict(corpus=np.repeat(bl.CORPORA, 60), lang=np.tile(bl.LANGS, 8 * 10), cluster=np.arange(480) // 6,
                           x=np.tile([0.5, 0.7], 240), y=0.5))
    mu, lo, hi, w = macro_delta(df, "x", "y", "table1", 300)
    assert abs(mu - 0.1) < 1e-12 and lo - 1e-12 <= mu <= hi + 1e-12 and w == "8/8"
    # (e) đọc kết luận
    assert "ỦNG HỘ" in verdict_tau(0.95, 0.05, 0.54, (0.01, 0.002, 0.02))
    assert "BÁC" in verdict_tau(0.5, 0.5, 0.54, (0.0, -0.01, 0.01))
    assert "ĐẠT" in verdict_qt("QT", (0.01, 0.004, 0.016), "6/8", (0.008, 0.001, 0.015))
    assert "không khác M0" in verdict_qt("QT", (0.0, -0.002, 0.002), "4/8", None)
    t = pd.DataFrame([{"model": "m", "_(a) dải đầu/cuối: M0 trang sai − trang đúng": (0.05, 0.02, 0.08),
                       "_(b) dải đầu/cuối: Δ QMVU trên trang sai": (0.01, 0.005, 0.02),
                       "_(b) dải đầu/cuối: Δ(sai) − Δ(đúng)": (0.0, -0.01, 0.01), "_(c) ΔnDCG@10": (0.0, -0.01, 0.01)}])
    assert "LT2 BÁC" in lt2_verdict(t)[0]
    # (f) notebook 19: nhãn kết luận, gộp ≥ 2/3 model, tên cột so sánh
    assert verdict_category(verdict_tau(0.95, 0.05, 0.54, (0.01, 0.002, 0.02))) == "ủng hộ"
    assert verdict_category(verdict_qt("QT", (0.0, -0.002, 0.002), "4/8", None)) == "không khác M0"
    assert verdict_category(verdict_qt("QT", (0.01, 0.004, 0.016), "6/8", (0.008, 0.001, 0.015))) == "đạt"
    pv = pooled_verdict({"a": {"H": "ủng hộ"}})
    assert "CHƯA ĐỦ" in pv[0]
    assert "KẾT LUẬN CHUNG: bác" in pooled_verdict({"a": {"H": "bác"}, "b": {"H": "bác"}, "c": {"H": "ủng hộ"}})[0]
    assert "không kết luận chung" in pooled_verdict({"a": {"H": "bác"}, "b": {"H": "ủng hộ"}})[0]
    cp = nb18_comps("last")
    assert cp[2] == ("QT τ0,07 − M0", "nd10_QT_tau07_s0@last", "nd10_M0") and len(cp) == 13 and ref_ck("colqwen2.5") == "last"
    # (g) notebook 20: luật trên toàn bộ dữ liệu tìm lại được nhóm cài sẵn
    n = 4000
    lang = rng.choice(["english", "french"], n)
    ct = [["Table"] if i % 3 == 0 else ["Text"] for i in range(n)]
    yy = rng.normal(-0.02, 0.05, n) + np.where((lang == "english") & (np.arange(n) % 3 == 0), 0.06, 0)
    d = pd.DataFrame(dict(model="m", corpus="c", lang=lang, ctype=ct, qtype=[["x"]] * n, m0_gap12=rng.random(n),
                          cluster=np.arange(n) // 2, d_nd=yy, d_hit=yy, nd_M0=0.5, nd_QMVU_s0=0.5 + yy, win3=False, loss3=False))
    tb, tried, npos, nlb, top_ = explore_rules(d, "d_nd", min_n=100, min_cl=20, top=3)
    assert "ctype has Table" in tb.iloc[0]["luật"] and "lang == english" in tb.iloc[0]["luật"] and nlb >= 1, tb
    assert len(rule_profile(d, top_, [("m0_gap12", "g")])) == 1 + len(top_)
    d["hit_M0"] = np.arange(n) % 2 == 0
    d["win3"] = (~d["hit_M0"]) & (yy > 0.05)
    d["loss3"] = d["hit_M0"] & (yy < -0.08)
    d["x_gen"] = np.where(np.arange(n) % 3 == 0, "A", "B")
    ws = winner_stats(d, num=["m0_gap12"], boolf=[], cat=["lang", "x_gen"], multi=["ctype"])
    assert ws.iloc[0]["ΔnDCG (điểm)"] >= ws.iloc[-1]["ΔnDCG (điểm)"] and {"sửa / mức chung", "% trong W3"} <= set(ws.columns)
    cs = feature_conditions(d, ["m0_gap12"], [], ["lang", "x_gen"], ["ctype"])
    tb2, *_ = explore_rules(d, "d_nd", min_n=100, min_cl=20, top=3, conds=cs)
    assert len(tb2) and tb2.iloc[0]["Δ d_nd (điểm)"] > 0
    d2 = pd.concat([d, d.assign(model="m2")], ignore_index=True)
    _, _, _, _, top2 = explore_rules(d2, "d_nd", min_n=100, min_cl=20, top=50, conds=feature_conditions(d2, [], [], ["lang", "x_gen"], []))
    st = stable_rules(d2, top2, ["m", "m2"])
    assert len(st) and "x_gen == A" in st.iloc[0]["luật"] and "lang == english" in st.iloc[0]["luật"], st
    d3 = pd.concat([d.assign(model=k) for k in ("a", "b", "c")], ignore_index=True)
    tb3, tried3, f3 = consensus_rules(d3, ["a", "b", "c"], min_n=100, min_cl=20, conds=feature_conditions(d3, [], [], ["lang", "x_gen"], ["ctype"]))
    assert len(tb3) and "lang == english" in tb3.iloc[0]["luật"] and all(r["dom"] > 0 for r in f3), tb3
    assert overall_wl(d3, ["a", "b", "c"])["thắng"].sum() > 0 and len(consensus_null(d3, ["a", "b", "c"], sizes=(200,), n_rand=20)) == 1
    rn = random_null(d, "d_nd", sizes=(300,), n_rand=50)
    assert rn.iloc[0]["% có cận dưới CI > 0"] < 20
    return ("QMVU probe selftest OK (khớp a + c·M0, hoán vị phần dư, dải đầu/cuối, Δ Bảng 1 theo cụm, đọc kết luận, "
            "gộp ≥ 2/3 model, luật toàn bộ dữ liệu)")
