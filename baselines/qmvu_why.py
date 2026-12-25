"""QMV-Update — VÌ SAO ĐÚNG, VÌ SAO SAI (notebook 16). Không train.

Sáu phần (đã được duyệt):
  1. Nhiều thước đo: Hit@1, MRR, nDCG@10, Recall@k, "lấy đủ mọi trang đúng" @k, R-precision, AP — cho M0, 3 seed QMVU, TA.
  2. Nhãn đúng/sai theo ΔnDCG@10 (cùng dấu ở cả 3 seed), đối chiếu với Recall@10, Hit@1, lấy-đủ@10.
  3. Luật HAI PHÍA: nhóm câu hỏi QMVU ít hại / có lợi hơn mức chung, và nhóm QMVU hại nặng hơn mức chung. Tìm trên nửa khám phá
     (chia của notebook 15, theo cụm câu hỏi), đóng băng, kiểm chứng trên nửa còn lại, chỉnh Holm cho nhiều luật.
  4. Tách nguyên nhân: hồi quy ΔnDCG theo ngôn ngữ, độ dài câu, độ chắc của M0, loại câu… (SE theo cụm), và hồi quy TRONG
     CÙNG MỘT CÂU HỎI (so 6 bản dịch với nhau, nên nội dung câu hỏi được giữ cố định).
  5. Soi bên trong (GPU): T có lệch I bao nhiêu, có thật sự đổi theo câu hỏi không; bật riêng q' (T = I), riêng T (q' = q),
     và q' + T trung bình (bỏ phần "riêng cho từng câu hỏi" của T). Đóng góp của từng loại mảnh từ vào thắng/thua.
  6. Tìm trên TOÀN KHO (GPU): QMVU/TA/M0 xếp hạng mọi trang của corpus, không chỉ 100 ứng viên của M0n.

Đầu vào chính: output notebook 15 bản 2 (file điểm `qmvu_analysis/scores/`, bảng `per_query.pkl`).
Module này không train, không sửa qmv_update.py / vidore_bl.py / qmvu_analysis.py.
"""
from __future__ import annotations

import gc
import math
import os
import time
import traceback
from collections import defaultdict

import numpy as np
import torch

import qmv_update as qmvu
import qmvu_analysis as qa
import vidore_bl as bl

VERSION = 1
log = bl.log
SEEDS, RUNS, CKPTS, REF, HALVES = qa.SEEDS, qa.RUNS, qa.CKPTS, qa.REF, qa.HALVES
KS = (1, 3, 5, 10, 20, 50, 100)                 # Recall@k
KALL = (5, 10, 20, 100)                         # lấy đủ mọi trang đúng trong top-k
METRICS = ["hit1", "mrr", "nd10", "rprec", "ap"] + [f"rec{k}" for k in KS] + [f"all{k}" for k in KALL]
ABL = {"qonly": "chỉ q' (T = I)", "tonly": "chỉ T (q' = q)", "tbar": "q' + T trung bình"}
FULL_K = 100
NEG = -1e4


# ===========================================================================
# 1. Thước đo từ một danh sách xếp hạng
# ===========================================================================
def metrics_from_order(order, relg, n_rel, idcg, relmat=None):
    """order [Q,K] chỉ số trang theo thứ tự (−1 = trống); relg[i] = {chỉ số trang: mức qrels > 0}; n_rel [Q] = số trang đúng
    trong qrels (kể cả trang nằm ngoài danh sách); idcg [Q] (nDCG@10 gain tuyến tính, như notebook 13).
    Trả về {tên: mảng [Q]}; câu không có trang đúng -> NaN."""
    order = np.asarray(order)
    Q, K = order.shape
    if relmat is not None:                                               # [Q, số trang] mức qrels, nhanh hơn nhiều
        G = np.where(order >= 0, relmat[np.arange(Q)[:, None], np.maximum(order, 0)], 0).astype(np.float64)
    else:
        G = np.zeros((Q, K), np.float64)
        for i in range(Q):
            r = relg[i]
            if r:
                G[i] = [r.get(int(p), 0) if p >= 0 else 0 for p in order[i]]
    R = G > 0
    n_rel = np.asarray(n_rel, np.float64)
    nr = np.maximum(n_rel, 1.0)
    cs = np.cumsum(R, 1)
    disc = 1.0 / np.log2(np.arange(2, 12))
    k10 = min(10, K)
    out = {"hit1": R[:, 0].astype(float)}
    first = np.where(R.any(1), R.argmax(1) + 1, 0)
    out["mrr"] = np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)
    out["nd10"] = np.where(idcg > 0, (G[:, :k10] * disc[:k10]).sum(1) / np.where(idcg > 0, idcg, 1.0), 0.0)
    rk = (np.clip(n_rel, 1, K) - 1).astype(int)
    out["rprec"] = cs[np.arange(Q), rk] / nr
    out["ap"] = ((cs / np.arange(1, K + 1)) * R).sum(1) / nr
    for k in KS:
        out[f"rec{k}"] = cs[:, min(k, K) - 1] / nr
    for k in KALL:
        out[f"all{k}"] = (cs[:, min(k, K) - 1] >= n_rel).astype(float)
    bad = n_rel <= 0
    for k in out:
        out[k] = np.where(bad, np.nan, out[k])
    return out


def order_from_scores(S, cand):
    o = np.argsort(np.where(np.isnan(S), np.inf, -S), axis=1, kind="stable")   # = qa.ranks_from_scores
    return np.take_along_axis(cand, o, 1)


def rel_lists(u, META):
    pidx = {p: i for i, p in enumerate(u["pids"])}
    rel = META[u["name"]]["rel"]
    relg = [{pidx[p]: g for p, g in rel.get(q, {}).items() if p in pidx} for q in u["qids"]]
    return relg, np.array([len(r) for r in relg])


# ===========================================================================
# 2. GPU: điểm toàn kho, biến thể bật/tắt q' và T, chẩn đoán T
# ===========================================================================
def why_file(work, model, name):
    return os.path.join(work, "why", model, f"{name}.npz")


@torch.no_grad()
def full_scores(qp, qmask, T, Dp, Mp, chunk=1024):
    """Điểm MỌI trang cho MỘT câu hỏi, đúng như qmvu.page_scores(qmvu.sim_matrix(...)):
    s(trang) = TB_{token câu hỏi} max_{token trang} cos(q'_i, T d_j).  qp [m,128] (0 ở token đệm), qmask [m] bool,
    T [128,128], Dp [P,L,128] (fp16 hoặc fp32), Mp [P,L] bool. Trả về [P] float32."""
    w = qmask.float() / qmask.float().sum().clamp_min(1.0)
    out = []
    for a in range(0, Dp.shape[0], chunk):
        D = Dp[a:a + chunk].float()
        Y = D @ T.T                                                      # T d
        n = (Y * Y).sum(-1).clamp_min(1e-12).sqrt().clamp_min(1e-6)       # như sim_matrix: clamp trước sqrt
        s = (torch.einsum("pld,md->pml", Y, qp) / n[:, None, :]).clamp(-1.0, 1.0)
        s = s.masked_fill(~Mp[a:a + chunk][:, None, :], NEG)
        out.append((s.max(-1).values * w[None]).sum(-1))
    return torch.cat(out)


@torch.no_grad()
def normalized_pages(T, Dp, chunk=1024):
    """T d / ‖T d‖ cho mọi token trang (dùng khi T giống nhau cho mọi câu: M0, TA). Trả về [P,L,128] float32."""
    out = torch.empty(Dp.shape, dtype=torch.float32, device=Dp.device)
    for a in range(0, Dp.shape[0], chunk):
        Y = Dp[a:a + chunk].float() @ T.T
        out[a:a + chunk] = Y / (Y * Y).sum(-1, keepdim=True).clamp_min(1e-12).sqrt().clamp_min(1e-6)
    return out


@torch.no_grad()
def full_scores_shared(qp, qmask, Yn, Mp, chunk=256):
    """Như full_scores nhưng cho CẢ LÔ câu hỏi dùng chung một T (Yn = normalized_pages(T, Dp)). qp [B,m,128]. Trả về [B,P]."""
    w = qmask.float() / qmask.float().sum(1, keepdim=True).clamp_min(1.0)
    out = []
    for a in range(0, Yn.shape[0], chunk):
        s = torch.einsum("pld,bmd->bpml", Yn[a:a + chunk], qp).clamp(-1.0, 1.0)
        s = s.masked_fill(~Mp[a:a + chunk][None, :, None, :], NEG)
        out.append((s.max(-1).values * w[:, None, :]).sum(-1))
    return torch.cat(out, 1)


def _pad_pages(embs, device):
    L = max(1, max(e.shape[0] for e in embs))
    X = torch.zeros(len(embs), L, 128, dtype=torch.float16)
    M = torch.zeros(len(embs), L, dtype=torch.bool)
    for i, e in enumerate(embs):
        X[i, :e.shape[0]] = e.to(torch.float16)
        M[i, :e.shape[0]] = True
    return X.to(device).float(), M.to(device)                           # float32 một lần, khỏi đổi kiểu mỗi câu


@torch.no_grad()
def why_unit(nets, qf, Dp, Mp, cand, ref_S, device, amp, qb=8, topk=FULL_K):
    """Một đơn vị (model × corpus). nets {tên: net}. Trả về dict mảng để lưu npz."""
    Q = len(qf)
    eye = torch.eye(128, device=device)
    res = {}
    seeds = [n for n in SEEDS if n in nets]

    def forward(net, ids):
        Qb, Qm, Qt = qf.pad(ids, device)
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None and torch.device(device).type == "cuda"):
            o = net(Qb, Qm, Qt)
        T = (o["U"].float() @ o["V"].float().transpose(1, 2))
        q0 = Qb.float() * Qm[..., None].float()
        return o["qp"].float(), q0, T, Qm, Qt

    # --- lượt 1: chẩn đoán T của từng seed QMVU + T trung bình
    Tbar = {}
    for n in seeds:
        Ts, d = [], defaultdict(list)
        for a in range(0, Q, qb):
            ids = list(range(a, min(Q, a + qb)))
            qp, q0, T, Qm, Qt = forward(nets[n], ids)
            Ts.append(T.half().cpu())
            sv = torch.linalg.svdvals(T)
            p = sv / sv.sum(-1, keepdim=True).clamp_min(1e-12)
            d["tdev"].append(((T - eye).flatten(1).norm(dim=1) / math.sqrt(128)).cpu())
            d["cond"].append((sv[:, 0] / sv[:, -1].clamp_min(1e-8)).cpu())
            d["erank"].append(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum(-1)).cpu())
            cont = Qm & (Qt == 0)
            qn = torch.nn.functional.normalize(q0, dim=-1)
            cs = (qp * qn).sum(-1)
            d["qshift"].append((((1 - cs) * cont).sum(1) / cont.sum(1).clamp_min(1)).cpu())
        Ts = torch.cat(Ts).float()
        Tb = Ts.mean(0)
        Tbar[n] = Tb.to(device)
        dev_all = (Ts - torch.eye(128)).flatten(1).norm(dim=1).clamp_min(1e-12)
        d["spec"] = [(Ts - Tb).flatten(1).norm(dim=1) / dev_all]                  # phần riêng-theo-câu / tổng độ lệch khỏi I
        for k, v in d.items():
            res[f"{n}__diag_{k}"] = torch.cat(v).numpy().astype(np.float32)
        res[f"{n}__tbar_dev"] = np.float32(((Tb - torch.eye(128)).norm() / math.sqrt(128)).item())
        del Ts
    # --- lượt 2: toàn kho cho mọi checkpoint; biến thể trên 100 ứng viên cho seed QMVU
    R = cand.shape[1]
    for n, net in nets.items():
        top_i = np.zeros((Q, min(topk, Dp.shape[0])), np.int32)
        top_s = np.zeros(top_i.shape, np.float32)
        abl = {v: np.full((Q, R), np.nan, np.float32) for v in ABL} if n in seeds else {}
        maxdiff = 0.0
        T0, Yn = None, None
        if n not in seeds:                                               # M0, TA: một T cho mọi câu
            T0 = forward(net, [0])[2][0]
            Yn = normalized_pages(T0, Dp)
        for a in range(0, Q, qb):
            ids = list(range(a, min(Q, a + qb)))
            qp, q0, T, Qm, _ = forward(net, ids)
            S_sh = None
            if Yn is not None:
                assert float((T - T0[None]).abs().max()) < 1e-5, f"{n}: T đổi theo câu hỏi, không được dùng đường dùng chung"
                S_sh = full_scores_shared(qp, Qm, Yn, Mp)
            for k, i in enumerate(ids):
                s = S_sh[k] if S_sh is not None else full_scores(qp[k], Qm[k], T[k], Dp, Mp)
                v, j = torch.topk(s, top_i.shape[1])
                top_i[i], top_s[i] = j.cpu().numpy(), v.cpu().numpy()
                ci = torch.as_tensor(cand[i], device=device)
                if ref_S is not None and n in ref_S:
                    maxdiff = max(maxdiff, float(np.nanmax(np.abs(s[ci].cpu().numpy() - ref_S[n][i]))))
                if abl:
                    Dc, Mc = Dp[ci], Mp[ci]
                    abl["qonly"][i] = full_scores(qp[k], Qm[k], eye, Dc, Mc).cpu().numpy()
                    abl["tonly"][i] = full_scores(q0[k], Qm[k], T[k], Dc, Mc).cpu().numpy()
                    abl["tbar"][i] = full_scores(qp[k], Qm[k], Tbar[n], Dc, Mc).cpu().numpy()
        del Yn
        res[f"{n}__full_idx"], res[f"{n}__full_S"] = top_i, top_s
        res[f"{n}__check_maxdiff"] = np.float32(maxdiff)
        for v, arr in abl.items():
            res[f"{n}__abl_{v}"] = arr
    return res


def why_worker(rank, device, units, ckpts, cfg, work, log_path):
    import sys
    fh = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = fh
    tag = f"[why|gpu{rank}]"
    try:
        if torch.device(device).type == "cuda":
            torch.cuda.set_device(torch.device(device))
            torch.backends.cuda.matmul.allow_tf32 = False                  # khớp đúng điểm của notebook 13/15
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))
        amp = getattr(torch, cfg["train"]["amp"]) if cfg["train"].get("amp") and torch.device(device).type == "cuda" else None
        for u in units:
            out = why_file(work, u["model"], u["name"])
            if os.path.isfile(out):
                log(f"{tag} {u['model']}/{u['name']}: đã có, bỏ qua")
                continue
            t0 = time.time()
            nets = {n: qa.load_net(ck, cfg, device) for n, ck in ckpts[u["model"]].items()}
            pembs, _ = bl.load_emb(u["pages"])
            qembs, _ = bl.load_emb(u["queries"])
            qf = qmvu.Flat.from_list(qembs, qmvu.last10_types(qembs))
            Dp, Mp = _pad_pages(pembs, device)
            del pembs, qembs
            cand = np.load(u["inputs"])["cand"]
            sf = qa.score_file(work, u["model"], u["name"])
            ref_S = None
            if os.path.isfile(sf):
                z = np.load(sf)
                ref_S = {n: z[f"{n}__S"] for n in nets if f"{n}__S" in z.files}
            res = why_unit(nets, qf, Dp, Mp, cand, ref_S, device, amp)
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez(out.replace(".npz", ".tmp.npz"), **res)
            os.replace(out.replace(".npz", ".tmp.npz"), out)
            md = max(float(res[f"{n}__check_maxdiff"]) for n in nets)
            log(f"{tag} {u['model']}/{u['name']}: {len(qf)} câu hỏi x {Dp.shape[0]} trang x {len(nets)} checkpoint | "
                f"lệch tối đa so với điểm notebook 15: {md:.1e} | {time.time() - t0:.0f}s")
            del nets, Dp, Mp, qf, res
            gc.collect()
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
        log(f"{tag} KẾT THÚC")
    except BaseException:
        log(f"{tag} LỖI:\n" + traceback.format_exc())
        fh.flush()
        raise SystemExit(1)


def run_why(work, devices, units, ckpts, cfg, poll=30):
    todo = [u for u in units if u["kind"] == "v3" and not os.path.isfile(why_file(work, u["model"], u["name"]))]
    if not todo:
        return []
    n = min(len(devices), len(todo))
    plan, load = [[] for _ in range(n)], [0.0] * n
    for u in sorted(todo, key=lambda u: -u["full_cost"]):
        r = int(np.argmin(load))
        plan[r].append(u)
        load[r] += u["full_cost"]
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    logs = [os.path.join(work, "logs", f"why_gpu{r}.log") for r in range(n)]
    return qmvu._spawn(why_worker, [(r, devices[r], plan[r], ckpts, cfg, work, logs[r]) for r in range(n)], logs, poll)


def reuse_why(work, units, roots=("/kaggle/input",)):
    """Dùng lại kết quả GPU của phiên notebook 16 trước (gắn output của nó làm input)."""
    import shutil
    n = 0
    for u in units:
        out = why_file(work, u["model"], u["name"])
        if u["kind"] != "v3" or os.path.isfile(out):
            continue
        hits = bl.find_paths(os.path.join("qmvu_why", "why", u["model"], f"{u['name']}.npz"), roots, max_depth=4, kind="file")
        if hits:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            shutil.copy2(hits[0], out)
            n += 1
    return n


# ===========================================================================
# 3. Bảng theo câu hỏi: mọi thước đo cho rerank, toàn kho, biến thể; chẩn đoán T
# ===========================================================================
def unit_table(u, META, work):
    import pandas as pd
    z = np.load(qa.score_file(work, u["model"], u["name"]))
    cand = np.load(u["inputs"])["cand"]
    idcg = np.load(u["idcg"])
    relg, n_rel = rel_lists(u, META)
    relmat = np.zeros((len(relg), len(u["pids"])), np.float32)
    for i, r in enumerate(relg):
        for p, gr in r.items():
            relmat[i, p] = gr
    cols = dict(model=u["model"], corpus=u["name"], qid=list(u["qids"]))
    for n in CKPTS:
        if f"{n}__S" in z.files:
            for k, v in metrics_from_order(order_from_scores(z[f"{n}__S"], cand), relg, n_rel, idcg, relmat).items():
                cols[f"{k}_{n}"] = v
    wf = why_file(work, u["model"], u["name"])
    if os.path.isfile(wf):
        w = np.load(wf)
        for n in CKPTS:
            if f"{n}__full_idx" in w.files:
                fi = w[f"{n}__full_idx"].astype(np.int64)
                for k, v in metrics_from_order(fi, relg, n_rel, idcg, relmat).items():
                    cols[f"full_{k}_{n}"] = v
                cset = [set(r.tolist()) for r in cand]                    # trang đúng tìm được mà KHÔNG có trong 100 ứng viên M0n
                new = [sum(1 for p in fi[i] if p in relg[i] and p not in cset[i]) for i in range(len(fi))]
                cols[f"full_new100_{n}"] = np.where(n_rel > 0, np.array(new) / np.maximum(n_rel, 1), np.nan)
            for ab in ABL:
                if f"{n}__abl_{ab}" in w.files:
                    for k, v in metrics_from_order(order_from_scores(w[f"{n}__abl_{ab}"], cand), relg, n_rel, idcg, relmat).items():
                        cols[f"abl_{ab}_{k}_{n}"] = v
            for dk in ("tdev", "spec", "cond", "erank", "qshift"):
                if f"{n}__diag_{dk}" in w.files:
                    cols[f"diag_{dk}_{n}"] = w[f"{n}__diag_{dk}"]
    return pd.DataFrame(cols)


def add_seed_means(df):
    """Thêm cột TB 3 seed (hậu tố _Q) và hiệu so với M0 (tiền tố d_) cho mọi thước đo có đủ 3 seed."""
    new = {}
    for pre in ("", "full_") + tuple(f"abl_{a}_" for a in ABL):
        for k in METRICS:
            cs = [f"{pre}{k}_{s}" for s in SEEDS]
            if all(c in df for c in cs):
                new[f"{pre}{k}_Q"] = df[cs].mean(axis=1)
    cs = [f"full_new100_{s}" for s in SEEDS]
    if all(c in df for c in cs):
        new["full_new100_Q"] = df[cs].mean(axis=1)
    for dk in ("tdev", "spec", "cond", "erank", "qshift"):
        cs = [f"diag_{dk}_{s}" for s in SEEDS]
        if all(c in df for c in cs):
            new[f"diag_{dk}_Q"] = df[cs].mean(axis=1)
    for k in METRICS:
        if f"{k}_Q" in new and f"{k}_M0" in df:
            new[f"d_{k}"] = new[f"{k}_Q"] - df[f"{k}_M0"]
    import pandas as pd
    return pd.concat([df.drop(columns=[c for c in new if c in df]), pd.DataFrame(new, index=df.index)], axis=1).copy()


def label_by_sign(df, k):
    """Nhãn theo dấu của Δ (QMVU − M0) ở cả 3 seed: tốt hơn / tệ hơn / không đổi / lẫn lộn."""
    D = np.stack([df[f"{k}_{s}"].values - df[f"{k}_M0"].values for s in SEEDS], 1)
    eps = 1e-12
    lab = np.full(len(df), "lẫn lộn", dtype=object)
    lab[(D > eps).all(1)] = "tốt hơn"
    lab[(D < -eps).all(1)] = "tệ hơn"
    lab[(np.abs(D) <= eps).all(1)] = "không đổi"
    return lab


def metric_table(df, n_boot=1000, prefixes=("",), comps=None):
    """Δ so với M0 (CI theo cụm) cho mọi thước đo. comps: các cột so sánh, mặc định QMVU (TB 3 seed), từng seed, TA."""
    import pandas as pd
    rows = []
    for m in df["model"].unique():
        x = df[df["model"] == m]
        for pre in prefixes:
            for k in METRICS:
                base = f"{pre}{k}_M0" if f"{pre}{k}_M0" in x else f"{k}_M0"
                if base not in x:
                    continue
                for name in (comps or ["Q", "TA_s0"]):
                    c = f"{pre}{k}_{name}"
                    if c not in x:
                        continue
                    d = (x[c] - x[base]).values.astype(float)
                    mu, lo, hi = qa.cluster_ci(d, x["cluster"].values, n_boot)
                    rows.append({"model": qa.LABEL.get(m, m), "cách xếp": pre.rstrip("_") or "rerank 100 ứng viên",
                                 "thước đo": k, "so sánh": f"{'QMVU TB 3 seed' if name == 'Q' else name} − M0",
                                 "M0": 100 * np.nanmean(x[base]), "mới": 100 * np.nanmean(x[c]), "Δ": 100 * mu,
                                 "CI95": qa._ci(lo, hi)})
    return pd.DataFrame(rows)


# ===========================================================================
# 4. Luật hai phía (khám phá -> đóng băng -> kiểm chứng + Holm)
# ===========================================================================
def contrast_stats(y, g, codes):
    """θ = TB(y | g) − TB(y | không g), SE theo cụm (hàm ảnh hưởng gộp theo cụm). Trả về (θ, se, TB nhóm, n, số cụm nhóm)."""
    ok = ~np.isnan(y)
    y, g, codes = y[ok], g[ok], codes[ok]
    n1, n0 = int(g.sum()), int((~g).sum())
    if n1 < 2 or n0 < 2:
        return np.nan, np.nan, np.nan, n1, 0
    m1, m0 = y[g].mean(), y[~g].mean()
    psi = np.where(g, (y - m1) / n1, -(y - m0) / n0)
    s = np.bincount(codes, psi)
    G = int((np.bincount(codes) > 0).sum())
    se = math.sqrt((s ** 2).sum() * G / max(1, G - 1))
    return m1 - m0, se, m1, n1, int(len(np.unique(codes[g])))


def search_rules_2side(df, y="d_nd10", min_n=300, min_cl=30, top=8):
    """Trên nửa KHÁM PHÁ: mọi luật 1–2 điều kiện (đặc trưng không suy ra từ đúng/sai của M0, như notebook 15), xếp theo
    z = θ / se. Trả về {'ít hại hơn': [...], 'hại nặng hơn': [...]} với θ = TB nhóm − TB phần còn lại."""
    import pandas as pd
    disc = (df["split"] == HALVES[0]).values
    yv = df[y].values.astype(float)
    codes = pd.factorize(df["cluster"])[0]
    conds = [(c, m) for c, m in qa.conditions(df, disc) if min_n <= (m & disc).sum() <= disc.sum() - min_n]
    yd, cd = yv[disc], codes[disc]
    cand, seen = [], set()

    def add(cs, m):
        md = m[disc]
        if md.sum() < min_n or (~md).sum() < min_n:
            return
        th, se, g, n, G = contrast_stats(yd, md, cd)
        if G < min_cl or not se or se != se:
            return
        sig = (n, round(th, 10))
        if sig in seen:
            return
        seen.add(sig)
        cand.append(dict(rule=" & ".join(sorted(qa.cond_text(c) for c in cs)), conds=cs, n_disc=n, cl_disc=G,
                         d_group_disc=100 * g, contrast_disc=100 * th, z_disc=th / se))

    for i, (c, m) in enumerate(conds):
        add([c], m)
        for c2, m2 in conds[i + 1:]:
            if c["feat"] != c2["feat"]:
                add([c, c2], m & m2)
    good = sorted(cand, key=lambda r: -r["z_disc"])[:top]
    bad = sorted(cand, key=lambda r: r["z_disc"])[:top]
    for r in good + bad:
        r["n_tried"] = len(cand)
    return {"ít hại hơn": good, "hại nặng hơn": bad}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def validate_rules_2side(df, frozen, y="d_nd10", others=("d_rec10", "d_hit1", "d_all10"), n_boot=1000):
    """Kiểm chứng trên nửa KIỂM CHỨNG: θ (nhóm − phần còn lại), TB nhóm kèm CI theo cụm, p hai phía, Holm trên mọi luật."""
    import pandas as pd
    hold = (df["split"] == HALVES[1]).values
    codes = pd.factorize(df["cluster"])[0]
    rows = []
    for side, rules in frozen.items():
        for r in rules:
            m = qa.apply_rule(df, r) & hold
            g = m[hold]
            yv = df[y].values.astype(float)[hold]
            th, se, gm, n, G = contrast_stats(yv, g, codes[hold])
            mu, lo, hi = qa.cluster_ci(df.loc[m, y].values, df.loc[m, "cluster"].values, n_boot)
            row = {"phía": side, "luật": r["rule"], "θ khám phá": r["contrast_disc"], "n": n, "số cụm": G,
                   "TB nhóm (Δ nDCG@10)": 100 * mu, "CI nhóm": qa._ci(lo, hi), "θ kiểm chứng": 100 * th,
                   "p": 2 * (1 - 0.5 * (1 + math.erf(abs(th / se) / math.sqrt(2)))) if se and se == se else np.nan,
                   "cùng dấu": bool(np.sign(th) == np.sign(r["contrast_disc"]))}
            for o in others:
                if o in df:
                    row[f"TB nhóm {o}"] = 100 * np.nanmean(df.loc[m, o].values)
            rows.append(row)
    t = pd.DataFrame(rows)
    if len(t):
        t["p Holm"] = holm(t["p"].fillna(1.0).values)
        t["xác nhận"] = (t["p Holm"] < 0.05) & t["cùng dấu"]
    return t


# ===========================================================================
# 5. Hồi quy (SE theo cụm) + hồi quy trong cùng một câu hỏi
# ===========================================================================
def ols_cluster(y, X, names, clusters):
    """OLS, sai số chuẩn theo cụm (sandwich, nhân G/(G-1)). Trả về DataFrame hệ số, CI95, p."""
    import pandas as pd
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    ok = ~np.isnan(y) & ~np.isnan(X).any(1)
    y, X, cl = y[ok], X[ok], np.asarray(clusters)[ok]
    keep = X.std(0) > 0
    if names and names[0] == "hằng số":
        keep[0] = True
    X, names = X[:, keep], [n for n, k in zip(names, keep) if k]
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    codes = pd.factorize(cl)[0]
    G = codes.max() + 1
    S = np.zeros((G, X.shape[1]))
    np.add.at(S, codes, X * e[:, None])
    V = XtX_inv @ (S.T @ S) @ XtX_inv * G / max(1, G - 1)
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    z = b / np.where(se > 0, se, np.nan)
    p = np.array([2 * (1 - 0.5 * (1 + math.erf(abs(v) / math.sqrt(2)))) if v == v else np.nan for v in z])
    return pd.DataFrame({"hệ số": b, "CI95": [f"[{lo:+.2f}; {hi:+.2f}]" for lo, hi in zip(b - 1.96 * se, b + 1.96 * se)],
                         "p": p}, index=names), int(len(y)), int(G)


def _z(x):
    x = np.asarray(x, float)
    sd = np.nanstd(x)
    return (x - np.nanmean(x)) / sd if sd > 0 else x * 0


def design(df, extra=(), fe=False):
    """Ma trận thiết kế. fe=False: hằng số + ngôn ngữ (gốc: tiếng Anh) + corpus + đặc trưng số chuẩn hoá + loại câu/nội dung/format.
    fe=True: chỉ các biến ĐỔI ĐƯỢC giữa các bản dịch của cùng một câu (ngôn ngữ, độ dài, độ chắc của M0) — dùng sau khi trừ TB
    theo nhóm bản dịch."""
    cols, names = [], []

    def add(v, n):
        cols.append(np.asarray(v, float))
        names.append(n)

    if not fe:
        add(np.ones(len(df)), "hằng số")
    for lg in ("french", "german", "italian", "portuguese", "spanish"):
        add((df["lang"] == lg).values, f"ngôn ngữ = {lg} (so với english)")
    num = [("n_tok", "log số token câu hỏi", True), ("m0_s1", "điểm hạng 1 của M0", False),
           ("m0_std", "độ trải điểm của M0", False), ("m0_gap12", "khoảng cách hạng 1–2 của M0", False)]
    if not fe:
        num += [("n_rel", "log số trang đúng", True), ("box_area", "diện tích vùng bằng chứng", False)]
    for c, n, lg in num:
        if c in df:
            v = df[c].astype(float).values
            add(_z(np.log1p(v) if lg else v), f"{n} (chuẩn hoá)")
    if not fe:
        cs = sorted(df["corpus"].unique())
        for c in cs[1:]:
            add((df["corpus"] == c).values, f"corpus = {c} (so với {cs[0]})")
        for col in ("qtype", "ctype"):
            vals = sorted({v for xs in df[col] for v in xs})
            for v in vals:
                h = df[col].apply(lambda xs, v=v: v in xs).values
                if 100 <= h.sum() <= len(df) - 100:
                    add(h, f"{col} có {v}")
        for f in sorted(df["fmt"].dropna().unique())[1:]:
            add((df["fmt"] == f).values, f"format = {f}")
    for c, n in extra:
        if c in df:
            add(_z(df[c].astype(float).values), f"{n} (chuẩn hoá)")
    return np.stack(cols, 1), names


def regress(df, y="d_nd10", extra=(), fe=False):
    """fe=True: trừ trung bình theo nhóm bản dịch (qgroup) cho cả y lẫn X — chỉ còn khác biệt GIỮA các bản dịch của cùng câu."""
    d = df[df[y].notna()]
    if fe:
        d = d[d["qgroup"].notna()]
    X, names = design(d, extra, fe)
    yy = 100 * d[y].values.astype(float)
    if fe:
        gid = __import__("pandas").factorize(d["qgroup"])[0]
        cnt = np.bincount(gid)
        yy = yy - (np.bincount(gid, yy) / cnt)[gid]
        X = X - (np.stack([np.bincount(gid, X[:, j]) for j in range(X.shape[1])], 1) / cnt[:, None])[gid]
    return ols_cluster(yy, X, names, d["cluster"].values)


# ===========================================================================
# 6. Mảnh từ nào gây thắng / thua (từ dữ liệu token của notebook 15)
# ===========================================================================
STOP = set("""a an the of to in on for and or is are was were be been by with at from as that this these those what which
who whom how when where why do does did it its their there than then into about over under per not no
le la les de des du un une et ou est sont que qui quoi quel quelle quels quelles pour par sur dans au aux en ce cette ces
el los las del y o es son que qué cual cuál cuales para por con una uno lo como en al se su sus
der die das und oder ist sind von zu mit den dem des ein eine einer im am auf für wie was welche welcher
il lo gli di e o è sono che per con una uno nel nella della delle dei al alla come cosa quale quali
o os as do da dos das e ou é são que para por com um uma no na nos nas ao como qual quais""".split())
TOK_CLASSES = ["tiền tố", "đệm (aug)", "dấu câu", "số", "hư từ / mảnh ngắn", "từ nội dung"]


def token_class(tok, i, m, npre):
    if i < npre:
        return "tiền tố"
    if i >= m - qa.N_AUG:
        return "đệm (aug)"
    t = qa.clean_tok(tok).replace("␣", "").strip()
    if not t or not any(ch.isalnum() for ch in t):
        return "dấu câu"
    if any(ch.isdigit() for ch in t):
        return "số"
    if t.lower() in STOP or len(t) <= 2:
        return "hư từ / mảnh ngắn"
    return "từ nội dung"


def token_decomp(df, work, lay, sel, rival_col, seed=REF):
    """Với mỗi câu trong `sel`: hiệu điểm (trang đúng − trang đối thủ) thay đổi bao nhiêu khi đổi M0 -> QMVU (seed), tách theo
    loại mảnh từ. Tổng các loại = thay đổi của hiệu điểm trang (vì điểm trang = TB theo mảnh). rival_col: cột SEL (1 = hạng 1
    của M0n, 3 = hạng 1 của QMVU_s0). Trả về DataFrame mỗi câu một hàng (đơn vị: điểm cos × 100)."""
    import pandas as pd
    npre = lay.n_prefix() if lay else 0
    rows, cache = [], {}
    sub = df[sel]
    for (m, c), g in sub.groupby(["model", "corpus"], sort=False):
        z = cache.setdefault((m, c), np.load(qa.score_file(work, m, c)))
        ql = z["q_len"]
        qoff = np.concatenate([[0], np.cumsum(ql)])
        toks = lay.query_tokens(list(g["text"])) if lay else [None] * len(g)
        for (idx, r), tk in zip(g.iterrows(), toks):
            a, b = int(qoff[r["row"]]), int(qoff[r["row"] + 1])
            t0 = z["M0__tmax"][a:b].astype(float)
            tq = z[f"{seed}__tmax"][a:b].astype(float)
            mm = b - a
            ch = ((tq[:, 0] - tq[:, rival_col]) - (t0[:, 0] - t0[:, rival_col])) / mm
            cls = [token_class(tk[i], i, mm, npre) if tk is not None and len(tk) == mm else
                   ("đệm (aug)" if i >= mm - qa.N_AUG else "từ nội dung") for i in range(mm)]
            row = {"idx": idx, "model": m, "cluster": r["cluster"], "lang": r["lang"], "tổng": 100 * ch.sum()}
            for k in TOK_CLASSES:
                msk = np.array([x == k for x in cls])
                row[k] = 100 * ch[msk].sum() if msk.any() else 0.0
                row[f"số mảnh: {k}"] = int(msk.sum())
            rows.append(row)
    return pd.DataFrame(rows)


def decomp_table(dd, n_boot=1000):
    import pandas as pd
    rows = {}
    for k in TOK_CLASSES + ["tổng"]:
        mu, lo, hi = qa.cluster_ci(dd[k].values, dd["cluster"].values, n_boot)
        rows[k] = {"TB đóng góp (điểm × 100)": mu, "CI95": qa._ci(lo / 100, hi / 100),
                   "TB số mảnh": dd[f"số mảnh: {k}"].mean() if f"số mảnh: {k}" in dd else np.nan}
    return pd.DataFrame(rows).T


def class_scale(df, work, lay, n_max=3000, seed=REF, rng=0):
    """Kính làm điểm max của từng loại mảnh trên TRANG ĐÚNG đổi bao nhiêu: TB (QMVU − M0) và tỉ số QMVU / M0, trên một mẫu câu."""
    import pandas as pd
    sub = df.sample(min(n_max, len(df)), random_state=rng) if len(df) > n_max else df
    acc = defaultdict(lambda: [0.0, 0.0, 0])
    npre = lay.n_prefix() if lay else 0
    cache = {}
    for (m, c), g in sub.groupby(["model", "corpus"], sort=False):
        z = cache.setdefault((m, c), np.load(qa.score_file(work, m, c)))
        ql = z["q_len"]
        qoff = np.concatenate([[0], np.cumsum(ql)])
        toks = lay.query_tokens(list(g["text"])) if lay else [None] * len(g)
        for (_, r), tk in zip(g.iterrows(), toks):
            a, b = int(qoff[r["row"]]), int(qoff[r["row"] + 1])
            t0, tq, mm = z["M0__tmax"][a:b, 0].astype(float), z[f"{seed}__tmax"][a:b, 0].astype(float), b - a
            for i in range(mm):
                k = token_class(tk[i], i, mm, npre) if tk is not None and len(tk) == mm else "từ nội dung"
                acc[k][0] += t0[i]
                acc[k][1] += tq[i]
                acc[k][2] += 1
    return pd.DataFrame({k: {"số mảnh": v[2], "TB điểm M0": v[0] / v[2], "TB điểm QMVU": v[1] / v[2],
                             "QMVU / M0": v[1] / v[0] if v[0] else np.nan} for k, v in acc.items() if v[2]}).T


# ===========================================================================
# 7. Selftest (CPU)
# ===========================================================================
def selftest():
    import pandas as pd
    # (a) thước đo trên ví dụ tính tay
    m = metrics_from_order(np.array([[3, 1, 2, 0]]), [{1: 2, 2: 1}], np.array([2]),
                           np.array([2 / math.log2(2) + 1 / math.log2(3)]))
    assert m["hit1"][0] == 0 and abs(m["mrr"][0] - 0.5) < 1e-12 and m["rec1"][0] == 0 and m["rec3"][0] == 1 and m["all5"][0] == 1
    assert abs(m["nd10"][0] - (2 / math.log2(3) + 1 / math.log2(4)) / (2 + 1 / math.log2(3))) < 1e-12
    assert abs(m["rprec"][0] - 0.5) < 1e-12 and abs(m["ap"][0] - (0.5 + 2 / 3) / 2) < 1e-12
    m = metrics_from_order(np.array([[0, 1]]), [{5: 1}], np.array([1]), np.array([1.0]))           # trang đúng ngoài danh sách
    assert m["rec100"][0] == 0 and m["all100"][0] == 0 and m["mrr"][0] == 0
    # (b) điểm toàn kho == qmvu.page_scores(sim_matrix) ; biến thể T = I, T trung bình
    g = torch.Generator().manual_seed(0)
    qp = torch.nn.functional.normalize(torch.randn(1, 7, 128, generator=g), dim=-1)
    qm = torch.ones(1, 7, dtype=torch.bool)
    qm[0, -2:] = False
    qp = qp * qm[..., None]
    U, V = torch.randn(1, 128, 128, generator=g) / 8, torch.randn(1, 128, 128, generator=g) / 8
    D = torch.nn.functional.normalize(torch.randn(1, 5, 9, 128, generator=g), dim=-1)
    Dm = torch.ones(1, 5, 9, dtype=torch.bool)
    Dm[0, 2, -4:] = False
    ref = qmvu.page_scores(qmvu.sim_matrix(qp, U, V, D, Dm), qm)[0]
    got = full_scores(qp[0], qm[0], U[0] @ V[0].T, D[0], Dm[0], chunk=2)
    assert torch.allclose(ref, got, atol=1e-5), (ref, got)
    I = torch.eye(128)[None]
    assert torch.allclose(qmvu.page_scores(qmvu.sim_matrix(qp, I, I, D, Dm), qm)[0], full_scores(qp[0], qm[0], torch.eye(128), D[0], Dm[0]), atol=1e-5)
    T2 = U[0] @ V[0].T
    Yn = normalized_pages(T2, D[0], chunk=2)
    both = full_scores_shared(torch.cat([qp, qp.flip(1)]), torch.cat([qm, qm.flip(1)]), Yn, Dm[0], chunk=3)
    assert torch.allclose(both[0], got, atol=1e-5) and torch.allclose(both[1], full_scores(qp[0].flip(0), qm[0].flip(0), T2, D[0], Dm[0]), atol=1e-5)
    rm = np.zeros((1, 6), np.float32)
    rm[0, 1], rm[0, 2] = 2, 1
    a1 = metrics_from_order(np.array([[3, 1, 2, 0]]), [{1: 2, 2: 1}], np.array([2]), np.array([1.0]))
    a2 = metrics_from_order(np.array([[3, 1, 2, 0]]), None, np.array([2]), np.array([1.0]), rm)
    assert all(np.allclose(a1[k], a2[k]) for k in a1)
    Tb = torch.randn(128, 128, generator=g) / 8
    assert torch.allclose(qmvu.page_scores(qmvu.sim_matrix(qp, Tb[None], I, D, Dm), qm)[0], full_scores(qp[0], qm[0], Tb, D[0], Dm[0]), atol=1e-5)
    # (c) luật hai phía: cài một nhóm ít hại và một nhóm hại nặng
    rng = np.random.default_rng(0)
    n = 6000
    lang = rng.choice(["english", "french", "german"], n)
    gap = rng.random(n)
    cl = np.arange(n) // 3
    y = rng.normal(-0.02, 0.05, n) + np.where(lang == "english", 0.03, 0) + np.where((lang == "german") & (gap > 0.5), -0.04, 0)
    df = pd.DataFrame(dict(model="m", corpus="c", lang=lang, m0_gap12=gap, qtype=[["x"]] * n, ctype=[["t"]] * n, cluster=cl,
                           split=np.where(cl % 2 == 0, *HALVES), d_nd10=y, d_rec10=y, d_hit1=y, d_all10=y))
    R = search_rules_2side(df, min_n=200, min_cl=20, top=3)
    assert R["ít hại hơn"][0]["rule"] == "lang == english", R["ít hại hơn"][0]["rule"]
    assert "lang == german" in R["hại nặng hơn"][0]["rule"] and "m0_gap12 > P50" in R["hại nặng hơn"][0]["rule"], R["hại nặng hơn"][0]
    import json
    V_ = validate_rules_2side(df, json.loads(json.dumps(qa._json_safe(R))), n_boot=100)
    assert V_.iloc[0]["xác nhận"] and abs(V_.iloc[0]["θ kiểm chứng"] - 100 * 0.03 * 1.5 / 1) < 2.5
    assert abs(holm([0.01, 0.04, 0.03])[1] - 0.06) < 1e-12
    # (d) hồi quy: hệ số cài sẵn; trong-cùng-câu loại được hiệu ứng riêng của câu hỏi
    q = np.repeat(np.arange(1000), 3)
    lg = np.tile(["english", "french", "german"], 1000)
    eff = rng.normal(0, 5, 1000)[q]                                       # hiệu ứng riêng câu hỏi (gây nhiễu)
    yy = (eff + np.where(lg == "french", -2.0, 0) + rng.normal(0, 0.5, 3000)) / 100
    d2 = pd.DataFrame(dict(lang=lg, qgroup=q, cluster=q, d_nd10=yy, n_tok=rng.integers(5, 40, 3000), m0_s1=rng.random(3000),
                           m0_std=rng.random(3000), m0_gap12=rng.random(3000)))
    t, nn, G = regress(d2, fe=True)
    assert abs(t.loc["ngôn ngữ = french (so với english)", "hệ số"] + 2.0) < 0.15 and G == 1000
    # (e) phân loại mảnh từ
    assert token_class("Query", 0, 20, 3) == "tiền tố" and token_class("x", 15, 20, 3) == "đệm (aug)"
    assert token_class("␣2023", 5, 20, 3) == "số" and token_class("␣de", 5, 20, 3) == "hư từ / mảnh ngắn"
    assert token_class("␣revenue", 5, 20, 3) == "từ nội dung" and token_class("?", 5, 20, 3) == "dấu câu"
    return "QMVU why selftest OK (thước đo, điểm toàn kho = sim_matrix, biến thể T, luật hai phía + Holm, hồi quy cụm/trong câu, mảnh từ)"
