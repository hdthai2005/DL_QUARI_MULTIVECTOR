"""MMDocIR (arXiv 2501.08828): chấm M0 và các kính đã train (output notebook 18) trên bộ test MMDocIR, đúng cách chấm của paper.

Cách chấm của MMDocIR (đã đọc code github.com/mmdocrag/mmdocir: encode.py, search.py, metric_eval.py):
  - mỗi câu hỏi CHỈ tìm trong các trang của tài liệu chứa nó: `page_vecs = encoded_page[start_pid:end_pid + 1]`,
    với page_indices = [start, end] (gồm cả end) là chỉ số dòng trong MMDocIR_pages.parquet;
  - page_id của câu hỏi = vị trí trang TRONG tài liệu (đếm từ 0);
  - Recall@k = |top-k ∩ trang đúng| / |trang đúng| (top-k xếp ổn định theo điểm giảm dần, như `top_k_indices`);
  - macro = trung bình đều 10 lĩnh vực (mỗi lĩnh vực = TB các câu của nó), micro = TB mọi câu.
Paper dùng ColPali v1.1 / ColQwen2 v1.0; ở đây là ColPali v1.3 / ColQwen2.5 v0.2 / ColSmol-256M (chỉ so gần đúng với paper).

Notebook 25 đổi dữ liệu sang định dạng BEIR giống ViDoRe v3 (corpus/ queries/ qrels/), nên encode dùng lại nguyên
`vidore_bl.run_model` (cùng prefix "Query: ", cùng dtype, cùng cách giữ token như notebook 11).
Notebook 26 chấm kính bằng đúng công thức `qmv_update.net_score` (như notebook 18), ứng viên = mọi trang của tài liệu.
"""
from __future__ import annotations

import ast
import json
import math
import os
import time

import numpy as np
import torch

import vidore_bl as bl
import qmv_update as qmvu

VERSION = 1
CORPUS = "mmdocir"
DOMAINS = ["Research report / Introduction", "Administration/Industry file", "Tutorial/Workshop", "Academic paper",
           "Brochure", "Financial report", "Guidebook", "Government", "Laws", "News"]      # đúng chuỗi trong metric_eval.py
N_DOCS, N_QUESTIONS, N_PAGES = 313, 1658, 20395
# Bảng 5 của paper (page-level, Recall@k, macro / micro), chỉ để tham khảo: model khác phiên bản
PAPER = {"ColPali v1.1 (paper)": dict(macro=dict(R1=53.0, R3=74.7, R5=80.8), micro=dict(R1=52.7, R3=75.0, R5=81.0)),
         "DSE-docmatix (paper)": dict(macro=dict(R1=50.2, R3=71.4, R5=79.5), micro=dict(R1=50.1, R3=71.8, R5=80.1)),
         "Col-Phi3 (paper, train MMDocIR)": dict(macro=dict(R1=57.0, R3=76.3, R5=82.2), micro=dict(R1=57.1, R3=76.8, R5=83.0))}
VARIANTS = ["QT_tau07_s0"]                       # 2026-12-12: user chỉ chạy QT (bỏ TA và các biến thể khác của nb18)
OLD_QMVU = ["QMVU_s0", "QMVU_s1", "QMVU_s2"]      # QMVU cũ τ0,02 (output notebook 13), giữ làm mốc so; chấm checkpoint REF_CK
REF_CK = {"colqwen2.5": "last", "colpali": "best", "colsmol": "best"}       # như notebook 19 / 22
KS = (1, 3, 5, 10)
METRICS = ["R1", "R3", "R5", "R10", "hit1", "nd10", "mrr"]
EPS = 1e-9
log = bl.log


# ---------------------------------------------------------------------------
# Nhãn loại bằng chứng (trường "type" của câu hỏi). Hai bộ nhãn trong dữ liệu:
#   MMLongBench-Doc: list trong chuỗi, ví dụ "['Chart', 'Pure-text (Plain-text)']"
#   DocBench: "text-only", "multimodal-t" (bảng), "multimodal-f" (hình), "meta-data"
# Gộp nhóm (để nối với hàng 1 / hàng 2 của phần ViDoRe) là cách chia của mình, ghi rõ khi báo cáo.
# ---------------------------------------------------------------------------
def evidence(type_raw):
    t = str(type_raw).strip()
    labels = [str(x) for x in ast.literal_eval(t)] if t.startswith("[") else [t]
    f = dict(ev_table=any(x in ("Table", "multimodal-t") for x in labels),
             ev_chart="Chart" in labels,
             ev_figure=any(x in ("Figure", "multimodal-f") for x in labels),
             ev_text=any(x in ("Pure-text (Plain-text)", "Generalized-text (Layout)", "text-only") for x in labels),
             ev_layout="Generalized-text (Layout)" in labels,
             ev_meta="meta-data" in labels,
             ev_source="DocBench" if not t.startswith("[") else "MMLongBench-Doc")
    if f["ev_table"]:
        g = "Bảng"
    elif f["ev_chart"] or f["ev_figure"]:
        g = "Biểu đồ / hình"
    elif f["ev_text"]:
        g = "Chữ"
    elif f["ev_meta"]:
        g = "Thông tin tài liệu (meta-data)"
    else:
        g = "Không ghi"
    f["ev_group"] = g
    return f


def _stem(name):
    return name[:-4] if str(name).lower().endswith(".pdf") else str(name)


def load_annotations(path):
    """-> (docs, Q). Q: DataFrame một dòng / câu hỏi, theo đúng thứ tự file (qidx 0..1657)."""
    import pandas as pd
    docs = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    rows = []
    for di, d in enumerate(docs):
        a, b = int(d["page_indices"][0]), int(d["page_indices"][1])
        for qa in d["questions"]:
            gold = sorted({int(x) for x in qa["page_id"]})
            rows.append(dict(qidx=len(rows), doc_idx=di, doc_name=d["doc_name"], domain=d["domain"], question=qa["Q"],
                             type_raw=str(qa.get("type", "")), page_start=a, page_end=b, n_pages=b - a + 1,
                             gold=gold, n_gold=len(gold), **evidence(qa.get("type", ""))))
    return docs, pd.DataFrame(rows)


def check_annotations(docs, Q):
    """Các bất biến mà code chấm của paper ngầm giả định. Trả về dict kiểm tra (assert nếu sai)."""
    rng = sorted((int(d["page_indices"][0]), int(d["page_indices"][1])) for d in docs)
    assert rng[0][0] == 0 and all(b[0] == a[1] + 1 for a, b in zip(rng, rng[1:])), "khoảng trang các tài liệu không liền nhau"
    assert set(Q["domain"]) <= set(DOMAINS), f"lĩnh vực lạ: {set(Q['domain']) - set(DOMAINS)}"
    bad = int(sum(any(p < 0 or p >= n for p in g) for g, n in zip(Q["gold"], Q["n_pages"])))
    assert bad == 0 and (Q["n_gold"] > 0).all(), f"{bad} câu có trang đúng ngoài tài liệu / không có trang đúng"
    return dict(docs=len(docs), questions=len(Q), pages=rng[-1][1] + 1, gold_per_q=float(Q["n_gold"].mean()),
                domains={k: int(v) for k, v in Q["domain"].value_counts().items()},
                ev_group={k: int(v) for k, v in Q["ev_group"].value_counts().items()})


# ---------------------------------------------------------------------------
# Notebook 25: đổi sang định dạng BEIR (như ViDoRe v3) để encode bằng vidore_bl.run_model
# ---------------------------------------------------------------------------
def convert_to_beir(pages_parquet, ann_path, out_dir, rows_per_file=1000, img_col="image_binary"):
    """corpus/corpus-xxxxx.parquet (corpus_id = chỉ số dòng toàn cục, image = {bytes, path}), queries/queries.parquet
    (query_id = qidx, language = english), qrels/qrels.parquet (corpus_id = page_start + page_id, score 1),
    questions.pkl (bảng Q), page_hashes.npy (sha1 ảnh, để kiểm trùng), audit.json. Kiểm (nếu parquet có cột): mọi dòng trong
    khoảng trang của tài liệu có doc_name = tên tài liệu (bỏ đuôi .pdf), domain đúng, passage_id = vị trí trang trong tài liệu
    (đã thấy trên dữ liệu thật 2026-12-12: khớp cả 20.395 dòng)."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    docs, Q = load_annotations(ann_path)
    audit = check_annotations(docs, Q)
    for s in ("corpus", "queries", "qrels"):
        os.makedirs(os.path.join(out_dir, s), exist_ok=True)
    pf = pq.ParquetFile(pages_parquet)
    cols = pf.schema_arrow.names
    assert img_col in cols, f"parquet không có cột {img_col}: {cols}"
    chk = [c for c in ("doc_name", "domain", "passage_id") if c in cols]
    want = {c: np.empty(audit["pages"], dtype=object) for c in chk}
    for d in docs:
        a, b = int(d["page_indices"][0]), int(d["page_indices"][1])
        if "doc_name" in want:
            want["doc_name"][a:b + 1] = _stem(d["doc_name"])
        if "domain" in want:
            want["domain"][a:b + 1] = d["domain"]
        if "passage_id" in want:
            want["passage_id"][a:b + 1] = [str(i) for i in range(b - a + 1)]
    g, part, buf_id, buf_img, hashes = 0, 0, [], [], []
    mism = {c: 0 for c in chk}
    img_t = pa.struct([("bytes", pa.binary()), ("path", pa.string())])

    def flush():
        nonlocal part, buf_id, buf_img
        if buf_id:
            t = pa.table({"corpus_id": pa.array(buf_id, pa.int64()), "image": pa.array(buf_img, img_t)})
            pq.write_table(t, os.path.join(out_dir, "corpus", f"corpus-{part:05d}.parquet"))
            part, buf_id, buf_img = part + 1, [], []

    for rb in pf.iter_batches(batch_size=256, columns=[img_col] + chk):
        ims = rb.column(img_col).to_pylist()
        meta = {c: rb.column(c).to_pylist() for c in chk}
        for j, im in enumerate(ims):
            assert g < audit["pages"], "parquet nhiều dòng hơn khoảng trang của annotations"
            b = im["bytes"] if isinstance(im, dict) else im
            for c in chk:
                v = meta[c][j]
                v = _stem(v) if c == "doc_name" else str(v)
                mism[c] += v != want[c][g]
            hashes.append(qmvu.bytes_hash(b))
            buf_id.append(g)
            buf_img.append({"bytes": b, "path": f"{g}.jpg"})
            g += 1
            if len(buf_id) == rows_per_file:
                flush()
    flush()
    assert g == audit["pages"], f"parquet có {g} dòng, annotations cần {audit['pages']}"
    assert not any(mism.values()), f"số dòng lệch {mism} so với page_indices -> thứ tự dòng không như code của paper"
    pq.write_table(pa.table({"query_id": pa.array(Q["qidx"].tolist(), pa.int64()), "query": Q["question"].tolist(),
                             "language": ["english"] * len(Q)}), os.path.join(out_dir, "queries", "queries.parquet"))
    qi, ci = [], []
    for r in Q.itertuples():
        for p in r.gold:
            qi.append(r.qidx)
            ci.append(r.page_start + p)
    pq.write_table(pa.table({"query_id": pa.array(qi, pa.int64()), "corpus_id": pa.array(ci, pa.int64()),
                             "score": pa.array([1] * len(qi), pa.int64())}), os.path.join(out_dir, "qrels", "qrels.parquet"))
    Q.to_pickle(os.path.join(out_dir, "questions.pkl"))
    np.save(os.path.join(out_dir, "page_hashes.npy"), np.asarray(hashes))
    audit.update(version=VERSION, row_checks=chk, corpus_files=part, columns=cols)
    qmvu.write_json(os.path.join(out_dir, "audit.json"), audit)
    with open(os.path.join(out_dir, "DONE.json"), "w") as fh:
        json.dump(dict(version=VERSION, pages=g, questions=len(Q)), fh)
    return audit


def make_subset(data_dir, n_docs, out_dir):
    """Bản nhỏ (chạy thử SMOKE / mô phỏng): n_docs tài liệu đầu theo thứ tự trang (trang 0..limit−1, id trang giữ nguyên),
    câu hỏi đánh số lại 0..n−1 theo đúng thứ tự cũ."""
    import shutil
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    import pandas as pd
    Q = pd.read_pickle(os.path.join(data_dir, "questions.pkl"))
    starts = sorted(Q["page_start"].unique())
    limit = int(Q.loc[Q["page_start"].isin(starts[:n_docs]), "page_end"].max()) + 1
    q = Q[Q["page_end"] < limit].copy().reset_index(drop=True)
    old2new = dict(zip(q["qidx"], range(len(q))))
    q["qidx"] = range(len(q))
    for s in ("corpus", "queries", "qrels"):
        os.makedirs(os.path.join(out_dir, s), exist_ok=True)
    t = pa.concat_tables([pq.read_table(f) for f in bl._parquets(data_dir, "corpus")])
    t = t.filter(pc.less(t.column("corpus_id"), limit))
    pq.write_table(t, os.path.join(out_dir, "corpus", "corpus-00000.parquet"))
    pq.write_table(pa.table({"query_id": pa.array(q["qidx"].tolist(), pa.int64()), "query": q["question"].tolist(),
                             "language": ["english"] * len(q)}), os.path.join(out_dir, "queries", "queries.parquet"))
    qr = pq.read_table(bl._parquets(data_dir, "qrels")[0]).to_pandas()
    qr = qr[qr["query_id"].isin(old2new)].copy()
    qr["query_id"] = qr["query_id"].map(old2new)
    pq.write_table(pa.Table.from_pandas(qr, preserve_index=False), os.path.join(out_dir, "qrels", "qrels.parquet"))
    q.to_pickle(os.path.join(out_dir, "questions.pkl"))
    np.save(os.path.join(out_dir, "page_hashes.npy"), np.load(os.path.join(data_dir, "page_hashes.npy"))[:limit])
    for f in ("audit.json", "DONE.json", "overlap.json"):
        if os.path.isfile(os.path.join(data_dir, f)):
            shutil.copy2(os.path.join(data_dir, f), os.path.join(out_dir, f))
    return out_dir, len(q), limit


def find_data(roots=("/kaggle/input",)):
    """Thư mục output notebook 25 (mmdocir_beir/ có corpus/ queries/ qrels/ DONE.json)."""
    hits = [os.path.dirname(p) for p in bl.find_paths(os.path.join("mmdocir_beir", "DONE.json"), roots, max_depth=5, kind="file")]
    return hits[0] if hits else None


def overlap_check(data_dir, Q, manifest):
    """Trùng KHỚP CHÍNH XÁC giữa bộ test MMDocIR và dữ liệu train của kính (manifest notebook 12): hash ảnh (sha1 byte ảnh)
    và câu hỏi (qmv_update.norm_query). Không bắt trùng gần đúng (ảnh mã hoá lại thì không thấy)."""
    H = np.load(os.path.join(data_dir, "page_hashes.npy"))
    th = {p["hash"] for p in manifest["pages"]}
    tq = {qmvu.norm_query(q["text"]) for q in manifest["queries"]}
    page_hit = np.array([h in th for h in H])
    q_hit = np.array([qmvu.norm_query(t) in tq for t in Q["question"]])
    docs_hit = set(Q.loc[q_hit, "doc_idx"])
    for r in Q.itertuples():
        if page_hit[r.page_start:r.page_end + 1].any():
            docs_hit.add(r.doc_idx)
    return dict(pages_same_image=int(page_hit.sum()), questions_same_text=int(q_hit.sum()), docs_affected=sorted(int(x) for x in docs_hit))


# ---------------------------------------------------------------------------
# Notebook 26: chấm trong từng tài liệu
# ---------------------------------------------------------------------------
def find_nb18_runs(model, roots=("/kaggle/input",)):
    """{tên: thư mục qmvu_runs/<model>/runs/<tên>}: QT_tau07_s0 (output notebook 18) và QMVU_s0..2 τ0,02 (output notebook 13,
    nếu gắn). Cần ít nhất best.pt hoặc last.pt."""
    out, notes = {}, []
    for n in VARIANTS + OLD_QMVU:
        hits = []
        for ck in ("best.pt", "last.pt"):
            hits += [os.path.dirname(p) for p in bl.find_paths(os.path.join("qmvu_runs", model, "runs", n, ck), roots,
                                                                max_depth=5, kind="file")]
        hits = sorted(set(hits))
        if len(hits) > 1:
            notes.append(f"{model}/{n}: thấy {len(hits)} bản, dùng {hits[0]} (chỉ nên gắn MỘT output notebook 18 / 13 cho mỗi model)")
        if hits:
            out[n] = hits[0]
    return out, notes


def identity_net(mcfg):
    """Kính T = I, q′ = q (TA với dU = dV = 0): cùng đường chấm với kính, cho điểm M0."""
    net = qmvu.build_net("TA", torch.eye(128), mcfg)
    return net


def load_net(kind, path, mcfg):
    st = torch.load(path, map_location="cpu", weights_only=False)
    net = qmvu.build_net(kind, torch.eye(128), mcfg)        # P là buffer, nạp lại từ checkpoint
    net.load_state_dict(st["model"])
    return net, dict(step=st.get("step"), val=st.get("val"))


@torch.no_grad()
def doc_scores(nets, qf, pf, Q, device, amp=None, qb=8, page_chunk=192, raw=True):
    """Điểm của từng câu hỏi trên MỌI trang của tài liệu chứa nó.
    nets: {tên: net} (chấm bằng qmv_update.net_score, như notebook 18); raw=True thêm "M0raw" = MaxSim tích vô hướng
    (TB theo token câu hỏi) để đối chiếu. qf / pf: qmv_update.Flat của câu hỏi / trang (thứ tự = qidx / chỉ số dòng).
    Trả về {tên: list mảng float32 [n_pages của tài liệu]} theo thứ tự Q."""
    out = {n: [None] * len(Q) for n in list(nets) + (["M0raw"] if raw else [])}
    for n in nets.values():
        n.eval()
    use_amp = amp is not None and torch.device(device).type == "cuda"
    for (a, b), g in Q.groupby(["page_start", "page_end"], sort=False):
        pages = list(range(int(a), int(b) + 1))
        P, M, _ = pf.pad(pages, device)                                  # [n, L, 128] float32
        qids = g["qidx"].tolist()
        for s in range(0, len(qids), qb):
            ids = qids[s:s + qb]
            Qb, Qm, Qt = qf.pad(ids, device)
            B = len(ids)
            for name, net in nets.items():
                with torch.autocast("cuda", dtype=amp, enabled=use_amp):
                    o = net(Qb, Qm, Qt)
                S = torch.cat([qmvu.net_score(net, o, P[c:c + page_chunk][None].expand(B, -1, -1, -1),
                                              M[c:c + page_chunk][None].expand(B, -1, -1), Qm)
                               for c in range(0, len(pages), page_chunk)], 1).float().cpu().numpy()
                for k, qi in enumerate(ids):
                    out[name][qi] = S[k].astype(np.float32)
            if raw:
                w = Qm.float() / Qm.float().sum(-1, keepdim=True).clamp_min(1.0)
                parts = []
                for c in range(0, len(pages), page_chunk):
                    s_ = torch.einsum("bmd,pnd->bpmn", Qb, P[c:c + page_chunk])
                    s_ = s_.masked_fill(~M[c:c + page_chunk][None, :, None, :], float("-inf")).amax(-1)
                    parts.append((s_ * w[:, None, :]).sum(-1))
                S = torch.cat(parts, 1).cpu().numpy()
                for k, qi in enumerate(ids):
                    out["M0raw"][qi] = S[k].astype(np.float32)
        del P, M
    assert all(all(x is not None for x in v) for v in out.values()), "thiếu điểm của một số câu hỏi"
    return out


def query_metrics(s, gold):
    """Một câu hỏi: s = điểm các trang của tài liệu, gold = vị trí trang đúng (trong tài liệu). Xếp ổn định theo điểm giảm dần
    (như top_k_indices của paper: hoà điểm thì trang đứng trước thắng)."""
    order = np.argsort(-np.asarray(s, dtype=np.float64), kind="stable")
    G = set(int(x) for x in gold)
    r = {f"R{k}": len(set(order[:k].tolist()) & G) / len(G) for k in KS}
    r["hit1"] = float(int(order[0]) in G)
    dcg = sum(1.0 / math.log2(i + 2) for i, p in enumerate(order[:10]) if int(p) in G)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(10, len(G))))
    r["nd10"] = dcg / idcg
    first = next(i for i, p in enumerate(order) if int(p) in G)
    r["mrr"] = 1.0 / (first + 1)
    r["rank1"] = first + 1
    return r


def per_query_table(model, scores, Q):
    """DataFrame dài: một dòng / (phương pháp, câu hỏi), các cột thước đo (thang 0–1)."""
    import pandas as pd
    rows = []
    for name, lst in scores.items():
        for r, s in zip(Q.itertuples(), lst):
            rows.append(dict(model=model, method=name, qidx=r.qidx, **query_metrics(s, r.gold)))
    return pd.DataFrame(rows)


def paper_table(PQ, Q, methods, metrics=("R1", "R3", "R5")):
    """Bảng kiểu Bảng 5 của paper: Recall@k macro (TB đều 10 lĩnh vực) / micro (TB mọi câu), thang 0–100."""
    import pandas as pd
    dom = Q.set_index("qidx")["domain"]
    rows = []
    for m in methods:
        t = PQ[PQ["method"] == m].set_index("qidx")
        d = dom.loc[t.index]
        r = {"phương pháp": m}
        for k in metrics:
            r[f"{k} macro"] = 100 * float(np.mean([t.loc[d.values == x, k].mean() for x in DOMAINS if (d.values == x).any()]))
            r[f"{k} micro"] = 100 * float(t[k].mean())
        rows.append(r)
    for name, v in PAPER.items():
        rows.append({"phương pháp": name, **{f"{k} {a}": v[a].get(k, np.nan) for k in metrics for a in ("macro", "micro")}})
    return pd.DataFrame(rows).set_index("phương pháp")


def cluster_ci(d, cl, n_boot=2000, seed=0):
    """TB và CI95 bootstrap theo cụm (cụm = tài liệu)."""
    codes, inv = np.unique(cl, return_inverse=True)
    s_ = np.bincount(inv, d, minlength=len(codes))
    n_ = np.bincount(inv, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    ms = []
    for a in range(0, n_boot, 200):
        idx = rng.integers(0, len(codes), size=(min(200, n_boot - a), len(codes)))
        ms.append(s_[idx].sum(1) / n_[idx].sum(1))
    ms = np.concatenate(ms)
    return float(s_.sum() / n_.sum()), float(np.quantile(ms, 0.025)), float(np.quantile(ms, 0.975))


def delta_table(PQ, Q, pairs, metrics=("R1", "R3", "R5", "hit1", "nd10", "mrr"), n_boot=2000, sel=None):
    """Δ (thang 0–100) của các cặp (tên, mới, gốc): TB mọi câu (micro), CI theo cụm tài liệu, thắng/thua/hoà; Δ macro (TB đều
    10 lĩnh vực, không có CI)."""
    import pandas as pd
    Qi = Q.set_index("qidx")
    rows = []
    for lab, new, ref in pairs:
        a = PQ[PQ["method"] == ref].set_index("qidx")
        b = PQ[PQ["method"] == new].set_index("qidx")
        if not len(a) or not len(b):
            continue
        idx = a.index if sel is None else a.index[np.asarray(sel)[a.index]]
        cl, dm = Qi.loc[idx, "doc_idx"].values, Qi.loc[idx, "domain"].values
        for k in metrics:
            d = (b.loc[idx, k] - a.loc[idx, k]).values.astype(float)
            mu, lo, hi = cluster_ci(d, cl, n_boot)
            W, L = int((d > EPS).sum()), int((d < -EPS).sum())
            mac = float(np.mean([d[dm == x].mean() for x in DOMAINS if (dm == x).any()]))
            rows.append({"so sánh": lab, "thước đo": k, "số câu": len(d), "gốc": 100 * float(a.loc[idx, k].mean()),
                         "mới": 100 * float(b.loc[idx, k].mean()), "Δ (micro)": 100 * mu,
                         "CI95 theo tài liệu": f"[{100 * lo:+.2f}; {100 * hi:+.2f}]", "Δ (macro)": 100 * mac,
                         "thắng/thua/hoà": f"{W}/{L}/{len(d) - W - L}", "_lo": lo, "_hi": hi, "_W": W, "_L": L})
    return pd.DataFrame(rows)


def save_scores(path, scores):
    """Điểm thô: với mỗi phương pháp, nối điểm các câu theo thứ tự Q + offsets."""
    arrs = {}
    for name, lst in scores.items():
        off = np.zeros(len(lst) + 1, np.int64)
        off[1:] = np.cumsum([len(x) for x in lst])
        arrs[f"{name}__S"] = np.concatenate(lst).astype(np.float32)
        arrs[f"{name}__off"] = off
    np.savez_compressed(path, **arrs)


def load_scores(path):
    z = np.load(path)
    names = sorted({k.rsplit("__", 1)[0] for k in z.files})
    return {n: [z[f"{n}__S"][a:b] for a, b in zip(z[f"{n}__off"][:-1], z[f"{n}__off"][1:])] for n in names}


# ---------------------------------------------------------------------------
# Tự kiểm
# ---------------------------------------------------------------------------
def _paper_recall(scores, gold, k):
    """Chép đúng logic metric_eval.py (top_k_indices + recall)."""
    idx = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
    top = [i for i, _ in (idx[:k] if k <= len(scores) else idx)]
    return len(set(top) & set(gold)) / len(gold)


def selftest():
    import tempfile
    import pandas as pd
    rng = np.random.default_rng(0)
    # 1) Recall@k khớp metric_eval.py, kể cả khi có điểm hoà và tài liệu ít trang hơn k
    for _ in range(300):
        n = int(rng.integers(3, 30))
        s = np.round(rng.normal(size=n), 1).astype(np.float32)
        gold = sorted(set(rng.integers(0, n, size=int(rng.integers(1, 4))).tolist()))
        m = query_metrics(s, gold)
        for k in (1, 3, 5, 10):
            assert abs(m[f"R{k}"] - _paper_recall(s.tolist(), gold, k)) < 1e-12, (s, gold, k)
        assert m["hit1"] == float(m["rank1"] == 1)
        assert (0 < m["nd10"] <= 1 + 1e-12) if m["rank1"] <= 10 else m["nd10"] == 0
    m = query_metrics(np.array([0.1, 0.9, 0.5]), [2])
    assert m["R1"] == 0 and m["R3"] == 1 and m["rank1"] == 2 and abs(m["nd10"] - 1 / math.log2(3)) < 1e-12
    # 2) nhãn loại bằng chứng
    assert evidence("['Chart', 'Pure-text (Plain-text)']")["ev_group"] == "Biểu đồ / hình"
    assert evidence("multimodal-t")["ev_group"] == "Bảng" and evidence("text-only")["ev_group"] == "Chữ"
    assert evidence("[]")["ev_group"] == "Không ghi" and evidence("meta-data")["ev_group"].startswith("Thông tin")
    # 3) chấm trong tài liệu: kính khởi tạo (QT, decoder = 0) == M0 (T = I) ≈ MaxSim tích vô hướng; chia khúc không đổi điểm
    nrm = lambda x: torch.nn.functional.normalize(x, dim=-1).half()
    pembs = [nrm(torch.randn(int(rng.integers(3, 9)), 128)) for _ in range(11)]
    qembs = [nrm(torch.randn(int(rng.integers(12, 16)), 128)) for _ in range(5)]
    pf, qf = qmvu.Flat.from_list(pembs), qmvu.Flat.from_list(qembs, qmvu.last10_types(qembs))
    Q = pd.DataFrame(dict(qidx=range(5), doc_idx=[0, 0, 1, 1, 1], page_start=[0, 0, 4, 4, 4], page_end=[3, 3, 10, 10, 10],
                          gold=[[0], [2], [1], [0, 3], [6]], domain=["News"] * 2 + ["Laws"] * 3))
    mc = dict(qmvu.CFG["model"])
    P, _ = torch.linalg.qr(torch.randn(128, 128))
    qt0 = qmvu.build_net("QT", P, mc)
    nets = {"M0": identity_net(mc), "QTinit": qt0}
    s1 = doc_scores(nets, qf, pf, Q, "cpu", qb=2, page_chunk=3)
    s2 = doc_scores(nets, qf, pf, Q, "cpu", qb=8, page_chunk=100)
    for n in s1:
        for x, y in zip(s1[n], s2[n]):
            assert np.allclose(x, y, atol=1e-5)
    for i, r in enumerate(Q.itertuples()):
        assert len(s1["M0"][i]) == r.page_end - r.page_start + 1
        assert np.allclose(s1["M0"][i], s1["QTinit"][i], atol=1e-4)
        assert np.allclose(s1["M0"][i], s1["M0raw"][i], atol=3e-3)
        ref = [float((qembs[i].float() @ pembs[p].float().T).amax(1).mean()) for p in range(r.page_start, r.page_end + 1)]
        assert np.allclose(s1["M0raw"][i], ref, atol=1e-4)
    # 4) bảng theo câu, bảng paper, Δ
    PQ = per_query_table("m", s1, Q)
    T = paper_table(PQ, Q, ["M0", "QTinit"])
    assert np.allclose(T.loc["M0"].values, T.loc["QTinit"].values)
    D = delta_table(PQ, Q, [("QTinit − M0", "QTinit", "M0")], n_boot=50)
    assert np.allclose(D["Δ (micro)"].values, 0, atol=1e-6)
    # 5) lưu / đọc điểm
    with tempfile.TemporaryDirectory() as td:
        save_scores(os.path.join(td, "s.npz"), s1)
        s3 = load_scores(os.path.join(td, "s.npz"))
        assert all(np.array_equal(x, y) for n in s1 for x, y in zip(s1[n], s3[n]))
        # 6) đổi định dạng: tài liệu mô phỏng 2 tài liệu, 5 trang
        _selftest_convert(td)
    return "mmdocir selftest OK (Recall@k == metric_eval.py, nhãn bằng chứng, chấm trong tài liệu, M0 == kính khởi tạo, " \
           "định dạng BEIR)"


def _selftest_convert(td):
    import io
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image

    def jpg(c):
        b = io.BytesIO()
        Image.new("RGB", (8, 8), (c, 0, 0)).save(b, format="JPEG")
        return b.getvalue()
    names = ["a"] * 2 + ["b"] * 3
    pq.write_table(pa.table({"doc_name": names, "domain": ["News"] * 2 + ["Laws"] * 3, "passage_id": ["0", "1", "0", "1", "2"],
                             "image_binary": [jpg(10 * i) for i in range(5)]}), os.path.join(td, "p.parquet"))
    ann = [dict(doc_name="a.pdf", domain="News", page_indices=[0, 1], layout_indices=[0, 0],
                questions=[dict(Q="q one", A="x", page_id=[1], type="['Table']")]),
           dict(doc_name="b.pdf", domain="Laws", page_indices=[2, 4], layout_indices=[0, 0],
                questions=[dict(Q="q two", A="y", page_id=[0, 2], type="text-only")])]
    with open(os.path.join(td, "a.jsonl"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(x) for x in ann))
    out = os.path.join(td, "mmdocir_beir")
    au = convert_to_beir(os.path.join(td, "p.parquet"), os.path.join(td, "a.jsonl"), out, rows_per_file=2)
    assert au["pages"] == 5 and au["corpus_files"] == 3 and au["row_checks"] == ["doc_name", "domain", "passage_id"]
    assert bl.corpus_ids(out) == [str(i) for i in range(5)]
    assert [q["qid"] for q in bl.load_queries(out)] == ["0", "1"]
    assert bl.load_qrels(out) == {"0": {"1": 1}, "1": {"2": 1, "4": 1}}
    sub, nq, lim = make_subset(out, 1, os.path.join(td, "sub"))
    assert (nq, lim) == (1, 2) and bl.corpus_ids(sub) == ["0", "1"] and bl.load_qrels(sub) == {"0": {"1": 1}}
    pq.write_table(pa.table({"doc_name": ["b"] + names[1:], "image_binary": [jpg(1)] * 5}), os.path.join(td, "bad.parquet"))
    try:
        convert_to_beir(os.path.join(td, "bad.parquet"), os.path.join(td, "a.jsonl"), out + "_bad")
        raise RuntimeError("phải báo lỗi thứ tự dòng")
    except AssertionError:
        pass
