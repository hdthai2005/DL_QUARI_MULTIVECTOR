"""QMV-Update — phân tích thắng/thua theo từng câu hỏi (notebook 15).

Câu hỏi: trên toàn bộ ViDoRe v3, QMV-Update kém M0. Vậy có NHÓM câu hỏi nào nó tốt hơn M0 không, nhóm đó có đặc điểm
gì, và đặc điểm đó có khớp với động cơ ban đầu không (đề cương mục 2.3: biểu diễn trang cố định cho mọi câu hỏi;
mục 2.5: khớp giả do lấy max trên hàng trăm ô)?

Định nghĩa
  đúng (Hit@1)     trang xếp hạng 1 có qrels > 0.
  New_Wins         M0 sai, QMVU đúng.   New_Loses: M0 đúng, QMVU sai.
  W3 / L3          thắng / thua ở CẢ 3 seed QMVU (lọc phần thắng-thua do nhiễu của một lần train).
  M0               initial.pt (T = I) chấm bằng cùng code: mốc so sánh như notebook 13/14.
  QMVU s0/s1/s2    best.pt đã train (VERSION 2). ColQwen được train bằng VERSION 1 nên dùng last.pt (như notebook 14).

Chống "chọn theo kết quả" (nếu lấy thẳng New_Wins làm bộ test thì M0 luôn 0%, QMVU luôn 100%):
  1. Chia câu hỏi thành 2 nửa theo nhóm câu hỏi dựng TỪ QRELS (make_groups): không phụ thuộc model, ngôn ngữ hay thứ
     hạng của M0n, nên các bản dịch của một câu hỏi luôn ở cùng nửa và mọi model dùng chung một cách chia.
  2. Nửa KHÁM PHÁ: tìm luật 1–2 điều kiện trên đặc trưng KHÔNG suy ra từ việc M0 đúng/sai (ngôn ngữ, loại câu hỏi,
     loại nội dung, độ chắc của M0 theo điểm, vùng bằng chứng, ...). Chọn theo cận dưới CI95 (theo cụm) của ΔHit@1.
  3. Ghi luật ra file (đóng băng), RỒI mới đo trên nửa KIỂM CHỨNG. Tiêu chí đạt được ghi trước (verdict).

Thống kê: mọi CI và p-value lấy CỤM (các bản dịch + câu hỏi có cùng tập trang đúng) làm đơn vị bốc mẫu, vì 6 bản dịch
của một câu hỏi không độc lập với nhau.

Cơ chế (token-level): với mỗi câu hỏi, lưu cho từng token câu hỏi điểm max và VỊ TRÍ ô ảnh được chọn trên 4 trang
(trang đúng, trang hạng 1 của M0n, trang hạng 1 của chính checkpoint, trang hạng 1 của QMVU_s0). Ánh xạ ô → vùng ảnh
bằng processor thật của từng model, rồi so với bbox bằng chứng của ViDoRe v3: "inbox" = tỉ lệ token khớp vào vùng bằng
chứng. Trang đúng ở đây = gold_best, được chọn theo hạng của M0n khi câu hỏi có nhiều trang đúng -> chỉ dùng cho phần
token-level; phần cơ chế in thêm tập con chỉ có MỘT trang đúng (không phụ thuộc M0n).

VERSION 2 (sửa bản 1, không phải chấm lại): chia nửa, CI/p theo cụm, nhóm so sánh W3/L3, đặc trưng nhãn không phụ thuộc
M0n, đếm trang gần trùng, cách chọn ví dụ, ghi chú tập val đã dùng để chọn checkpoint.

Module này không train, không sửa qmv_update.py / vidore_bl.py.
"""
from __future__ import annotations

import ast
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import time
import traceback
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

import qmv_update as qmvu
import vidore_bl as bl

VERSION = 2
log = bl.log
RUNS = ["QMVU_s0", "QMVU_s1", "QMVU_s2", "TA_s0"]
CKPTS = ["M0"] + RUNS
SEEDS = ["QMVU_s0", "QMVU_s1", "QMVU_s2"]
HALVES = ("khám phá", "kiểm chứng")
SEL = ("gold", "m0n_top1", "own_top1", "ref_top1")   # 4 trang được lưu token-level (ref = hạng 1 của QMVU_s0)
REF = "QMVU_s0"
LABEL = {"colqwen2.5": "ColQwen2.5", "colpali": "ColPali v1.3", "colsmol": "ColSmol-256M"}
N_AUG = 10                                        # token augmentation cuối câu hỏi (đã kiểm ở notebook 12)
MAX_COMP, MIN_COMP = 0.25, 10                     # thành phần dùng để chia nửa: lớn nhất <= 25% số câu hỏi, có >= 10 thành phần
MIN_CL = 30                                       # số cụm tối thiểu của một luật trên nửa khám phá
DUP_TAUS = (0.8, 0.5, 0.3)                        # ngưỡng Jaccard cụm 3 từ để coi hai trang là gần trùng
DUP_EX = 0.3                                      # ví dụ điển hình: trang sai phải KHÔNG gần trùng trang đúng

# Đặc trưng dùng để TÌM LUẬT: không suy ra từ việc M0 xếp trang đúng ở đâu (nếu dùng "M0 sai" làm điều kiện thì
# M0 = 0% trên nhóm theo định nghĩa -> vòng luẩn quẩn). Các đặc trưng có dấu * dùng nhãn (qrels/bbox), tính trên MỌI trang
# đúng của câu hỏi, không dùng thứ hạng của M0: đó là đặc điểm của dữ liệu, không phải kết quả.
RULE_NUM = ["n_tok", "n_rel*", "n_rel_docs*", "box_area*", "n_boxes*", "md_len*", "m0_gap12", "m0_std", "m0_s1"]
RULE_BOOL = ["has_digit", "multi_rel*"]
RULE_CAT = ["lang", "corpus", "fmt"]
RULE_MULTI = ["qtype", "ctype"]
# Chỉ dùng để MÔ TẢ: phụ thuộc thứ hạng của M0, hoặc đo trên trang đúng do M0n chọn (gold_best), hoặc là kết quả của QMVU
DESC_ONLY = ["m0_rank", "m0_margin", "m0_sibling_err", "pull_M0", "gm_M0", "inbox_M0", "nonimg_M0", "box_chance", "lift_M0",
             "d_inbox_Q", "pull_QMVU_s0", "inbox_QMVU_s0", "nonimg_QMVU_s0", "page_ntok"]


def strip_star(f):
    return f.rstrip("*")


# ===========================================================================
# 1. Tìm input
# ===========================================================================
def _find(tail, roots, kind="file"):
    return bl.find_paths(tail, roots, max_depth=4, kind=kind)


def find_checkpoints(model, roots=("/kaggle/input",)):
    """M0 = initial.pt; mỗi run: best.pt nếu là checkpoint ĐÃ train (bước >= 0), không thì last.pt (ColQwen VERSION 1)."""
    out, notes = {}, []

    def one(run, name):
        hits = _find(os.path.join("qmvu_runs", model, "runs", run, name), roots)
        if len(hits) > 1:
            notes.append(f"{run}/{name}: thấy {len(hits)} bản, dùng {hits[0]} (chỉ nên gắn MỘT output notebook 13 cho mỗi model)")
        return hits[0] if hits else None

    for run in RUNS:
        best, last, pick = one(run, "best.pt"), one(run, "last.pt"), None
        if best:
            st = torch.load(best, map_location="cpu", weights_only=False)
            if int(st["step"]) >= 0:
                pick = dict(path=best, file="best", step=int(st["step"]), val=st.get("val"))
            else:
                notes.append(f"{run}: best.pt là checkpoint khởi tạo (VERSION 1) -> dùng last.pt")
        if pick is None and last:
            st = torch.load(last, map_location="cpu", weights_only=False)
            pick = dict(path=last, file="last", step=int(st["step"]), val=st.get("val"))
        if pick:
            out[run] = dict(pick, kind=run.split("_")[0])
    init = None
    for r in RUNS:
        init = one(r, "initial.pt")
        if init:
            break
    if init:
        st = torch.load(init, map_location="cpu", weights_only=False)
        out["M0"] = dict(path=init, file="initial", step=int(st["step"]), kind=st.get("kind", "QMVU"), val=st.get("val"))
    return {k: out[k] for k in CKPTS if k in out}, notes


def find_val_inputs(model, roots=("/kaggle/input",)):
    """Tập val CÙNG phân phối train (5% tách theo tài liệu): vector ở output nb12, val_q/val_cand ở output nb13."""
    done = _find(os.path.join("qmvu_enc", model, "train", "DONE.json"), roots)
    res = _find(os.path.join("qmvu_runs", model, "resources.json"), roots)
    if not done or not res:
        return None
    return dict(train_dir=os.path.dirname(done[0]), resources=res[0])


def find_processor_dir(model, roots=("/kaggle/input",)):
    return bl.find_model_dir(bl.MODELS[model]["adapter"], ("preprocessor_config.json",), roots)


# ===========================================================================
# 2. Metadata ViDoRe v3: loại câu hỏi, loại nội dung, bbox bằng chứng, tài liệu của trang
# ===========================================================================
GROUP_COLS = ("original_query_id", "query_id_original", "source_query_id", "parent_query_id", "translation_of", "query_group")


def as_list(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple, np.ndarray)):
        return [str(v).strip() for v in x if v is not None and str(v).strip()]
    s = str(x).strip()
    if s.startswith("["):
        try:
            return [str(v).strip() for v in ast.literal_eval(s) if str(v).strip()]
        except Exception:
            pass
    return [s] if s else []


def load_v3_meta(root):
    """Trả về dict(Q={qid: text, lang, qtype[], ctype[], fmt, group}, rel={qid: {pid: grade}}, boxes={qid: {pid: [(x1,y1,x2,y2)]}},
    P={pid: doc, pno, md_len}, schema={sub: [cột]})."""
    import pyarrow.parquet as pq
    schema = {s: pq.ParquetFile(bl._parquets(root, s)[0]).schema_arrow.names for s in ("corpus", "queries", "qrels")}
    gcol = next((c for c in GROUP_COLS if c in schema["queries"]), None)
    Q = {}
    for f in bl._parquets(root, "queries"):
        use = [c for c in ("query_id", "query", "language", "query_types", "content_type", "query_format", "answer", "raw_answers", gcol)
               if c and c in schema["queries"]]
        for r in pq.read_table(f, columns=use).to_pylist():
            qid = str(int(r["query_id"]))
            Q[qid] = dict(text=r.get("query") or "", lang=r.get("language") or "", qtype=as_list(r.get("query_types")),
                          ctype=as_list(r.get("content_type")), fmt=str(r.get("query_format") or ""),
                          answer=str(r.get("answer") or ""), raw=str(r.get("raw_answers") or ""),
                          group=None if gcol is None or r.get(gcol) is None else str(r.get(gcol)))
    rel, boxes, rel_ctype = {}, {}, {}
    use = [c for c in ("query_id", "corpus_id", "score", "bounding_boxes", "content_type") if c in schema["qrels"]]
    for f in bl._parquets(root, "qrels"):
        for r in pq.read_table(f, columns=use).to_pylist():
            s = int(r["score"])
            if s <= 0:
                continue
            q, p = str(int(r["query_id"])), str(int(r["corpus_id"]))
            rel.setdefault(q, {})[p] = s
            bb = []
            for b in (r.get("bounding_boxes") or []):
                try:
                    x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
                except (TypeError, KeyError, ValueError):
                    continue
                bb.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
            boxes.setdefault(q, {})[p] = bb
            if r.get("content_type") is not None:
                rel_ctype.setdefault(q, set()).update(as_list(r.get("content_type")))
    for q, cs in rel_ctype.items():                  # loại nội dung: ưu tiên của câu hỏi, không có thì lấy từ qrels
        if q in Q and not Q[q]["ctype"]:
            Q[q]["ctype"] = sorted(cs)
    P = {}
    use = [c for c in ("corpus_id", "doc_id", "page_number_in_doc", "markdown") if c in schema["corpus"]]
    for f in bl._parquets(root, "corpus"):
        for r in pq.read_table(f, columns=use).to_pylist():
            P[str(int(r["corpus_id"]))] = dict(doc=str(r.get("doc_id")), pno=r.get("page_number_in_doc"),
                                               md_len=len(r.get("markdown") or ""))
    return dict(Q=Q, rel=rel, boxes=boxes, P=P, schema=schema, group_col=gcol)


def page_sizes(root, need=None, threads=4):
    """{pid: (w, h)} — chỉ đọc header ảnh (PIL không giải mã toàn ảnh)."""
    import pyarrow.parquet as pq
    from PIL import Image

    def one(f):
        out = {}
        for rb in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["corpus_id", "image"]):
            for cid, im in zip(rb.column("corpus_id").to_pylist(), rb.column("image").to_pylist()):
                pid = str(int(cid))
                if (need is None or pid in need) and im and im.get("bytes"):
                    out[pid] = Image.open(io.BytesIO(im["bytes"])).size
        return out

    res = {}
    with ThreadPoolExecutor(threads) as ex:
        for d in ex.map(one, bl._parquets(root, "corpus")):
            res.update(d)
    return res


def read_pages(root, pids):
    """{pid: PIL.Image} cho một số ít trang (ví dụ minh hoạ)."""
    import pyarrow.parquet as pq
    want, out = set(pids), {}
    for f in bl._parquets(root, "corpus"):
        for rb in pq.ParquetFile(f).iter_batches(batch_size=32, columns=["corpus_id", "image"]):
            for cid, im in zip(rb.column("corpus_id").to_pylist(), rb.column("image").to_pylist()):
                if str(int(cid)) in want and im and im.get("bytes"):
                    out[str(int(cid))] = bl._decode(im["bytes"]).convert("RGB")
        if len(out) == len(want):
            break
    return out


def page_shingles(root):
    """{pid: mảng uint32 đã sắp (mã băm các cụm 3 từ liên tiếp của markdown)} cho mọi trang của corpus."""
    import pyarrow.parquet as pq
    out = {}
    for f in bl._parquets(root, "corpus"):
        for r in pq.read_table(f, columns=["corpus_id", "markdown"]).to_pylist():
            w = re.findall(r"\w+", (r.get("markdown") or "").lower())
            out[str(int(r["corpus_id"]))] = np.unique(np.fromiter(
                (zlib.crc32(" ".join(w[i:i + 3]).encode("utf-8")) for i in range(len(w) - 2)), dtype=np.uint32))
    return out


def jaccard(a, b, min_sh=8):
    """Jaccard của hai tập cụm 3 từ; NaN nếu một trang có quá ít chữ (không kết luận được)."""
    if a is None or b is None or len(a) < min_sh or len(b) < min_sh:
        return np.nan
    k = len(np.intersect1d(a, b, assume_unique=True))
    return k / (len(a) + len(b) - k)


def dup_score(pid, rel_pids, sh):
    """Độ giống chữ lớn nhất giữa trang pid và các trang đúng."""
    v = [jaccard(sh.get(pid), sh.get(p)) for p in rel_pids]
    v = [x for x in v if x == x]
    return max(v) if v else np.nan


def dup_background(SH, META, n=2000, seed=0):
    """Mức nền: độ giống giữa hai trang lấy ngẫu nhiên (cùng corpus) và hai trang khác nhau của cùng một tài liệu."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    rnd, doc = [], []
    for c, sh in SH.items():
        pids = sorted(sh, key=int)
        for a, b in rng.integers(0, len(pids), (n, 2)):
            if a != b:
                rnd.append(jaccard(sh[pids[a]], sh[pids[b]]))
        by = defaultdict(list)
        for p in pids:
            by[META[c]["P"][p]["doc"]].append(p)
        docs = [v for v in by.values() if len(v) >= 2]
        for i in (rng.integers(0, len(docs), n) if docs else []):
            a, b = rng.choice(len(docs[i]), 2, replace=False)
            doc.append(jaccard(sh[docs[i][a]], sh[docs[i][b]]))
    rows = {}
    for k, v in (("hai trang ngẫu nhiên cùng corpus", rnd), ("hai trang ngẫu nhiên cùng tài liệu", doc)):
        v = np.asarray(v, float)
        v = v[~np.isnan(v)]
        if len(v):
            rows[k] = {"số cặp đủ chữ": len(v), "trung vị": np.median(v), "P99": np.quantile(v, 0.99),
                       **{f"% >= {t}": 100 * (v >= t).mean() for t in DUP_TAUS}}
    return pd.DataFrame(rows).T


# ===========================================================================
# 2b. Nhóm câu hỏi: bản dịch, cụm thống kê, chia 2 nửa — CHỈ dùng qrels/metadata, không dùng kết quả của model nào
# ===========================================================================
class _UF:
    def __init__(self, items):
        self.p = {i: i for i in items}

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def join(self, items):
        items = list(items)
        for b in items[1:]:
            ra, rb = self.find(items[0]), self.find(b)
            if ra != rb:
                self.p[rb] = ra

    def comps(self):
        out = defaultdict(list)
        for i in self.p:
            out[self.find(i)].append(i)
        return list(out.values())


def _q_keys(qid, meta):
    """Các khoá có thể nhận ra 'cùng một câu hỏi' giữa các ngôn ngữ."""
    q, rel = meta["Q"][qid], meta["rel"].get(qid, {})
    bx = meta["boxes"].get(qid, {})
    return {"cột nhóm": q.get("group") or None,
            "qrels+bbox": tuple(sorted((p, g, tuple(sorted(bx.get(p, [])))) for p, g in rel.items())) or None,
            "answer": q.get("answer") or None, "raw_answers": q.get("raw") or None,
            "qrels": tuple(sorted(rel.items())) or None}


def make_groups(META):
    """{corpus: dict(qgroup, cluster, pcomp, split, by)} + bảng tóm tắt.
      qgroup   nhóm bản dịch, CHỈ gồm nhóm có đúng một câu cho mỗi ngôn ngữ (không thì None) -> so sánh cặp ngôn ngữ;
      cluster  đơn vị bốc mẫu của CI/p: bản dịch + mọi câu hỏi có cùng tập trang đúng;
      pcomp    thành phần liên thông theo trang đúng chung (cụm thô hơn, để kiểm độ nhạy của CI);
      split    nửa khám phá / kiểm chứng: chia theo thành phần tài liệu, không được thì theo trang, không được thì theo cụm."""
    import pandas as pd
    out, rep = {}, {}
    for c, meta in META.items():
        qids = sorted(meta["Q"], key=int)
        langs = {meta["Q"][q]["lang"] for q in qids}
        keys = {q: _q_keys(q, meta) for q in qids}
        best = None
        for name in ("cột nhóm", "qrels+bbox", "answer", "raw_answers", "qrels"):
            g = defaultdict(list)
            for q in qids:
                if keys[q][name] is not None:
                    g[keys[q][name]].append(q)
            perfect = [v for v in g.values() if len(v) == len(langs) and {meta["Q"][q]["lang"] for q in v} == langs]
            share = len(langs) * len(perfect) / len(qids)
            if best is None or share > best[0] + 1e-9:
                best = (share, name, g, perfect)
        share, name, g, perfect = best
        qgroup = {q: f"{c}|q{min(v, key=int)}" for v in perfect for q in v}
        uf = _UF(qids)
        for v in g.values():
            if len({meta["Q"][q]["lang"] for q in v}) == len(v):              # tránh gộp các câu khác nhau có cùng đáp án
                uf.join(v)
        gr = defaultdict(list)
        for q in qids:
            if keys[q]["qrels"] is not None:
                gr[keys[q]["qrels"]].append(q)
        for v in gr.values():
            uf.join(v)
        clusters = uf.comps()

        def merged(of):
            u = _UF(qids)
            for v in clusters:
                u.join(v)
            by = defaultdict(list)
            for q in qids:
                for x in of(q):
                    by[x].append(q)
            for v in by.values():
                u.join(v)
            return u.comps()

        def big(comps):
            return max(len(v) for v in comps) / len(qids)

        def lab(comps, t):
            return {q: f"{c}|{t}{min(v, key=int)}" for v in comps for q in v}

        pages = merged(lambda q: meta["rel"].get(q, {}))
        docs = merged(lambda q: {meta["P"].get(p, {}).get("doc", p) for p in meta["rel"].get(q, {})})
        for by, comps in (("tài liệu", docs), ("trang", pages), ("cụm câu hỏi", clusters)):
            if by == "cụm câu hỏi" or (len(comps) >= MIN_COMP and big(comps) <= MAX_COMP):
                break
        split, cnt = {}, [0, 0]                                                # thứ tự theo mã băm, xếp vào nửa đang ít hơn
        for v in sorted(comps, key=lambda v: hashlib.md5(f"{c}|{min(v, key=int)}".encode()).hexdigest()):
            h = 0 if cnt[0] <= cnt[1] else 1
            cnt[h] += len(v)
            split.update({q: HALVES[h] for q in v})
        out[c] = dict(qgroup=qgroup, cluster=lab(clusters, "c"), pcomp=lab(pages, "p"), split=split, by=by)
        rep[c] = {"câu hỏi": len(qids), "khoá nhận bản dịch": name, "% câu thuộc nhóm đủ ngôn ngữ": round(100 * share, 1),
                  "số cụm": len(clusters), "cụm lớn nhất": max(map(len, clusters)),
                  "thành phần trang": len(pages), "lớn nhất (trang) %": round(100 * big(pages), 1),
                  "thành phần tài liệu": len(docs), "lớn nhất (tài liệu) %": round(100 * big(docs), 1),
                  "chia theo": by, HALVES[0]: cnt[0], HALVES[1]: cnt[1]}
    return out, pd.DataFrame(rep).T


def label_feats(meta, sizes, grid=64):
    """Đặc trưng từ nhãn của từng câu hỏi, tính trên MỌI trang đúng (không phụ thuộc model, hạng M0n)."""
    t = (np.arange(grid) + 0.5) / grid
    gx, gy = np.meshgrid(t, t)
    out = {}
    for q in meta["Q"]:
        rel = meta["rel"].get(q, {})
        area, nb = [], 0
        for p in rel:
            bb = meta["boxes"].get(q, {}).get(p, [])
            nb += len(bb)
            if bb and p in sizes:
                m = np.zeros((grid, grid), bool)
                for x1, y1, x2, y2 in norm_boxes(bb, *sizes[p]):
                    m |= (gx >= x1) & (gx <= x2) & (gy >= y1) & (gy <= y2)
                area.append(m.mean())
        md = [meta["P"][p]["md_len"] for p in rel if p in meta["P"]]
        out[q] = dict(n_rel=len(rel), multi_rel=len(rel) >= 2, max_grade=max(rel.values()) if rel else 0,
                      n_rel_docs=len({meta["P"].get(p, {}).get("doc") for p in rel}), n_boxes=nb,
                      box_area=float(np.mean(area)) if area else np.nan, md_len=float(np.mean(md)) if md else np.nan)
    return out


# ===========================================================================
# 3. Ánh xạ token trang -> vùng ảnh (dùng processor thật của từng model)
# ===========================================================================
_TILE = re.compile(r"<row_(\d+)_col_(\d+)>")


def layout_from_tokens(model, toks, grid_thw=None, image_token=None):
    """toks: token của trang (đúng thứ tự embedding). Trả về (box [L,4] float32 chuẩn hoá 0..1, NaN nếu không phải
    token ảnh; kind [L] int8: 0 = không phải ảnh, 1 = ô ảnh, 2 = ảnh tổng thể của ColSmol)."""
    L = len(toks)
    box = np.full((L, 4), np.nan, np.float32)
    kind = np.zeros(L, np.int8)
    if image_token is None:
        image_token = {"colpali": "<image>", "colqwen2.5": "<|image_pad|>", "colsmol": "<image>"}[model]
    pos = [i for i, t in enumerate(toks) if t == image_token]
    if not pos:
        raise ValueError("không thấy token ảnh")
    if model == "colpali" or (model != "colsmol" and grid_thw is None):
        g = int(round(math.sqrt(len(pos))))
        assert g * g == len(pos), f"{len(pos)} token ảnh không phải lưới vuông"
        gh = gw = g
    elif model == "colqwen2.5":
        t, h, w = (int(v) for v in np.asarray(grid_thw).reshape(-1)[:3])
        gh, gw = h // 2, w // 2                        # Qwen2.5-VL gộp 2x2 patch 14px -> 1 token
        assert t == 1 and gh * gw == len(pos), f"grid {grid_thw} không khớp {len(pos)} token ảnh"
    if model != "colsmol":
        for k, i in enumerate(pos):
            r, c = divmod(k, gw)
            box[i] = (c / gw, r / gh, (c + 1) / gw, (r + 1) / gh)
            kind[i] = 1
        return box, kind
    # ColSmol (Idefics3): <row_i_col_j> + 64 token (8x8) cho từng ô, rồi <global-img> + 64 token cho cả trang
    cur, tiles, owner = ("global",), {}, {}
    for i, t in enumerate(toks):
        m = _TILE.fullmatch(t)
        if m:
            cur = (int(m.group(1)), int(m.group(2)))
        elif t == "<global-img>":
            cur = ("global",)
        elif t == image_token:
            tiles.setdefault(cur, []).append(i)
            owner[i] = cur
    rows = max([k[0] for k in tiles if k != ("global",)] or [1])
    cols = max([k[1] for k in tiles if k != ("global",)] or [1])
    for key, idx in tiles.items():
        s = int(round(math.sqrt(len(idx))))
        assert s * s == len(idx), f"ô {key}: {len(idx)} token không phải lưới vuông"
        for k, i in enumerate(idx):
            r, c = divmod(k, s)
            if key == ("global",):
                box[i] = (c / s, r / s, (c + 1) / s, (r + 1) / s)
                kind[i] = 2
            else:
                tr, tc = key[0] - 1, key[1] - 1
                box[i] = ((tc + c / s) / cols, (tr + r / s) / rows, (tc + (c + 1) / s) / cols, (tr + (r + 1) / s) / rows)
                kind[i] = 1
    return box, kind


class Layouts:
    """Bộ đệm layout theo kích thước ảnh (layout chỉ phụ thuộc kích thước trang) + token hoá câu hỏi."""

    def __init__(self, model, proc_dir):
        import colpali_engine.models as cem
        self.model = model
        self.proc = getattr(cem, bl.MODELS[model]["proc_cls"]).from_pretrained(proc_dir)
        self.proc.query_prefix = bl.QUERY_PREFIX           # như lúc encode (vidore_bl.Encoder)
        self.image_token = getattr(self.proc, "image_token", None)
        self.cache = {}

    def get(self, w, h):
        from PIL import Image
        key = (int(w), int(h))
        if key not in self.cache:
            b = self.proc.process_images([Image.new("RGB", key, "white")])
            ids = b["input_ids"][0][b["attention_mask"][0].bool()].tolist()
            toks = self.proc.tokenizer.convert_ids_to_tokens(ids)
            g = b.get("image_grid_thw")
            self.cache[key] = layout_from_tokens(self.model, toks, None if g is None else g[0].tolist(), self.image_token)
        return self.cache[key]

    def query_tokens(self, texts, bs=256):
        out = []
        for a in range(0, len(texts), bs):
            b = self.proc.process_queries(texts=list(texts[a:a + bs]))
            for ids, am in zip(b["input_ids"], b["attention_mask"]):
                out.append(self.proc.tokenizer.convert_ids_to_tokens(ids[am.bool()].tolist()))
        return out

    def n_prefix(self):
        """Số token đầu thuộc tiền tố 'Query:' (kể cả <bos> nếu có)."""
        toks = self.query_tokens(["abc def"])[0]
        k = next((i for i, t in enumerate(toks[:6]) if ":" in t), None)
        return 0 if k is None else k + 1


def centers(box):
    return np.stack([(box[:, 0] + box[:, 2]) / 2, (box[:, 1] + box[:, 3]) / 2], 1)


def inbox_mask(box, kind, boxes_norm, swap=False):
    """Token ảnh có TÂM nằm trong một bbox bằng chứng. swap=True: đổi x<->y (đối chứng: ánh xạ đúng thì lift giảm)."""
    c = centers(box)
    cx, cy = (c[:, 1], c[:, 0]) if swap else (c[:, 0], c[:, 1])
    m = np.zeros(len(kind), bool)
    for x1, y1, x2, y2 in boxes_norm:
        m |= (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
    return m & (kind > 0)


def norm_boxes(bb, w, h):
    return [(max(0.0, x1 / w), max(0.0, y1 / h), min(1.0, x2 / w), min(1.0, y2 / h)) for x1, y1, x2, y2 in bb
            if x2 > x1 and y2 > y1]


# ===========================================================================
# 4. Chấm lại bằng checkpoint + lưu thông tin token-level (GPU, mỗi GPU một tiến trình)
# ===========================================================================
def load_net(ck, cfg, device):
    st = torch.load(ck["path"], map_location="cpu", weights_only=False)
    net = qmvu.build_net(st.get("kind") or ck["kind"], torch.eye(128), cfg["model"])
    net.load_state_dict(st["model"])                   # P (cơ sở PCA) là buffer, nạp từ checkpoint
    return net.to(device).eval()


@torch.no_grad()
def score_unit(nets, qf, q_idx, pf, cands, gold, device, amp, qb=4):
    """nets {tên: net}; cands[i] = mảng chỉ số trang ứng viên (thứ tự M0n); gold[i] = trang đúng tốt nhất.
    Trả về {tên: S [Q,R] float32 (NaN = không có ứng viên), own [Q] (vị trí hạng 1), tmax [T,4] float16,
    targ [T,4] int16} với T = tổng số token câu hỏi; cột = SEL (trang đúng, hạng 1 của M0n, hạng 1 riêng,
    hạng 1 của QMVU_s0 — để so cùng một trang sai giữa M0 và QMVU ở ví dụ thua)."""
    Qn = len(q_idx)
    R = max(len(c) for c in cands)
    qlen = qf.lengths()[np.asarray(q_idx)]
    ref = REF if REF in nets else next(iter(nets))
    order = [ref] + [n for n in nets if n != ref]
    res = {n: dict(S=np.full((Qn, R), np.nan, np.float32), own=np.zeros(Qn, np.int64), tmax=[], targ=[]) for n in nets}
    for a in range(0, Qn, qb):
        ids = list(range(a, min(Qn, a + qb)))
        Qb, Qm, Qt = qf.pad([q_idx[i] for i in ids], device)
        cl = [[int(p) for p in cands[i]] + [int(gold[i]) if gold[i] >= 0 else int(cands[i][0])] for i in ids]
        Lc = max(len(c) for c in cl)
        cl = [c + [c[0]] * (Lc - len(c)) for c in cl]
        uniq = sorted({p for c in cl for p in c})
        where = {p: k for k, p in enumerate(uniq)}
        Pu, Mu, _ = pf.pad(uniq, device)
        gi = torch.tensor([[where[p] for p in c] for c in cl], device=device)
        D, Dm = Pu[gi], Mu[gi]
        ref_own = {}
        for name in order:                                                    # ref chấm trước để biết trang hạng 1 của nó
            net = nets[name]
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None and torch.device(device).type == "cuda"):
                o = net(Qb, Qm, Qt)
            sim = qmvu.sim_matrix(o["qp"], o["U"], o["V"], D, Dm)          # như net_score (ngoài autocast)
            S = qmvu.page_scores(sim, Qm).float()
            mx, am = sim.max(-1)                                              # [B, Lc, m]
            for k, i in enumerate(ids):
                nc = len(cands[i])
                s = S[k, :nc].cpu().numpy()
                res[name]["S"][i, :nc] = s
                own = int(np.argmax(s))                                       # = argsort(-s, stable)[0]
                res[name]["own"][i] = own
                if name == ref:
                    ref_own[i] = own
                pos = torch.tensor([nc, 0, own, ref_own[i]], device=device)
                m = int(qlen[i])
                res[name]["tmax"].append(mx[k, pos, :m].T.float().cpu().numpy().astype(np.float16))
                res[name]["targ"].append(am[k, pos, :m].T.cpu().numpy().astype(np.int16))
            del sim, S, mx, am, o
        del D, Dm, Pu, Mu
    for n in res:
        res[n]["tmax"] = np.concatenate(res[n]["tmax"]) if res[n]["tmax"] else np.zeros((0, len(SEL)), np.float16)
        res[n]["targ"] = np.concatenate(res[n]["targ"]) if res[n]["targ"] else np.zeros((0, len(SEL)), np.int16)
    return res, qlen


def score_file(work, model, name):
    return os.path.join(work, "scores", model, f"{name}.npz")


def score_worker(rank, device, units, ckpts, cfg, work, log_path):
    import sys
    fh = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = fh
    tag = f"[score|gpu{rank}]"
    try:
        if torch.device(device).type == "cuda":
            torch.cuda.set_device(torch.device(device))
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))
        amp = getattr(torch, cfg["train"]["amp"]) if cfg["train"].get("amp") and torch.device(device).type == "cuda" else None
        for u in units:
            out = score_file(work, u["model"], u["name"])
            if os.path.isfile(out):
                log(f"{tag} {u['model']}/{u['name']}: đã có, bỏ qua")
                continue
            t0 = time.time()
            nets = {n: load_net(ck, cfg, device) for n, ck in ckpts[u["model"]].items()}
            z = np.load(u["inputs"])
            cand, gold = z["cand"], z["gold"]
            cands = [r[r >= 0] for r in cand]
            if u["kind"] == "val":
                pf = qmvu.Flat.load(os.path.join(u["train_dir"], "pages"))
                qf = qmvu.Flat.load(os.path.join(u["train_dir"], "queries"), types=True)
                q_idx = z["q_idx"].tolist()
            else:
                pembs, _ = bl.load_emb(u["pages"])
                qembs, _ = bl.load_emb(u["queries"])
                pf, qf = qmvu.Flat.from_list(pembs), qmvu.Flat.from_list(qembs, qmvu.last10_types(qembs))
                q_idx = list(range(len(qf)))
                del pembs, qembs
            res, qlen = score_unit(nets, qf, q_idx, pf, cands, gold, device, amp)
            arr = dict(q_len=qlen.astype(np.int64))
            for n, r in res.items():
                arr.update({f"{n}__S": r["S"], f"{n}__own": r["own"], f"{n}__tmax": r["tmax"], f"{n}__targ": r["targ"]})
            os.makedirs(os.path.dirname(out), exist_ok=True)
            np.savez(out.replace(".npz", ".tmp.npz"), **arr)
            os.replace(out.replace(".npz", ".tmp.npz"), out)
            log(f"{tag} {u['model']}/{u['name']}: {len(q_idx)} câu hỏi x {len(nets)} checkpoint | {time.time() - t0:.0f}s")
            del nets, pf, qf, res
            gc.collect()
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
        log(f"{tag} KẾT THÚC")
    except BaseException:
        log(f"{tag} LỖI:\n" + traceback.format_exc())
        fh.flush()
        raise SystemExit(1)


def reuse_scores(work, units, roots=("/kaggle/input",)):
    """Dùng lại file điểm của phiên notebook 15 trước (gắn output của nó làm input)."""
    n = 0
    for u in units:
        out = score_file(work, u["model"], u["name"])
        if os.path.isfile(out):
            continue
        hits = _find(os.path.join("qmvu_analysis", "scores", u["model"], f"{u['name']}.npz"), roots)
        if hits:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            shutil.copy2(hits[0], out)
            n += 1
    return n


def run_scoring(work, devices, units, ckpts, cfg, poll=30):
    todo = [u for u in units if not os.path.isfile(score_file(work, u["model"], u["name"]))]
    if not todo:
        return []
    n = min(len(devices), len(todo))
    plan, load = [[] for _ in range(n)], [0.0] * n
    for u in sorted(todo, key=lambda u: -u["cost"]):          # chia việc: việc lớn trước, vào GPU đang nhẹ nhất
        r = int(np.argmin(load))
        plan[r].append(u)
        load[r] += u["cost"]
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    logs = [os.path.join(work, "logs", f"score_gpu{r}.log") for r in range(n)]
    return qmvu._spawn(score_worker, [(r, devices[r], plan[r], ckpts, cfg, work, logs[r]) for r in range(n)], logs, poll)


# ===========================================================================
# 5. Chuẩn bị đầu vào chấm cho từng model
# ===========================================================================
def gold_best(qids, pids, cand, rel):
    """Trang đúng 'tốt nhất' của mỗi câu hỏi: mức qrels cao nhất; hoà thì trang M0n xếp cao hơn."""
    pidx = {p: i for i, p in enumerate(pids)}
    gold = np.full(len(qids), -1, np.int64)
    for i, q in enumerate(qids):
        rank = {int(p): r for r, p in enumerate(cand[i])}
        best = None
        for p, g in rel.get(q, {}).items():
            if p in pidx:
                k = (g, -rank.get(pidx[p], 10 ** 6), -pidx[p])
                if best is None or k > best[0]:
                    best = (k, pidx[p])
        if best:
            gold[i] = best[1]
    return gold


def prepare_model(model, V3, META, work, roots=("/kaggle/input",), R=100, val=None):
    wdir = os.path.join(work, "inputs", model)
    spec = qmvu.prepare_eval(model, list(V3), V3, roots, wdir, R=R)
    units = []
    for ev in spec:
        c = ev["corpus"]
        qids = json.load(open(ev["queries"].replace(".safetensors", ".json"), encoding="utf-8"))["ids"]
        pids = json.load(open(ev["pages"].replace(".safetensors", ".json"), encoding="utf-8"))["ids"]
        cand = np.load(ev["cand"])
        gold = gold_best(qids, pids, cand, META[c]["rel"])
        inp = os.path.join(wdir, f"{c}_inputs.npz")
        np.savez(inp, cand=cand, gold=gold)
        units.append(dict(model=model, name=c, kind="v3", inputs=inp, pages=ev["pages"], queries=ev["queries"],
                          gains=ev["gains"], idcg=ev["idcg"], langs=ev["langs"], qids=qids, pids=pids,
                          cost=len(qids) * os.path.getsize(ev["pages"]) / max(1, len(pids))))
    if val:
        man = qmvu.read_json(os.path.join(val["train_dir"], "manifest.json"))
        res = qmvu.read_json(val["resources"])
        vq = [int(q) for q in res["val_q"]]
        R2 = max(len(res["val_cand"][str(q)]) for q in vq)
        cand = np.full((len(vq), R2), -1, np.int64)
        for i, q in enumerate(vq):
            c = res["val_cand"][str(q)]
            cand[i, :len(c)] = c
        gold = np.array([man["queries"][q]["page"] for q in vq], np.int64)
        inp = os.path.join(wdir, "val_inputs.npz")
        np.savez(inp, cand=cand, gold=gold, q_idx=np.asarray(vq, np.int64))
        tot = np.load(os.path.join(val["train_dir"], "pages_off.npy"))
        units.append(dict(model=model, name="val", kind="val", inputs=inp, train_dir=val["train_dir"], resources=val["resources"],
                          cost=len(vq) * 2 * 256 * float(tot[-1]) / max(1, len(tot) - 1)))
    return units


# ===========================================================================
# 6. Bảng theo câu hỏi
# ===========================================================================
def _page_lens(pages_path):
    from safetensors import safe_open
    with safe_open(pages_path, "pt") as f:
        return np.diff(f.get_tensor("offsets").numpy())


def ranks_from_scores(S, rel_mask):
    """S [Q,R] (NaN = không có), rel_mask [Q,R] bool. Trả về order, hit@1, hạng (1-based) trang liên quan đầu tiên."""
    order = np.argsort(np.where(np.isnan(S), np.inf, -S), axis=1, kind="stable")
    rs = np.take_along_axis(rel_mask, order, 1)
    R = S.shape[1]
    return order, rs[:, 0], np.where(rs.any(1), rs.argmax(1) + 1, R + 1)


def doc_sub(doc):
    if doc.startswith("ct:arxiv:"):
        return "ColPali/arxiv"
    if doc.startswith("ct:") and ".pdf" in doc:
        return "ColPali/pdf"
    if doc.startswith("ct:"):
        return "ColPali/ảnh đơn"
    return "VDR"


def build_v3_table(model, units, META, work, groups, lay=None, sizes=None, shingles=None):
    """Mỗi hàng = một câu hỏi ViDoRe v3 của model. Trả về (DataFrame, dict thống kê ánh xạ)."""
    import pandas as pd
    rows, mapst = [], dict(pages=0, valid=0, q_box=0, lift=[], lift_swap=[])
    npre = lay.n_prefix() if lay else 0
    disc10 = 1.0 / np.log2(np.arange(2, 12))
    for u in units:
        if u["kind"] != "v3":
            continue
        c, meta = u["name"], META[u["name"]]
        z = np.load(score_file(work, model, c))
        names = [n for n in CKPTS if f"{n}__S" in z.files]
        inp = np.load(u["inputs"])
        cand, gold = inp["cand"], inp["gold"]
        gains, idcg = np.load(u["gains"]), np.load(u["idcg"])
        relm = gains > 0
        qlen = z["q_len"]
        qoff = np.concatenate([[0], np.cumsum(qlen)])
        plen = _page_lens(u["pages"])
        pids, qids, langs = u["pids"], u["qids"], u["langs"]
        Qn = len(qids)
        G, lf, sh = groups[c], label_feats(meta, (sizes or {}).get(c, {})), (shingles or {}).get(c)
        per = {}
        for n in names:
            S = z[f"{n}__S"]
            order, hit, rank = ranks_from_scores(S, relm)
            g = np.take_along_axis(gains, order, 1)[:, :10]
            nd = np.where(idcg > 0, (g * disc10[:g.shape[1]]).sum(1) / np.where(idcg > 0, idcg, 1), 0.0)
            per[n] = dict(S=S, order=order, hit=hit, rank=rank, nd=nd, top=cand[np.arange(Qn), order[:, 0]],
                          tmax=z[f"{n}__tmax"], targ=z[f"{n}__targ"])
        m0 = per["M0"]
        s_sorted = np.take_along_axis(m0["S"], m0["order"], 1)
        best_rel = np.where(relm.any(1), np.where(relm, m0["S"], -np.inf).max(1), np.nan)
        qtoks = lay.query_tokens([meta["Q"].get(q, {}).get("text", "") for q in qids]) if lay else None
        for i, q in enumerate(qids):
            qm = meta["Q"].get(q, {})
            rel = meta["rel"].get(q, {})
            gp = int(gold[i])
            gpid = pids[gp] if gp >= 0 else None
            gdocs = {meta["P"].get(p, {}).get("doc") for p in rel}
            gdoc = meta["P"].get(gpid, {}).get("doc", "?") if gpid else "?"
            m = int(qlen[i])
            a, b = int(qoff[i]), int(qoff[i + 1])
            lo, hi = min(npre, m), max(min(npre, m), m - N_AUG)
            cont = np.arange(lo, hi) if hi > lo else np.arange(0, m)
            r = dict(model=model, corpus=c, qid=q, row=i, lang=langs[i], text=qm.get("text", ""),
                     qtype=qm.get("qtype", []), ctype=qm.get("ctype", []), fmt=qm.get("fmt", ""), group=qm.get("group"),
                     n_tok=int(len(cont)), has_digit=any(ch.isdigit() for ch in qm.get("text", "")),
                     **lf[q], qgroup=G["qgroup"].get(q), cluster=G["cluster"][q], pcomp=G["pcomp"][q],
                     split=G["split"][q], split_by=G["by"], gold_pid=gpid, gold_doc=gdoc, gold_in_cand=bool(relm[i].any()),
                     page_ntok=int(plen[gp]) if gp >= 0 else np.nan,
                     m0n_top1=pids[int(cand[i, 0])],
                     tok_ok=None if qtoks is None else len(qtoks[i]) == m)
            r["m0_gap12"] = float(s_sorted[i, 0] - s_sorted[i, 1]) if s_sorted.shape[1] > 1 else np.nan
            r["m0_std"] = float(np.nanstd(m0["S"][i]))
            r["m0_s1"] = float(s_sorted[i, 0])
            r["m0_margin"] = float(s_sorted[i, 0] - best_rel[i]) if relm[i].any() else np.nan
            for n in names:
                p = per[n]
                tp = pids[int(p["top"][i])]
                r[f"hit_{n}"] = bool(p["hit"][i])
                r[f"nd_{n}"] = float(p["nd"][i])
                r[f"rank_{n}"] = int(p["rank"][i])
                r[f"top_{n}"] = tp
                r[f"sib_{n}"] = bool((not p["hit"][i]) and meta["P"].get(tp, {}).get("doc") in gdocs)
                tm = p["tmax"][a:b].astype(np.float32)
                r[f"gm_{n}"] = float(tm[:, 0].mean() - tm[:, 1].mean())          # điểm(trang đúng) − điểm(hạng 1 M0n)
                d = tm[cont, 0] - tm[cont, 1]
                r[f"pull_{n}"] = float((d < 0).mean()) if gpid != r["m0n_top1"] else np.nan
                r[f"dup_{n}"] = dup_score(tp, rel, sh) if sh is not None and not p["hit"][i] else np.nan
            r["m0_rank"] = r["rank_M0"]
            r["m0_sibling_err"] = r["sib_M0"]
            # ---- bbox: token câu hỏi khớp vào vùng bằng chứng?
            for n in names:
                r[f"inbox_{n}"] = r[f"nonimg_{n}"] = np.nan
            r["box_chance"] = r["lift_M0"] = np.nan
            bb = meta["boxes"].get(q, {}).get(gpid, []) if gpid else []
            if lay is not None and sizes is not None and gpid in sizes.get(c, {}):
                w, h = sizes[c][gpid]
                try:
                    box, kind = lay.get(w, h)
                except Exception as e:                                  # noqa: BLE001
                    box, kind = None, None
                    mapst.setdefault("errors", []).append(str(e)[:120])
                mapst["pages"] += 1
                if box is not None and len(kind) == int(plen[gp]):
                    mapst["valid"] += 1
                    nb = norm_boxes(bb, w, h)
                    if nb:
                        inb = inbox_mask(box, kind, nb)
                        chance = float(inb[kind > 0].mean())
                        r["box_chance"] = chance
                        for n in names:
                            ag = per[n]["targ"][a:b, 0].astype(np.int64)[cont]
                            r[f"inbox_{n}"] = float(inb[ag].mean())
                            r[f"nonimg_{n}"] = float((kind[ag] == 0).mean())
                        if chance > 0:
                            mapst["q_box"] += 1
                            r["lift_M0"] = r["inbox_M0"] / chance
                            inbs = inbox_mask(box, kind, nb, swap=True)
                            ag = per["M0"]["targ"][a:b, 0].astype(np.int64)[cont]
                            mapst["lift"].append((r["inbox_M0"], chance))
                            mapst["lift_swap"].append((float(inbs[ag].mean()), float(inbs[kind > 0].mean())))
            rows.append(r)
    df = pd.DataFrame(rows)
    seeds = [s for s in SEEDS if f"hit_{s}" in df]
    df["hit_Q"] = df[[f"hit_{s}" for s in seeds]].mean(axis=1)
    df["nd_Q"] = df[[f"nd_{s}" for s in seeds]].mean(axis=1)
    df["d_hit"] = df["hit_Q"] - df["hit_M0"].astype(float)
    df["d_nd"] = df["nd_Q"] - df["nd_M0"]
    df["win3"] = (~df["hit_M0"]) & df[[f"hit_{s}" for s in seeds]].all(axis=1)
    df["loss3"] = df["hit_M0"] & ~df[[f"hit_{s}" for s in seeds]].any(axis=1)
    df["is_en"] = df["lang"] == "english"
    for s in seeds:
        if f"inbox_{s}" in df:
            df[f"d_inbox_{s}"] = df[f"inbox_{s}"] - df["inbox_M0"]
    if any(f"inbox_{s}" in df for s in seeds):
        df["d_inbox_Q"] = df[[f"d_inbox_{s}" for s in seeds if f"d_inbox_{s}" in df]].mean(axis=1)
    for k in ("lift", "lift_swap"):                  # tỉ số của hai trung bình (ổn định hơn TB của tỉ số khi bbox rất nhỏ)
        v = np.asarray(mapst[k], float).reshape(-1, 2)
        mapst[k] = float(v[:, 0].mean() / v[:, 1].mean()) if len(v) and v[:, 1].mean() > 0 else np.nan
    mapst["tok_ok"] = float(df["tok_ok"].mean()) if lay else np.nan
    return df, mapst


def build_val_table(model, unit, work, lay=None):
    """Tập val cùng phân phối train (1024 câu hỏi): một trang đúng duy nhất, ứng viên = top-100 của M0 trên 36k trang."""
    import pandas as pd
    man = qmvu.read_json(os.path.join(unit["train_dir"], "manifest.json"))
    z, inp = np.load(score_file(work, model, "val")), np.load(unit["inputs"])
    cand, gold, q_idx = inp["cand"], inp["gold"], inp["q_idx"]
    names = [n for n in CKPTS if f"{n}__S" in z.files]
    relm = (cand == gold[:, None]) & (cand >= 0)
    npre = lay.n_prefix() if lay else 0
    rows = []
    per = {}
    for n in names:
        order, hit, rank = ranks_from_scores(z[f"{n}__S"], relm)
        per[n] = dict(order=order, hit=hit, rank=rank, top=cand[np.arange(len(cand)), order[:, 0]], S=z[f"{n}__S"])
    s0 = np.take_along_axis(per["M0"]["S"], per["M0"]["order"], 1)
    for i, qi in enumerate(q_idx):
        q = man["queries"][int(qi)]
        gp = man["pages"][q["page"]]
        r = dict(model=model, qi=int(qi), src=q["src"], sub=doc_sub(gp["doc"]), text=q["text"], cluster=gp["doc"],
                 n_tok=int(z["q_len"][i]) - N_AUG - npre, has_digit=any(ch.isdigit() for ch in q["text"]),
                 gold_in_cand=bool(relm[i].any()), m0_gap12=float(s0[i, 0] - s0[i, 1]), m0_s1=float(s0[i, 0]))
        for n in names:
            p = per[n]
            r[f"hit_{n}"] = bool(p["hit"][i])
            rk = int(p["rank"][i])
            r[f"rank_{n}"] = rk
            r[f"nd_{n}"] = 1.0 / math.log2(rk + 1) if rk <= 10 else 0.0
            tp = int(p["top"][i])
            r[f"sib_{n}"] = bool((not p["hit"][i]) and man["pages"][tp]["doc"] == gp["doc"])
        rows.append(r)
    df = pd.DataFrame(rows)
    seeds = [s for s in SEEDS if f"hit_{s}" in df]
    df["hit_Q"] = df[[f"hit_{s}" for s in seeds]].mean(axis=1)
    df["nd_Q"] = df[[f"nd_{s}" for s in seeds]].mean(axis=1)
    df["d_hit"] = df["hit_Q"] - df["hit_M0"].astype(float)
    df["d_nd"] = df["nd_Q"] - df["nd_M0"]
    df["win3"] = (~df["hit_M0"]) & df[[f"hit_{s}" for s in seeds]].all(axis=1)
    df["loss3"] = df["hit_M0"] & ~df[[f"hit_{s}" for s in seeds]].any(axis=1)
    return df


# ===========================================================================
# 7. Thống kê
# ===========================================================================
def _cl_sums(d, cl):
    """Tổng và số phần tử của từng cụm (bỏ NaN)."""
    import pandas as pd
    d = np.asarray(d, np.float64)
    ok = ~np.isnan(d)
    codes = pd.factorize(np.asarray(cl, dtype=object)[ok])[0]
    return np.bincount(codes, d[ok]), np.bincount(codes).astype(float)


def cluster_ci(d, cl, n_boot=2000, seed=0, alpha=0.05, chunk=200):
    """TB và CI bootstrap, bốc mẫu theo CỤM (không theo câu hỏi). Trả về (TB, dưới, trên)."""
    s_, n_ = _cl_sums(d, cl)
    K = len(s_)
    if K == 0:
        return np.nan, np.nan, np.nan
    if K == 1:
        return float(s_[0] / n_[0]), np.nan, np.nan
    rng = np.random.default_rng(seed)
    ms = []
    for a in range(0, n_boot, chunk):
        idx = rng.integers(0, K, size=(min(chunk, n_boot - a), K))
        ms.append(s_[idx].sum(1) / n_[idx].sum(1))
    ms = np.concatenate(ms)
    return float(s_.sum() / n_.sum()), float(np.quantile(ms, alpha / 2)), float(np.quantile(ms, 1 - alpha / 2))


def signflip_p(d, cl, n=10000, seed=0, chunk=500):
    """p hai phía: đổi dấu ngẫu nhiên tổng của từng CỤM (thay cho McNemar vốn coi mọi câu hỏi độc lập)."""
    s_ = _cl_sums(d, cl)[0]
    s_ = s_[np.abs(s_) > 1e-12]
    if not len(s_):
        return 1.0
    rng, obs, cnt = np.random.default_rng(seed), abs(s_.sum()), 0
    for a in range(0, n, chunk):
        sg = rng.integers(0, 2, size=(min(chunk, n - a), len(s_))) * 2.0 - 1.0
        cnt += int((np.abs(sg @ s_) >= obs - 1e-9).sum())
    return (1 + cnt) / (n + 1)


def _ci(lo, hi, k=100, dg=2):
    return f"[{k * lo:+.{dg}f}; {k * hi:+.{dg}f}]"


def contingency(base, new, cl, n_boot=2000):
    base, new = np.asarray(base, bool), np.asarray(new, bool)
    n = len(base)
    d = new.astype(float) - base.astype(float)
    W, L = int((~base & new).sum()), int((base & ~new).sum())
    m, lo, hi = cluster_ci(d, cl, n_boot)
    _, lo1, hi1 = cluster_ci(d, np.arange(n), n_boot)
    return dict(n=n, **{"Hit@1 gốc": 100 * base.mean(), "Hit@1 mới": 100 * new.mean(), "Δ": 100 * m, "CI95": _ci(lo, hi),
                        "CI95 nếu coi độc lập": _ci(lo1, hi1), "New_Wins": W, "New_Loses": L, "W−L": W - L,
                        "Wins %": 100 * W / max(1, n), "Loses %": 100 * L / max(1, n),
                        "cả hai đúng %": 100 * (base & new).mean(), "cả hai sai %": 100 * (~base & ~new).mean(),
                        "p (đổi dấu theo cụm)": signflip_p(d, cl)})


def winloss_table(df, n_boot=2000):
    """So từng checkpoint với M0, kèm 'mức nhiễu nền': seed QMVU so với seed QMVU khác (cùng phương pháp)."""
    import pandas as pd
    seeds = [s for s in SEEDS if f"hit_{s}" in df]
    cl = df["cluster"].values
    rows = {}
    for s in seeds:
        rows[f"{s} vs M0"] = contingency(df["hit_M0"], df[f"hit_{s}"], cl, n_boot)
    if len(seeds) >= 2:
        maj = df[[f"hit_{s}" for s in seeds]].sum(axis=1) >= 2
        rows["QMVU đa số 2/3 vs M0"] = contingency(df["hit_M0"], maj, cl, n_boot)
    if "hit_TA_s0" in df:
        rows["TA_s0 vs M0"] = contingency(df["hit_M0"], df["hit_TA_s0"], cl, n_boot)
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            rows[f"(nhiễu) {seeds[j]} vs {seeds[i]}"] = contingency(df[f"hit_{seeds[i]}"], df[f"hit_{seeds[j]}"], cl, n_boot)
    t = pd.DataFrame(rows).T
    w, l = int(df["win3"].sum()), int(df["loss3"].sum())
    t.loc["W3/L3 (thắng/thua ở CẢ 3 seed)", ["n", "New_Wins", "New_Loses", "W−L"]] = [len(df), w, l, w - l]
    return t


def flip_summary(df):
    """Tỉ lệ đổi kết quả ở cả 3 seed, tính trên đúng nhóm có thể đổi: W3 trên các câu M0 sai, L3 trên các câu M0 đúng."""
    nw, nr = int((~df["hit_M0"]).sum()), int(df["hit_M0"].sum())
    return {"M0 sai": nw, "W3": int(df["win3"].sum()), "W3 / M0 sai %": 100 * df["win3"].sum() / max(1, nw),
            "M0 đúng": nr, "L3": int(df["loss3"].sum()), "L3 / M0 đúng %": 100 * df["loss3"].sum() / max(1, nr)}


def _groups(df, col, multi):
    if multi:
        vals = sorted({v for xs in df[col] for v in xs})
        return [(v, df[col].apply(lambda xs, v=v: v in xs)) for v in vals]
    return [(v, df[col] == v) for v in sorted(df[col].dropna().unique(), key=str)]


def _delta_row(sub, n_boot):
    mu, lo, hi = cluster_ci(sub["d_hit"], sub["cluster"], n_boot)
    r = {"n": len(sub), "số cụm": sub["cluster"].nunique(), "Hit@1 M0": 100 * sub["hit_M0"].mean(),
         "Hit@1 QMVU": 100 * sub["hit_Q"].mean(), "ΔHit@1": 100 * mu, "CI95": _ci(lo, hi)}
    if "d_nd" in sub:
        m2, l2, h2 = cluster_ci(sub["d_nd"], sub["cluster"], n_boot)
        r.update({"ΔnDCG@10": 100 * m2, "CI95 nDCG": _ci(l2, h2)})
    return r


def delta_by(df, col, n_boot=1000, multi=False, min_n=30):
    """ΔHit@1, ΔnDCG@10 (TB 3 seed − M0) theo nhóm của cột col, CI theo cụm; kèm tỉ lệ W3/L3 trên nhóm có thể đổi."""
    import pandas as pd
    rows = {}
    for v, m in _groups(df, col, multi):
        sub = df[m]
        if len(sub) >= min_n:
            f = flip_summary(sub)
            rows[str(v)] = {**_delta_row(sub, n_boot), "W3 / M0 sai %": f["W3 / M0 sai %"], "L3 / M0 đúng %": f["L3 / M0 đúng %"]}
    return pd.DataFrame(rows).T


def delta_by_quartile(df, feats, n_boot=1000):
    """ΔHit@1 theo tứ phân vị (tính riêng từng model) của đặc trưng KHÔNG phụ thuộc đúng/sai của M0."""
    import pandas as pd
    rows = {}
    for f in feats:
        if f not in df or df[f].notna().mean() < 0.5:
            continue
        rk = df.groupby("model")[f].rank(pct=True, method="average")
        for k in range(4):
            sub = df[(rk > k / 4) & (rk <= (k + 1) / 4)]
            if len(sub) >= 30:
                rows[f"{f} | Q{k + 1}"] = {"TB đặc trưng": sub[f].astype(float).mean(), **_delta_row(sub, n_boot)}
    return pd.DataFrame(rows).T


def profile(df, feats_num, feats_bool, n_min=10):
    """Đặc trưng của nhóm thắng/thua, mỗi nhóm so với ĐÚNG nền của nó:
      W3 so với 'M0 sai, cả 3 seed vẫn sai'; L3 so với 'M0 đúng, cả 3 seed vẫn đúng'.
    (Bản 1 so W3 với L3: hai nhóm này khác nhau sẵn ở chỗ M0 sai/đúng, nên chênh lệch không nói gì về QMVU.)
    SMD tính trên đặc trưng đã chuẩn hoá theo từng model. Cột 'SMD W − SMD L': đặc trưng chỉ làm câu hỏi DỄ ĐỔI (điểm sát
    nhau) có hai SMD gần bằng nhau; đặc trưng thật sự có lợi cho QMVU có SMD W lớn hơn hẳn SMD L."""
    import pandas as pd
    seeds = [s for s in SEEDS if f"hit_{s}" in df]
    anyq, allq = df[[f"hit_{s}" for s in seeds]].any(axis=1), df[[f"hit_{s}" for s in seeds]].all(axis=1)
    W, WB, L, LB = df["win3"], (~df["hit_M0"]) & ~anyq, df["loss3"], df["hit_M0"] & allq
    rows = {}

    def smd(x, a, b):
        u, v = x[a].dropna(), x[b].dropna()
        if len(u) < n_min or len(v) < n_min:
            return np.nan, np.nan, np.nan
        sd = math.sqrt((u.var(ddof=1) + v.var(ddof=1)) / 2)
        return len(u), len(v), (u.mean() - v.mean()) / sd if sd > 0 else np.nan

    for f in feats_num + feats_bool:
        if f not in df:
            continue
        x = pd.to_numeric(df[f], errors="coerce").astype(float)
        z = x.groupby(df["model"]).transform(lambda v: (v - v.mean()) / v.std(ddof=1) if v.std(ddof=1) > 0 else v * np.nan)
        (_, _, sw), (_, _, sl) = smd(z, W, WB), smd(z, L, LB)
        if sw != sw and sl != sl:
            continue
        rows[f] = {"TB W3": x[W].mean(), "TB M0 sai, giữ sai": x[WB].mean(), "SMD W": sw,
                   "TB L3": x[L].mean(), "TB M0 đúng, giữ đúng": x[LB].mean(), "SMD L": sl, "SMD W − SMD L": sw - sl,
                   "chỉ mô tả": f in DESC_ONLY}
    t = pd.DataFrame(rows).T
    return t.reindex(t["SMD W − SMD L"].astype(float).abs().sort_values(ascending=False).index) if len(t) else t


def flip_rates(df, col, multi=False, min_n=30):
    """Theo từng giá trị: tỉ lệ W3 trong các câu M0 sai, tỉ lệ L3 trong các câu M0 đúng (so với mức chung)."""
    import pandas as pd
    al = flip_summary(df)
    rows = {"(toàn bộ)": {"n": len(df), **al}}
    for v, m in _groups(df, col, multi):
        if m.sum() >= min_n:
            rows[str(v)] = {"n": int(m.sum()), **flip_summary(df[m])}
    t = pd.DataFrame(rows).T
    t["W3 so với mức chung"] = t["W3 / M0 sai %"] / max(al["W3 / M0 sai %"], 1e-9)
    t["L3 so với mức chung"] = t["L3 / M0 đúng %"] / max(al["L3 / M0 đúng %"], 1e-9)
    return t


def mechanism(df, n_boot=1000):
    """Mục 2.5: QMVU có kéo token câu hỏi về vùng bằng chứng hơn M0 không? Δ inbox (TB 3 seed − M0), CI theo cụm."""
    import pandas as pd
    d = df[df["inbox_M0"].notna()]
    seeds = [s for s in SEEDS if f"hit_{s}" in d]
    anyq, allq = d[[f"hit_{s}" for s in seeds]].any(axis=1), d[[f"hit_{s}" for s in seeds]].all(axis=1)
    subs = {"mọi câu hỏi có bbox": np.ones(len(d), bool), "chỉ một trang đúng (không phụ thuộc M0n)": (d["n_rel"] == 1).values,
            "một trang đúng, bbox ≤ 25% trang": ((d["n_rel"] == 1) & (d["box_chance"] <= 0.25)).values,
            "W3": d["win3"].values, "M0 sai, giữ sai": ((~d["hit_M0"]) & ~anyq).values,
            "L3": d["loss3"].values, "M0 đúng, giữ đúng": (d["hit_M0"] & allq).values}
    rows = {}
    for k, m in subs.items():
        x = d[m]
        if len(x) < 10:
            continue
        mu, lo, hi = cluster_ci(x["d_inbox_Q"], x["cluster"], n_boot)
        rows[k] = {"n": len(x), "diện tích bbox": x["box_chance"].mean(), "inbox M0": x["inbox_M0"].mean(),
                   "inbox QMVU": x["inbox_M0"].mean() + mu, "Δ inbox": mu, "CI95": _ci(lo, hi, 1, 4)}
    return pd.DataFrame(rows).T


def dup_table(df, n_boot=1000):
    """Nhãn thiếu? Trang hạng 1 'sai' nhưng gần trùng chữ với một trang đúng. Tính lại Hit@1 nếu coi các trang đó là đúng."""
    import pandas as pd
    seeds = [s for s in SEEDS if f"hit_{s}" in df]
    rows = {}
    for t in (None,) + DUP_TAUS:
        def ok(n):
            return (df[f"hit_{n}"] if t is None else df[f"hit_{n}"] | (df[f"dup_{n}"] >= t)).astype(bool)
        h0, hs = ok("M0"), pd.concat([ok(s) for s in seeds], axis=1)
        d = hs.mean(axis=1) - h0.astype(float)
        mu, lo, hi = cluster_ci(d, df["cluster"], n_boot)
        r = {"Hit@1 M0": 100 * h0.mean(), "Hit@1 QMVU": 100 * hs.mean(axis=1).mean(), "ΔHit@1": 100 * mu, "CI95": _ci(lo, hi),
             "W3": int((~h0 & hs.all(axis=1)).sum()), "L3": int((h0 & ~hs.any(axis=1)).sum())}
        if t is not None:
            w0 = ~df["hit_M0"]
            dq = df[[f"dup_{s}" for s in seeds]].mean(axis=1)
            r.update({"M0 sai: % trang sai gần trùng": 100 * (df.loc[w0, "dup_M0"] >= t).mean(),
                      "W3: % trang sai của M0 gần trùng": 100 * (df.loc[df["win3"], "dup_M0"] >= t).mean(),
                      "L3: % trang sai của QMVU gần trùng": 100 * (dq[df["loss3"]] >= t).mean()})
        rows["nhãn gốc (chặt)" if t is None else f"coi gần trùng >= {t} là đúng"] = r
    return pd.DataFrame(rows).T


def macro_table(df, n_boot=5000, seed=0):
    """ΔnDCG@10 của Bảng 1/9/10 (TB đều theo corpus, như báo cáo) với CI theo CỤM; kèm CI kiểu cũ và CI theo thành phần trang."""
    import pandas as pd
    var = {"QMVU TB 3 seed − M0": lambda x: x["d_nd"]}
    for s in SEEDS:
        if f"nd_{s}" in df:
            var[f"{s} − M0"] = lambda x, s=s: x[f"nd_{s}"] - x["nd_M0"]
    if "nd_TA_s0" in df:
        var["TA_s0 − M0"] = lambda x: x["nd_TA_s0"] - x["nd_M0"]
        var["QMVU TB 3 seed − TA_s0"] = lambda x: x["nd_Q"] - x["nd_TA_s0"]

    def ci(parts, key):
        rng = np.random.default_rng(seed)
        tot = np.zeros(n_boot)
        for d, cl in parts:
            s_, n_ = _cl_sums(d, np.arange(len(d)) if key is None else cl[key].values)
            for a in range(0, n_boot, 250):
                idx = rng.integers(0, len(s_), size=(min(250, n_boot - a), len(s_)))
                tot[a:a + len(idx)] += s_[idx].sum(1) / n_[idx].sum(1)
        tot /= len(parts)
        return _ci(float(np.quantile(tot, 0.025)), float(np.quantile(tot, 0.975)))

    rows = []
    for m in df["model"].unique():
        for st, spec in bl.SETTINGS.items():
            x = df[(df["model"] == m) & df["corpus"].isin(spec["corpora"]) & df["lang"].isin(spec["langs"])]
            for name, fn in var.items():
                parts = [(fn(g).values.astype(float), g[["cluster", "pcomp"]]) for _, g in x.groupby("corpus", sort=False)]
                ds = [float(d.mean()) for d, _ in parts]
                if parts:
                    rows.append({"model": LABEL.get(m, m), "bảng": st, "so sánh": name, "Δ": 100 * float(np.mean(ds)),
                                 "CI95 theo cụm": ci(parts, "cluster"), "CI95 theo thành phần trang": ci(parts, "pcomp"),
                                 "CI95 coi độc lập (kiểu cũ)": ci(parts, None),
                                 "corpus thắng": f"{sum(v > 1e-8 for v in ds)}/{len(ds)}"})
    return pd.DataFrame(rows)


# ===========================================================================
# 8. Tìm luật trên nửa khám phá, kiểm chứng trên nửa còn lại
# ===========================================================================
def _num_cols(df):
    return [strip_star(f) for f in RULE_NUM if strip_star(f) in df and df[strip_star(f)].notna().mean() > 0.5]


def conditions(df, disc):
    """Điều kiện ứng viên: (mô tả, mask). Ngưỡng của đặc trưng số = phân vị 25/50/75 tính trên nửa khám phá,
    RIÊNG cho từng model (điểm của các model không cùng thang)."""
    conds = []
    for f in _num_cols(df):
        x = df[f].astype(float).values
        for q in (0.25, 0.5, 0.75):
            thr = np.full(len(df), np.nan)
            for m in df["model"].unique():
                mm = (df["model"] == m).values
                v = x[mm & disc]
                if np.isfinite(v).sum() >= 20:
                    thr[mm] = np.nanquantile(v, q)
            ok = np.isfinite(x) & np.isfinite(thr)
            conds.append((dict(feat=f, op="<=", q=q), ok & (x <= thr)))
            conds.append((dict(feat=f, op=">", q=q), ok & (x > thr)))
    for f in [strip_star(b) for b in RULE_BOOL]:
        if f in df:
            v = df[f].astype(bool).values
            conds += [(dict(feat=f, op="==", val=True), v), (dict(feat=f, op="==", val=False), ~v)]
    for f in RULE_CAT:
        if f in df and df[f].nunique() > 1:
            for val in df[f].dropna().unique():
                conds.append((dict(feat=f, op="==", val=val), (df[f] == val).values))
            if f == "lang":
                conds.append((dict(feat=f, op="!=", val="english"), (df[f] != "english").values))
    for f in RULE_MULTI:
        if f in df:
            for val in sorted({v for xs in df[f] for v in xs}):
                has = df[f].apply(lambda xs, v=val: v in xs).values
                conds += [(dict(feat=f, op="has", val=val), has), (dict(feat=f, op="not has", val=val), ~has)]
    return conds


def cond_text(c):
    if c["op"] in ("<=", ">"):
        return f"{c['feat']} {c['op']} P{int(100 * c['q'])}"
    return f"{c['feat']} {c['op']} {c['val']}"


def apply_rule(df, rule, ref_df=None):
    """Áp luật đã đóng băng lên df. Ngưỡng phân vị lấy từ nửa khám phá của ref_df (mặc định chính df), theo model."""
    ref = df if ref_df is None else ref_df
    disc = (ref["split"] == "khám phá").values
    m = np.ones(len(df), bool)
    for c in rule["conds"]:
        if c["op"] in ("<=", ">"):
            x = df[c["feat"]].astype(float).values
            thr = np.full(len(df), np.nan)
            for mod in df["model"].unique():
                v = ref[c["feat"]].astype(float).values[(ref["model"] == mod).values & disc]
                if np.isfinite(v).sum() >= 20:
                    thr[(df["model"] == mod).values] = np.nanquantile(v, c["q"])
            ok = np.isfinite(x) & np.isfinite(thr)
            m &= ok & ((x <= thr) if c["op"] == "<=" else (x > thr))
        elif c["op"] == "==":
            m &= (df[c["feat"]] == c["val"]).values if c["feat"] not in [strip_star(b) for b in RULE_BOOL] else \
                (df[c["feat"]].astype(bool) == bool(c["val"])).values
        elif c["op"] == "!=":
            m &= (df[c["feat"]] != c["val"]).values
        else:
            has = df[c["feat"]].apply(lambda xs, v=c["val"]: v in xs).values
            m &= has if c["op"] == "has" else ~has
    return m


def search_rules(df, min_n=150, top=10, max_pairs=True, min_cl=MIN_CL):
    """Tìm trên nửa khám phá: luật 1–2 điều kiện có cận dưới CI95 của ΔHit@1 cao nhất, cỡ >= min_n, >= min_cl cụm.
    Sai số chuẩn tính theo CỤM (cluster-robust), không coi các bản dịch là độc lập."""
    import pandas as pd
    disc = (df["split"] == HALVES[0]).values
    y = df["d_hit"].values.astype(float)
    codes = pd.factorize(df["cluster"])[0]
    conds = [(c, m & disc) for c, m in conditions(df, disc) if (m & disc).sum() >= min_n]

    def stat(m):
        v, c = y[m], codes[m]
        n, mu = len(v), v.mean()
        rs, nc = np.bincount(c, v - mu), np.bincount(c)
        G = int((nc > 0).sum())
        if G < max(2, min_cl):
            return None
        se = math.sqrt((rs ** 2).sum() * G / (G - 1)) / n
        return mu - 1.96 * se, mu, n, G

    cand = []
    for i, (c, m) in enumerate(conds):
        r = stat(m)
        if r:
            cand.append((*r, [c]))
        for c2, m2 in (conds[i + 1:] if max_pairs else []):
            if c["feat"] == c2["feat"]:
                continue
            mm = m & m2
            if mm.sum() < min_n:
                continue
            r = stat(mm)
            if r:
                cand.append((*r, [c, c2]))
    cand.sort(key=lambda t: -t[0])
    out, seen, masks = [], set(), set()
    for lb, mu, n, G, cs in cand:
        key = " & ".join(sorted(cond_text(c) for c in cs))
        sig = (round(lb, 12), round(mu, 12), n)                                # cùng một nhóm viết bằng hai luật khác nhau
        if key in seen or sig in masks:
            continue
        seen.add(key)
        masks.add(sig)
        out.append(dict(rule=key, conds=cs, n_disc=int(n), cl_disc=int(G), d_hit_disc=100 * mu, lb95_disc=100 * lb,
                        n_tried=len(cand)))
        if len(out) >= top:
            break
    return out


def _json_safe(o):
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    return o


def validate_rule(df, rule, n_boot=2000, alpha=0.05):
    """Đo trên nửa KIỂM CHỨNG: nhóm thoả luật và phần còn lại. CI và p theo cụm."""
    import pandas as pd
    hold = (df["split"] == HALVES[1]).values
    m = apply_rule(df, rule)
    seeds = [s for s in SEEDS if f"hit_{s}" in df]
    rows = {}
    for name, mask in (("thoả luật", m & hold), ("không thoả", ~m & hold)):
        sub = df[mask]
        if not len(sub):
            continue
        cl = sub["cluster"].values
        r = {"n": len(sub), "số cụm": sub["cluster"].nunique(), "Hit@1 M0": 100 * sub["hit_M0"].mean()}
        for s in seeds:
            r[f"Hit@1 {s}"] = 100 * sub[f"hit_{s}"].mean()
        r["Hit@1 QMVU (TB)"] = 100 * sub["hit_Q"].mean()
        if "hit_TA_s0" in sub:
            r["Hit@1 TA"] = 100 * sub["hit_TA_s0"].mean()
        mu, lo, hi = cluster_ci(sub["d_hit"], cl, n_boot, alpha=alpha)
        r.update({"ΔHit@1": 100 * mu, "dưới": 100 * lo, "CI": _ci(lo, hi), "p (đổi dấu theo cụm)": signflip_p(sub["d_hit"], cl)})
        wl = [(int((~sub["hit_M0"] & sub[f"hit_{s}"]).sum()), int((sub["hit_M0"] & ~sub[f"hit_{s}"]).sum())) for s in seeds]
        r["W/L từng seed"] = " ".join(f"{w}/{l}" for w, l in wl)
        r["seed thắng"] = f"{sum(w > l for w, l in wl)}/{len(wl)}"
        if "nd_Q" in sub:
            mu2, lo2, hi2 = cluster_ci(sub["d_nd"], cl, n_boot, alpha=alpha)
            r.update({"nDCG@10 M0": 100 * sub["nd_M0"].mean(), "nDCG@10 QMVU": 100 * sub["nd_Q"].mean(),
                      "ΔnDCG@10": 100 * mu2, "CI nDCG": _ci(lo2, hi2)})
        rows[name] = r
    return pd.DataFrame(rows).T, m & hold


def verdict(tab_pooled, tabs):
    """Tiêu chí ĐẶT TRƯỚC cho luật chính (gộp 3 model), đo trên nửa kiểm chứng; phải đạt cả ba:
      (1) cận dưới CI95 theo cụm của ΔHit@1 gộp > 0; (2) ΔnDCG@10 gộp >= 0; (3) ΔHit@1 > 0 ở >= 2/3 số model."""
    if tab_pooled is None or "thoả luật" not in tab_pooled.index:
        return False, "không có câu hỏi nào thoả luật trên nửa kiểm chứng"
    r = tab_pooled.loc["thoả luật"]
    pos = [m for m, t in tabs.items() if "thoả luật" in t.index and t.loc["thoả luật", "ΔHit@1"] > 0]
    c1, c2, c3 = bool(r["dưới"] > 0), bool(r["ΔnDCG@10"] >= 0), 3 * len(pos) >= 2 * len(tabs)
    txt = (f"(1) cận dưới CI95 của ΔHit@1 gộp = {r['dưới']:+.2f} {'ĐẠT' if c1 else 'KHÔNG'} | (2) ΔnDCG@10 gộp = "
           f"{r['ΔnDCG@10']:+.2f} {'ĐẠT' if c2 else 'KHÔNG'} | (3) {len(pos)}/{len(tabs)} model dương {'ĐẠT' if c3 else 'KHÔNG'}")
    return c1 and c2 and c3, txt


def language_pairs(df, n_boot=2000):
    """Cùng một câu hỏi: ΔHit@1 và ΔnDCG@10 của bản tiếng Anh − TB các bản dịch khác. Chỉ dùng nhóm bản dịch đủ mọi ngôn
    ngữ (qgroup của make_groups: khoá lấy từ qrels/metadata, không phụ thuộc model). CI theo cụm."""
    import pandas as pd
    d = df[df["qgroup"].notna()]
    if not len(d):
        return None
    en = d["lang"] == "english"
    cols = ["d_hit", "d_nd", "hit_M0"]
    a = d[en].set_index(["model", "qgroup"])[cols].astype(float)
    b = d[~en].astype({c: float for c in cols}).groupby(["model", "qgroup"])[cols].mean()
    x = (a - b).dropna()
    cl = d[en].set_index(["model", "qgroup"])["cluster"].reindex(x.index).values
    out = dict(groups=len(x), questions=int(d["qgroup"].nunique()), share=float(df["qgroup"].notna().mean()))
    for c in cols:
        mu, lo, hi = cluster_ci(x[c], cl, n_boot)
        out[c] = (100 * mu, 100 * lo, 100 * hi)
    return out


# ===========================================================================
# 9. Ví dụ điển hình + hình
# ===========================================================================
def clean_tok(t):
    return t.replace("Ġ", "␣").replace("▁", "␣").replace("Ċ", "⏎")


def pick_examples(df, col="win3", k=8, per_model=3, per_corpus=2, feats=("m0_gap12", "n_tok", "box_area")):
    """Ví dụ 'điển hình' = gần trung vị của nhóm (theo model), lấy trên TOÀN BỘ câu hỏi (không lấy từ một luật nào).
    Điều kiện để bảng token và hình có nghĩa:
      THẮNG: M0 xếp hạng 1 trang sai (= hạng 1 của M0n) và QMVU_s0 xếp hạng 1 đúng trang gold;
      THUA : M0 xếp hạng 1 đúng trang gold và QMVU_s0 xếp hạng 1 trang sai;
      trang sai KHÔNG gần trùng chữ với trang đúng (loại lỗi do nhãn thiếu); có bbox <= 50% trang.
    Mỗi cụm câu hỏi và mỗi cặp (trang đúng, trang sai) chỉ được dùng một lần."""
    win = col == "win3"
    wrong, dup = ("m0n_top1", "dup_M0") if win else (f"top_{REF}", f"dup_{REF}")
    base = df[df[col] & (df["box_chance"] <= 0.5) & (df[dup] < DUP_EX)
              & ((df["top_M0"] == df["m0n_top1"]) & (df[f"top_{REF}"] == df["gold_pid"]) if win else
                 (df["top_M0"] == df["gold_pid"]) & (df[f"top_{REF}"] != df["gold_pid"]))]
    if not len(base):
        return []
    z = np.zeros(len(base))
    for f in feats:
        if f in base:
            x = base[f].astype(float)
            g = x.groupby(base["model"])
            z += ((x - g.transform("median")) / g.transform("std").replace(0, np.nan)).abs().fillna(0).values
    base = base.assign(_z=z).sort_values(["_z", "corpus", "qid"])
    out, used, nm, nc = [], set(), defaultdict(int), defaultdict(int)
    for idx, r in base.iterrows():
        keys = {("cl", r["cluster"]), ("pg", r["corpus"], r["gold_pid"], r[wrong])}
        if keys & used or nm[r["model"]] >= per_model or nc[r["corpus"]] >= per_corpus:
            continue
        used |= keys
        nm[r["model"]] += 1
        nc[r["corpus"]] += 1
        out.append(idx)
        if len(out) >= k:
            break
    return out


def example_detail(r, work, META, lay=None, seed=REF, wrong="m0"):
    """Bảng token: điểm max trên trang đúng và trên trang SAI, dưới M0 và QMVU.
    wrong='m0'  : trang sai = trang M0 (M0n) xếp hạng 1 — dùng cho ví dụ THẮNG;
    wrong='ref' : trang sai = trang QMVU_s0 xếp hạng 1 — dùng cho ví dụ THUA (M0 đúng nên không có trang sai của M0)."""
    import pandas as pd
    z = np.load(score_file(work, r["model"], r["corpus"]))
    ql = z["q_len"]
    a = int(ql[:r["row"]].sum())
    b = a + int(ql[r["row"]])
    toks = lay.query_tokens([r["text"]])[0] if lay else None
    if toks is None or len(toks) != b - a:
        toks = [f"t{i}" for i in range(b - a)]
    col = 1 if wrong == "m0" else 3
    wpid = r["m0n_top1"] if wrong == "m0" else r[f"top_{REF}"]
    t0, tq = z["M0__tmax"][a:b].astype(float), z[f"{seed}__tmax"][a:b].astype(float)
    g0, gq = z["M0__targ"][a:b], z[f"{seed}__targ"][a:b]
    tab = pd.DataFrame({"token": [clean_tok(t) for t in toks],
                        "M0 trang đúng": t0[:, 0], "M0 trang sai": t0[:, col], "M0 chênh": t0[:, 0] - t0[:, col],
                        "QMVU trang đúng": tq[:, 0], "QMVU trang sai": tq[:, col], "QMVU chênh": tq[:, 0] - tq[:, col]})
    tab["đổi chênh"] = tab["QMVU chênh"] - tab["M0 chênh"]
    tab["loại"] = ["aug" if i >= len(toks) - N_AUG else "nội dung" for i in range(len(toks))]
    return tab, dict(g0=g0, gq=gq, col=col, wrong_pid=wpid,
                     wrong_title="trang M0 xếp hạng 1 (SAI)" if wrong == "m0" else f"trang {seed} xếp hạng 1 (SAI)")


def draw_example(r, args, work, V3, META, lay, sizes, out_png, seed=REF):
    """2 khung: trang đúng (bbox xanh lá) và trang sai. Đánh dấu ô mà từng token nội dung khớp vào:
    x đỏ = M0, o xanh dương = QMVU."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    g0, gq, col = args["g0"], args["gq"], args["col"]
    imgs = read_pages(V3[r["corpus"]], [r["gold_pid"], args["wrong_pid"]])
    npre = lay.n_prefix()
    m = len(g0)
    cont = np.arange(min(npre, m), max(min(npre, m), m - N_AUG))
    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    for k, (pid, title) in enumerate(((r["gold_pid"], "trang ĐÚNG"), (args["wrong_pid"], args["wrong_title"]))):
        ax = axes[k]
        im = imgs.get(pid)
        if im is None:
            ax.set_axis_off()
            continue
        w, h = im.size
        ax.imshow(im)
        box, kind = lay.get(w, h)
        if k == 0:
            for x1, y1, x2, y2 in META[r["corpus"]]["boxes"].get(r["qid"], {}).get(pid, []):
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="lime", lw=2.5))
        c = centers(box)
        j = 0 if k == 0 else col                                             # cột SEL của trang trong khung này
        for arr, mk, color in ((g0, "x", "red"), (gq, "o", "blue")):
            idx = arr[cont, j].astype(np.int64)
            ok = (idx < len(kind)) & (kind[np.minimum(idx, len(kind) - 1)] > 0)
            xs, ys = c[idx[ok], 0] * w, c[idx[ok], 1] * h
            if mk == "x":
                ax.scatter(xs, ys, marker="x", s=60, c=color, linewidths=1.8)
            else:
                ax.scatter(xs, ys, marker="o", s=60, facecolors="none", edgecolors=color, linewidths=1.8)
        ax.set_title(f"{title}\ncorpus_id {pid}")
        ax.set_axis_off()
    fig.suptitle(f"[{LABEL[r['model']]} | {r['corpus']} | {r['lang']}] {r['text'][:150]}\n"
                 f"x đỏ = ô M0 khớp, o xanh = ô {seed} khớp, khung xanh lá = vùng bằng chứng", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=80)
    plt.close(fig)
    return out_png


# ===========================================================================
# 10. Xuất markdown đơn giản (không cần tabulate)
# ===========================================================================
def md_table(df, digits=2, index=True):
    def f(v):
        if isinstance(v, (float, np.floating)):
            return "" if v != v else f"{v:.{digits}f}"
        return str(v)
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join(([str(idx)] if index else []) + [f(v) for v in row.values]) + " |")
    return "\n".join(lines)


# ===========================================================================
# 11. Selftest (CPU, dữ liệu giả)
# ===========================================================================
def selftest():
    import pandas as pd
    # (a) layout từ chuỗi token đúng như processor thật in ra (đã đối chiếu colpali-engine 0.3.18)
    toks = ["<image>"] * 1024 + ["<bos>", "<bos>", "Describe", "▁the", "▁image", ".", "\n"]
    box, kind = layout_from_tokens("colpali", toks)
    assert kind.sum() == 1024 and np.allclose(box[33], [1 / 32, 1 / 32, 2 / 32, 2 / 32])
    toks = ["<|im_start|>", "user", "Ċ", "<|vision_start|>"] + ["<|image_pad|>"] * (31 * 24) + ["<|vision_end|>", "x"]
    box, kind = layout_from_tokens("colqwen2.5", toks, [1, 62, 48])
    assert kind.sum() == 744 and np.allclose(box[4 + 24], [0, 1 / 31, 1 / 24, 2 / 31])          # hàng 2, cột 1
    toks = ["<|im_start|>", "User", ":"]
    for rr in (1, 2):
        for cc in (1, 2, 3):
            toks += ["<fake_token_around_image>", f"<row_{rr}_col_{cc}>"] + ["<image>"] * 64
        toks += ["Ċ"]
    toks += ["<fake_token_around_image>", "<global-img>"] + ["<image>"] * 64 + ["<fake_token_around_image>", "D"]
    box, kind = layout_from_tokens("colsmol", toks)
    assert (kind == 1).sum() == 6 * 64 and (kind == 2).sum() == 64
    i = toks.index("<row_2_col_3>") + 1 + 9                                                   # ô (2,3), hàng 1 cột 1 trong ô
    assert np.allclose(box[i], [(2 + 1 / 8) / 3, (1 + 1 / 8) / 2, (2 + 2 / 8) / 3, (1 + 2 / 8) / 2]), box[i]
    m = inbox_mask(box, kind, [(0.0, 0.0, 0.34, 0.5)])
    assert m[kind == 1].sum() == 64 and m[kind == 2].sum() > 0                               # ô (1,1) + một phần ảnh tổng thể
    # (b) score_unit khớp qmv_update.rerank_scores (cùng đường chấm notebook 13/14)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    P = torch.linalg.qr(torch.randn(128, 128))[0]
    net = qmvu.QMVU("qmvu", P, r=128, L=1, d=32, layers=1, heads=4, ffn=64)
    for mod in (net.dec_q, net.dec_u, net.dec_v):
        torch.nn.init.normal_(mod.fc2.weight, std=0.05)
    net.eval()
    pe = [torch.nn.functional.normalize(torch.randn(int(rng.integers(5, 9)), 128), dim=-1) for _ in range(12)]
    qe = [torch.nn.functional.normalize(torch.randn(int(rng.integers(12, 16)), 128), dim=-1) for _ in range(5)]
    pf, qf = qmvu.Flat.from_list(pe), qmvu.Flat.from_list(qe, qmvu.last10_types(qe))
    cands = [rng.permutation(12)[:int(rng.integers(5, 8))] for _ in range(5)]
    gold = np.array([int(rng.integers(0, 12)) for _ in range(5)])
    res, qlen = score_unit({"x": net}, qf, list(range(5)), pf, cands, gold, "cpu", None, qb=2)
    ref = qmvu.rerank_scores(net, qf, list(range(5)), pf, [c.tolist() for c in cands], "cpu", None)
    for i in range(5):
        assert np.allclose(res["x"]["S"][i, :len(cands[i])], ref[i], atol=1e-5)
    assert res["x"]["tmax"].shape == (int(qlen.sum()), len(SEL))
    assert np.array_equal(res["x"]["tmax"][:, 2], res["x"]["tmax"][:, 3])        # chỉ 1 net -> ref = chính nó
    with torch.no_grad():                                                    # điểm trang = TB max theo token
        o = net(*qf.pad([0], "cpu"))
        D, Dm, _ = pf.pad([int(gold[0])], "cpu")
        s = qmvu.page_scores(qmvu.sim_matrix(o["qp"], o["U"], o["V"], D[None], Dm[None]), qf.pad([0], "cpu")[1])
    assert abs(float(s) - res["x"]["tmax"][:qlen[0], 0].astype(float).mean()) < 2e-3
    # (c) tìm luật: luật cài sẵn phải được tìm ra, và kiểm chứng phải thấy nó trên nửa còn lại
    n = 4000
    lang = rng.choice(["english", "french", "german"], n)
    gap = rng.random(n)
    good = (lang == "english") & (gap < 0.5)
    hit0 = rng.random(n) < 0.5
    hq = {s: np.where(good, rng.random(n) < 0.8, np.where(rng.random(n) < 0.3, ~hit0, hit0)) for s in SEEDS}
    df = pd.DataFrame(dict(model="m", corpus="c", lang=lang, m0_gap12=gap, hit_M0=hit0, qtype=[["x"]] * n, ctype=[["t"]] * n,
                           cluster=np.arange(n) // 2, split=np.where((np.arange(n) // 2) % 2 == 0, *HALVES),
                           **{f"hit_{s}": v for s, v in hq.items()}))
    df["hit_Q"] = df[[f"hit_{s}" for s in SEEDS]].mean(axis=1)
    df["d_hit"] = df["hit_Q"] - df["hit_M0"].astype(float)
    df["win3"] = (~df["hit_M0"]) & df[[f"hit_{s}" for s in SEEDS]].all(axis=1)
    df["loss3"] = df["hit_M0"] & ~df[[f"hit_{s}" for s in SEEDS]].any(axis=1)
    best = search_rules(df, min_n=200)[0]
    assert set(best["rule"].split(" & ")) == {"lang == english", "m0_gap12 <= P50"}, best["rule"]
    tab, mask = validate_rule(df, json.loads(json.dumps(_json_safe(best))), n_boot=200)
    assert tab.loc["thoả luật", "ΔHit@1"] > 15 and mask.sum() > 300
    # (d) CI/p theo cụm: 6 bản sao giống hệt của cùng dữ liệu không được làm CI hẹp đi
    d = rng.choice([-1.0, 0.0, 1.0], 300, p=[0.2, 0.7, 0.1])
    d6, cl6 = np.repeat(d, 6), np.repeat(np.arange(300), 6)
    w = lambda c: c[2] - c[1]
    one, rep6, naive = cluster_ci(d, np.arange(300)), cluster_ci(d6, cl6), cluster_ci(d6, np.arange(1800))
    assert abs(one[0] - rep6[0]) < 1e-12 and abs(w(rep6) / w(one) - 1) < 0.1 and 2.0 < w(one) / w(naive) < 2.9
    assert signflip_p(d6, cl6) >= signflip_p(d6, np.arange(1800)) and signflip_p(np.ones(40), np.arange(40)) < 0.001
    assert signflip_p(np.r_[np.ones(20), -np.ones(20)], np.arange(40)) > 0.9
    c = contingency(np.array([1, 1, 0, 0], bool), np.array([1, 0, 1, 1], bool), np.arange(4), n_boot=50)
    assert c["New_Wins"] == 2 and c["New_Loses"] == 1
    # (e) nhóm câu hỏi: 20 câu x 2 ngôn ngữ, mỗi câu có 2 trang đúng CÙNG mức (đúng tình huống làm bản 1 chia sai)
    Q, rel, boxes = {}, {}, {}
    for b in range(20):
        for li, lg in enumerate(("english", "french")):
            qid = str(100 * li + b)
            Q[qid] = dict(text="", lang=lg, qtype=[], ctype=[], fmt="", answer="Yes", raw="", group=None)
            rel[qid] = {str(2 * b): 2, str(2 * b + 1): 2}
            boxes[qid] = {str(2 * b): [(0.0, 0.0, 50.0, 100.0)]}
    meta = dict(Q=Q, rel=rel, boxes=boxes, P={str(i): dict(doc=f"d{i // 4}", md_len=10 + i) for i in range(40)})
    G, rp = make_groups({"c": meta})
    G = G["c"]
    for b in range(20):
        a, f = str(b), str(100 + b)
        assert G["split"][a] == G["split"][f] and G["cluster"][a] == G["cluster"][f] and G["qgroup"][a] == G["qgroup"][f] is not None
    assert len(set(G["cluster"].values())) == 20 and G["by"] == "tài liệu" and rp.loc["c", "% câu thuộc nhóm đủ ngôn ngữ"] == 100
    assert all(len({G["split"][q] for q in Q if int(q) % 100 in (2 * k, 2 * k + 1)}) == 1 for k in range(10))   # cùng tài liệu
    assert abs(rp.loc["c", HALVES[0]] - rp.loc["c", HALVES[1]]) <= 4
    gb = [gold_best(["0"], ["0", "1"], np.array([o]), rel)[0] for o in ([0, 1], [1, 0])]
    assert gb == [0, 1]                                                       # gold_best đổi theo hạng M0n -> không dùng để chia
    lf = label_feats(meta, {str(i): (100, 100) for i in range(40)})["0"]
    assert lf["n_rel"] == 2 and lf["n_boxes"] == 1 and abs(lf["box_area"] - 0.5) < 0.02 and lf["md_len"] == 10.5
    # (f) trang gần trùng
    sh = lambda t: np.unique(np.array([zlib.crc32(" ".join(t[i:i + 3]).encode()) for i in range(len(t) - 2)], dtype=np.uint32))
    t1 = [f"w{i}" for i in range(40)]
    S = {"1": sh(t1), "2": sh(t1[:36] + ["a", "b", "c", "d"]), "3": sh([f"v{i}" for i in range(40)]), "4": sh(t1[:5])}
    assert dup_score("2", ["1", "3"], S) > 0.7 and dup_score("3", ["1"], S) == 0 and np.isnan(dup_score("4", ["1"], S))
    # (g) ví dụ: mỗi cặp trang một lần, loại trang sai gần trùng
    ex = pd.DataFrame(dict(model="m", corpus=["a", "a", "b", "c"], qid=list("1234"), cluster=list("wxyz"), win3=True, hit_M0=False,
                           box_chance=0.2, dup_M0=[0.0, 0.0, 0.9, 0.0], top_M0="9", m0n_top1="9", top_QMVU_s0="5",
                           gold_pid=["5", "5", "5", "6"], m0_gap12=0.1, n_tok=5, box_area=0.2))
    assert len(pick_examples(ex)) == 1
    return "QMVU analysis selftest OK (layout 3 model, score_unit = rerank_scores, tìm + kiểm chứng luật, CI theo cụm, nhóm câu hỏi, gần trùng)"
