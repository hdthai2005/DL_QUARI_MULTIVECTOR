"""MMDocIR giai đoạn 2: chọn dữ liệu train từ bộ train MMDocIR (HF: MMDocIR/MMDocIR_Train_Dataset), loại trang gần trùng với
bộ test MMDocIR và ViDoRe v3, ghi dạng để qmv_update (notebook 12/13/18) dùng lại nguyên đường encode / đào negative / train.

Sự thật đã kiểm (2026-12-12, file tải từ HF):
  - 7 nguồn: ArxivQA, DUDE, MP-DocVQA, SciQAG, SlideVQA, TAT-DQA, Wiki-ss; tổng 65.319 câu (paper ghi 73.843 và có CUAD, HF không
    có CUAD mà có Wiki-ss -> lệch giữa paper và dữ liệu);
  - annotations_top1_negative/<nguồn>_train.jsonl: mỗi câu 1 trang đúng + 1 trang negative (6 nguồn: negative cùng tài liệu;
    Wiki-ss: tài liệu khác). page_id là int (Wiki-ss: chuỗi). query_id của Wiki-ss không duy nhất -> dùng số dòng;
  - parquet/<nguồn>_filter.parquet: 1 row group, cột file_name, page, domain, image (PNG, vd. 1551×2000), page_size, layouts;
    số dòng = đúng số trang (đúng + negative) trong annotations;
  - ảnh train là PNG độ phân giải cao, ảnh test MMDocIR là JPEG 612×792 -> so byte (sha1) KHÔNG bắt được trang trùng. Vì vậy kiểm
    gần trùng bằng ảnh xám thu nhỏ 32×32 (trừ trung bình, chuẩn hoá) + cos: trên bộ test, cùng một trang sau khi phóng to lên
    2000 px PNG hoặc nén JPEG q60 vẫn có cos ≥ 0,996 (100 trang); chỉ 0,93% trang test có trang ≥ 0,99 ở tài liệu KHÁC.

Định dạng output (thư mục mmdocir_train/):
  pages/pages-<nguồn>-<k>.parquet : một dòng / trang cần dùng: key, src, doc, page, sha1 (bytes GỐC), w0, h0, image{bytes, path}
                                    (ảnh đã thu nhỏ cạnh dài ≤ long_edge, JPEG chất lượng jpeg_q);
  queries.parquet                 : câu đã chọn: src, qrow, query, pos (key), neg (key hoặc "" nếu negative bị loại);
  audit.json, DONE.json.
Trong qmv_update, cả bộ mang nhãn nguồn kỹ thuật "vdr" (dùng chung đường negative có sẵn: câu hỏi có danh sách negative);
`sub` giữ tên nguồn thật.
"""
import hashlib
import io
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np

VERSION = 1
REPO = "MMDocIR/MMDocIR_Train_Dataset"
SOURCES = ["ArxivQA", "DUDE", "MP-DocVQA", "SciQAG", "SlideVQA", "TAT-DQA", "Wiki-ss"]
CFG = dict(max_queries=30000, headroom=1.05, extra=50, long_edge=1024, jpeg_q=90, thumb_n=32, dup_cos=0.99, blank_std=5.0,
           pages_per_file=2500, seed=0)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def norm_query(q):
    import unicodedata
    q = (q or "").strip().split("\n")[0].strip()
    return " ".join(unicodedata.normalize("NFKC", q).casefold().split())


def page_key(src, doc, page):
    return f"{src}|{doc}|{page}"


def doc_of_key(key):
    return key.rsplit("|", 1)[0]


# --------------------------------------------------------------------------- chọn câu
def quotas(counts, total):
    """Chia đều `total` câu cho các nguồn; nguồn nào ít hơn phần chia thì lấy hết, phần dư chia lại cho các nguồn còn lại."""
    q = {k: 0 for k in counts}
    left, act = int(total), {k for k, v in counts.items() if v > 0}
    while left > 0 and act:
        share = max(1, left // len(act))
        for k in sorted(act):
            add = min(share, counts[k] - q[k], left)
            q[k] += add
            left -= add
        act = {k for k in act if q[k] < counts[k]}
    return q


def load_ann(path, src):
    out = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        if not line.strip():
            continue
        r = json.loads(line)
        p, n = r["positive_passages"][0], (r["negative_passages"] or [None])[0]
        out.append(dict(src=src, qrow=i, query=r["query"].strip(), pos=page_key(src, p["doc_name"], p["page_id"]),
                        neg=page_key(src, n["doc_name"], n["page_id"]) if n else ""))
    return out


def candidates(ann, cfg, ref_queries=frozenset()):
    """ann: dict nguồn -> list câu. Bỏ câu trùng chữ với bài test (ref_queries, đã chuẩn hoá) và câu cùng chữ nhưng khác trang
    đúng (qmv_update.build_manifest cũng bỏ các câu này; bỏ trước để quota không bị hụt); mỗi câu chữ giữ một lần.
    Trả về (quota, cand: nguồn -> list câu theo thứ tự cố định, dài ≤ quota × headroom + extra, needed: tập key trang)."""
    pos_of = {}
    for L in ann.values():
        for r in L:
            pos_of.setdefault(norm_query(r["query"]), set()).add(r["pos"])
    stats = dict(total=sum(len(L) for L in ann.values()))
    clean, seen = {}, set()
    n_ref = n_conf = n_dup = 0
    for s in SOURCES:
        keep = []
        for r in sorted(ann.get(s, []), key=lambda r: digest([cfg["seed"], r["src"], r["qrow"]])):
            nq = norm_query(r["query"])
            if not nq or nq in ref_queries:
                n_ref += 1
                continue
            if len(pos_of[nq]) > 1:
                n_conf += 1
                continue
            if nq in seen:
                n_dup += 1
                continue
            seen.add(nq)
            keep.append(r)
        clean[s] = keep
    stats.update(test_text_match=n_ref, conflicting=n_conf, duplicate=n_dup, valid={s: len(v) for s, v in clean.items()})
    quota = quotas({s: len(v) for s, v in clean.items()}, cfg["max_queries"])
    cand = {s: clean[s][:min(len(clean[s]), int(quota[s] * cfg["headroom"]) + cfg["extra"])] for s in clean}
    needed = {k for L in cand.values() for r in L for k in (r["pos"], r["neg"]) if k}
    stats.update(quota=quota, candidates={s: len(v) for s, v in cand.items()}, needed_pages=len(needed))
    return quota, cand, needed, stats


def finalize(cand, quota, blocked_docs, have_pages):
    """Câu cuối cùng: theo thứ tự ứng viên, bỏ câu có trang đúng thuộc tài liệu bị chặn (hoặc thiếu ảnh), lấy đủ quota.
    Negative thuộc tài liệu bị chặn (hoặc thiếu ảnh) -> bỏ negative, giữ câu."""
    final, st = [], {}
    for s, L in cand.items():
        got, drop_pos, drop_neg = [], 0, 0
        for r in L:
            if len(got) >= quota[s]:
                break
            if doc_of_key(r["pos"]) in blocked_docs or r["pos"] not in have_pages:
                drop_pos += 1
                continue
            neg = r["neg"]
            if neg and (doc_of_key(neg) in blocked_docs or neg not in have_pages):
                neg, drop_neg = "", drop_neg + 1
            got.append(dict(r, neg=neg))
        final += got
        st[s] = dict(selected=len(got), quota=quota[s], dropped_blocked_pos=drop_pos, dropped_neg=drop_neg)
    return final, st


# --------------------------------------------------------------------------- ảnh
def thumb(b, n=32):
    """-> (vector n*n float32 đã trừ trung bình + chuẩn hoá, độ lệch chuẩn mức xám 0–255)."""
    from PIL import Image
    im = Image.open(io.BytesIO(b))
    im.draft("L", (n * 4, n * 4))                      # JPEG: giải mã thẳng ở độ phân giải nhỏ
    a = np.asarray(im.convert("L").resize((n, n), Image.BOX), dtype=np.float32).flatten()
    sd = float(a.std())
    a = a - a.mean()
    return a / (np.linalg.norm(a) + 1e-6), sd


def shrink(b, long_edge, q):
    """Thu nhỏ để cạnh dài ≤ long_edge (không phóng to), lưu JPEG chất lượng q. -> (bytes, (w0, h0), (w, h))."""
    from PIL import Image
    im = Image.open(io.BytesIO(b))
    im.load()
    w0, h0 = im.size
    im = im.convert("RGB")
    s = min(1.0, long_edge / max(w0, h0))
    if s < 1.0:
        im = im.resize((max(1, round(w0 * s)), max(1, round(h0 * s))), Image.LANCZOS)
    o = io.BytesIO()
    im.save(o, "JPEG", quality=q)
    return o.getvalue(), (w0, h0), im.size


def thumbs_of(blobs, n=32, threads=4):
    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(lambda b: thumb(b, n), blobs))
    V = np.stack([r[0] for r in res]).astype(np.float16) if res else np.zeros((0, n * n), np.float16)
    return V, np.array([r[1] for r in res], np.float32)


def near_dup(A, B, chunk=4096):
    """Với mỗi hàng của A: cos lớn nhất với các hàng của B và chỉ số. A, B: vector đã chuẩn hoá (float16)."""
    import torch
    Bt = torch.from_numpy(np.asarray(B, np.float32)).T.contiguous()
    mx = np.full(len(A), -1.0, np.float32)
    am = np.full(len(A), -1, np.int64)
    if len(B) == 0:
        return mx, am
    for a in range(0, len(A), chunk):
        S = torch.from_numpy(np.asarray(A[a:a + chunk], np.float32)) @ Bt
        v, i = S.max(1)
        mx[a:a + chunk], am[a:a + chunk] = v.numpy(), i.numpy()
    return mx, am


# --------------------------------------------------------------------------- đọc / ghi
PAGE_SCHEMA = None


def _page_schema():
    import pyarrow as pa
    global PAGE_SCHEMA
    if PAGE_SCHEMA is None:
        PAGE_SCHEMA = pa.schema([("key", pa.string()), ("src", pa.string()), ("doc", pa.string()), ("page", pa.string()),
                                 ("sha1", pa.string()), ("w0", pa.int32()), ("h0", pa.int32()),
                                 ("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())]))])
    return PAGE_SCHEMA


class PageWriter:
    """Ghi trang đã chọn của một nguồn thành nhiều file ≤ per_file trang (để chia đều cho 4 GPU khi encode)."""

    def __init__(self, out_dir, src, per_file):
        self.dir, self.src, self.per, self.k, self.n, self.w, self.buf, self.files = out_dir, src, per_file, 0, 0, None, [], []
        os.makedirs(out_dir, exist_ok=True)

    def _flush(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        if not self.buf:
            return
        if self.w is None:
            p = os.path.join(self.dir, f"pages-{self.src}-{self.k:02d}.parquet")
            self.w, self.n = pq.ParquetWriter(p + ".tmp", _page_schema()), 0
            self.files.append(p)
        cols = {k: [r[k] for r in self.buf] for k in _page_schema().names}
        self.w.write_table(pa.table(cols, schema=_page_schema()), row_group_size=128)
        self.n += len(self.buf)
        self.buf = []
        if self.n >= self.per:
            self._close_file()

    def _close_file(self):
        if self.w is not None:
            self.w.close()
            os.replace(self.files[-1] + ".tmp", self.files[-1])
            self.w, self.k = None, self.k + 1

    def add(self, rec):
        self.buf.append(rec)
        if len(self.buf) >= 128 or self.n + len(self.buf) >= self.per:
            self._flush()

    def close(self):
        self._flush()
        self._close_file()
        return self.files


def stream_source(src, path_or_file, needed, out_dir, cfg, threads=4, batch=32, log=print):
    """Đọc lần lượt mọi dòng của parquet một nguồn: thumbnail MỌI trang (để chặn cả tài liệu), thu nhỏ + ghi trang cần dùng.
    -> dict(keys, docs, V (thumbnail), sd, sha1, files, n_rows, n_written)."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path_or_file, buffer_size=8 << 20, pre_buffer=False)
    pw = PageWriter(out_dir, src, cfg["pages_per_file"])
    keys, V, SD, SH, written, seen = [], [], [], [], 0, set()
    ex = ThreadPoolExecutor(threads)
    n_rows = pf.metadata.num_rows

    def one(rec):
        k, b = rec
        v, sd = thumb(b, cfg["thumb_n"])
        h = hashlib.sha1(b).hexdigest()
        out = None
        if k in needed:
            jb, (w0, h0), _ = shrink(b, cfg["long_edge"], cfg["jpeg_q"])
            out = (jb, w0, h0)
        return k, v, sd, h, out

    for rb in pf.iter_batches(batch_size=batch, columns=["file_name", "page", "image"]):
        d = rb.to_pydict()
        recs = [(page_key(src, f, p), b) for f, p, b in zip(d["file_name"], d["page"], d["image"])]
        for k, v, sd, h, out in ex.map(one, recs):
            keys.append(k)
            V.append(v.astype(np.float16))
            SD.append(sd)
            SH.append(h)
            if out is not None and k not in seen:
                seen.add(k)
                doc, page = k.split("|", 1)[1].rsplit("|", 1)
                pw.add(dict(key=k, src=src, doc=doc, page=page, sha1=h, w0=out[1], h0=out[2],
                            image=dict(bytes=out[0], path=k)))
                written += 1
        if len(keys) % (batch * 100) == 0:
            log(f"  {src}: {len(keys)}/{n_rows} dòng")
    ex.shutdown()
    files = pw.close()
    return dict(keys=keys, docs=[doc_of_key(k) for k in keys], V=np.stack(V) if V else np.zeros((0, cfg["thumb_n"] ** 2), np.float16),
                sd=np.array(SD, np.float32), sha1=SH, files=files, n_rows=len(keys), n_written=written)


def block_docs(res, ref_V, ref_sha1, cfg):
    """Tài liệu train bị chặn nếu có ÍT NHẤT một trang gần trùng (cos ≥ dup_cos, trang không trắng) hoặc trùng byte với bài
    test. -> (tập tài liệu bị chặn, thống kê)."""
    mx, _ = near_dup(res["V"], ref_V)
    blank = res["sd"] < cfg["blank_std"] if cfg.get("blank_std") else np.zeros(len(mx), bool)
    hit = ((mx >= cfg["dup_cos"]) & ~blank) | np.array([h in ref_sha1 for h in res["sha1"]], bool)
    docs = np.array(res["docs"])
    blocked = set(docs[hit].tolist())
    st = dict(rows=len(mx), pages_near_dup=int(hit.sum()), blank_skipped=int(((mx >= cfg["dup_cos"]) & blank).sum()),
              docs=int(len(set(docs.tolist()))), docs_blocked=len(blocked),
              maxcos_pct={str(p): float(np.percentile(mx, p)) for p in (50, 90, 99, 99.9)} if len(mx) else {},
              n_ge={str(t): int((mx >= t).sum()) for t in (0.95, 0.97, 0.98, 0.99, 0.995)})
    return blocked, st


def reference(dirs, n=32, threads=4, log=print):
    """Thư mục dạng BEIR (corpus/*.parquet có image{bytes}, queries/*.parquet): ViDoRe v3 và bộ test MMDocIR (output nb25).
    -> (V thumbnail mọi trang, tập sha1 byte ảnh, tập câu hỏi đã chuẩn hoá (mọi ngôn ngữ), thống kê theo thư mục)."""
    import glob
    import pyarrow.parquet as pq
    import vidore_bl as bl
    Vs, H, Qs, st = [], set(), set(), {}
    for d in dirs:
        blobs = []
        for f in sorted(glob.glob(os.path.join(d, "corpus", "*.parquet"))):
            for rb in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["image"]):
                blobs += [x["bytes"] for x in rb.column("image").to_pylist() if x and x.get("bytes")]
        V, _ = thumbs_of(blobs, n, threads)
        H |= {hashlib.sha1(b).hexdigest() for b in blobs}
        qs = {norm_query(q["text"]) for q in bl.load_queries(d)}
        Vs.append(V)
        Qs |= qs
        st[os.path.basename(d.rstrip("/\\"))] = dict(pages=len(blobs), queries=len(qs))
        log(f"  tham chiếu {d}: {len(blobs)} trang, {len(qs)} câu")
        del blobs
    return np.concatenate(Vs) if Vs else np.zeros((0, n * n), np.float16), H, Qs, st


def write_queries(final, out_dir):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = {k: [r[k] for r in final] for k in ("src", "qrow", "query", "pos", "neg")}
    pq.write_table(pa.table(cols), os.path.join(out_dir, "queries.parquet"))


def find_subset(roots=("/kaggle/input", "/kaggle/working")):
    import vidore_bl as bl
    hits = bl.find_paths(os.path.join("mmdocir_train", "DONE.json"), roots, max_depth=5, kind="file")
    return os.path.dirname(hits[0]) if hits else None


def scan_subset(d):
    """-> (rows, files) đúng định dạng qmv_update.build_manifest (nguồn kỹ thuật "vdr"): một dòng câu hỏi / câu đã chọn và một
    dòng không có câu hỏi / trang (để negative tìm được trang). Thứ tự file và dòng = thứ tự đọc của qmv_update.encode_worker."""
    import pyarrow.parquet as pq
    files = sorted(os.path.join(d, "pages", f) for f in os.listdir(os.path.join(d, "pages")) if f.endswith(".parquet"))
    loc = {}
    for fi, f in enumerate(files):
        t = pq.read_table(f, columns=["key", "sha1", "src", "doc"]).to_pydict()
        for ri, (k, h, s, doc) in enumerate(zip(t["key"], t["sha1"], t["src"], t["doc"])):
            assert k not in loc, f"trang lặp: {k}"
            loc[k] = dict(file=fi, row=ri, hash=h, doc="vdr:" + doc_of_key(k), sub=s)
    Qt = pq.read_table(os.path.join(d, "queries.parquet")).to_pydict()
    rows, used = [], set()
    for s, query, pos, neg in zip(Qt["src"], Qt["query"], Qt["pos"], Qt["neg"]):
        assert pos in loc, f"thiếu ảnh trang đúng {pos}"
        rows.append(dict(src="vdr", query=query, vid=pos, negs=[neg] if neg else [], **loc[pos]))
        used.add(pos)
        if neg:
            assert neg in loc, f"thiếu ảnh trang negative {neg}"
            used.add(neg)
    for k in sorted(used):
        rows.append(dict(src="vdr", query="", vid=k, negs=[], **loc[k]))
    return rows, files


# --------------------------------------------------------------------------- selftest
def selftest():
    import tempfile
    from PIL import Image, ImageDraw
    assert quotas({"a": 10, "b": 100, "c": 100}, 90) == {"a": 10, "b": 40, "c": 40}
    assert sum(quotas({"a": 5, "b": 7}, 100).values()) == 12
    rng = np.random.default_rng(0)

    def page(seed, w=600, h=780, fmt="PNG"):
        r = np.random.default_rng(seed)
        im = Image.new("RGB", (w, h), "white")
        dr = ImageDraw.Draw(im)
        for _ in range(40):                       # toạ độ tỉ lệ: cùng seed = cùng trang ở mọi độ phân giải
            x, y, L = r.uniform(0.03, 0.8), r.uniform(0.03, 0.97), r.uniform(0.05, 0.18)
            dr.rectangle([int(x * w), int(y * h), int((x + L) * w), int(y * h + 0.008 * h)], fill=(0, 0, 0))
        o = io.BytesIO()
        im.save(o, fmt, quality=85) if fmt == "JPEG" else im.save(o, fmt)
        return o.getvalue()

    # cùng trang khác độ phân giải / định dạng -> cos rất cao; trang khác -> thấp hơn ngưỡng
    a, b = thumb(page(1, 1551, 2000))[0], thumb(shrink(page(1, 1551, 2000), 792, 60)[0])[0]
    c = thumb(page(2, 1551, 2000))[0]
    assert float(a @ b) >= 0.99 and float(a @ c) < 0.9, (float(a @ b), float(a @ c))
    jb, (w0, h0), (w, h) = shrink(page(3, 1551, 2000), 1024, 90)
    assert (w0, h0) == (1551, 2000) and max(w, h) == 1024 and Image.open(io.BytesIO(jb)).format == "JPEG"
    assert shrink(page(3, 500, 600), 1024, 90)[2] == (500, 600)          # không phóng to

    # luồng đầy đủ trên 2 nguồn mô phỏng
    import pyarrow as pa
    import pyarrow.parquet as pq
    with tempfile.TemporaryDirectory() as tmp:
        ann = {}
        for s, nd in (("DUDE", 4), ("Wiki-ss", 6)):
            fn, pg, im, L = [], [], [], []
            for di in range(nd):
                for p in range(2):
                    fn.append(f"d{di}")
                    pg.append(p if s == "DUDE" else str(p))
                    im.append(page(100 * (s == "DUDE") + 10 * di + p, 900, 1160))
                L.append(dict(query=f"{s} question {di}?", positive_passages=[dict(doc_name=f"d{di}", page_id=0 if s == "DUDE" else "0")],
                              negative_passages=[dict(doc_name=f"d{di}", page_id=1 if s == "DUDE" else "1")]))
            L.append(dict(query="What is the title?", positive_passages=[dict(doc_name="d0", page_id=0 if s == "DUDE" else "0")],
                          negative_passages=[]))                                   # cùng chữ, khác trang ở 2 nguồn -> bỏ
            pq.write_table(pa.table({"file_name": fn, "page": pg, "image": im}), os.path.join(tmp, f"{s}.parquet"))
            with open(os.path.join(tmp, f"{s}.jsonl"), "w", encoding="utf-8") as fh:
                fh.write("\n".join(json.dumps(x) for x in L))
            ann[s] = load_ann(os.path.join(tmp, f"{s}.jsonl"), s)
        cfg = dict(CFG, max_queries=7, headroom=1.0, extra=1, pages_per_file=3)
        quota, cand, needed, st = candidates(ann, cfg, ref_queries={norm_query("Wiki-ss question 5?")})
        assert st["conflicting"] == 2 and st["test_text_match"] == 1 and sum(quota.values()) == 7, st
        # bài test chứa trang d1/0 của DUDE (ảnh JPEG nhỏ) -> chặn cả tài liệu DUDE|d1
        ref_V, _ = thumbs_of([shrink(page(100 + 10, 900, 1160), 612, 60)[0], page(999)])
        out, have, blocked = os.path.join(tmp, "out"), set(), set()
        for s, nd in (("DUDE", 4), ("Wiki-ss", 6)):
            res = stream_source(s, os.path.join(tmp, f"{s}.parquet"), needed, os.path.join(out, "pages"), cfg, threads=2,
                                batch=3, log=lambda *x: None)
            assert res["n_rows"] == 2 * nd and res["n_written"] == len([k for k in needed if k.startswith(s + "|")])
            have |= {k for k in needed if k.startswith(s + "|")}
            b, bst = block_docs(res, ref_V, set(), cfg)
            blocked |= b
        assert blocked == {"DUDE|d1"}, blocked
        final, fst = finalize(cand, quota, blocked, have)
        assert all(doc_of_key(r["pos"]) != "DUDE|d1" for r in final) and len(final) == 6, (len(final), fst)
        assert fst["DUDE"]["dropped_blocked_pos"] == 1 and fst["Wiki-ss"]["selected"] == 3
        write_queries(final, out)
        rows, files = scan_subset(out)
        assert len(files) >= 4 and all(r["src"] == "vdr" for r in rows)
        nq = [r for r in rows if r["query"]]
        assert len(nq) == 6 and all(r["negs"] for r in nq)
        t = pq.read_table(files[0]).to_pylist()[0]
        assert Image.open(io.BytesIO(t["image"]["bytes"])).size[1] == 1024
        # đúng định dạng build_manifest + thứ tự đọc của encode_worker
        import qmv_update as qmvu
        man = qmvu.build_manifest([dict(r) for r in rows], files, set(), set(),
                                  dict(data=dict(qmvu.CFG["data"], ct_max_queries=0, vdr_max_queries=100, max_pages=1000)))
        assert man["audit"]["selected_queries"]["vdr"] == 6 and man["audit"]["conflicting_queries"] == 0
        for p in man["pages"]:
            r = pq.read_table(files[p["file"]], columns=["sha1"]).column("sha1").to_pylist()[p["row"]]
            assert r == p["hash"]
        assert sum(len(q["negs"]) for q in man["queries"] if q["split"] == "train") > 0
    return "mmdocir_train selftest OK (quota, lọc câu trùng, thumbnail gần trùng, thu nhỏ, chặn tài liệu, scan -> build_manifest)"


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    print(selftest())
