"""QMV-Update: QuARI cho multi-vector, bản sửa các lỗi đã tìm thấy ở QMV_A (notebook 03–08 và notebook của bạn user).

Sửa so với QMV_A (mỗi mục ghi nguồn phát hiện):
  1. Nhiễu kiểu QuARI CHỈ vào đầu vào hypernetwork; câu hỏi dùng để chấm điểm là câu hỏi sạch
     (QMV_A cộng nhiễu σ=0.1·u·N(0,I) vào cả q dùng chấm điểm khi train -> lệch train/test; bạn user phát hiện, `noise_leak`).
  2. T = U Vᵀ HẠNG 128 = E, khởi tạo U = V = P (cơ sở trực giao đủ 128 chiều) => T = I lúc đầu, điểm = M0n chính xác
     (QMV_A: hạng 64 khởi tạo PCA mất −0,0167 nDCG trước khi học; notebook 08). Vẫn đúng dạng QuARI T = U Vᵀ, không cộng I.
     Lệch QuARI: hạng 128 thay vì 64 (QuARI dùng 64 trên E = 512–1152).
  3. Dùng MỌI token (kể cả token prompt) như M0n/MTEB (QMV_A chỉ dùng token ảnh: −0,0073; notebook 08).
  4. Hard negative CÙNG TÀI LIỆU (trang anh em, chọn trang khó nhất theo M0) và loại trang anh em khỏi semi-positive
     (bạn user phát hiện: lỗi hạng 1 hay là nhầm trang anh em; semi-positive cũ hay chính là trang anh em).
  5. Không resume checkpoint của thiết kế/dữ liệu khác (fingerprint).
Giữ như QMV_A: hypernetwork transformer + token U/V khởi tạo 0, lặp L=4, độ giống A (cos sau chuẩn hoá T d), semi-positive,
loss tương phản đối xứng, lr 1e-5 -> 2e-7, batch 32 (16 ColPali + 16 VDR), τ = 0.02.

Đối chứng chạy cùng: TA (một T = U Vᵀ học được, dùng chung mọi câu hỏi, khởi tạo = I) — baseline mà paper QuARI so trực tiếp.
Đánh giá: xếp lại top-100 của M0n (lấy từ output notebook 11) trên 8 corpus ViDoRe v3, câu hỏi 6 ngôn ngữ (như Bảng 1),
kèm tiếng Anh (Bảng 9) và tiếng Pháp (Bảng 10).

Mọi số trong file này là thiết kế/đề xuất; chưa có kết quả GPU.
"""
from __future__ import annotations

import gc
import glob
import hashlib
import json
import math
import os
import re
import shutil
import time
import traceback
import unicodedata
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import vidore_bl as bl

VERSION = 2              # 2: checkpoint khởi tạo không còn được chọn làm "best"; chấm thêm bước cuối
DATA_VERSION = 1         # phiên bản cách chọn dữ liệu (fingerprint notebook 12) — tách khỏi VERSION để output nb12 cũ vẫn dùng được
CFG = dict(
    data=dict(ct_max_queries=15000, vdr_max_queries=15000, max_pages=36000, val_frac=0.05, seed=0, query_chunk=2048),
    model=dict(r=128, L=4, d=256, layers=4, heads=8, ffn=1024, dropout=0.1, max_len=256, sigma=0.1),
    train=dict(steps=5000, batch=32, lr=1e-5, lr_min=2e-7, warmup_frac=0.05, wd=0.01, clip=1.0, tau=0.02,
               n_hard=7, n_sib=3, n_semi=2, semi_k=100, semi_tau=0.05, skip_top=3, mine_k=100, eval_every=500,
               val_q=1024, log_every=100, amp="bfloat16"),
    runs=[["QMVU", 0], ["QMVU", 1], ["QMVU", 2], ["TA", 0]],
    eval=dict(R=100, bootstrap=10000),
)
TYPE_TEXT, TYPE_AUG, TYPE_U, TYPE_V = 0, 1, 2, 3
NEG = -1e4
log = bl.log


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def write_json(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False)
    os.replace(tmp, path)


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ===========================================================================
# 1. Dữ liệu train: quét ColPali train + VDR tiếng Anh, loại trùng ViDoRe v3, chọn câu hỏi/trang, chia train/val
# ===========================================================================
VDR_ID = re.compile(r"^[a-z]{2}_\d+_([0-9a-f]{40})$")


def clean_query(q):
    """Bỏ dòng hướng dẫn trả lời kiểu DocVQA ("\\nYour answer should be very brief.")."""
    return (q or "").strip().split("\n")[0].strip()


def norm_query(q):
    return " ".join(unicodedata.normalize("NFKC", clean_query(q)).casefold().split())


def colpali_doc_key(source, image_filename):
    """Nhóm theo tài liệu (giống quari_bind.data_sources): arxiv -> mã bài; pdf/tatdqa -> file .pdf; docvqa -> chính ảnh."""
    fn = image_filename or ""
    if source == "arxiv_qa":
        return "arxiv:" + os.path.basename(fn).rsplit("_", 1)[0]
    m = re.search(r"^(.*?\.pdf)", fn)
    return m.group(1) if m else fn


def bytes_hash(b):
    return hashlib.sha1(b).hexdigest()


def find_train_sources(roots=("/kaggle/input",)):
    ct_dirs = [p for p in bl.find_paths("colpali_train_set", roots)
               if glob.glob(os.path.join(p, "**", "train-*.parquet"), recursive=True)]
    vdr_dirs = [p for p in bl.find_paths("vdr_multilingual_en", roots) if glob.glob(os.path.join(p, "en", "*.parquet"))]
    ct = sorted(glob.glob(os.path.join(ct_dirs[0], "**", "train-*.parquet"), recursive=True)) if ct_dirs else []
    vdr = sorted(glob.glob(os.path.join(vdr_dirs[0], "en", "*.parquet"))) if vdr_dirs else []
    return ct, vdr


def _scan_file(path, src, fi):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols = ["query", "image", "image_filename", "source", "page"] if src == "ct" else ["id", "query", "image", "negatives", "language"]
    miss = set(cols) - set(pf.schema_arrow.names)
    assert not miss, f"{path} thiếu cột {miss}"
    rows, ri = [], 0
    for rb in pf.iter_batches(batch_size=32, columns=cols):
        for r in rb.to_pylist():
            img = r.get("image") or {}
            b = img.get("bytes") if isinstance(img, dict) else None
            if b:
                if src == "ct":
                    doc = "ct:" + colpali_doc_key(r["source"], r["image_filename"])
                    rows.append(dict(src=src, file=fi, row=ri, hash=bytes_hash(b), doc=doc, query=clean_query(r["query"]),
                                     sub=r.get("source") or ""))
                else:
                    assert r["language"] == "en", f"VDR en chứa language={r['language']}"
                    m = VDR_ID.fullmatch(r["id"] or "")
                    rows.append(dict(src=src, file=fi, row=ri, hash=bytes_hash(b), doc="vdr:" + (m.group(1) if m else r["id"]),
                                     query=clean_query(r["query"]), vid=r["id"], negs=list(r["negatives"] or []), sub="vdr"))
            ri += 1
    return rows


def scan_sources(ct_files, vdr_files, threads=8):
    jobs = [(f, "ct", i) for i, f in enumerate(ct_files)] + [(f, "vdr", len(ct_files) + i) for i, f in enumerate(vdr_files)]
    with ThreadPoolExecutor(threads) as ex:
        parts = list(ex.map(lambda j: _scan_file(*j), jobs))
    return [r for p in parts for r in p], [j[0] for j in jobs]


def scan_v3_reference(v3_dirs, threads=8):
    """Hash bytes ảnh trang + câu hỏi chuẩn hoá (CẢ 6 ngôn ngữ) của 8 corpus ViDoRe v3."""
    import pyarrow.parquet as pq

    def one(d):
        hs = set()
        for f in sorted(glob.glob(os.path.join(d, "corpus", "*.parquet"))):
            for rb in pq.ParquetFile(f).iter_batches(batch_size=32, columns=["image"]):
                for x in rb.column("image").to_pylist():
                    if x and x.get("bytes"):
                        hs.add(bytes_hash(x["bytes"]))
        qs = {norm_query(q["text"]) for q in bl.load_queries(d)}
        return hs, qs

    with ThreadPoolExecutor(threads) as ex:
        res = list(ex.map(one, v3_dirs))
    return set().union(*[r[0] for r in res]), set().union(*[r[1] for r in res])


def build_manifest(rows, files, ref_hashes, ref_queries, cfg):
    """Chọn câu hỏi/trang. Kiểm tra trùng là so KHỚP CHÍNH XÁC (bytes ảnh, câu hỏi chuẩn hoá) — không bắt near-duplicate."""
    dc = cfg["data"]
    seed = dc["seed"]
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb_ = find(a), find(b)
        if ra != rb_:
            parent[max(ra, rb_)] = min(ra, rb_)

    first_doc_of_hash = {}
    for r in rows:                                   # cùng ảnh ở hai tài liệu -> gộp nhóm (để không lọt qua hai split)
        find(r["doc"])
        if r["hash"] in first_doc_of_hash:
            union(first_doc_of_hash[r["hash"]], r["doc"])
        else:
            first_doc_of_hash[r["hash"]] = r["doc"]
    for r in rows:
        r["nq"] = norm_query(r["query"]) if r["query"] else ""
    blocked = {find(r["doc"]) for r in rows if r["hash"] in ref_hashes or (r["nq"] and r["nq"] in ref_queries)}
    audit = dict(rows=len(rows), rows_ct=sum(r["src"] == "ct" for r in rows), rows_vdr=sum(r["src"] == "vdr" for r in rows),
                 test_match_rows=sum(1 for r in rows if r["hash"] in ref_hashes or (r["nq"] and r["nq"] in ref_queries)),
                 blocked_groups=len(blocked))
    rows = [r for r in rows if find(r["doc"]) not in blocked]
    audit["rows_after_test_block"] = len(rows)
    by_q = {}
    for r in rows:
        if r["nq"]:
            by_q.setdefault(r["nq"], []).append(r)
    conflict = {q for q, rs in by_q.items() if len({x["hash"] for x in rs}) > 1}
    audit["conflicting_queries"] = len(conflict)
    seen, cands = set(), {"ct": [], "vdr": []}
    for r in rows:
        if not r["nq"] or r["nq"] in conflict or r["nq"] in seen:
            continue
        seen.add(r["nq"])
        cands[r["src"]].append(r)
    for s in cands:
        cands[s].sort(key=lambda r: digest([seed, s, r["nq"], r["hash"]]))
    sel = {"ct": cands["ct"][:dc["ct_max_queries"]], "vdr": cands["vdr"][:dc["vdr_max_queries"]]}
    audit["valid_queries"] = {s: len(v) for s, v in cands.items()}

    def split_of(doc):
        return "val" if int(digest([seed, "split", find(doc)])[:8], 16) % 10000 < dc["val_frac"] * 10000 else "train"

    loc = {}
    for r in rows:
        loc.setdefault(r["hash"], r)
    pages, page_idx = [], {}

    def add_page(h):
        if h not in page_idx:
            r = loc[h]
            page_idx[h] = len(pages)
            pages.append(dict(hash=h, src=r["src"], file=r["file"], row=r["row"], doc=find(r["doc"]), split=split_of(r["doc"])))
        return page_idx[h]

    queries, skipped = [], 0
    inter = [x for pair in zip(sel["ct"], sel["vdr"]) for x in pair] + sel["ct"][len(sel["vdr"]):] + sel["vdr"][len(sel["ct"]):]
    for r in inter:
        if r["hash"] not in page_idx and len(pages) >= dc["max_pages"]:
            skipped += 1
            continue
        p = add_page(r["hash"])
        queries.append(dict(qid=f"{r['src']}:{digest([r['nq'], r['hash']])[:20]}", src=r["src"], text=r["query"],
                            page=p, split=pages[p]["split"], negs=list(r.get("negs") or [])))
    vid2hash = {r["vid"]: r["hash"] for r in rows if r["src"] == "vdr"}
    n_neg_pages = 0
    for q in queries:                                # negative do VDR cung cấp: chỉ trang train, trong ngân sách trang
        if q["split"] != "train":
            q["negs"] = []
            continue
        keep = []
        for vid in q["negs"]:
            h = vid2hash.get(vid)
            if h is None or split_of(loc[h]["doc"]) != "train":
                continue
            if h not in page_idx:
                if len(pages) >= dc["max_pages"]:
                    continue
                n_neg_pages += 1
            keep.append(add_page(h))
        q["negs"] = [p for p in keep if p != q["page"]]
    audit.update(selected_queries={s: sum(q["src"] == s for q in queries) for s in ("ct", "vdr")},
                 queries_skipped_page_budget=skipped, pages=len(pages), pages_vdr_negative_only=n_neg_pages,
                 split_queries={s: sum(q["split"] == s for q in queries) for s in ("train", "val")},
                 pages_by_src={s: sum(p["src"] == s for p in pages) for s in ("ct", "vdr")},
                 docs_with_siblings=sum(1 for d, c in _doc_counts(pages).items() if c > 1))
    man = dict(version=DATA_VERSION, data_cfg=dc, files=[os.path.basename(f) for f in files], pages=pages, queries=queries,
               audit=audit)
    man["fingerprint"] = digest([DATA_VERSION, dc, [p["hash"] for p in pages], [(q["text"], q["page"], q["split"]) for q in queries]])
    return man


def _doc_counts(pages):
    c = {}
    for p in pages:
        c[p["doc"]] = c.get(p["doc"], 0) + 1
    return c


# ===========================================================================
# 2. Encode dữ liệu train trên nhiều GPU (mỗi GPU một tiến trình, chia theo FILE parquet để không đọc trùng)
# ===========================================================================
def assign_files(man, n):
    need = {}
    for i, p in enumerate(man["pages"]):
        need.setdefault(p["file"], []).append(i)
    load, plan = [0] * n, [[] for _ in range(n)]
    for f, idx in sorted(need.items(), key=lambda kv: -len(kv[1])):
        r = int(np.argmin(load))
        plan[r].append(f)
        load[r] += len(idx)
    return plan, need


def find_shard(work, rel, roots=("/kaggle/input",)):
    p = os.path.join(work, rel)
    if os.path.isfile(p):
        return p
    hits = bl.find_paths(os.path.join("qmvu_enc", os.path.basename(work.rstrip("/\\")), rel), roots, max_depth=4, kind="file")
    return hits[0] if hits else None


def save_flat(prefix, embs, extra=None):
    """embs: list tensor [n_i, 128] -> prefix_emb.npy (fp16 phẳng) + prefix_off.npy (+ các mảng phụ)."""
    lens = np.array([e.shape[0] for e in embs], dtype=np.int64)
    off = np.zeros(len(embs) + 1, dtype=np.int64)
    off[1:] = np.cumsum(lens)
    flat = torch.cat(embs).to(torch.float16).numpy() if embs else np.zeros((0, 128), np.float16)
    for name, arr in [("emb", flat), ("off", off)] + list((extra or {}).items()):
        np.save(prefix + f"_{name}.tmp.npy", arr)
        os.replace(prefix + f"_{name}.tmp.npy", prefix + f"_{name}.npy")


@torch.no_grad()
def encode_queries_typed(enc, texts, bs=64):
    """Embedding câu hỏi + cờ token augmentation (theo id token), như M0n: giữ mọi token có attention_mask = 1."""
    aug_id = enc.proc.tokenizer.convert_tokens_to_ids(enc.proc.query_augmentation_token)
    embs, types = [], []
    for i in range(0, len(texts), bs):
        b = enc.proc.process_queries(texts=texts[i:i + bs])
        ids, am = b["input_ids"], b["attention_mask"].bool()
        e = bl.embed_batch(enc.model, b, enc.device, enc.extra)
        for k in range(len(e)):
            t = (ids[k][am[k]] == aug_id).to(torch.uint8)
            assert t.shape[0] == e[k].shape[0]
            embs.append(e[k])
            types.append(t)
    return embs, types


def encode_worker(rank, n, device, model, base_dir, adapter_dir, dtype_name, man_path, src_files, work, deadline, log_path):
    import sys
    fh = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = fh
    tag = f"[{model}|gpu{rank}]"
    try:
        if torch.device(device).type == 'cuda':
            torch.cuda.set_device(torch.device(device))
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(1, n)))
        man = read_json(man_path)
        plan, need = assign_files(man, n)
        enc = bl.Encoder(model, base_dir, adapter_dir, device=device, dtype=getattr(torch, bl.resolve_dtype(model, dtype_name)))
        bs = bl.MODELS[model]["page_bs"]
        pool = ThreadPoolExecutor(4)
        import pyarrow.parquet as pq
        for f in plan[rank]:
            rel = os.path.join("shards", f"pages_f{f:03d}")
            if find_shard(work, rel + "_done.json"):
                log(f"{tag} file {f}: đã có shard, bỏ qua")
                continue
            if time.time() > deadline:
                log(f"{tag} hết hạn trước file {f}")
                return
            want = {man["pages"][i]["row"]: i for i in need[f]}
            t0, ids, embs, buf = time.time(), [], [], []

            def flush(buf):
                nonlocal bs
                imgs = list(pool.map(bl._decode, [b for _, b in buf]))
                e, bs = enc.encode_images(imgs, bs)
                ids.extend(i for i, _ in buf)
                embs.extend(e)

            ri = 0
            for rb in pq.ParquetFile(src_files[f]).iter_batches(batch_size=32, columns=["image"]):
                for x in rb.column("image").to_pylist():
                    if ri in want:
                        buf.append((want[ri], x["bytes"]))
                        if len(buf) == bs:
                            flush(buf)
                            buf = []
                    ri += 1
                if time.time() > deadline:
                    log(f"{tag} hết hạn giữa file {f}; bỏ shard dở")
                    return
            if buf:
                flush(buf)
            assert sorted(ids) == sorted(need[f]), f"file {f}: thiếu trang"
            os.makedirs(os.path.join(work, "shards"), exist_ok=True)
            save_flat(os.path.join(work, rel), embs, dict(idx=np.asarray(ids, dtype=np.int64)))
            write_json(os.path.join(work, rel + "_done.json"), dict(pages=len(ids), sec=time.time() - t0))
            log(f"{tag} file {f}: {len(ids)} trang trong {(time.time() - t0) / 60:.1f} phút "
                f"({len(ids) / max(1e-9, time.time() - t0):.1f} trang/s)")
        Q = man["queries"]
        ch = man["data_cfg"]["query_chunk"]
        for k in range(rank, (len(Q) + ch - 1) // ch, n):
            rel = os.path.join("shards", f"queries_c{k:03d}")
            if find_shard(work, rel + "_done.json"):
                continue
            if time.time() > deadline:
                log(f"{tag} hết hạn trước khối câu hỏi {k}")
                return
            part = Q[k * ch:(k + 1) * ch]
            embs, types = encode_queries_typed(enc, [q["text"] for q in part])
            for t in types:   # quy ước dùng cho câu hỏi đánh giá: token augmentation là 10 token cuối
                assert int(t.sum()) == 10 and bool(t[-10:].all()), "token augmentation không phải 10 token cuối"
            os.makedirs(os.path.join(work, "shards"), exist_ok=True)
            save_flat(os.path.join(work, rel), embs, dict(types=torch.cat(types).numpy()))
            write_json(os.path.join(work, rel + "_done.json"), dict(queries=len(part)))
            log(f"{tag} khối câu hỏi {k}: {len(part)} câu")
        log(f"{tag} KẾT THÚC")
    except BaseException:
        log(f"{tag} LỖI:\n" + traceback.format_exc())
        fh.flush()
        raise SystemExit(1)


def _spawn(target, arg_list, logs, poll=20):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    procs = []
    for args in arg_list:
        p = ctx.Process(target=target, args=args, daemon=False)
        p.start()
        procs.append(p)
    pos = [0] * len(logs)

    def tail():
        for r, lp in enumerate(logs):
            if os.path.isfile(lp):
                with open(lp, encoding="utf-8", errors="replace") as fh:
                    fh.seek(pos[r])
                    new = fh.read()
                    pos[r] = fh.tell()
                for line in new.splitlines():
                    if line.strip() and "Loading weights" not in line and "it/s]" not in line:
                        print(line, flush=True)

    while any(p.is_alive() for p in procs):
        time.sleep(poll)
        tail()
    tail()
    return [p.exitcode for p in procs]


def run_encode(model, base_dir, adapter_dir, man, src_files, work, devices, dtype_name="auto", deadline=None, poll=20):
    """Encode trang + câu hỏi train trên mọi thiết bị, rồi gộp thành train/{pages,queries}_*.npy. Trả về True nếu xong."""
    deadline = deadline or time.time() + 1e9
    prev = find_shard(work, os.path.join("train", "DONE.json"))
    if prev and read_json(prev).get("fingerprint") == man["fingerprint"]:
        log(f"[{model}] dữ liệu train đã encode xong ({os.path.dirname(prev)}), bỏ qua")
        return True
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    man_path = os.path.join(work, "train", "manifest.json")
    write_json(man_path, man)
    logs = [os.path.join(work, "logs", f"encode_{model}_r{r}.log") for r in range(len(devices))]
    codes = _spawn(encode_worker, [(r, len(devices), d, model, base_dir, adapter_dir, dtype_name, man_path, src_files, work,
                                    deadline, logs[r]) for r, d in enumerate(devices)], logs, poll)
    if any(c != 0 for c in codes):
        raise RuntimeError(f"tiến trình encode lỗi (exit {codes}); xem log ở trên / {logs}")
    plan, need = assign_files(man, len(devices))
    n_chunks = (len(man["queries"]) + man["data_cfg"]["query_chunk"] - 1) // man["data_cfg"]["query_chunk"]
    p_done = [find_shard(work, os.path.join("shards", f"pages_f{f:03d}_done.json")) for f in need]
    q_done = [find_shard(work, os.path.join("shards", f"queries_c{k:03d}_done.json")) for k in range(n_chunks)]
    if not all(p_done) or not all(q_done):
        log(f"[{model}] CHƯA XONG: {sum(map(bool, p_done))}/{len(p_done)} file trang, {sum(map(bool, q_done))}/{n_chunks} "
            f"khối câu hỏi. Save Version, gắn output này làm input rồi chạy lại.")
        return False
    merge_shards(work, man, list(need), n_chunks)
    return True


def merge_shards(work, man, files, n_chunks):
    """Gộp shard theo đúng thứ tự trang/câu hỏi của manifest bằng memmap (không giữ toàn bộ trong RAM)."""
    out = os.path.join(work, "train")
    os.makedirs(out, exist_ok=True)
    P = len(man["pages"])
    lens = np.zeros(P, dtype=np.int64)
    shards = []
    for f in files:
        pre = find_shard(work, os.path.join("shards", f"pages_f{f:03d}_done.json")).replace("_done.json", "")
        off, idx = np.load(pre + "_off.npy"), np.load(pre + "_idx.npy")
        lens[idx] = np.diff(off)
        shards.append((pre, off, idx))
    goff = np.zeros(P + 1, dtype=np.int64)
    goff[1:] = np.cumsum(lens)
    assert (lens > 0).all(), "có trang chưa được encode"
    mm = np.lib.format.open_memmap(os.path.join(out, "pages_emb.tmp.npy"), mode="w+", dtype=np.float16, shape=(int(goff[-1]), 128))
    for pre, off, idx in shards:
        e = np.load(pre + "_emb.npy", mmap_mode="r")
        for k, i in enumerate(idx):
            mm[goff[i]:goff[i + 1]] = e[off[k]:off[k + 1]]
        mm.flush()
        del e
        if pre.startswith(work):                     # xoá ngay shard đã chép để đĩa không chứa hai bản cùng lúc
            for s in ("_emb.npy", "_off.npy", "_idx.npy", "_done.json"):
                if os.path.isfile(pre + s):
                    os.remove(pre + s)
    mm.flush()
    del mm
    os.replace(os.path.join(out, "pages_emb.tmp.npy"), os.path.join(out, "pages_emb.npy"))
    np.save(os.path.join(out, "pages_off.npy"), goff)
    qe, qo, qt = [], [0], []
    for k in range(n_chunks):
        pre = find_shard(work, os.path.join("shards", f"queries_c{k:03d}_done.json")).replace("_done.json", "")
        e, o, t = np.load(pre + "_emb.npy"), np.load(pre + "_off.npy"), np.load(pre + "_types.npy")
        qe.append(e)
        qt.append(t)
        qo.extend((o[1:] + qo[-1]).tolist())
    np.save(os.path.join(out, "queries_emb.npy"), np.concatenate(qe))
    np.save(os.path.join(out, "queries_off.npy"), np.asarray(qo, dtype=np.int64))
    np.save(os.path.join(out, "queries_types.npy"), np.concatenate(qt))
    assert len(qo) - 1 == len(man["queries"])
    write_json(os.path.join(out, "DONE.json"), dict(fingerprint=man["fingerprint"], pages=P, queries=len(man["queries"]),
                                                    page_tokens=int(goff[-1]), gb=round(goff[-1] * 256 / 1e9, 2)))
    for k in range(n_chunks):
        pre = os.path.join(work, "shards", f"queries_c{k:03d}")
        for s in ("_emb.npy", "_off.npy", "_types.npy", "_done.json"):
            if os.path.isfile(pre + s):
                os.remove(pre + s)
    log(f"[merge] {P} trang ({goff[-1] * 256 / 1e9:.2f} GB), {len(man['queries'])} câu hỏi -> {out}")


# ===========================================================================
# 3. Kho vector phẳng (memmap) + gom batch
# ===========================================================================
class Flat:
    def __init__(self, emb, off, types=None):
        self.emb, self.off, self.types = emb, np.asarray(off), types

    @classmethod
    def load(cls, prefix, types=False):
        return cls(np.load(prefix + "_emb.npy", mmap_mode="r"), np.load(prefix + "_off.npy"),
                   np.load(prefix + "_types.npy") if types else None)

    @classmethod
    def from_list(cls, embs, types=None):
        off = np.zeros(len(embs) + 1, dtype=np.int64)
        off[1:] = np.cumsum([e.shape[0] for e in embs])
        emb = torch.cat(embs).to(torch.float16).numpy() if embs else np.zeros((0, 128), np.float16)
        return cls(emb, off, None if types is None else np.concatenate(types))

    def __len__(self):
        return len(self.off) - 1

    def lengths(self):
        return np.diff(self.off)

    def get(self, i):
        return torch.from_numpy(np.array(self.emb[self.off[i]:self.off[i + 1]]))

    def pad(self, idx, device, dtype=torch.float32):
        """idx: list -> (X [N, Lmax, 128], mask [N, Lmax], type [N, Lmax] hoặc None)."""
        idx = list(idx)
        L = max(1, max(int(self.off[i + 1] - self.off[i]) for i in idx))
        X = torch.zeros(len(idx), L, 128, dtype=torch.float16)
        M = torch.zeros(len(idx), L, dtype=torch.bool)
        T = torch.zeros(len(idx), L, dtype=torch.long) if self.types is not None else None
        for k, i in enumerate(idx):
            a, b = int(self.off[i]), int(self.off[i + 1])
            X[k, :b - a] = torch.from_numpy(np.array(self.emb[a:b]))
            M[k, :b - a] = True
            if T is not None:
                T[k, :b - a] = torch.from_numpy(self.types[a:b].astype(np.int64))
        return X.to(device=device, dtype=dtype), M.to(device), None if T is None else T.to(device)


def last10_types(embs):
    """Quy ước đã kiểm khi encode dữ liệu train: token augmentation là 10 token cuối của câu hỏi."""
    out = []
    for e in embs:
        t = np.zeros(e.shape[0], dtype=np.uint8)
        t[-10:] = 1
        out.append(t)
    return out


# ===========================================================================
# 4. Mô hình: QMVU (hypernetwork) và TA (một T dùng chung)
# ===========================================================================
class MLP2(nn.Module):
    def __init__(self, i, h, o):
        super().__init__()
        self.ln, self.fc1, self.fc2 = nn.LayerNorm(i), nn.Linear(i, h), nn.Linear(h, o)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(self.ln(x))))


class QMVU(nn.Module):
    """kind 'qmvu': (q', T = U Vᵀ) = H(Q).  kind 'ta': T = (P + dU)(P + dV)ᵀ học được, dùng chung, q' = q.
    P [128, r] trực giao; r = 128 => lúc khởi tạo T = P Pᵀ = I và q' = q => điểm = M0 chính xác.
    q_mode 'fixed' (biến thể QT, notebook 18): hypernetwork chỉ sinh T, q' = q (dec_q vẫn được tạo để khởi tạo ngẫu nhiên
    giống hệt QMVU nhưng bị đóng băng ở 0 nên không bao giờ dùng). LỆCH QuARI: QuARI có sinh q'."""

    def __init__(self, kind, P, r=128, L=4, d=256, layers=4, heads=8, ffn=1024, dropout=0.1, max_len=256, sigma=0.1,
                 q_mode="residual"):
        super().__init__()
        assert kind in ("qmvu", "ta") and q_mode in ("residual", "fixed")
        self.kind, self.r, self.L, self.sigma, self.max_len = kind, int(r), int(L), float(sigma), int(max_len)
        self.q_fixed = kind == "qmvu" and q_mode == "fixed"
        self.register_buffer("P", P[:, :self.r].float().clone())
        if kind == "ta":
            self.dU = nn.Parameter(torch.zeros(128, self.r))
            self.dV = nn.Parameter(torch.zeros(128, self.r))
            return
        self.in_mlp = nn.Sequential(nn.Linear(128, d), nn.GELU(), nn.Linear(d, d))
        self.in_ln = nn.LayerNorm(d)
        self.pos = nn.Embedding(self.max_len, d)
        self.typ = nn.Embedding(4, d)
        self.fidx = nn.Embedding(2 * self.r, d)
        self.tstep = nn.Embedding(max(1, self.L), d)
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(d), enable_nested_tensor=False)
        self.dec_q, self.dec_u, self.dec_v = MLP2(d, d, 128), MLP2(d, d, 128), MLP2(d, d, 128)
        for m in (self.dec_q, self.dec_u, self.dec_v):     # Δ = 0 lúc đầu: q' = q, U = V = P
            nn.init.zeros_(m.fc2.weight)
            nn.init.zeros_(m.fc2.bias)
        if self.q_fixed:                                    # QT: không học q' (ngoài optimizer, không weight decay)
            for p in self.dec_q.parameters():
                p.requires_grad_(False)

    def forward(self, q, qmask, type_id):
        B, m, _ = q.shape
        q = q.float()
        if self.kind == "ta":
            U, V = (self.P + self.dU)[None].expand(B, -1, -1), (self.P + self.dV)[None].expand(B, -1, -1)
            return dict(qp=q * qmask[..., None], U=U, V=V)
        assert m <= self.max_len, f"câu hỏi {m} token > max_len {self.max_len}"
        x_in = q
        if self.training and self.sigma > 0:            # SỬA 1: nhiễu chỉ vào đầu vào hypernetwork
            x_in = q + self.sigma * torch.rand(B, 1, 1, device=q.device) * torch.randn_like(q)
        dev = q.device
        x = self.in_ln(self.in_mlp(x_in)) + self.pos(torch.arange(m, device=dev))[None] + self.typ(type_id)
        ft = torch.tensor([TYPE_U] * self.r + [TYPE_V] * self.r, device=dev)
        f = (self.typ(ft) + self.fidx(torch.arange(2 * self.r, device=dev)))[None].expand(B, -1, -1)
        pad = torch.cat([~qmask, torch.zeros(B, 2 * self.r, dtype=torch.bool, device=dev)], 1)
        h = x
        for t in range(max(1, self.L)):                  # token câu hỏi là điều kiện, token U/V cập nhật cộng dồn
            out = self.encoder(torch.cat([x + self.tstep.weight[t][None, None], f.to(x.dtype)], 1), src_key_padding_mask=pad)
            h, f = out[:, :m], out[:, m:]
        if self.q_fixed:
            qp = F.normalize(q, dim=-1) * qmask[..., None].float()                         # QT: q' = q (sạch)
        else:
            qp = F.normalize(q + self.dec_q(h).float(), dim=-1) * qmask[..., None].float()   # q SẠCH
        U = self.dec_u(f[:, :self.r]).float().transpose(1, 2) + self.P[None]
        V = self.dec_v(f[:, self.r:]).float().transpose(1, 2) + self.P[None]
        return dict(qp=qp, U=U, V=V)


def sim_matrix(qp, U, V, D, dmask, eps=1e-6):
    """cos(q'_i, T d_j) tính trong không gian r chiều. qp [B,m,128]; U,V [B,128,r]; D [B,P,n,128]; dmask [B,P,n]."""
    z = torch.einsum("bpnd,bdr->bpnr", D, V)
    uq = torch.einsum("bmd,bdr->bmr", qp, U)
    num = torch.einsum("bmr,bpnr->bpmn", uq, z)
    G = U.transpose(1, 2) @ U
    tn = (torch.einsum("bpnr,brs->bpns", z, G) * z).sum(-1).clamp_min(eps * eps).sqrt()   # clamp TRƯỚC sqrt
    s = (num / tn.clamp_min(eps)[:, :, None, :]).clamp(-1.0, 1.0)
    return s.masked_fill(~dmask[:, :, None, :], NEG)


def page_scores(sim, qmask):
    mx = sim.max(-1).values
    w = qmask.float() / qmask.float().sum(-1, keepdim=True).clamp_min(1.0)
    return (mx * w[:, None, :]).sum(-1)


def net_score(net, out, D, dmask, qmask):
    return page_scores(sim_matrix(out["qp"], out["U"], out["V"], D, dmask), qmask)


KINDS = {"QMVU": ("qmvu", "residual"), "QT": ("qmvu", "fixed"), "TA": ("ta", "residual")}   # QT = "chỉ T" (q' = q)


def build_net(kind, P, mcfg):
    k, qm = KINDS[kind]
    return QMVU(k, P, r=mcfg["r"], L=mcfg["L"], d=mcfg["d"], layers=mcfg["layers"], heads=mcfg["heads"], ffn=mcfg["ffn"],
                dropout=mcfg["dropout"], max_len=mcfg["max_len"], sigma=mcfg["sigma"], q_mode=qm)


@torch.no_grad()
def query_diag(net, qf, device, amp, qb=64):
    """Chẩn đoán theo câu hỏi, cùng định nghĩa notebook 16: tdev = ‖T − I‖/√128; qshift = TB trên token văn bản của
    (1 − cos(q', q)); erank = số chiều hiệu dụng của T; spec = ‖T − T̄‖ / ‖T − I‖ với T̄ = TB của T trên mọi câu (2 lượt)."""
    net.eval()
    Q, eye = len(qf), torch.eye(128, device=device)

    def fwd(ids):
        Qb, Qm, Qt = qf.pad(ids, device)
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None and torch.device(device).type == 'cuda'):
            o = net(Qb, Qm, Qt)
        return o, o["U"].float() @ o["V"].float().transpose(1, 2), Qb, Qm, Qt

    out, Tsum = {k: [] for k in ("tdev", "qshift", "erank")}, torch.zeros(128, 128, dtype=torch.float64, device=device)
    for a in range(0, Q, qb):
        o, T, Qb, Qm, Qt = fwd(list(range(a, min(Q, a + qb))))
        Tsum += T.double().sum(0)
        out["tdev"].append(((T - eye).flatten(1).norm(dim=1) / math.sqrt(128)).cpu())
        sv = torch.linalg.svdvals(T)
        p = sv / sv.sum(-1, keepdim=True).clamp_min(1e-12)
        out["erank"].append(torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum(-1)).cpu())
        cont = Qm & (Qt == TYPE_TEXT)
        cs = (o["qp"].float() * F.normalize(Qb.float(), dim=-1)).sum(-1)
        out["qshift"].append((((1 - cs) * cont).sum(1) / cont.sum(1).clamp_min(1)).cpu())
    Tb = (Tsum / max(1, Q)).float()
    spec = []
    for a in range(0, Q, qb):
        _, T, _, _, _ = fwd(list(range(a, min(Q, a + qb))))
        spec.append(((T - Tb).flatten(1).norm(dim=1) / (T - eye).flatten(1).norm(dim=1).clamp_min(1e-12)).cpu())
    res = {k: torch.cat(v).numpy().astype(np.float32) for k, v in out.items()}
    res["spec"] = torch.cat(spec).numpy().astype(np.float32)
    res["tbar_dev"] = np.float32(((Tb - eye).norm() / math.sqrt(128)).item())
    return res


def pca_basis(pages, n_samples=200000, seed=0):
    """Cơ sở trực giao ĐỦ 128 chiều, sắp theo năng lượng (mô-men bậc 2, không trừ trung bình)."""
    rng = np.random.default_rng(seed)
    tot = int(pages.off[-1])
    idx = np.unique(rng.integers(0, tot, size=min(n_samples, tot)))
    X = F.normalize(torch.from_numpy(np.asarray(pages.emb[idx], dtype=np.float32)), dim=-1)
    M = X.T @ X / X.shape[0]
    ev, V = torch.linalg.eigh(M.double())
    o = torch.argsort(ev, descending=True)
    return V[:, o].float().contiguous(), (ev[o].cumsum(0) / ev.sum()).tolist()


# ===========================================================================
# 5. Tài nguyên train: M0 top-k (đào hard negative, ứng viên val), trang anh em khó nhất, semi-positive
# ===========================================================================
@torch.no_grad()
def maxsim_rows(Q, Qm, Pd, Pm, chunk=256):
    """Q [B,m,d], Pd [P,L,d] (cùng thiết bị, fp16) -> điểm M0 (trung bình theo token) [B,P] fp32."""
    out = []
    w = Qm.float() / Qm.float().sum(-1, keepdim=True).clamp_min(1)
    for s in range(0, Pd.shape[0], chunk):
        sim = torch.einsum("bmd,pld->bpml", Q, Pd[s:s + chunk]).float()
        sim = sim.masked_fill(~Pm[s:s + chunk][None, :, None, :], NEG).amax(-1)
        out.append((sim * w[:, None, :]).sum(-1))
    return torch.cat(out, 1)


def mine_worker(rank, n, device, train_dir, k, sib_lists, log_path):
    """Chấm M0 mọi câu hỏi (phần rank::n) với MỌI trang train/val; lưu top-k và điểm của các trang anh em."""
    import sys
    fh = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = fh
    try:
        if torch.device(device).type == 'cuda':
            torch.cuda.set_device(torch.device(device))
        pages = Flat.load(os.path.join(train_dir, "pages"))
        qs = Flat.load(os.path.join(train_dir, "queries"))
        dt = torch.float16 if torch.device(device).type == 'cuda' else torch.float32
        L = int(pages.lengths().max())
        Pd = torch.zeros(len(pages), L, 128, dtype=dt, device=device)        # dựng thẳng trên GPU theo khối, không qua RAM
        Pm = torch.zeros(len(pages), L, dtype=torch.bool, device=device)
        for a in range(0, len(pages), 1024):
            X, M, _ = pages.pad(range(a, min(len(pages), a + 1024)), device, dt)
            Pd[a:a + X.shape[0], :X.shape[1]] = X
            Pm[a:a + X.shape[0], :X.shape[1]] = M
            del X, M
        mine = list(range(rank, len(qs), n))
        top_i = np.full((len(mine), k), -1, dtype=np.int32)                   # -1 = không có (kho < k trang)
        top_s = np.full((len(mine), k), -np.inf, dtype=np.float32)
        sib_s = {}
        t0 = time.time()
        bs = 8
        for a in range(0, len(mine), bs):
            ids = mine[a:a + bs]
            Q, Qm, _ = qs.pad(ids, device, dt)
            S = maxsim_rows(Q, Qm, Pd, Pm)
            v, i = S.topk(min(k, S.shape[1]), dim=1)
            top_i[a:a + len(ids), :i.shape[1]] = i.cpu().numpy()
            top_s[a:a + len(ids), :v.shape[1]] = v.cpu().numpy()
            for r, qi in enumerate(ids):
                sl = sib_lists.get(qi)
                if sl:
                    sib_s[qi] = S[r, torch.as_tensor(sl, device=S.device)].cpu().tolist()
            if (a // bs) % 200 == 0:
                log(f"[mine|gpu{rank}] {a + len(ids)}/{len(mine)} câu hỏi, {time.time() - t0:.0f}s")
        np.savez(log_path.replace(".log", ".npz"), q=np.asarray(mine), top_i=top_i, top_s=top_s)
        write_json(log_path.replace(".log", "_sib.json"), {str(q): s for q, s in sib_s.items()})
        log(f"[mine|gpu{rank}] KẾT THÚC {len(mine)} câu hỏi trong {time.time() - t0:.0f}s")
    except BaseException:
        log(f"[mine|gpu{rank}] LỖI:\n" + traceback.format_exc())
        fh.flush()
        raise SystemExit(1)


def build_resources(train_dir, man, work, devices, cfg, poll=20):
    """Hard negative (≤ n_sib trang anh em khó nhất + negative VDR + M0 hạng skip_top..k), semi-positive (không anh em),
    ứng viên val (M0 top-100 trên toàn bộ trang, KHÔNG ép trang đúng vào)."""
    tc = cfg["train"]
    pages, Q = man["pages"], man["queries"]
    members = {}
    for i, p in enumerate(pages):
        members.setdefault(p["doc"], []).append(i)
    sib_lists = {qi: [p for p in members[pages[q["page"]]["doc"]] if p != q["page"]] for qi, q in enumerate(Q)}
    sib_lists = {qi: s for qi, s in sib_lists.items() if s}
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    logs = [os.path.join(work, "logs", f"mine_r{r}.log") for r in range(len(devices))]
    for lp in logs:
        for ext in (".log", ".npz", "_sib.json"):
            if os.path.isfile(lp.replace(".log", ext)):
                os.remove(lp.replace(".log", ext))
    codes = _spawn(mine_worker, [(r, len(devices), d, train_dir, tc["mine_k"], sib_lists, logs[r])
                                 for r, d in enumerate(devices)], logs, poll)
    if any(c != 0 for c in codes):
        raise RuntimeError(f"tiến trình đào negative lỗi (exit {codes}); xem {logs}")
    top_i = np.full((len(Q), tc["mine_k"]), -1, dtype=np.int32)
    sib_score = {}
    for lp in logs:
        z = np.load(lp.replace(".log", ".npz"))
        top_i[z["q"]] = z["top_i"]
        sib_score.update({int(k): v for k, v in read_json(lp.replace(".log", "_sib.json")).items()})
    train_pages = np.array([i for i, p in enumerate(pages) if p["split"] == "train"])
    hard, semi_of_page, n_sib_used, n_vdr_used = {}, {}, 0, 0
    for qi, q in enumerate(Q):
        if q["split"] != "train":
            continue
        pos = q["page"]
        sl = sib_lists.get(qi, [])
        sib = [p for _, p in sorted(zip(sib_score.get(qi, []), sl), key=lambda t: -t[0])][:tc["n_sib"]] if sl else []
        sibset = set(sl)
        rest = [p for p in q["negs"] if p != pos and p not in sibset]
        rest += [int(p) for p in top_i[qi, tc["skip_top"]:] if int(p) >= 0 and int(p) != pos and int(p) not in sibset
                 and pages[int(p)]["split"] == "train"]
        rest = list(dict.fromkeys(rest))
        hard[qi] = (sib + rest)[:tc["n_hard"]]
        n_sib_used += len(sib)
        n_vdr_used += sum(1 for p in hard[qi] if p in set(q["negs"]))
    # semi-positive: 100 láng giềng gần nhất của trang đúng theo vector trung bình trang (chỉ trang train, bỏ trang anh em)
    pf = Flat.load(os.path.join(train_dir, "pages"))
    dev = devices[0]
    means = torch.stack([F.normalize(F.normalize(pf.get(int(i)).float(), dim=-1).mean(0), dim=0) for i in range(len(pf))])
    mt = means[torch.as_tensor(train_pages)].to(dev)
    tp_pos = sorted({q["page"] for q in Q if q["split"] == "train"})
    n_sib_in_old_semi = n_semi_old = 0
    for a in range(0, len(tp_pos), 512):
        ps = tp_pos[a:a + 512]
        sims = means[torch.as_tensor(ps)].to(dev) @ mt.T
        v, i = sims.topk(min(tc["semi_k"] + 64, sims.shape[1]), dim=1)
        for r, p in enumerate(ps):
            doc = pages[p]["doc"]
            cand = [(float(s), int(train_pages[j])) for s, j in zip(v[r].tolist(), i[r].tolist())]
            old = [c for c in cand if c[1] != p][:tc["n_semi"]]
            n_semi_old += len(old)
            n_sib_in_old_semi += sum(1 for _, c in old if pages[c]["doc"] == doc)
            cand = [c for c in cand if c[1] != p and pages[c[1]]["doc"] != doc][:tc["semi_k"]]
            if not cand:
                continue
            w = torch.softmax(torch.tensor([c[0] for c in cand]) / tc["semi_tau"], 0)
            semi_of_page[p] = [(cand[j][1], float(w[j])) for j in range(min(tc["n_semi"], len(cand)))]
    val_q = [qi for qi, q in enumerate(Q) if q["split"] == "val"]
    assert val_q, "không có câu hỏi validation (kiểm tra val_frac / dữ liệu)"
    rng = np.random.default_rng(12345)
    if len(val_q) > tc["val_q"]:
        val_q = sorted(rng.choice(val_q, size=tc["val_q"], replace=False).tolist())
    stats = dict(train_queries=len(hard), val_queries=len(val_q), queries_with_siblings=sum(1 for qi in hard if sib_lists.get(qi)),
                 sibling_negatives=n_sib_used, vdr_negatives=n_vdr_used,
                 old_semi_that_were_siblings=n_sib_in_old_semi / max(1, n_semi_old),
                 val_gold_in_top100=float(np.mean([Q[qi]["page"] in set(top_i[qi].tolist()) for qi in val_q])) if val_q else None)
    res = dict(hard={str(k): v for k, v in hard.items()}, semi={str(k): v for k, v in semi_of_page.items()},
               val_q=val_q, val_cand={str(qi): [int(p) for p in top_i[qi] if p >= 0] for qi in val_q}, stats=stats)
    write_json(os.path.join(work, "resources.json"), res)
    log(f"[resources] {json.dumps(stats, ensure_ascii=False)}")
    return res


# ===========================================================================
# 6. Batch + loss + validation
# ===========================================================================
class TrainData:
    def __init__(self, train_dir, man, res, device, cfg):
        self.pages = Flat.load(os.path.join(train_dir, "pages"))
        self.qs = Flat.load(os.path.join(train_dir, "queries"), types=True)
        self.Q, self.device, self.tc = man["queries"], device, cfg["train"]
        self.hard = {int(k): v for k, v in res["hard"].items()}
        self.semi = {int(k): v for k, v in res["semi"].items()}
        self.by_src = {s: [qi for qi in self.hard if self.Q[qi]["src"] == s] for s in ("ct", "vdr")}
        self.train_pages = np.array(sorted({p["page"] for qi, p in enumerate(self.Q) if qi in self.hard}))
        self.val_q, self.val_cand = res["val_q"], {int(k): v for k, v in res["val_cand"].items()}

    def sample(self, step, B, with_semi=True):
        rng = np.random.default_rng([self.tc.get("seed_data", 0), step])
        srcs = [s for s in ("ct", "vdr") if self.by_src[s]]
        per = [B // len(srcs)] * len(srcs)
        per[0] += B - sum(per)
        q_idx = []
        for s, k in zip(srcs, per):
            pool = self.by_src[s]
            q_idx += [pool[j] for j in rng.choice(len(pool), size=k, replace=len(pool) < k)]
        return self.make_batch(q_idx, rng, with_semi)

    def make_batch(self, q_idx, rng, with_semi=True):
        Bq, k, s = len(q_idx), self.tc["n_hard"], (self.tc["n_semi"] if with_semi else 0)
        pos = [self.Q[qi]["page"] for qi in q_idx]
        Pt = Bq + k + s
        pidx = torch.zeros(Bq, Pt, dtype=torch.long)
        cmask = torch.ones(Bq, Pt, dtype=torch.bool)
        alpha = torch.zeros(Bq, Pt)
        pos_set, col_of = set(pos), {}
        for j, p in enumerate(pos):
            col_of.setdefault(p, j)
        for b, qi in enumerate(q_idx):
            pidx[b, :Bq] = torch.tensor(pos)
            alpha[b, b] = 1.0
            for j in range(Bq):
                if j != b and pos[j] == pos[b]:
                    cmask[b, j] = False
            hard = [h for h in self.hard[qi] if h != pos[b]]
            used = set(pos)
            for t in range(k):
                if t < len(hard):
                    c = hard[t]
                else:
                    c = int(self.train_pages[rng.integers(len(self.train_pages))])
                    while c in used and len(self.train_pages) > len(used):
                        c = int(self.train_pages[rng.integers(len(self.train_pages))])
                pidx[b, Bq + t] = c
                if c in pos_set or c in used:
                    cmask[b, Bq + t] = False
                used.add(c)
            sem = self.semi.get(pos[b], [])
            for t in range(s):
                col = Bq + k + t
                if t >= len(sem):
                    pidx[b, col] = pos[b]
                    cmask[b, col] = False
                    continue
                c, w = sem[t]
                pidx[b, col] = c
                if c in pos_set:
                    j = col_of[c]
                    if j != b:
                        alpha[b, j] = max(float(alpha[b, j]), w)
                    cmask[b, col] = False
                elif c in used:
                    for t2 in range(k):
                        if int(pidx[b, Bq + t2]) == c:
                            cmask[b, Bq + t2] = False
                    alpha[b, col] = w
                else:
                    alpha[b, col] = w
        uniq = sorted(set(pidx.flatten().tolist()))
        Pu, Mu, _ = self.pages.pad(uniq, self.device)
        where = {p: i for i, p in enumerate(uniq)}
        gi = torch.tensor([[where[int(p)] for p in row] for row in pidx.tolist()], device=self.device)
        Qb, Qm, Qt = self.qs.pad(q_idx, self.device)
        same = torch.tensor([[pos[i] == pos[j] and i != j for j in range(Bq)] for i in range(Bq)], device=self.device)
        return dict(q=Qb, qmask=Qm, type_id=Qt, D=Pu[gi], dmask=Mu[gi], cmask=cmask.to(self.device),
                    alpha=alpha.to(self.device), Bq=Bq, same=same)


def loss_fn(S, batch, tau):
    """Tương phản đối xứng kiểu QuARI: hàng = câu hỏi -> trang (mục tiêu mềm alpha), cột = trang đúng -> câu hỏi."""
    Bq = batch["Bq"]
    logits = (S / tau).masked_fill(~batch["cmask"], -1e4)
    row = -(batch["alpha"] * torch.log_softmax(logits, dim=1)).sum(1).mean()
    Sc = (S[:, :Bq] / tau).masked_fill(batch["same"], -1e4)
    col = F.cross_entropy(Sc.T, torch.arange(Bq, device=S.device))
    return 0.5 * (row + col), dict(row=float(row.detach()), col=float(col.detach()))


@torch.no_grad()
def rerank_scores(net, qs, q_idx, pages, cands, device, amp, qb=4):
    """Điểm của net cho từng câu hỏi trên danh sách ứng viên. cands[i] = list chỉ số trang. Trả về list mảng điểm."""
    net.eval()
    out = []
    for a in range(0, len(q_idx), qb):
        ids = q_idx[a:a + qb]
        Qb, Qm, Qt = qs.pad(ids, device)
        cl = [cands[k] for k in range(a, a + len(ids))]
        R = max(len(c) for c in cl)
        uniq = sorted({p for c in cl for p in c})
        Pu, Mu, _ = pages.pad(uniq, device)
        where = {p: i for i, p in enumerate(uniq)}
        gi = torch.tensor([[where[p] for p in c] + [where[c[0]]] * (R - len(c)) for c in cl], device=device)
        with torch.autocast("cuda", dtype=amp, enabled=amp is not None and torch.device(device).type == 'cuda'):
            o = net(Qb, Qm, Qt)
        S = net_score(net, o, Pu[gi], Mu[gi], Qm).float().cpu().numpy()
        out += [S[k, :len(cl[k])] for k in range(len(ids))]
    return out


def ndcg10_single(order, gold):
    for r, p in enumerate(order[:10]):
        if p == gold:
            return 1.0 / math.log2(r + 2)
    return 0.0


def validate(net, data, device, amp):
    qi = data.val_q
    sc = rerank_scores(net, data.qs, qi, data.pages, [data.val_cand[q] for q in qi], device, amp)
    nd = [ndcg10_single([data.val_cand[q][j] for j in np.argsort(-s, kind="stable")], data.Q[q]["page"])
          for q, s in zip(qi, sc)]
    by = {s: float(np.mean([v for q, v in zip(qi, nd) if data.Q[q]["src"] == s] or [np.nan])) for s in ("ct", "vdr")}
    return dict(val_ndcg10=float(np.mean(nd)), val_ct=by["ct"], val_vdr=by["vdr"])


# ===========================================================================
# 7. Train + đánh giá một lần chạy trên một GPU
# ===========================================================================
def run_fingerprint(man_fp, kind, seed, cfg):
    return digest([VERSION, man_fp, kind, seed, cfg["model"], cfg["train"]])


def run_spec(r):
    """Một phần tử của cfg['runs']: [kind, seed] (lần chạy chuẩn, tên '<kind>_s<seed>') hoặc [kind, seed, overrides, tên]
    (biến thể, ví dụ dict(train=dict(tau=0.07))). overrides chỉ áp cho lần chạy đó và đi vào fingerprint của nó."""
    kind, seed = str(r[0]), int(r[1])
    over = {k: dict(v) for k, v in (r[2] if len(r) > 2 and r[2] else {}).items()}
    assert kind in KINDS, kind
    assert not over or len(r) > 3, "biến thể có overrides phải có tên riêng"
    name = str(r[3]) if len(r) > 3 else f"{kind}_s{seed}"
    return dict(kind=kind, seed=seed, over=over, name=name, standard=(not over and name == f"{kind}_s{seed}"))


def run_cfg(cfg, over):
    """Bản sao cfg với overrides của một lần chạy (không đổi cfg gốc; lần chạy chuẩn -> cfg y hệt -> fingerprint y hệt)."""
    import copy
    c = copy.deepcopy(cfg)
    for sec, v in (over or {}).items():
        c[sec].update(v)
    return c


def find_run_file(work, run, name, roots=("/kaggle/input",)):
    p = os.path.join(work, "runs", run, name)
    if os.path.isfile(p):
        return p
    hits = bl.find_paths(os.path.join("qmvu_runs", os.path.basename(work.rstrip("/\\")), "runs", run, name), roots,
                         max_depth=4, kind="file")
    return hits[0] if hits else None


def train_worker(rank, device, kind, seed, train_dir, work, cfg, eval_spec, deadline, log_path, run_name=None, over=None):
    """eval_spec: list dict(corpus, pages, queries, cand [Q,R], gains [Q,R], idcg [Q], langs) — đường dẫn file ở input.
    run_name/over: biến thể (notebook 18), xem run_spec. Lần chạy chuẩn: cfg và fingerprint y như trước."""
    import sys
    fh = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = fh
    cfg = run_cfg(cfg, over)
    run = run_name or f"{kind}_s{seed}"
    tag = f"[{run}|gpu{rank}]"
    try:
        if torch.device(device).type == 'cuda':
            torch.cuda.set_device(torch.device(device))
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))
        man = read_json(os.path.join(train_dir, "manifest.json"))
        res = read_json(os.path.join(work, "resources.json"))
        P = torch.load(os.path.join(work, "pca.pt"), weights_only=False)["P"]
        tc, mc = cfg["train"], cfg["model"]
        amp = getattr(torch, tc["amp"]) if tc.get("amp") and torch.device(device).type == 'cuda' else None
        rdir = os.path.join(work, "runs", run)
        os.makedirs(rdir, exist_ok=True)
        fp = run_fingerprint(man["fingerprint"], kind, seed, cfg)
        done = find_run_file(work, run, "final.json")
        if done and read_json(done).get("fingerprint") == fp:
            if not done.startswith(work):
                shutil.copytree(os.path.dirname(done), rdir, dirs_exist_ok=True)
            log(f"{tag} đã xong ở phiên trước, bỏ qua")
            return
        torch.manual_seed(seed)
        np.random.seed(seed)
        data = TrainData(train_dir, man, res, device, cfg)
        data.tc = dict(tc, seed_data=seed)
        net = build_net(kind, P, mc).to(device)
        opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=tc["lr"], betas=(0.9, 0.98),
                                weight_decay=tc["wd"])
        total, warm, floor = tc["steps"], max(1, int(tc["warmup_frac"] * tc["steps"])), tc["lr_min"] / tc["lr"]
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) *
                                                  (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))
        start, best = 0, -1.0
        last = find_run_file(work, run, "last.pt")
        if last:
            st = torch.load(last, map_location="cpu", weights_only=False)
            if st.get("fingerprint") == fp:
                net.load_state_dict(st["model"])
                opt.load_state_dict(st["opt"])
                sched.load_state_dict(st["sched"])
                start, best = st["step"], st["best"]
                if not last.startswith(work):
                    for f in ("best.pt", "initial.pt", "log.jsonl"):
                        src = os.path.join(os.path.dirname(last), f)
                        if os.path.isfile(src):
                            shutil.copy2(src, os.path.join(rdir, f))
                log(f"{tag} chạy tiếp từ bước {start} ({last})")
            else:
                log(f"{tag} CẢNH BÁO: last.pt thuộc thiết kế/dữ liệu khác -> bỏ, train lại từ đầu")
        logf = open(os.path.join(rdir, "log.jsonl"), "a", encoding="utf-8")

        def save(path, step, extra=None):
            torch.save(dict(model=net.state_dict(), step=step, kind=kind, seed=seed, fingerprint=fp, **(extra or {})), path)

        if start == 0:
            # VERSION 2: checkpoint khởi tạo KHÔNG được tham gia chọn "best" — best luôn là model ĐÃ TRAIN.
            # (VERSION 1 cho khởi tạo tham gia; khi train làm val tụt, bảng kết quả trả lại đúng M0 và che mất số thật.)
            v = validate(net, data, device, amp)
            best = -float("inf")
            save(os.path.join(rdir, "initial.pt"), -1, dict(val=v))
            logf.write(json.dumps(dict(step=-1, **v)) + "\n")
            log(f"{tag} VAL trước train (= M0, chỉ để tham chiếu): {json.dumps(v)}")
        n_par = sum(p.numel() for p in net.parameters() if p.requires_grad)
        log(f"{tag} {n_par:,} tham số học | {len(data.hard)} câu hỏi train | {total} bước | thiết bị {device}")
        net.train()
        t0, n_skip = time.time(), 0
        for step in range(start, total):
            if time.time() > deadline:
                torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                                best=best, fingerprint=fp), os.path.join(rdir, "last.pt"))
                log(f"{tag} HẾT HẠN ở bước {step}; đã lưu last.pt")
                return
            batch = data.sample(step, tc["batch"], with_semi=True)
            with torch.autocast("cuda", dtype=amp, enabled=amp is not None):
                out = net(batch["q"], batch["qmask"], batch["type_id"])
            S = net_score(net, out, batch["D"], batch["dmask"], batch["qmask"])
            loss, parts = loss_fn(S, batch, tc["tau"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(net.parameters(), tc["clip"])
            if not torch.isfinite(loss) or not torch.isfinite(gn):
                n_skip += 1
                opt.zero_grad(set_to_none=True)
                if n_skip > max(3, 0.2 * (step - start + 1)):
                    raise FloatingPointError(f"{run}: {n_skip} bước NaN/Inf")
                continue
            opt.step()
            sched.step()
            if step % tc["log_every"] == 0:
                with torch.no_grad():
                    T = out["U"] @ out["V"].transpose(1, 2)
                    I = torch.eye(128, device=T.device)[None]
                    cont = batch["qmask"] & (batch["type_id"] == TYPE_TEXT)          # 1 − cos(q', q) trên token văn bản
                    cs = (out["qp"].float() * F.normalize(batch["q"].float(), dim=-1)).sum(-1)
                    rec = dict(step=step, loss=float(loss), gn=float(gn), lr=sched.get_last_lr()[0], **parts,
                               T_minus_I=float((T - I).flatten(1).norm(dim=1).mean()),
                               qshift=float(((1 - cs) * cont).sum() / cont.sum().clamp_min(1)), sec=time.time() - t0)
                logf.write(json.dumps(rec) + "\n")
                logf.flush()
                eta = (total - step - 1) * rec["sec"] / max(1, step - start + 1) / 60
                log(f"{tag} bước {step} loss={rec['loss']:.4f} |T−I|={rec['T_minus_I']:.3f} qshift={rec['qshift']:.3f} "
                    f"lr={rec['lr']:.2e} {rec['sec']:.0f}s còn ~{eta:.0f} phút")
            if (step + 1) % tc["eval_every"] == 0 or step == total - 1:
                v = validate(net, data, device, amp)
                net.train()
                logf.write(json.dumps(dict(step=step, **v)) + "\n")
                logf.flush()
                flag = ""
                if v["val_ndcg10"] > best:
                    best = v["val_ndcg10"]
                    save(os.path.join(rdir, "best.pt"), step, dict(val=v))
                    flag = " <- best (trong các checkpoint đã train)"
                log(f"{tag} VAL bước {step}: nDCG@10={v['val_ndcg10']:.4f} (CT {v['val_ct']:.4f} | VDR {v['val_vdr']:.4f}){flag}")
                torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1,
                                best=best, fingerprint=fp, val=v), os.path.join(rdir, "last.pt"))
        logf.close()
        # ---- đánh giá ViDoRe v3: xếp lại top-R của M0n bằng model ĐÃ TRAIN có val cao nhất (best.pt; VERSION 2 không
        #      bao giờ là checkpoint khởi tạo). initial.pt chỉ chấm ở lần chạy đầu để kiểm tra đường chấm (= M0).
        #      last.pt vẫn được lưu để chẩn đoán sau nếu cần.
        assert torch.load(os.path.join(rdir, "best.pt"), map_location="cpu", weights_only=False)["step"] >= 0, \
            f"{run}: best.pt là checkpoint khởi tạo — không được dùng làm kết quả"
        todo = [("best", "best.pt")] + ([("init", "initial.pt")] if rank == 0 else [])
        evals = {}
        for name, f in todo:
            evals[name] = eval_checkpoint(net, os.path.join(rdir, f), eval_spec, device, amp, rdir, name, tag,
                                          save_scores=bool(cfg.get("eval", {}).get("save_scores", False)))
        write_json(os.path.join(rdir, "final.json"), dict(fingerprint=fp, kind=kind, seed=seed, name=run, over=over or {},
                                                          evals=evals, minutes=(time.time() - t0) / 60))
        log(f"{tag} KẾT THÚC")
    except BaseException:
        log(f"{tag} LỖI:\n" + traceback.format_exc())
        fh.flush()
        raise SystemExit(1)


def eval_checkpoint(net, ckpt_path, eval_spec, device, amp, rdir, name, tag, save_scores=False):
    """Nạp checkpoint vào net, xếp lại top-R của M0n trên từng corpus, lưu nDCG@10 theo câu hỏi vào
    rdir/ndcg10_<name>_<corpus>.npy. Trả về dict(step, val, corpora={corpus: nDCG@10 TB mọi ngôn ngữ}).
    save_scores (notebook 18): lưu thêm điểm [Q,R] (scores_<name>_<corpus>.npy) và chẩn đoán theo câu hỏi
    (diag_<name>_<corpus>.npz: tdev, qshift, erank, spec, tbar_dev)."""
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net.load_state_dict(st["model"])
    res = dict(step=st["step"], val=st.get("val"), file=os.path.basename(ckpt_path), corpora={})
    for ev in eval_spec:
        t1 = time.time()
        pembs, _ = bl.load_emb(ev["pages"])
        qembs, qmeta = bl.load_emb(ev["queries"])
        pf, qf = Flat.from_list(pembs), Flat.from_list(qembs, last10_types(qembs))
        cand = np.load(ev["cand"])
        sc = rerank_scores(net, qf, list(range(len(qf))), pf, [c.tolist() for c in cand], device, amp)
        gains, idcg = np.load(ev["gains"]), np.load(ev["idcg"])
        nd = np.zeros(len(sc))
        for i, s in enumerate(sc):
            o = np.argsort(-s, kind="stable")[:10]
            nd[i] = (gains[i][o] / np.log2(np.arange(2, 2 + len(o)))).sum() / idcg[i] if idcg[i] > 0 else 0.0
        np.save(os.path.join(rdir, f"ndcg10_{name}_{ev['corpus']}.npy"), nd)
        if save_scores:
            S = np.full((len(sc), cand.shape[1]), np.nan, np.float32)
            for i, s in enumerate(sc):
                S[i, :len(s)] = s
            np.save(os.path.join(rdir, f"scores_{name}_{ev['corpus']}.npy"), S)
            np.savez(os.path.join(rdir, f"diag_{name}_{ev['corpus']}.npz"), **query_diag(net, qf, device, amp))
        res["corpora"][ev["corpus"]] = float(nd.mean())
        log(f"{tag} eval {name} (bước {st['step']}) {ev['corpus']}: nDCG@10 (mọi ngôn ngữ) {nd.mean():.4f} | {time.time() - t1:.0f}s")
        del pembs, qembs, pf, qf
        gc.collect()
    return res


def eval_worker(rank, device, jobs, work, cfg, eval_spec, log_path):
    """Chỉ chấm (không train). jobs: list dict(run, kind, name, path). Ghi vào work/runs/<run>/."""
    import sys
    fh = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = fh
    tag = f"[eval|gpu{rank}]"
    try:
        if torch.device(device).type == 'cuda':
            torch.cuda.set_device(torch.device(device))
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 4))
        tc = cfg["train"]
        amp = getattr(torch, tc["amp"]) if tc.get("amp") and torch.device(device).type == 'cuda' else None
        for j in jobs:
            rdir = os.path.join(work, "runs", j["run"])
            os.makedirs(rdir, exist_ok=True)
            out = os.path.join(rdir, f"eval_{j['name']}.json")
            if os.path.isfile(out) and read_json(out).get("src") == j["path"]:
                log(f"{tag} {j['run']} {j['name']}: đã chấm ở phiên này, bỏ qua")
                continue
            net = build_net(j["kind"], torch.eye(128), cfg["model"]).to(device)   # P là buffer, nạp lại từ checkpoint
            r = eval_checkpoint(net, j["path"], eval_spec, device, amp, rdir, j["name"], f"{tag}[{j['run']}]",
                                save_scores=bool(cfg.get("eval", {}).get("save_scores", False)))
            write_json(out, dict(r, src=j["path"]))
            del net
            torch.cuda.empty_cache()
        log(f"{tag} KẾT THÚC")
    except BaseException:
        log(f"{tag} LỖI:\n" + traceback.format_exc())
        fh.flush()
        raise SystemExit(1)


def run_eval_checkpoints(work, devices, cfg, eval_spec, jobs, poll=30):
    """Chia các checkpoint cho các GPU (vòng tròn), mỗi GPU một tiến trình."""
    assert devices and jobs
    n = min(len(devices), len(jobs))
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    logs = [os.path.join(work, "logs", f"eval_gpu{r}.log") for r in range(n)]
    args = [(r, devices[r], jobs[r::n], work, cfg, eval_spec, logs[r]) for r in range(n)]
    return _spawn(eval_worker, args, logs, poll)


def prepare_eval(model, corpora, data_dirs, bl_roots, work, R=100):
    """Từ output notebook 11: ứng viên = top-R của M0n (cách chấm MTEB), mức liên quan của ứng viên, IDCG đầy đủ."""
    spec = []
    for c in corpora:
        pages = bl.find_paths(os.path.join("bl", "emb", model, c, "pages.safetensors"), bl_roots, max_depth=4, kind="file")
        queries = bl.find_paths(os.path.join("bl", "emb", model, c, "queries.safetensors"), bl_roots, max_depth=4, kind="file")
        units = bl.find_paths(os.path.join("bl", "results", "units", f"{model}__{c}.npz"), bl_roots, max_depth=4, kind="file")
        assert pages and queries and units, f"thiếu output notebook 11 cho {model}/{c} (embedding + results/units)"
        z = np.load(units[0])
        qmeta = json.load(open(queries[0].replace(".safetensors", ".json"), encoding="utf-8"))
        pmeta = json.load(open(pages[0].replace(".safetensors", ".json"), encoding="utf-8"))
        assert list(z["qids"]) == qmeta["ids"] and list(z["page_ids"]) == pmeta["ids"], f"{c}: thứ tự khác output notebook 11"
        qrels = bl.load_qrels(data_dirs[c])
        cand = z["mteb_topk_idx"][:, :R].astype(np.int64)
        gains = np.zeros(cand.shape, dtype=np.float32)
        idcg = np.zeros(len(cand), dtype=np.float64)
        for i, qid in enumerate(qmeta["ids"]):
            rel = qrels.get(qid, {})
            gains[i] = [rel.get(pmeta["ids"][j], 0) for j in cand[i]]
            ideal = sorted(rel.values(), reverse=True)[:10]
            idcg[i] = sum(g / math.log2(k + 2) for k, g in enumerate(ideal))
        d = os.path.join(work, "eval_inputs")
        os.makedirs(d, exist_ok=True)
        for name, arr in (("cand", cand), ("gains", gains), ("idcg", idcg)):
            np.save(os.path.join(d, f"{c}_{name}.npy"), arr)
        spec.append(dict(corpus=c, pages=pages[0], queries=queries[0], cand=os.path.join(d, f"{c}_cand.npy"),
                         gains=os.path.join(d, f"{c}_gains.npy"), idcg=os.path.join(d, f"{c}_idcg.npy"),
                         langs=qmeta["langs"], m0n_mteb=z["mteb_ndcg10"].tolist()))
    return spec


def run_training(train_dir, work, devices, cfg, eval_spec, deadline, poll=30):
    runs = [run_spec(r) for r in cfg["runs"]]
    assert devices, "không có thiết bị nào"
    assert len({r["name"] for r in runs}) == len(runs), "tên lần chạy bị trùng"
    logs = [os.path.join(work, "logs", f"train_{r['name']}.log") for r in runs]
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    args = [(i, devices[i % len(devices)], r["kind"], r["seed"], train_dir, work, cfg, eval_spec, deadline, logs[i], r["name"],
             r["over"]) for i, r in enumerate(runs)]
    if len(devices) >= len(runs):
        codes = _spawn(train_worker, args, logs, poll)
    else:                                            # ít thiết bị hơn số lần chạy: chạy theo đợt
        codes = []
        for a in range(0, len(args), len(devices)):
            codes += _spawn(train_worker, args[a:a + len(devices)], logs[a:a + len(devices)], poll)
    return codes


# ===========================================================================
# 8. Tổng hợp: bảng theo thiết lập (6 ngôn ngữ / EN / FR), Δ so với M0n, CI bootstrap macro theo corpus
# ===========================================================================
def macro_bootstrap(diffs, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    means = np.zeros(n)
    for d in diffs:
        d = np.asarray(d, dtype=np.float64)
        means += d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    means /= len(diffs)
    return float(np.mean([np.mean(d) for d in diffs])), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def collect(work, eval_spec, runs):
    """per[model_name][corpus] = mảng nDCG@10 theo câu hỏi (cùng thứ tự output notebook 11)."""
    """Mỗi lần chạy cho 2 dòng, đều là model ĐÃ TRAIN:
         '<k> s<s> best-val'  = checkpoint đã train có val cao nhất (VERSION 2 không cho khởi tạo tham gia)
         '<k> s<s> cuối'      = checkpoint bước cuối (last.pt)"""
    per = {"M0n (MTEB, nb11)": {}, "M0 (cùng đường chấm)": {}}
    for ev in eval_spec:
        per["M0n (MTEB, nb11)"][ev["corpus"]] = np.asarray(ev["m0n_mteb"])
    variants = (("best", "best-val"), ("last", "cuối"))
    groups = {}
    for sp in (run_spec(r) for r in runs):
        d = os.path.join(work, "runs", sp["name"])
        # lần chạy chuẩn giữ đúng tên cũ "QMVU s0 …"; biến thể dùng tên riêng ("QMVU tau07 s0 …")
        base = f"{sp['kind']} s{sp['seed']}" if sp["standard"] else sp["name"].replace("_", " ")
        groups.setdefault(sp["kind"] if sp["standard"] else re.sub(r"_s\d+$", "", sp["name"]).replace("_", " "), []).append(base)
        for ck, label in variants:
            name = f"{base} {label}"
            per[name] = {}
            for ev in eval_spec:
                f = os.path.join(d, f"ndcg10_{ck}_{ev['corpus']}.npy")
                if os.path.isfile(f):
                    per[name][ev["corpus"]] = np.load(f)
        for ev in eval_spec:
            f0 = os.path.join(d, f"ndcg10_init_{ev['corpus']}.npy")
            if os.path.isfile(f0):
                per["M0 (cùng đường chấm)"][ev["corpus"]] = np.load(f0)
    for g in sorted(groups):
        for ck, label in variants:
            seeds = [f"{b} {label}" for b in groups[g]]
            if len(seeds) > 1 and all(len(per[x]) == len(eval_spec) for x in seeds):
                per[f"{g} {label} (TB {len(seeds)} seed)"] = {c: np.mean([per[x][c] for x in seeds], 0) for c in per[seeds[0]]}
    return {k: v for k, v in per.items() if v}


def report(per, eval_spec, n_boot=10000, ref="M0 (cùng đường chấm)"):
    import pandas as pd
    langs = {ev["corpus"]: np.asarray(ev["langs"]) for ev in eval_spec}
    corpora = [ev["corpus"] for ev in eval_spec]
    tables, deltas = {}, {}
    for st, spec in bl.SETTINGS.items():
        cs = [c for c in spec["corpora"] if c in corpora]
        if not cs:
            continue
        rows = {}
        for name, d in per.items():
            if all(c in d for c in cs):
                rows[name] = {bl.SHORT[c]: 100 * bl.lang_mean(d[c], langs[c], spec["langs"]) for c in cs}
        df = pd.DataFrame(rows).T
        df["TB"] = df.mean(axis=1)
        tables[st] = df
        if ref in per:
            out = {}
            for name, d in per.items():
                if name == ref or not all(c in d for c in cs):
                    continue
                diffs = [(d[c] - per[ref][c])[np.isin(langs[c], spec["langs"])] for c in cs]
                m, lo, hi = macro_bootstrap(diffs, n_boot)
                wins = sum(df.loc[name, bl.SHORT[c]] - df.loc[ref, bl.SHORT[c]] > 1e-6 for c in cs)   # bỏ nhiễu số thực
                out[name] = dict(delta=100 * m, lo95=100 * lo, hi95=100 * hi, wins=f"{wins}/{len(cs)}")
            deltas[st] = pd.DataFrame(out).T
    return tables, deltas


def outcome(deltas, name):
    """Ngưỡng ĐẶT TRƯỚC (như notebook 04–06): Δ macro >= +0,5 điểm, thắng >= nửa số corpus, cận dưới CI95 > 0."""
    d = deltas.get("table1")
    if d is None or name not in d.index:
        return f"{name}: chưa đủ dữ liệu"
    r = d.loc[name]
    w, n = map(int, str(r["wins"]).split("/"))
    ok = r["delta"] >= 0.5 and w >= (n + 1) // 2 and r["lo95"] > 0
    return (f"{name} (Bảng 1, 6 ngôn ngữ): Δ = {r['delta']:+.2f} điểm, CI95 [{r['lo95']:+.2f}; {r['hi95']:+.2f}], thắng {r['wins']} "
            f"-> {'ĐẠT ngưỡng đặt trước' if ok else 'CHƯA đạt ngưỡng đặt trước'}")


# ===========================================================================
# 9. Tự kiểm tra (CPU)
# ===========================================================================
def selftest():
    torch.manual_seed(0)
    P = torch.linalg.qr(torch.randn(128, 128))[0]
    B, m, n, Pn = 2, 7, 9, 3
    q = F.normalize(torch.randn(B, m, 128), dim=-1)
    qm = torch.ones(B, m, dtype=torch.bool)
    qm[1, -2:] = False
    ty = torch.zeros(B, m, dtype=torch.long)
    ty[:, -3:] = TYPE_AUG
    D = F.normalize(torch.randn(B, Pn, n, 128), dim=-1)
    dm = torch.ones(B, Pn, n, dtype=torch.bool)
    dm[0, 1, -4:] = False
    m0 = page_scores(torch.einsum("bmd,bpnd->bpmn", q, D).masked_fill(~dm[:, :, None, :], NEG), qm)
    for kind in ("qmvu", "ta"):
        net = QMVU(kind, P, r=128, L=2, d=32, layers=1, heads=4, ffn=64, dropout=0.0, max_len=16, sigma=0.5)
        net.eval()
        s = net_score(net, net(q, qm, ty), D, dm, qm)
        assert (s - m0).abs().max() < 1e-4, (kind, (s - m0).abs().max())        # khởi tạo = M0 chính xác
    net = QMVU("qmvu", P, r=128, L=2, d=32, layers=1, heads=4, ffn=64, dropout=0.0, max_len=16, sigma=1.0)
    net.train()
    a = net(q, qm, ty)["qp"]
    assert (a - q * qm[..., None]).abs().max() < 1e-6, "nhiễu lọt vào câu hỏi dùng chấm điểm"
    torch.nn.init.normal_(net.dec_q.fc2.weight, std=0.05)
    torch.manual_seed(1); a1 = net(q, qm, ty)["qp"]
    torch.manual_seed(2); a2 = net(q, qm, ty)["qp"]
    assert (a1 - a2).abs().max() > 1e-5, "nhiễu phải tới được hypernetwork"
    net.zero_grad()
    S = net_score(net, net(q, qm, ty), D, dm, qm)
    S.sum().backward()
    assert net.dec_u.fc2.weight.grad.abs().sum() > 0 and torch.isfinite(net.dec_v.fc2.weight.grad).all()
    # sim_matrix == bản tường minh T = U Vᵀ
    U, V = torch.randn(B, 128, 128) * 0.1 + P, torch.randn(B, 128, 128) * 0.1 + P
    T = U @ V.transpose(1, 2)
    Td = torch.einsum("bxy,bpny->bpnx", T, D)
    ref = (torch.einsum("bmd,bpnd->bpmn", q, Td) / Td.norm(dim=-1)[:, :, None, :]).clamp(-1, 1)
    ref = ref.masked_fill(~dm[:, :, None, :], NEG)
    assert (sim_matrix(q, U, V, D, dm) - ref).abs().max() < 1e-3
    # loss: hữu hạn, đối xứng đúng hình
    S = torch.randn(4, 4 + 3, requires_grad=True)
    batch = dict(Bq=4, cmask=torch.ones(4, 7, dtype=torch.bool), alpha=torch.cat([torch.eye(4), torch.zeros(4, 3)], 1),
                 same=torch.zeros(4, 4, dtype=torch.bool))
    l, _ = loss_fn(S, batch, 0.02)
    l.backward()
    assert torch.isfinite(l) and S.grad is not None
    # bootstrap macro + manifest
    m, lo, hi = macro_bootstrap([np.ones(50) * 0.1, np.ones(30) * 0.3], 200)
    assert abs(m - 0.2) < 1e-12 and lo <= m <= hi
    assert colpali_doc_key("arxiv_qa", "images/1810.07757_2.jpg") == "arxiv:1810.07757"
    assert colpali_doc_key("pdf", "x/abc.pdf/page_9.jpg") == "x/abc.pdf"
    # biến thể QT (chỉ T, q' = q): khởi tạo = M0; q' không đổi dù dec_q bị đổi; dec_q không học; T vẫn học
    small = dict(CFG["model"], d=32, layers=1, heads=4, ffn=64, L=2, dropout=0.0, max_len=16, sigma=0.5)
    qt = build_net("QT", P, small)
    qt.eval()
    assert qt.q_fixed and (net_score(qt, qt(q, qm, ty), D, dm, qm) - m0).abs().max() < 1e-4
    assert not any(p.requires_grad for p in qt.dec_q.parameters()) and qt.dec_u.fc2.weight.requires_grad
    torch.nn.init.normal_(qt.dec_q.fc2.weight, std=0.5)
    torch.nn.init.normal_(qt.dec_u.fc2.weight, std=0.05)
    o = qt(q, qm, ty)
    assert (o["qp"] - q * qm[..., None]).abs().max() < 1e-6, "QT phải giữ q' = q"
    qt.zero_grad()
    net_score(qt, o, D, dm, qm).sum().backward()
    assert qt.dec_u.fc2.weight.grad.abs().sum() > 0 and qt.dec_q.fc2.weight.grad is None
    assert not build_net("QMVU", P, small).q_fixed and build_net("TA", P, small).kind == "ta"
    # cấu hình mặc định KHÔNG đổi (fingerprint lần chạy + khoá tài nguyên của notebook 13) -> output cũ vẫn dùng lại được
    assert run_fingerprint("selftest", "QMVU", 0, run_cfg(CFG, {})) == \
        "b45d60b3532ed20a58927f096b7f850f5e0894c140cfaac24d178b05bcbbfdc0", "CFG mặc định đã đổi -> fingerprint cũ mất hiệu lực"
    assert digest(["selftest", CFG["train"]]) == "5c24613cbac5be650023f98063545ce7fecfe847346e2d55a5092fc23e7747ed"
    sp = run_spec(["QT", 0, dict(train=dict(tau=0.07)), "QT_tau07_s0"])
    assert sp["name"] == "QT_tau07_s0" and not sp["standard"] and run_spec(["TA", 0])["standard"]
    c2 = run_cfg(CFG, sp["over"])
    assert c2["train"]["tau"] == 0.07 and CFG["train"]["tau"] == 0.02 and c2["model"] == CFG["model"]
    assert run_fingerprint("x", "QT", 0, c2) != run_fingerprint("x", "QT", 0, CFG)
    # collect: tên lần chạy chuẩn giữ nguyên, biến thể có tên riêng
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        ev = [dict(corpus="hr", m0n_mteb=[0.5, 0.5])]
        runs = [["QMVU", 0], ["QMVU", 1], ["QT", 0, dict(train=dict(tau=0.07)), "QT_tau07_s0"]]
        for r in runs:
            d = os.path.join(td, "runs", run_spec(r)["name"])
            os.makedirs(d)
            np.save(os.path.join(d, "ndcg10_best_hr.npy"), np.array([0.4, 0.6]))
        np.save(os.path.join(td, "runs", "QMVU_s0", "ndcg10_init_hr.npy"), np.array([0.5, 0.5]))
        names = set(collect(td, ev, runs))
        assert {"QMVU s0 best-val", "QMVU s1 best-val", "QMVU best-val (TB 2 seed)", "QT tau07 s0 best-val",
                "M0 (cùng đường chấm)", "M0n (MTEB, nb11)"} == names, names
    # chẩn đoán theo câu hỏi: khởi tạo -> T = I, q' = q
    qf = Flat.from_list([q[0].clone(), q[1, :5].clone()], last10_types([q[0], q[1, :5]]))
    dg = query_diag(build_net("QMVU", P, small), qf, "cpu", None, qb=1)
    assert np.abs(dg["tdev"]).max() < 1e-4 and np.abs(dg["qshift"]).max() < 1e-5 and abs(dg["erank"].mean() - 128) < 0.5
    return ("QMV-Update selftest OK (khởi tạo = M0, nhiễu không lọt, gradient, T = U Vᵀ tường minh, loss, bootstrap, "
            "biến thể QT, fingerprint mặc định không đổi, tên biến thể, chẩn đoán)")
