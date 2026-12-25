"""ViDoRe v3 baseline: chạy ColQwen2.5 / ColPali / ColSmol NGUYÊN BẢN, chấm điểm theo đúng cách MTEB,
để đối chiếu với paper ViDoRe v3 (arXiv 2601.08620) trước khi gắn QuARI.

Bám theo MTEB (mteb/models/model_implementations/colpali_models.py, colqwen_models.py, colsmol_models.py):
  - model chạy fp16, câu hỏi = "Query: " + câu hỏi + 10 token augmentation (processor.process_queries);
  - trang = processor.process_images (cấu hình ảnh mặc định của từng model);
  - embedding giữ MỌI token có attention_mask = 1 (kể cả token prompt), MaxSim trên TOÀN KHO;
  - MTEB đệm vector 0 cho trang ngắn hơn trang dài nhất kho, nên max theo trang không âm khi trang có đệm.
    Biến thể "mteb" tái hiện đúng điều này; biến thể "raw" bỏ đệm (chỉ để đối chiếu);
  - nDCG@10 với gain TUYẾN TÍNH (pytrec_eval), qrels có mức 1 và 2;
  - bộ đa ngôn ngữ: điểm = trung bình đều điểm của từng ngôn ngữ (mỗi ngôn ngữ là một hf_subset trong MTEB).

Ba thiết lập trong paper:
  table1  : câu hỏi cả 6 ngôn ngữ, 8 corpus công khai            (Bảng 1, cross-lingual)
  table9  : câu hỏi tiếng Anh, 5 corpus tiếng Anh                (Bảng 9, có ColSmol)
  table10 : câu hỏi tiếng Pháp, 3 corpus tiếng Pháp              (Bảng 10)
Nuclear và Telecom là tập riêng của tác giả, không công khai, nên cột "Avg." của paper không tái lập được.

Module này không phụ thuộc quari_bind.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Hằng số: corpus, ngôn ngữ, số của paper
# ---------------------------------------------------------------------------
CORPORA = ["computer_science", "finance_en", "pharmaceuticals", "hr", "industrial", "physics", "energy", "finance_fr"]
EN_CORPORA = ["computer_science", "finance_en", "pharmaceuticals", "hr", "industrial"]
FR_CORPORA = ["physics", "energy", "finance_fr"]
LANGS = ["english", "french", "spanish", "german", "italian", "portuguese"]
SHORT = {"computer_science": "C.S.", "finance_en": "Fin.EN", "pharmaceuticals": "Phar.", "hr": "H.R.",
         "industrial": "Ind.", "physics": "Phys.", "energy": "Ener.", "finance_fr": "Fin.FR"}

# nDCG@10 (thang 0–100) chép từ paper arXiv 2601.08620. Chỉ 8 corpus công khai.
PAPER = {
    "table1": {
        "colqwen2.5": dict(computer_science=72.3, finance_en=52.3, pharmaceuticals=57.9, hr=51.2, industrial=41.3,
                           physics=45.9, energy=59.7, finance_fr=39.1),
        "colpali": dict(computer_science=65.3, finance_en=34.4, pharmaceuticals=53.1, hr=44.8, industrial=35.6,
                        physics=41.7, energy=47.1, finance_fr=21.8),
    },
    "table9": {
        "colqwen2.5": dict(computer_science=75.2, finance_en=61.2, pharmaceuticals=60.9, hr=59.2, industrial=49.4),
        "colpali": dict(computer_science=72.5, finance_en=43.3, pharmaceuticals=57.7, hr=53.3, industrial=47.0),
        "colsmol": dict(computer_science=57.4, finance_en=47.7, pharmaceuticals=51.4, hr=46.0, industrial=38.5),
    },
    "table10": {
        "colqwen2.5": dict(physics=47.8, energy=62.3, finance_fr=43.6),
        "colpali": dict(physics=43.2, energy=50.5, finance_fr=23.6),
    },
}
SETTINGS = {
    "table1": dict(corpora=CORPORA, langs=LANGS, title="Bảng 1 — câu hỏi 6 ngôn ngữ (cross-lingual), 8 corpus"),
    "table9": dict(corpora=EN_CORPORA, langs=["english"], title="Bảng 9 — câu hỏi tiếng Anh, 5 corpus tiếng Anh"),
    "table10": dict(corpora=FR_CORPORA, langs=["french"], title="Bảng 10 — câu hỏi tiếng Pháp, 3 corpus tiếng Pháp"),
}

# Model: base + LoRA adapter (đúng tên thư mục trong dataset). Revision ghi để đối chiếu, notebook không tải.
MODELS = {
    "colqwen2.5": dict(model_cls="ColQwen2_5", proc_cls="ColQwen2_5_Processor",
                       base="colqwen2.5-base", adapter="colqwen2.5-v0.2", repo="vidore/colqwen2.5-v0.2",
                       page_bs=16, label="ColQwen2.5 (colqwen2.5-v0.2)", dtype="bfloat16"),   # fp16 -> NaN/Inf ở vision tower (đã gặp trên L4)
    "colpali": dict(model_cls="ColPali", proc_cls="ColPaliProcessor",
                    base="colpaligemma-3b-pt-448-base", adapter="colpali-v1.3", repo="vidore/colpali-v1.3",
                    page_bs=32, label="ColPali (colpali-v1.3)", dtype="float16"),
    "colsmol": dict(model_cls="ColIdefics3", proc_cls="ColIdefics3Processor",
                    base="ColSmolVLM-Instruct-256M-base", adapter="colSmol-256M", repo="vidore/colSmol-256M",
                    page_bs=16, label="ColSmol-256M", dtype="float16"),
}
QUERY_PREFIX = "Query: "
PROBE_QUERIES = ["What was the total revenue of ACME in 2023?", "chart of energy consumption by country"]
TOL = 1.0   # |ta − paper| <= 1,0 điểm nDCG@10 thì coi là khớp (paper làm tròn 0,1; khác phần cứng/phiên bản)


def resolve_dtype(model, dtype_name):
    """'auto' = dtype riêng của từng model (MODELS[model]['dtype']): ColQwen2.5 bf16, ColPali/ColSmol fp16 như MTEB."""
    return MODELS[model]["dtype"] if dtype_name in (None, "auto") else dtype_name


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------------------
# Tìm input trên Kaggle (glob giới hạn độ sâu, KHÔNG dùng ** vì có thể rất chậm)
# ---------------------------------------------------------------------------
def find_paths(tail, roots=("/kaggle/input",), max_depth=5, kind="dir"):
    out, seen = [], set()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for d in range(0, max_depth + 1):
            for p in glob.glob(os.path.join(root, *(["*"] * d), tail)):
                if (kind == "dir" and not os.path.isdir(p)) or (kind == "file" and not os.path.isfile(p)):
                    continue
                rp = os.path.realpath(p)
                if rp not in seen:
                    seen.add(rp)
                    out.append(p)
    return sorted(out)


def find_v3_dir(name, roots=("/kaggle/input",)):
    """Thư mục vidore_v3_<name> có corpus/ queries/ qrels/."""
    hits = [p for p in find_paths(f"vidore_v3_{name}", roots) if all(
        glob.glob(os.path.join(p, s, "*.parquet")) for s in ("corpus", "queries", "qrels"))]
    return hits[0] if hits else None


def diagnose_v3(roots=("/kaggle/input",)):
    """In mọi thư mục vidore_v3_* tìm thấy và số parquet trong corpus/queries/qrels, cùng danh sách dataset đã gắn."""
    for p in find_paths("vidore_v3_*", roots):
        print("  thấy:", p, {s: len(glob.glob(os.path.join(p, s, "*.parquet"))) for s in ("corpus", "queries", "qrels")})
    for root in roots:
        for d in range(1, 4):
            for p in sorted(glob.glob(os.path.join(root, *(["*"] * d)))):
                if os.path.isdir(p) and d == 3:
                    print("  input đã gắn:", p)


def find_model_dir(name, must=("config.json",), roots=("/kaggle/input",)):
    hits = [p for p in find_paths(name, roots) if all(os.path.isfile(os.path.join(p, f)) for f in must)]
    return hits[0] if hits else None


def dataset_revisions(roots=("/kaggle/input",)):
    revs = {}
    for f in find_paths("qb_part_*.json", roots, max_depth=4, kind="file"):
        try:
            revs.update(json.load(open(f)).get("dataset_revs", {}))
        except Exception:
            pass
    return revs


# ---------------------------------------------------------------------------
# Dữ liệu ViDoRe v3 (định dạng gốc BEIR của vidore/vidore_v3_*)
# ---------------------------------------------------------------------------
def _parquets(root, sub):
    return sorted(glob.glob(os.path.join(root, sub, "*.parquet")))


def load_queries(root):
    import pyarrow.parquet as pq
    rows = []
    for f in _parquets(root, "queries"):
        rows += pq.read_table(f, columns=["query_id", "query", "language"]).to_pylist()
    return [dict(qid=str(int(r["query_id"])), text=r["query"], lang=r["language"]) for r in rows]


def load_qrels(root):
    import pyarrow.parquet as pq
    qrels = {}
    for f in _parquets(root, "qrels"):
        for r in pq.read_table(f, columns=["query_id", "corpus_id", "score"]).to_pylist():
            s = int(r["score"])
            if s > 0:
                qrels.setdefault(str(int(r["query_id"])), {})[str(int(r["corpus_id"]))] = s
    return qrels


def corpus_ids(root):
    import pyarrow.parquet as pq
    ids = []
    for f in _parquets(root, "corpus"):
        ids += [str(int(x)) for x in pq.read_table(f, columns=["corpus_id"]).column("corpus_id").to_pylist()]
    return ids


def _decode(b):
    from PIL import Image
    im = Image.open(io.BytesIO(b))
    im.load()
    return im


# ---------------------------------------------------------------------------
# Nạp model: base + merge LoRA thủ công (có kiểm chứng)
# ---------------------------------------------------------------------------
def _conversion_map(cls):
    conv = {}
    for k in reversed(cls.__mro__):
        conv.update(getattr(k, "_checkpoint_conversion_mapping", None) or {})
    return conv


def map_adapter_path(path, mods, conv):
    """Tên module trong adapter (lúc train) -> tên module của model trong transformers hiện tại."""
    if path in mods:
        return path
    for pat, rep in conv.items():
        new = re.sub(pat, rep, path)
        if new != path and new in mods:
            return new
    return None


def merge_lora(model, adapter_dir, model_cls):
    """W += (B @ A) * alpha / r cho MỌI cặp LoRA trong adapter. Dừng nếu có cặp không ánh xạ được.
    Lý do không dùng autoload của PEFT: với transformers 5, tên module đổi so với lúc train adapter; autoload có thể
    báo MISSING rồi khởi tạo LoRA mới (lora_B = 0), tức là âm thầm chạy model base (đã gặp với ColQwen2.5)."""
    from safetensors.torch import load_file
    acfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
    assert not acfg.get("use_dora"), "DoRA chưa hỗ trợ"
    r, alpha = acfg["r"], acfg["lora_alpha"]
    scale = alpha / math.sqrt(r) if acfg.get("use_rslora") else alpha / r
    sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    pairs = {}
    for k, v in sd.items():
        m = re.match(r"^base_model\.model\.(.+)\.lora_([AB])(?:\.default)?\.weight$", k)
        assert m, f"key adapter không phải LoRA A/B: {k} (modules_to_save chưa hỗ trợ)"
        pairs.setdefault(m.group(1), {})[m.group(2)] = v
    mods = dict(model.named_modules())
    conv = _conversion_map(model_cls)
    done = 0
    with torch.no_grad():
        for path, ab in sorted(pairs.items()):
            assert set(ab) == {"A", "B"}, (path, list(ab))
            mp = map_adapter_path(path, mods, conv)
            assert mp is not None, f"không ánh xạ được module adapter {path}"
            lin = mods[mp]
            assert isinstance(lin, torch.nn.Linear), (mp, type(lin))
            delta = (ab["B"].float() @ ab["A"].float()) * scale
            assert delta.shape == lin.weight.shape, (mp, tuple(delta.shape), tuple(lin.weight.shape))
            lin.weight.add_(delta.to(lin.weight.device, lin.weight.dtype))
            done += 1
    assert done == len(pairs) > 0
    return dict(n_lora=done, scale=scale, r=r, alpha=alpha)


def tie_meta_weights(model):
    """Nối lại trọng số 'tied' còn ở meta (chưa có dữ liệu) với tensor nguồn.
    Gặp với ColPali + transformers 5.14.1: PaliGemmaForConditionalGeneration nằm BÊN TRONG ColPali nên
    lm_head.weight (tied với embed_tokens) không được nối khi nạp. lm_head chỉ tạo logits, không ảnh hưởng embedding."""
    fixed = []
    for prefix, sub in model.named_modules():
        tk = getattr(sub, "_tied_weights_keys", None)
        if not isinstance(tk, dict):
            continue
        for tgt, src in tk.items():
            try:
                t, s = sub.get_parameter(tgt), sub.get_parameter(src)
            except AttributeError:
                continue
            if t.is_meta and not s.is_meta:
                mod_path, _, pname = tgt.rpartition(".")
                setattr(sub.get_submodule(mod_path) if mod_path else sub, pname, s)
                fixed.append(f"{prefix}.{tgt}" if prefix else tgt)
    return fixed


def meta_tensors(model):
    return [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta]


def _to_dev(batch, device):
    return {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


@torch.no_grad()
def embed_batch(model, batch, device, extra=None):
    """Chạy model, trả về list tensor fp16 [n_token_thật, 128] (token có attention_mask = 1).
    extra: tham số phụ cho forward (ColPali: logits_to_keep=1). 'labels' bị bỏ: chỉ dùng để tính loss."""
    batch = _to_dev({k: v for k, v in batch.items() if k != "labels"}, device)
    out = model(**batch, **(extra or {}))
    am = batch["attention_mask"].bool()
    res = []
    for i in range(out.shape[0]):
        e = out[i][am[i]]
        if not torch.isfinite(e).all():
            raise FloatingPointError("embedding có NaN/Inf; thử DTYPE='bfloat16' ở cell cấu hình")
        res.append(e.to(torch.float16).cpu())
    return res


class Encoder:
    def __init__(self, name, base_dir, adapter_dir, device="cuda", dtype=torch.float16, attn="sdpa"):
        import colpali_engine.models as cem
        spec = MODELS[name]
        self.name, self.device, self.dtype = name, device, dtype
        # ColPali bọc PaliGemmaForConditionalGeneration: mặc định tính logits 257k từ cho MỌI token (rất tốn VRAM,
        # không dùng cho embedding). Chỉ giữ logits của 1 token; hidden state, tức embedding, không đổi.
        self.extra = {"logits_to_keep": 1} if spec["model_cls"] == "ColPali" else {}
        self.model_cls = getattr(cem, spec["model_cls"])
        self.proc = getattr(cem, spec["proc_cls"]).from_pretrained(adapter_dir)
        self.proc.query_prefix = QUERY_PREFIX
        t0 = time.time()
        try:
            import accelerate  # noqa: F401
            dm = dict(device_map=device)
        except ImportError:
            dm = {}

        def _load(a):
            m, inf = self.model_cls.from_pretrained(base_dir, dtype=dtype, attn_implementation=a,
                                                    output_loading_info=True, **dm)
            self.tied_fixed = tie_meta_weights(m)
            left = meta_tensors(m)
            assert not left, f"tensor chưa có dữ liệu sau khi nạp (sẽ thành rác/lỗi): {left[:5]}"
            return (m if dm else m.to(device)), inf

        try:
            self.model, info = _load(attn)
        except (ValueError, ImportError) as e:
            if "attn" not in str(e).lower() and "attention" not in str(e).lower():
                raise
            log(f"[{name}] attn_implementation={attn} không dùng được ({str(e)[:120]}); thử 'eager'")
            attn = "eager"
            self.model, info = _load(attn)
        self.model.eval()
        miss = list(info.get("missing_keys", []))
        unexp = list(info.get("unexpected_keys", []))
        mism = list(info.get("mismatched_keys", []))
        log(f"[{name}] base: missing={len(miss)} unexpected={len(unexp)} mismatched={len(mism)}", miss[:4], unexp[:4],
            f"| nối lại tied: {self.tied_fixed}")
        assert not miss and not mism, "base thiếu/lệch trọng số -> một phần model sẽ bị khởi tạo ngẫu nhiên, dừng lại"
        e0 = self.encode_queries(PROBE_QUERIES, bs=8)
        self.merge = merge_lora(self.model, adapter_dir, self.model_cls)
        e1 = self.encode_queries(PROBE_QUERIES, bs=8)
        cos = torch.cat([torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=-1) for a, b in zip(e0, e1)])
        self.merge["cos_base_vs_merged"] = float(cos.mean())
        log(f"[{name}] merge LoRA {self.merge['n_lora']} module, scale={self.merge['scale']}, "
            f"cos(base, sau merge) = {self.merge['cos_base_vs_merged']:.4f} | attn={attn} dtype={dtype} | {time.time() - t0:.0f}s")
        assert self.merge["cos_base_vs_merged"] < 0.999, "merge LoRA không làm đổi embedding -> adapter chưa được áp dụng"
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.attn = attn

    def _run(self, fn, items, bs):
        out, i = [], 0
        while i < len(items):
            chunk = items[i:i + bs]
            try:
                out += embed_batch(self.model, fn(chunk), self.device, self.extra)
                i += len(chunk)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                log(f"[{self.name}] OOM -> giảm batch còn {bs}")
        return out, bs

    def encode_queries(self, texts, bs=64):
        out, _ = self._run(lambda t: self.proc.process_queries(texts=t), list(texts), bs)
        return out

    def encode_images(self, images, bs):
        return self._run(self.proc.process_images, images, bs)


# ---------------------------------------------------------------------------
# Lưu / đọc embedding (định dạng phẳng: emb [tổng token, 128] fp16 + offsets [N+1])
# ---------------------------------------------------------------------------
def save_emb(path, embs, meta):
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lens = torch.tensor([e.shape[0] for e in embs], dtype=torch.int64)
    off = torch.zeros(len(embs) + 1, dtype=torch.int64)
    off[1:] = lens.cumsum(0)
    tmp = path + ".tmp"
    save_file({"emb": torch.cat(embs).to(torch.float16).contiguous(), "offsets": off}, tmp)
    os.replace(tmp, path)
    with open(path.replace(".safetensors", ".json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False)


def load_emb(path):
    from safetensors.torch import load_file
    d = load_file(path)
    meta = json.load(open(path.replace(".safetensors", ".json"), encoding="utf-8"))
    off = d["offsets"].tolist()
    return [d["emb"][off[i]:off[i + 1]] for i in range(len(off) - 1)], meta


def emb_bytes(embs):
    return sum(e.numel() for e in embs) * 2


# ---------------------------------------------------------------------------
# MaxSim toàn kho
# ---------------------------------------------------------------------------
@torch.no_grad()
def maxsim_all(qembs, pembs, device, q_bs=32, mem_gb=2.0):
    """Trả về (mteb, raw) [Q, P] float32.
    raw : sum_i max_{j thật} <q_i, d_j>
    mteb: như MTEB — trang được đệm vector 0 tới độ dài trang dài nhất kho, nên trang có đệm có max_j >= 0."""
    P = len(pembs)
    plen = torch.tensor([e.shape[0] for e in pembs], device=device)
    Lmax = int(plen.max())
    Pd = torch.zeros(P, Lmax, pembs[0].shape[1], dtype=torch.float16, device=device)
    for i, e in enumerate(pembs):
        Pd[i, :e.shape[0]] = e.to(device)
    pmask = torch.arange(Lmax, device=device)[None] < plen[:, None]          # [P, L]
    padded = plen < Lmax                                                       # [P]
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    mteb = torch.empty(len(qembs), P)
    raw = torch.empty(len(qembs), P)
    try:
        for qs in range(0, len(qembs), q_bs):
            qb = qembs[qs:qs + q_bs]
            m = max(e.shape[0] for e in qb)
            Q = torch.zeros(len(qb), m, Pd.shape[-1], device=device)
            qm = torch.zeros(len(qb), m, dtype=torch.bool, device=device)
            for i, e in enumerate(qb):
                Q[i, :e.shape[0]] = e.to(device).float()
                qm[i, :e.shape[0]] = True
            pc = max(1, int(mem_gb * 1e9 / (4 * len(qb) * m * Lmax * 2)))
            for ps in range(0, P, pc):
                blk = Pd[ps:ps + pc].float()                                     # [pc, L, d]
                s = torch.einsum("bmd,pld->bpml", Q, blk)                         # [B, pc, m, L]
                s = s.masked_fill(~pmask[ps:ps + pc][None, :, None, :], float("-inf"))
                mx = s.amax(-1)                                                   # [B, pc, m]
                mx_m = torch.where(padded[ps:ps + pc][None, :, None], mx.clamp_min(0.0), mx)
                w = qm[:, None, :].float()
                raw[qs:qs + len(qb), ps:ps + pc] = (mx.masked_fill(~qm[:, None, :], 0.0) * w).sum(-1).cpu()
                mteb[qs:qs + len(qb), ps:ps + pc] = (mx_m.masked_fill(~qm[:, None, :], 0.0) * w).sum(-1).cpu()
                del s, mx, mx_m, blk
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    del Pd
    return mteb, raw


# ---------------------------------------------------------------------------
# Độ đo (như pytrec_eval: gain tuyến tính)
# ---------------------------------------------------------------------------
def ndcg_at_k(order, rel, k=10):
    """order: list doc id đã xếp hạng; rel: {doc_id: grade > 0}."""
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(order[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def per_query_metrics(scores, page_ids, queries, qrels, topk=100):
    """scores [Q, P] (torch, cpu). Trả về dict mảng theo query + top-k (id trang, điểm) để dùng lại cho rerank."""
    vals, idx = torch.topk(scores, k=min(topk, scores.shape[1]), dim=1)
    idx, vals = idx.numpy(), vals.numpy()
    out = dict(ndcg10=[], recall10=[], recall100=[], mrr10=[])
    for qi, q in enumerate(queries):
        rel = qrels.get(q["qid"], {})
        order = [page_ids[j] for j in idx[qi]]
        out["ndcg10"].append(ndcg_at_k(order, rel, 10))
        pos = set(rel)
        out["recall10"].append(len(pos & set(order[:10])) / len(pos) if pos else 0.0)
        out["recall100"].append(len(pos & set(order[:100])) / len(pos) if pos else 0.0)
        first = next((i for i, d in enumerate(order[:10]) if d in pos), None)
        out["mrr10"].append(0.0 if first is None else 1.0 / (first + 1))
    out = {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}
    out["topk_idx"], out["topk_score"] = idx.astype(np.int32), vals.astype(np.float32)
    return out


def lang_mean(values, langs, keep):
    """Trung bình đều các ngôn ngữ trong keep (mỗi ngôn ngữ = trung bình các query của nó) — như MTEB."""
    langs = np.asarray(langs)
    ms = [float(values[langs == l].mean()) for l in keep if (langs == l).any()]
    return float(np.mean(ms)) if ms else float("nan")


# ---------------------------------------------------------------------------
# Một đơn vị = (model, corpus). Chạy SONG SONG nhiều GPU:
#   mỗi GPU một tiến trình (spawn), nạp model MỘT lần, encode phần trang/câu hỏi của mình (chia xen kẽ i::n_gpu)
#   cho mọi corpus, ghi shard; tiến trình chính gộp shard theo đúng thứ tự gốc, chấm toàn kho, lưu kết quả.
# ---------------------------------------------------------------------------
def unit_tag(model, corpus):
    return f"{model}__{corpus}"


def find_result(work, model, corpus, roots=("/kaggle/input",)):
    """Kết quả đã có ở working hoặc ở output phiên trước được gắn làm input."""
    name = f"{unit_tag(model, corpus)}.json"
    p = os.path.join(work, "results", "units", name)
    if os.path.isfile(p):
        return p
    hits = find_paths(os.path.join("bl", "results", "units", name), roots, max_depth=4, kind="file")
    return hits[0] if hits else None


def disk_free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def iter_page_shard(root, bs, rank, n_shards, limit=None, pool=None):
    """Sinh (vị trí gốc, id, PIL) theo lô cho các trang có vị trí % n_shards == rank (trong `limit` trang đầu).
    Ảnh của lô kế tiếp được giải mã song song khi GPU chạy lô hiện tại."""
    import pyarrow.parquet as pq
    pool = pool or ThreadPoolExecutor(4)

    def raw_batches():
        g, buf = 0, []
        for f in _parquets(root, "corpus"):
            for rb in pq.ParquetFile(f).iter_batches(batch_size=64, columns=["corpus_id", "image"]):
                cids = rb.column("corpus_id").to_pylist()
                imgs = rb.column("image").to_pylist()
                for cid, im in zip(cids, imgs):
                    if limit is not None and g >= limit:
                        if buf:
                            yield buf
                        return
                    if g % n_shards == rank:
                        buf.append((g, str(int(cid)), im["bytes"]))
                    g += 1
                    if len(buf) == bs:
                        yield buf
                        buf = []
        if buf:
            yield buf

    nxt = None
    for b in raw_batches():
        fut = (b, pool.map(_decode, [x[2] for x in b]))
        if nxt is not None:
            yield [x[0] for x in nxt[0]], [x[1] for x in nxt[0]], list(nxt[1])
        nxt = fut
    if nxt is not None:
        yield [x[0] for x in nxt[0]], [x[1] for x in nxt[0]], list(nxt[1])


def eval_queries(data_dir):
    qrels = load_qrels(data_dir)
    return [q for q in load_queries(data_dir) if q["qid"] in qrels], qrels


def shard_path(shard_dir, model, corpus, rank, kind):
    return os.path.join(shard_dir, f"{unit_tag(model, corpus)}__r{rank}_{kind}.safetensors")


def worker(rank, n_shards, device, model, base_dir, adapter_dir, dtype_name, jobs, shard_dir, deadline,
           page_limit, log_path, log_every=256):
    """Tiến trình con trên một GPU. jobs: list (corpus, data_dir). Ghi shard trang + câu hỏi cho từng corpus,
    rồi file .done. Hết hạn giữa corpus thì bỏ corpus đó (không ghi .done)."""
    import sys
    import traceback
    fh = open(log_path, "a", buffering=1, encoding="utf-8")
    sys.stdout = sys.stderr = fh
    tag = f"[{model}|gpu{rank}]"
    try:
        if torch.device(device).type == 'cuda':
            torch.cuda.set_device(torch.device(device))
        torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(1, n_shards)))
        enc = Encoder(model, base_dir, adapter_dir, device=device, dtype=getattr(torch, resolve_dtype(model, dtype_name)))
        bs = MODELS[model]["page_bs"]
        pool = ThreadPoolExecutor(4)
        for corpus, data_dir in jobs:
            done = shard_path(shard_dir, model, corpus, rank, "done").replace(".safetensors", "")
            if os.path.isfile(done):
                log(f"{tag} {corpus}: shard đã có, bỏ qua")
                continue
            if time.time() > deadline:
                log(f"{tag} hết hạn trước {corpus}")
                break
            t0 = time.time()
            pos, ids, embs, nxt_log, aborted = [], [], [], log_every, False
            for p, i, imgs in iter_page_shard(data_dir, bs, rank, n_shards, page_limit, pool):
                e, bs = enc.encode_images(imgs, bs)
                pos += p
                ids += i
                embs += e
                if len(ids) >= nxt_log:
                    log(f"{tag} {corpus}: {len(ids)} trang ({len(ids) / (time.time() - t0):.1f} trang/s trên GPU này)")
                    nxt_log += log_every
                if time.time() > deadline:
                    aborted = True
                    break
            if aborted:
                log(f"{tag} hết hạn giữa {corpus}; bỏ shard dở")
                break
            t_pages = time.time() - t0
            qs, _ = eval_queries(data_dir)
            sel = list(range(rank, len(qs), n_shards))
            tq = time.time()
            qembs = enc.encode_queries([qs[k]["text"] for k in sel]) if sel else []
            meta = dict(model=model, corpus=corpus, rank=rank, n_shards=n_shards, page_limit=page_limit)
            save_emb(shard_path(shard_dir, model, corpus, rank, "pages"), embs or [torch.zeros(0, 128, dtype=torch.float16)],
                     dict(meta, ids=ids, pos=pos, empty=not embs))
            save_emb(shard_path(shard_dir, model, corpus, rank, "queries"), qembs or [torch.zeros(0, 128, dtype=torch.float16)],
                     dict(meta, ids=[qs[k]["qid"] for k in sel], pos=sel, empty=not qembs))
            with open(done, "w") as f:
                json.dump(dict(dtype=resolve_dtype(model, dtype_name), pages=len(ids), queries=len(sel), sec_pages=t_pages, sec_queries=time.time() - tq,
                               merge=enc.merge, attn=enc.attn, bs_final=bs), f)
            log(f"{tag} {corpus}: xong {len(ids)} trang trong {t_pages / 60:.1f} phút, {len(sel)} câu hỏi")
        log(f"{tag} KẾT THÚC")
    except BaseException:
        log(f"{tag} LỖI:\n" + traceback.format_exc())
        fh.flush()
        raise SystemExit(1)


def _gather_shards(shard_dir, model, corpus, n_shards, kind):
    items = []
    for r in range(n_shards):
        embs, meta = load_emb(shard_path(shard_dir, model, corpus, r, kind))
        if meta.get("empty"):
            continue
        items += list(zip(meta["pos"], meta["ids"], embs))
    items.sort(key=lambda x: x[0])
    return [x[1] for x in items], [x[2] for x in items]


def shards_complete(shard_dir, model, corpus, n_shards):
    return all(os.path.isfile(shard_path(shard_dir, model, corpus, r, "done").replace(".safetensors", ""))
               for r in range(n_shards))


def merge_and_score(model, corpus, data_dir, work, shard_dir, n_shards, device, save_embeddings=True, page_limit=None):
    """Gộp shard theo thứ tự gốc, chấm toàn kho (biến thể mteb + raw), lưu kết quả theo query (+ embedding)."""
    t0 = time.time()
    queries, qrels = eval_queries(data_dir)
    page_ids, pembs = _gather_shards(shard_dir, model, corpus, n_shards, "pages")
    qids, qembs = _gather_shards(shard_dir, model, corpus, n_shards, "queries")
    assert qids == [q["qid"] for q in queries], "thứ tự câu hỏi sau khi gộp không khớp"
    if page_limit is None:
        assert page_ids == corpus_ids(data_dir), "thiếu/thừa trang sau khi gộp shard"
    else:                                   # chạy thử: chỉ giữ câu hỏi có trang đúng trong phần đã encode
        keep = set(page_ids)
        sel = [i for i, q in enumerate(queries) if keep & set(qrels[q["qid"]])]
        queries, qembs = [queries[i] for i in sel], [qembs[i] for i in sel]
    info = [json.load(open(shard_path(shard_dir, model, corpus, r, "done").replace(".safetensors", "")))
            for r in range(n_shards)]
    ts = time.time()
    mteb, raw = maxsim_all(qembs, pembs, device)
    m_mteb = per_query_metrics(mteb, page_ids, queries, qrels)
    m_raw = per_query_metrics(raw, page_ids, queries, qrels)
    t_s = time.time() - ts
    langs = [q["lang"] for q in queries]
    L = np.asarray(langs)
    res = dict(model=model, corpus=corpus, n_pages=len(page_ids), n_queries=len(queries), n_gpu=n_shards,
               n_queries_by_lang={l: langs.count(l) for l in LANGS},
               page_tokens_mean=float(np.mean([e.shape[0] for e in pembs])),
               query_tokens_mean=float(np.mean([e.shape[0] for e in qembs])),
               ndcg10_by_lang={l: float(m_mteb["ndcg10"][L == l].mean()) for l in LANGS if l in langs},
               ndcg10_raw_by_lang={l: float(m_raw["ndcg10"][L == l].mean()) for l in LANGS if l in langs},
               recall100_by_lang={l: float(m_mteb["recall100"][L == l].mean()) for l in LANGS if l in langs},
               seconds=dict(pages_wall=max(i["sec_pages"] for i in info), queries_wall=max(i["sec_queries"] for i in info),
                            score=t_s),
               merge=info[0]["merge"], attn=info[0]["attn"], dtype=info[0].get("dtype"), page_limit=page_limit)
    os.makedirs(os.path.join(work, "results", "units"), exist_ok=True)
    np.savez_compressed(os.path.join(work, "results", "units", f"{unit_tag(model, corpus)}.npz"),
                        qids=np.asarray([q["qid"] for q in queries]), langs=L, page_ids=np.asarray(page_ids),
                        **{f"mteb_{k}": v for k, v in m_mteb.items()}, **{f"raw_{k}": v for k, v in m_raw.items()})
    saved = None
    if save_embeddings and page_limit is None:
        need = (emb_bytes(pembs) + emb_bytes(qembs)) / 1e9
        free = disk_free_gb(work)
        if free < need + 1.0:
            log(f"[{model}|{corpus}] KHÔNG lưu embedding: cần {need:.2f} GB, còn trống {free:.2f} GB")
        else:
            base = os.path.join(work, "emb", model, corpus)
            save_emb(os.path.join(base, "pages.safetensors"), pembs, dict(ids=page_ids, model=model, corpus=corpus))
            save_emb(os.path.join(base, "queries.safetensors"), qembs,
                     dict(ids=[q["qid"] for q in queries], langs=langs, model=model, corpus=corpus,
                          query_prefix=QUERY_PREFIX))
            saved = need
    res["embeddings_saved_gb"] = saved
    with open(os.path.join(work, "results", "units", f"{unit_tag(model, corpus)}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    for r in range(n_shards):                       # xoá shard để giữ đĩa
        for kind in ("pages", "queries"):
            for ext in (".safetensors", ".json"):
                p = shard_path(shard_dir, model, corpus, r, kind).replace(".safetensors", ext)
                if os.path.isfile(p):
                    os.remove(p)
    log(f"[{model}|{corpus}] {len(page_ids)} trang, {len(queries)} câu hỏi | nDCG@10 6 ngôn ngữ "
        f"{100 * lang_mean(m_mteb['ndcg10'], langs, LANGS):.1f} | encode {res['seconds']['pages_wall'] / 60:.1f} phút "
        f"({n_shards} GPU), chấm {t_s:.0f}s" + (f" | lưu {saved:.2f} GB embedding" if saved else ""))
    return res


def run_model(model, base_dir, adapter_dir, jobs, work, devices, dtype_name="auto", deadline=None,
              save_embeddings=True, page_limit=None, score_device=None, poll=20):
    """Chạy một model trên nhiều thiết bị song song rồi gộp + chấm từng corpus. jobs: list (corpus, data_dir).
    Trả về list corpus đã chấm xong."""
    import multiprocessing as mp
    deadline = deadline or (time.time() + 1e9)
    n = len(devices)
    shard_dir = os.path.join(work, "shards")
    os.makedirs(shard_dir, exist_ok=True)
    logs = [os.path.join(work, "logs", f"{model}_r{r}.log") for r in range(n)]
    os.makedirs(os.path.dirname(logs[0]), exist_ok=True)
    ctx = mp.get_context("spawn")
    procs = []
    for r, dev in enumerate(devices):
        p = ctx.Process(target=worker, args=(r, n, dev, model, base_dir, adapter_dir, dtype_name, jobs, shard_dir,
                                             deadline, page_limit, logs[r]), daemon=False)
        p.start()
        procs.append(p)
    pos = [0] * n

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
    bad = [r for r, p in enumerate(procs) if p.exitcode != 0]
    done = []
    score_device = score_device or devices[0]
    for corpus, data_dir in jobs:
        if shards_complete(shard_dir, model, corpus, n):
            merge_and_score(model, corpus, data_dir, work, shard_dir, n, score_device, save_embeddings, page_limit)
            done.append(corpus)
            if torch.device(score_device).type == 'cuda':
                torch.cuda.empty_cache()
    if bad:
        raise RuntimeError(f"tiến trình GPU {bad} lỗi — xem log ở trên và file {[logs[r] for r in bad]}; "
                           f"đã chấm xong {done}")
    return done


# ---------------------------------------------------------------------------
# Tổng hợp và so với paper
# ---------------------------------------------------------------------------
def load_units(work, models, corpora, roots=("/kaggle/input",)):
    units = {}
    for m in models:
        for c in corpora:
            p = find_result(work, m, c, roots)
            if p:
                r = json.load(open(p, encoding="utf-8"))
                if r.get("page_limit") is None:
                    units[(m, c)] = r
    return units


def score_of(unit, setting, variant="mteb"):
    key = "ndcg10_by_lang" if variant == "mteb" else "ndcg10_raw_by_lang"
    by = unit[key]
    ms = [by[l] for l in SETTINGS[setting]["langs"] if l in by]
    return 100 * float(np.mean(ms)) if ms else float("nan")


NATIVE = {c: ("english" if c in EN_CORPORA else "french") for c in CORPORA}


def table1_variants(units, models):
    """Paper không nói rõ Bảng 1 có tính cả câu hỏi cùng ngôn ngữ với tài liệu hay không. Mã MTEB (eval_langs) tính cả 6
    ngôn ngữ — đó là cách chính của notebook. Bảng này tính thêm biến thể 'bỏ ngôn ngữ gốc' (5 ngôn ngữ dịch) để xem
    cách nào sát số paper hơn. Trả về DataFrame: hàng = (model, cách tính), cột = corpus, + |Δ| trung bình so với paper."""
    import pandas as pd
    rows = {}
    for m in models:
        paper = PAPER["table1"].get(m)
        if not paper:
            continue
        for name, keep in (("6 ngôn ngữ (MTEB)", lambda c: LANGS), ("bỏ ngôn ngữ gốc (5)", lambda c: [l for l in LANGS if l != NATIVE[c]])):
            r = {}
            for c in CORPORA:
                if (m, c) in units:
                    by = units[(m, c)]["ndcg10_by_lang"]
                    r[SHORT[c]] = 100 * float(np.mean([by[l] for l in keep(c) if l in by]))
            if r:
                r["|Δ| TB so paper"] = float(np.mean([abs(r[SHORT[c]] - paper[c]) for c in CORPORA if SHORT[c] in r]))
                rows[(MODELS[m]["label"], name)] = r
        rows[(MODELS[m]["label"], "paper")] = {SHORT[c]: paper[c] for c in CORPORA}
    return pd.DataFrame(rows).T if rows else None


def compare_tables(units, models):
    """Mỗi thiết lập: DataFrame hàng = (model, ta | paper | Δ), cột = corpus + trung bình các corpus có số paper."""
    import pandas as pd
    out = {}
    for st, spec in SETTINGS.items():
        rows = {}
        for m in models:
            paper = PAPER[st].get(m)
            ours = {SHORT[c]: score_of(units[(m, c)], st) for c in spec["corpora"] if (m, c) in units}
            if not ours:
                continue
            rows[(MODELS[m]["label"], "ta")] = ours
            if paper:
                rows[(MODELS[m]["label"], "paper")] = {SHORT[c]: paper[c] for c in spec["corpora"] if c in paper}
                rows[(MODELS[m]["label"], "Δ")] = {SHORT[c]: ours[SHORT[c]] - paper[c]
                                                    for c in spec["corpora"] if c in paper and SHORT[c] in ours}
        if not rows:
            continue
        df = pd.DataFrame(rows).T
        cols = [SHORT[c] for c in spec["corpora"] if SHORT[c] in df.columns]
        df = df[cols]
        full = df[cols].notna().all(axis=1)
        df["TB"] = np.where(full, df[cols].mean(axis=1), np.nan)
        out[st] = df
    return out


def verdict(units, models):
    lines, n_ok, n_all = [], 0, 0
    worst = []
    for st, spec in SETTINGS.items():
        for m in models:
            paper = PAPER[st].get(m)
            if not paper:
                continue
            for c in spec["corpora"]:
                if (m, c) not in units or c not in paper:
                    continue
                d = score_of(units[(m, c)], st) - paper[c]
                n_all += 1
                n_ok += abs(d) <= TOL
                worst.append((abs(d), st, m, c, d))
    worst.sort(reverse=True)
    lines.append(f"Khớp (|Δ| <= {TOL} điểm): {n_ok}/{n_all} ô có số trong paper.")
    for a, st, m, c, d in worst[:6]:
        if a > TOL:
            lines.append(f"  lệch: {st} {m} {SHORT[c]}: Δ = {d:+.1f}")
    return lines, n_ok, n_all


def raw_vs_mteb(units):
    diffs = [score_of(u, "table1", "mteb") - score_of(u, "table1", "raw") for u in units.values()]
    return float(np.max(np.abs(diffs))) if diffs else float("nan")


def lang_table(units, models):
    import pandas as pd
    rows = {}
    for m in models:
        for c in CORPORA:
            if (m, c) in units:
                rows[(MODELS[m]["label"], SHORT[c])] = {l[:2]: 100 * units[(m, c)]["ndcg10_by_lang"].get(l, np.nan)
                                                        for l in LANGS}
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------------------
# Tự kiểm tra (CPU, vài giây)
# ---------------------------------------------------------------------------
def selftest():
    # 1) nDCG gain tuyến tính, có mức 2
    rel = {"a": 2, "b": 1}
    assert abs(ndcg_at_k(["a", "b", "c"], rel) - 1.0) < 1e-12
    v = ndcg_at_k(["c", "b", "a"], rel)
    exp = (1 / math.log2(3) + 2 / math.log2(4)) / (2 + 1 / math.log2(3))
    assert abs(v - exp) < 1e-12, (v, exp)
    # 2) MaxSim "mteb" == colpali-engine score_multi_vector trên tensor ĐÃ ĐỆM theo kiểu MTEB
    from colpali_engine.utils.processing_utils import BaseVisualRetrieverProcessor as B
    g = torch.Generator().manual_seed(0)
    qs = [torch.nn.functional.normalize(torch.randn(n, 16, generator=g), dim=-1).half() for n in (3, 5, 4)]
    ps = [torch.nn.functional.normalize(torch.randn(n, 16, generator=g), dim=-1).half() for n in (7, 2, 9, 9, 1)]
    mteb, raw = maxsim_all(qs, ps, "cpu", q_bs=2, mem_gb=1e-6)
    Qp = torch.nn.utils.rnn.pad_sequence([q.float() for q in qs], batch_first=True)
    Pp = torch.nn.utils.rnn.pad_sequence([p.float() for p in ps], batch_first=True)
    ref = B.score_multi_vector(Qp, Pp, device="cpu")
    assert torch.allclose(mteb, ref, atol=1e-5), (mteb, ref)
    ref_raw = torch.stack([torch.stack([(q.float() @ p.float().T).amax(1).sum() for p in ps]) for q in qs])
    assert torch.allclose(raw, ref_raw, atol=1e-5)
    # 3) trung bình theo ngôn ngữ
    assert abs(lang_mean(np.array([1.0, 0.0, 0.0, 0.0]), ["en", "fr", "fr", "fr"], ["en", "fr"]) - 0.5) < 1e-12
    # 4) ánh xạ tên module adapter
    conv = {r"^model\.layers": "language_model.layers"}
    assert map_adapter_path("model.layers.0.mlp.up_proj", {"language_model.layers.0.mlp.up_proj": 1}, conv) \
        == "language_model.layers.0.mlp.up_proj"
    return "selftest OK (nDCG tuyến tính, MaxSim == colpali-engine, trung bình ngôn ngữ, ánh xạ adapter)"


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
