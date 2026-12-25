"""Mô phỏng notebook 15 (phân tích thắng/thua) trên CPU, cho cả 3 model, bằng dữ liệu GIẢ + processor THẬT.

Dựng cây input giống Kaggle trong thư mục tạm:
  - 8 corpus ViDoRe v3 giả (6 ngôn ngữ, query_types / content_type / query_format, qrels có bounding_boxes, 2 cỡ trang,
    tài liệu 2 trang -> trang anh em);
  - output notebook 11 giả: vector trang có ĐỘ DÀI ĐÚNG như processor thật sinh ra cho cỡ trang đó; vector câu hỏi có độ dài
    đúng như tokenizer thật; token nội dung của câu hỏi được "cài" vào các ô NẰM TRONG bbox của trang đúng (để kiểm tra
    ánh xạ ô -> vùng: lift phải > 1 và lớn hơn đối chứng đổi trục);
  - output notebook 13 giả: initial/best/last.pt (hypernetwork nhỏ, nhiễu ngẫu nhiên), file nDCG theo câu hỏi do
    qmv_update.eval_checkpoint sinh, resources.json; ColQwen giả lập VERSION 1 (best.pt = khởi tạo -> phải dùng last.pt);
  - output notebook 12 giả: tập train/val phẳng + manifest.
Rồi chạy ĐÚNG các cell của notebook 15 (thay /kaggle/..., "cuda" -> "cpu", 2 tiến trình CPU) và kiểm tra kết quả.
Số đo KHÔNG có ý nghĩa nghiên cứu.

Chạy: PYTHONPATH=<colpali-engine 0.3.18 + torchvision> python -X utf8 dev_tools/sim_analysis.py <HF_HOME có snapshot
      vidore/colqwen2.5-v0.2, vidore/colpali-v1.3, vidore/colSmol-256M (chỉ file cấu hình processor/tokenizer)>
"""
import glob
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
import qmv_update as qmvu  # noqa: E402
import qmvu_analysis as qa  # noqa: E402
import vidore_bl as bl  # noqa: E402

NB = os.path.join(HERE, "notebooks", "15_qmvu_winloss_analysis.ipynb")
LANGS = bl.LANGS
SIZES = [(595, 842), (1240, 1754)]
REPO = {"colqwen2.5": "colqwen2.5-v0.2", "colpali": "colpali-v1.3", "colsmol": "colSmol-256M"}
SMALL = dict(d=32, layers=1, heads=4, ffn=64, L=1)
NOISE = {"english": 0.5, "french": 0.9, "spanish": 1.0, "german": 1.2, "italian": 1.0, "portuguese": 1.3}


def png(text, size):
    im = Image.new("RGB", size, "white")
    ImageDraw.Draw(im).text((20, 40), text, fill="black")
    b = io.BytesIO()
    im.save(b, format="PNG")
    return b.getvalue()


def fake_v3(root, name, rng, n_docs=4, n_base=4):
    d = os.path.join(root, f"vidore_v3_{name}")
    for s in ("corpus", "queries", "qrels"):
        os.makedirs(os.path.join(d, s), exist_ok=True)
    pages = []
    for doc in range(n_docs):
        for p in range(2):
            pid = 2 * doc + p
            size = SIZES[pid % 2]
            words = [f"{name}{pid if pid != 3 else 2}w{i}" for i in range(60)]                 # trang 3 gần trùng chữ với trang 2
            words = words[:56] + [f"{name}p{pid}x{i}" for i in range(4)]
            pages.append(dict(corpus_id=pid, image={"bytes": png(f"{name} doc {doc} page {p}", size), "path": f"{pid}.png"},
                              doc_id=f"{name}_doc{doc}", page_number_in_doc=p, markdown=" ".join(words)))
    pq.write_table(pa.Table.from_pylist(pages), os.path.join(d, "corpus", "test-00000-of-00001.parquet"))
    qrows, rrows = [], []
    for b in range(n_base):
        gold = 2 * (b % n_docs) + (b // n_docs) % 2
        w, h = SIZES[gold % 2]
        box = dict(annotator=0, x1=0.1 * w, y1=0.2 * h, x2=0.55 * w, y2=0.5 * h)
        for li, lang in enumerate(LANGS):
            qid = 10 * b + li
            qrows.append(dict(query_id=qid, query=f"{lang} question {b} about revenue 20{b}{b} of {name}", language=lang,
                              query_types=["numerical", "extractive"] if b % 2 else ["open-ended"],
                              content_type=["Table"] if b % 2 else ["Text"], answer=f"{lang} answer {b}", raw_answers=["Yes"],
                              query_format="question" if b < 2 else "keyword",
                              query_generator="human" if b % 2 else "llm", query_generation_pipeline="p1" if b < 2 else "p2",
                              source_type="pdf", query_type_for_generation=["numerical"] if b % 2 else ["open-ended"]))
            rrows.append(dict(query_id=qid, corpus_id=gold, score=2, content_type=["Table"], bounding_boxes=[box]))
            if b == 3:                                                       # HAI trang đúng cùng mức: gold_best đổi theo hạng M0n
                g2 = (gold + 2) % (2 * n_docs)
                w2, h2 = SIZES[g2 % 2]
                rrows.append(dict(query_id=qid, corpus_id=g2, score=2, content_type=["Text"],
                                  bounding_boxes=[dict(annotator=0, x1=0.1 * w2, y1=0.2 * h2, x2=0.55 * w2, y2=0.5 * h2)]))
            elif b % 2:
                rrows.append(dict(query_id=qid, corpus_id=(gold + 2) % (2 * n_docs), score=1, content_type=["Text"],
                                  bounding_boxes=[]))
    pq.write_table(pa.Table.from_pylist(qrows), os.path.join(d, "queries", "test-00000-of-00001.parquet"))
    pq.write_table(pa.Table.from_pylist(rrows), os.path.join(d, "qrels", "test-00000-of-00001.parquet"))
    return d


def unit(v):
    return torch.nn.functional.normalize(torch.as_tensor(v, dtype=torch.float32), dim=-1)


def noisy(v, a, rng):
    """v + a * (vector ngẫu nhiên độ dài 1), rồi chuẩn hoá: a là tỉ lệ nhiễu/tín hiệu theo độ dài."""
    return unit(v + a * unit(rng.standard_normal(128)))


def fake_nb11(out_root, model, lay, v3dirs, rng):
    """Vector trang/câu hỏi có độ dài đúng như processor thật; nội dung câu hỏi cài vào ô trong bbox của trang đúng."""
    npre = lay.n_prefix()
    pre_vec = unit(rng.standard_normal((8, 128)))
    aug_vec = unit(rng.standard_normal(128))
    for c, d in v3dirs.items():
        meta = qa.load_v3_meta(d)
        sizes = qa.page_sizes(d)
        pids = bl.corpus_ids(d)
        queries, qrels = bl.eval_queries(d)
        concepts = {}
        pembs = {}
        for pid in pids:
            box, kind = lay.get(*sizes[pid])
            pembs[pid] = unit(rng.standard_normal((len(kind), 128)))
        for q in queries:                                                    # cài khái niệm vào trang đúng (trong bbox)
            base = int(q["qid"]) // 10
            if base in concepts:
                continue
            concepts[base] = unit(rng.standard_normal((6, 128)))
            rel = qrels[q["qid"]]
            gold = max(rel, key=lambda p: rel[p])
            for gp in [p for p in rel if rel[p] == rel[gold]]:
                box, kind = lay.get(*sizes[gp])
                bb = qa.norm_boxes(meta["boxes"][q["qid"]][gp], *sizes[gp])
                inside = np.flatnonzero(qa.inbox_mask(box, kind, bb))
                pos = rng.choice(inside, size=min(len(inside), 18), replace=False)
                for k, p in enumerate(pos):
                    pembs[gp][p] = noisy(concepts[base][k % 6], 0.3, rng)
            sib = str(int(gold) ^ 1)                                         # trang anh em: bản yếu hơn, ngoài bbox
            if sib in pembs:
                for k, p in enumerate(rng.choice(len(pembs[sib]), size=12, replace=False)):
                    pembs[sib][p] = noisy(concepts[base][k % 6], 0.35, rng)
        qembs = []
        for q in queries:
            toks = lay.query_tokens([q["text"]])[0]
            m = len(toks)
            base = int(q["qid"]) // 10
            e = torch.zeros(m, 128)
            for i in range(m):
                if i < npre:
                    e[i] = pre_vec[i % 8]
                elif i >= m - qa.N_AUG:
                    e[i] = aug_vec
                else:
                    e[i] = noisy(concepts[base][(i - npre) % 6], NOISE[q["lang"]], rng)
            qembs.append(e.half())
        pl = [pembs[p].half() for p in pids]
        mteb, raw = bl.maxsim_all(qembs, pl, "cpu")
        mm = bl.per_query_metrics(mteb, pids, queries, qrels)
        base_dir = os.path.join(out_root, "bl", "emb", model, c)
        bl.save_emb(os.path.join(base_dir, "pages.safetensors"), pl, dict(ids=pids, model=model, corpus=c))
        bl.save_emb(os.path.join(base_dir, "queries.safetensors"), qembs,
                    dict(ids=[q["qid"] for q in queries], langs=[q["lang"] for q in queries], model=model, corpus=c))
        os.makedirs(os.path.join(out_root, "bl", "results", "units"), exist_ok=True)
        np.savez_compressed(os.path.join(out_root, "bl", "results", "units", f"{model}__{c}.npz"),
                            qids=np.asarray([q["qid"] for q in queries]), langs=np.asarray([q["lang"] for q in queries]),
                            page_ids=np.asarray(pids), mteb_topk_idx=mm["topk_idx"], mteb_ndcg10=mm["ndcg10"])


def fake_nb12(root, model, rng, n_pages=40, n_q=30):
    out = os.path.join(root, "qmvu_enc", model, "train")
    os.makedirs(out, exist_ok=True)
    docs = ["ct:arxiv:1234", "ct:x/a.pdf", "ct:img1.png", "vdr:abc", "vdr:def", "ct:x/b.pdf", "ct:arxiv:99", "vdr:ghi"]
    pages = [dict(hash=f"h{i}", src="vdr" if docs[i % 8].startswith("vdr") else "ct", file=0, row=i, doc=docs[i % 8],
                  split="val" if i % 2 else "train") for i in range(n_pages)]
    pe = [unit(rng.standard_normal((int(rng.integers(20, 40)), 128))) for _ in range(n_pages)]
    Q, qe = [], []
    for k in range(n_q):
        p = int(rng.integers(0, n_pages))
        m = int(rng.integers(14, 22))
        e = unit(rng.standard_normal((m, 128)))
        e[:m - 10] = unit(pe[p][:m - 10] + 0.6 * torch.randn(m - 10, 128))
        qe.append(e)
        Q.append(dict(qid=f"q{k}", src=pages[p]["src"], text=f"question {k} 2023", page=p, split=pages[p]["split"], negs=[]))
    qmvu.save_flat(os.path.join(out, "pages"), [x.half() for x in pe])
    qmvu.save_flat(os.path.join(out, "queries"), [x.half() for x in qe],
                   dict(types=np.concatenate([np.r_[np.zeros(len(x) - 10), np.ones(10)].astype(np.uint8) for x in qe])))
    qmvu.write_json(os.path.join(out, "manifest.json"), dict(fingerprint="sim", pages=pages, queries=Q, data_cfg={}))
    qmvu.write_json(os.path.join(out, "DONE.json"), dict(fingerprint="sim", pages=n_pages, queries=n_q))
    mteb, _ = bl.maxsim_all([x.half() for x in qe], [x.half() for x in pe], "cpu")
    val_q = [k for k, q in enumerate(Q) if q["split"] == "val"]
    cand = {str(k): torch.topk(mteb[k], 20).indices.tolist() for k in val_q}
    return dict(val_q=val_q, val_cand=cand, hard={}, semi={}, stats={})


def fake_nb13(root, model, v3dirs, in_root, res, rng, version1):
    work = os.path.join(root, "qmvu_runs", model)
    os.makedirs(work, exist_ok=True)
    qmvu.write_json(os.path.join(work, "resources.json"), res)
    P = torch.linalg.qr(torch.randn(128, 128))[0]
    mc = dict(qmvu.CFG["model"], **SMALL)
    spec = qmvu.prepare_eval(model, list(v3dirs), v3dirs, (in_root,), os.path.join(root, "_tmp_eval"), R=100)
    for k, s in [("QMVU", 0), ("QMVU", 1), ("QMVU", 2), ("TA", 0)]:
        run = f"{k}_s{s}"
        rdir = os.path.join(work, "runs", run)
        os.makedirs(rdir, exist_ok=True)
        torch.manual_seed(100 + s + (10 if k == "TA" else 0))
        net = qmvu.build_net(k, P, mc)
        save = lambda path, step, n=net: torch.save(dict(model=n.state_dict(), step=step, kind=k, seed=s, fingerprint="sim",
                                                           val=dict(val_ndcg10=0.5)), path)
        save(os.path.join(rdir, "initial.pt"), -1)
        if k == "QMVU":
            for mod in (net.dec_q, net.dec_u, net.dec_v):
                torch.nn.init.normal_(mod.fc2.weight, std=0.02)
        else:
            torch.nn.init.normal_(net.dU, std=0.02)
            torch.nn.init.normal_(net.dV, std=0.02)
        if version1:
            torch.save(torch.load(os.path.join(rdir, "initial.pt"), weights_only=False), os.path.join(rdir, "best.pt"))
            save(os.path.join(rdir, "last.pt"), 5000)
        else:
            save(os.path.join(rdir, "best.pt"), 3999)
            save(os.path.join(rdir, "last.pt"), 5000)
        tag = f"[sim {model} {run}]"
        qmvu.eval_checkpoint(net, os.path.join(rdir, "best.pt"), spec, "cpu", None, rdir, "best", tag)
        if s == 0 and k == "QMVU":
            qmvu.eval_checkpoint(net, os.path.join(rdir, "initial.pt"), spec, "cpu", None, rdir, "init", tag)
    shutil.rmtree(os.path.join(root, "_tmp_eval"), ignore_errors=True)


def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run_nb(tmp, overrides):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    for src in cells(NB):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/"))
               .replace('"cuda"', '"cpu"'))
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            with open(head.split(None, 1)[1].strip(), "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("PINS ="):                         # môi trường local đã có thư viện (PYTHONPATH)
            continue
        if src.lstrip().startswith("MODELS_TO_RUN"):
            src += "\n" + overrides
        exec(compile(src, "<cell>", "exec"), g)
    return g


def main():
    hf = sys.argv[1]
    snap = {m: glob.glob(os.path.join(hf, "hub", f"models--vidore--{r}", "snapshots", "*"))[0] for m, r in REPO.items()}
    tmp = tempfile.mkdtemp(prefix="sima_", dir=os.environ.get("SIM_TMP"))
    print("tmp =", tmp)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    inp = os.path.join(tmp, "input")
    core, evald = (os.path.join(inp, "datasets", "u", n) for n in ("qb-offline-core", "qb-offline-eval"))
    v3 = {}
    for c in bl.CORPORA:
        v3[c] = fake_v3(os.path.join(core if c == "hr" else evald, "data"), c, rng)
    shutil.copytree(snap["colqwen2.5"], os.path.join(core, "colqwen2.5-v0.2"))
    for m in ("colpali", "colsmol"):
        shutil.copytree(snap[m], os.path.join(inp, "datasets", "u", "colpali-colsmol", "bl_models", REPO[m]))
    os.makedirs(os.path.join(core, "wheels"), exist_ok=True)
    nb11 = os.path.join(inp, "notebooks", "u", "nb11")
    for m in REPO:
        print(f"[sim] dữ liệu giả cho {m}")
        lay = qa.Layouts(m, snap[m])
        fake_nb11(nb11, m, lay, v3, rng)
        res = fake_nb12(os.path.join(inp, "notebooks", "u", f"nb12-{m}"), m, rng)
        fake_nb13(os.path.join(inp, "notebooks", "u", f"nb13-{m}"), m, v3, inp, res, rng, version1=(m == "colqwen2.5"))

    ov = 'DEVICES = ["cpu", "cpu"]; MIN_N = 5; MIN_CL = 2; N_BOOT = 100; N_EXAMPLES = 4; CFG_MODEL = ' + json.dumps(SMALL)
    print("\n######## notebook 15 ########")
    g = run_nb(tmp, ov + "; ALLOW_CPU_SCORING = True")
    assert g["qa"].VERSION == 2
    work = os.path.join(tmp, "working", "qmvu_analysis")
    assert g["MODELS"] == list(REPO), g["MODELS"]
    ck = g["CKPTS"]
    assert all(ck["colqwen2.5"][s]["file"] == "last" for s in qa.SEEDS), ck["colqwen2.5"]          # VERSION 1 -> last.pt
    assert all(ck[m][s]["file"] == "best" for m in ("colpali", "colsmol") for s in qa.SEEDS)
    for m in REPO:
        d = g["DF"][m]
        assert len(d) == 8 * 4 * 6, len(d)
        for n, run, name in (("M0", "QMVU_s0", "init"), ("QMVU_s1", "QMVU_s1", "best"), ("TA_s0", "TA_s0", "best")):
            if m == "colqwen2.5" and n != "M0":
                continue
            for c in bl.CORPORA:
                ref = np.load(os.path.join(inp, "notebooks", "u", f"nb13-{m}", "qmvu_runs", m, "runs", run, f"ndcg10_{name}_{c}.npy"))
                assert np.allclose(ref, d.loc[d.corpus == c, f"nd_{n}"].values, atol=1e-6), (m, n, c)
        ms = g["MAPST"][m]
        assert ms["tok_ok"] == 1.0 and ms["valid"] == ms["pages"] > 0, ms
        assert ms["lift"] > 1.5 and ms["lift"] > ms["lift_swap"] + 0.3, ms                    # ánh xạ ô -> vùng đúng
        assert set(d.split) == {"khám phá", "kiểm chứng"}
        assert (d.split_by == "cụm câu hỏi").all()                                              # ít tài liệu/trang -> chia theo cụm
        assert m in g["DFV"] and len(g["DFV"][m]) == len(json.load(open(os.path.join(
            inp, "notebooks", "u", f"nb13-{m}", "qmvu_runs", m, "resources.json")))["val_q"])
    a = g["ALL"].assign(base=g["ALL"].qid.astype(int) // 10)
    k = a.groupby(["corpus", "base"])
    assert k.split.nunique().max() == 1 and k.cluster.nunique().max() == 1 and k.qgroup.nunique().max() == 1
    assert a.qgroup.notna().all() and a.groupby("cluster").size().max() == 3 * 6                # 3 model x 6 ngôn ngữ
    assert a[a.base == 3].groupby("corpus").gold_pid.nunique().max() > 1, "ca thử phải làm gold_best đổi theo ngôn ngữ/model"
    old = {key: {int(hashlib.md5(f"{key[0]}|p{p}".encode()).hexdigest()[:8], 16) % 2 for p in v}
           for key, v in k.gold_pid.unique().items()}
    assert any(len(v) > 1 for v in old.values()), "cách chia của bản 1 phải làm rò bản dịch trên ca thử này"
    s1 = a[a.model == "colpali"].groupby(["corpus", "split"]).size().unstack()
    assert (s1.values == 12).all(), s1
    sh = g["SH"]["hr"]
    assert qa.jaccard(sh["2"], sh["3"]) > 0.7 and qa.jaccard(sh["0"], sh["1"]) == 0
    near = a[(~a.hit_M0) & (a.top_M0 == "3") & (a.base == 1)]                                    # base 1: trang đúng 2 và 4
    print("[sim] M0 chọn trang 3 (gần trùng trang đúng 2):", len(near))
    assert (near.dup_M0 > 0.7).all() and a.loc[a.hit_M0, "dup_M0"].isna().all()
    assert len(g["MAC"]) == 3 * len(bl.SETTINGS) * 6 and set(g["DUP"]) == set(REPO), len(g["MAC"])
    t1 = g["MAC"][(g["MAC"].model == "ColPali v1.3") & (g["MAC"]["so sánh"] == "QMVU TB 3 seed − M0")].iloc[0]
    d = g["DF"]["colpali"]
    assert abs(t1["Δ"] - 100 * np.mean([d.loc[d.corpus == c, "d_nd"].mean() for c in bl.CORPORA])) < 1e-9
    assert isinstance(g["VERDICT"], tuple) and [x["vai trò"] for x in g["SUMMARY_VAL"]].count("CHÍNH") <= 1
    assert set(g["MECH"]) == set(REPO) | {"gộp 3 model"} and len(g["QUART"]["gộp 3 model"])
    fr = json.load(open(os.path.join(work, "rules_frozen.json"), encoding="utf-8"))
    assert fr["primary"] == "gộp 3 model" and "gộp 3 model" in fr["rules"]
    assert g["SUMMARY_VAL"] and g["EXAMPLES"], "thiếu bảng kiểm chứng / ví dụ"
    assert {e["loại"] for e in g["EXAMPLES"] if e.get("hinh")} == {"THẮNG", "THUA"}, [e["loại"] for e in g["EXAMPLES"]]
    figs = [e.get("hinh") for e in g["EXAMPLES"] if e.get("hinh")]
    assert figs and all(os.path.isfile(f) for f in figs), figs
    sm = json.load(open(os.path.join(work, "summary.json"), encoding="utf-8"))
    assert set(sm["winloss"]) == set(REPO)
    pairs = [(e["corpus"], e["trang_dung"].split()[0], e["trang_sai"]) for e in g["EXAMPLES"] if e["loại"] == "THẮNG"]
    assert len(pairs) == len(set(pairs)) and all(e["giong_chu_voi_trang_dung"] < qa.DUP_EX for e in g["EXAMPLES"])
    lp = g["LP"]["gộp 3 model"]
    assert lp and lp["groups"] == 3 * 8 * 4 and lp["questions"] == 8 * 4 and lp["share"] == 1.0, lp
    for m in REPO:                                                                              # số nhóm KHÔNG đổi theo model
        assert g["LP"][m]["groups"] == 8 * 4
    for f in ("W3", "L3", "New_Wins_s0", "New_Loses_s0"):
        assert os.path.isfile(os.path.join(work, "lists", f"{f}_colpali.csv"))

    print("\n######## notebook 15 chạy lại, dùng file điểm của 'phiên trước' gắn làm input ########")
    shutil.move(work, os.path.join(inp, "notebooks", "u", "nb15", "qmvu_analysis"))
    g2 = run_nb(tmp, ov)
    assert g2["codes"] == [], g2["codes"]                                                       # không chấm lại
    assert np.allclose(g2["ALL"]["nd_Q"].values, g["ALL"]["nd_Q"].values) and (g2["ALL"].split == g["ALL"].split).all()
    print(f"\nSIM NOTEBOOK 15 OK — 3 model, {len(g['ALL'])} câu hỏi giả, lift ánh xạ "
          + ", ".join(f"{m} {g['MAPST'][m]['lift']:.2f} (đổi trục {g['MAPST'][m]['lift_swap']:.2f})" for m in REPO)
          + " | số đo giả, không có ý nghĩa nghiên cứu")
    if os.environ.get("SIM_KEEP"):
        print("giữ thư mục tạm (SIM_KEEP):", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
