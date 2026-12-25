"""Mô phỏng notebook 22 (tập con QT τ0,07 thắng > thua ở cả 3 model) trên CPU, bằng dữ liệu GIẢ (không cần processor).

Dựng cây input giống Kaggle trong thư mục tạm:
  - 8 corpus ViDoRe v3 giả (6 ngôn ngữ, query_types / content_type / query_format / 4 cột sinh câu hỏi / đáp án, qrels có
    bounding_boxes, ảnh trang nhỏ, markdown);
  - output notebook 15 bản 2 giả: per_query.pkl (cụm câu hỏi thật từ qa.make_groups, đặc trưng nhãn thật từ qa.label_feats,
    nDCG@10 / Hit@1 của M0 tính bằng công thức của qa.build_v3_table), file điểm scores/<model>/<corpus>.npz (M0__S),
    eval_inputs của ColPali (để đi nhánh "lấy mức liên quan từ notebook 15");
  - output notebook 18 giả cho 3 model (ColQwen = notebook, checkpoint last; ColPali / ColSmol = dataset, checkpoint best):
    runs/QT_tau07_s0/{best.pt, scores_<ck>_*.npy, ndcg10_<ck>_*.npy, scores_init_*.npy}, eval_inputs (ColQwen, ColSmol);
  - hiệu ứng cài sẵn: ở câu tiếng Anh có content_type Chart, QT đẩy trang đúng lên (thắng); câu khác chỉ nhiễu, hơi thua.
Rồi chạy ĐÚNG các cell của notebook 22 (thay /kaggle/...) và kiểm tra: khớp M0 / nb18 / thắng-thua, mọi tập con đạt mức ở mọi
model (tính lại độc lập), tìm lại nhóm cài sẵn, đối chứng đủ số lần, file xuất lọc đúng hàng. Số đo KHÔNG có ý nghĩa nghiên cứu.

Chạy: PYTHONPATH=<colpali-engine 0.3.18 + torchvision> python -X utf8 dev_tools/sim_subset.py
"""
import io
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
sys.path.insert(0, os.path.join(HERE, "dev_tools"))
import qmvu_analysis as qa  # noqa: E402
import vidore_bl as bl  # noqa: E402

NB = os.environ.get("SIM_NB") or os.path.join(HERE, "notebooks", "22_qt_subset_3models.ipynb")
MODELS = ["colqwen2.5", "colpali", "colsmol"]
CK = {"colqwen2.5": "last", "colpali": "best", "colsmol": "best"}
CTYPES = ["Text", "Table", "Chart", "Image", "Infographic", "Mixed"]
R = 20
DISC = 1.0 / np.log2(np.arange(2, 12))


def png(size):
    b = io.BytesIO()
    Image.new("RGB", size, "white").save(b, format="PNG")
    return b.getvalue()


def fake_v3(root, name, rng, n_docs=10, per_doc=3, n_base=50):
    d = os.path.join(root, f"vidore_v3_{name}")
    for s in ("corpus", "queries", "qrels"):
        os.makedirs(os.path.join(d, s), exist_ok=True)
    pages, sizes = [], {}
    for doc in range(n_docs):
        for p in range(per_doc):
            pid = per_doc * doc + p
            size = (60, 80) if pid % 2 else (80, 100)
            sizes[pid] = size
            md = " ".join(f"w{rng.integers(0, 200)}" for _ in range(40)) + (" | 12 | 34 |" if pid % 3 == 0 else "") + \
                (f" {rng.integers(0, 9999)}" * int(rng.integers(0, 5)))
            pages.append(dict(corpus_id=pid, image={"bytes": png(size), "path": f"{pid}.png"}, doc_id=f"{name}_d{doc}",
                              page_number_in_doc=p, markdown=md))
    pq.write_table(pa.Table.from_pylist(pages), os.path.join(d, "corpus", "test-00000-of-00001.parquet"))
    n_pages = len(pages)
    qrows, rrows = [], []
    for b in range(n_base):
        ct = sorted(set(rng.choice(CTYPES, size=int(rng.integers(1, 3)))))
        qt = sorted(set(rng.choice(["numerical", "extractive", "open-ended", "boolean"], size=int(rng.integers(1, 3)))))
        rel = rng.choice(n_pages, size=int(rng.integers(1, 4)), replace=False)
        grades = rng.integers(1, 3, size=len(rel))
        boxes = {}
        for p in rel:
            w, h = sizes[int(p)]
            y1 = float(rng.uniform(0, 0.8))
            boxes[int(p)] = [dict(annotator=0, x1=0.1 * w, y1=y1 * h, x2=0.6 * w, y2=(y1 + 0.15) * h)] if rng.random() < 0.8 else []
        ans = f"answer {rng.integers(0, 999)}" if rng.random() < 0.5 else "yes"
        meta = dict(query_format=str(rng.choice(["question", "keyword", "instruction"])),
                    query_generator=str(rng.choice(["human", "llm"])), query_generation_pipeline=str(rng.choice(["p1", "p2", "p3"])),
                    source_type=str(rng.choice(["pdf", "web"])), query_type_for_generation=[str(rng.choice(qt))])
        for li, lang in enumerate(bl.LANGS):
            qid = 10 * b + li
            words = " ".join(f"w{rng.integers(0, 200)}" for _ in range(int(rng.integers(4, 12))))
            qrows.append(dict(query_id=qid, query=f"{lang} {words}" + (" 2024" if b % 3 == 0 else ""), language=lang,
                              query_types=qt, content_type=ct, answer=ans, raw_answers=[ans], **meta))
            for p, g in zip(rel, grades):
                rrows.append(dict(query_id=qid, corpus_id=int(p), score=int(g), content_type=ct, bounding_boxes=boxes[int(p)]))
    pq.write_table(pa.Table.from_pylist(qrows), os.path.join(d, "queries", "test-00000-of-00001.parquet"))
    pq.write_table(pa.Table.from_pylist(rrows), os.path.join(d, "qrels", "test-00000-of-00001.parquet"))
    return d


def nd_hit(S, gains, idcg):
    """Công thức của qa.build_v3_table (độc lập với qw.metrics_from_order)."""
    order = np.argsort(np.where(np.isnan(S), np.inf, -S), axis=1, kind="stable")
    g = np.take_along_axis(gains, order, 1)[:, :10]
    nd = np.where(idcg > 0, (g * DISC[:g.shape[1]]).sum(1) / np.where(idcg > 0, idcg, 1), 0.0)
    return nd, g[:, 0] > 0


def build(tmp, rng):
    inp = os.path.join(tmp, "input")
    core = os.path.join(inp, "datasets", "u", "qb-offline-core")
    V3 = {c: fake_v3(core, c, rng) for c in bl.CORPORA}
    META = {c: qa.load_v3_meta(V3[c]) for c in bl.CORPORA}
    groups, _ = qa.make_groups(META)
    nb15 = os.path.join(inp, "notebooks", "u", "nb15-v2", "qmvu_analysis")
    nb18 = {"colqwen2.5": os.path.join(inp, "notebooks", "u", "nb18-colqwen", "qmvu_runs", "colqwen2.5"),
            "colpali": os.path.join(inp, "datasets", "u", "hehesdsd", "qmvu_runs", "colpali"),
            "colsmol": os.path.join(inp, "datasets", "u", "colsmol", "qmvu_runs", "colsmol")}
    rows, wl = [], {m: [0, 0] for m in MODELS}
    plant_n = 0
    for c in bl.CORPORA:
        meta = META[c]
        qids = sorted(meta["Q"], key=int)
        pids = sorted(meta["P"], key=int)
        sizes = qa.page_sizes(V3[c])
        lf = qa.label_feats(meta, sizes)
        Qn = len(qids)
        cand = np.stack([rng.permutation(len(pids))[:R] for _ in range(Qn)])
        gains = np.array([[meta["rel"].get(q, {}).get(pids[j], 0) for j in cand[i]] for i, q in enumerate(qids)], np.float32)
        idcg = np.array([sum(g / np.log2(k + 2) for k, g in enumerate(sorted(meta["rel"].get(q, {}).values(), reverse=True)[:10]))
                         for q in qids])
        plant = np.array([meta["Q"][q]["lang"] == "english" and "Chart" in meta["Q"][q]["ctype"] for q in qids])
        plant_n += int(plant.sum())
        for mi, m in enumerate(MODELS):
            S0 = rng.normal(0.5, 0.05, (Qn, R)) + 0.06 * (gains > 0)
            S0[0, -1] = np.nan                                          # một ô trống
            S0 = S0.astype(np.float32).astype(np.float64)               # như file điểm notebook 15
            SQ = S0 + rng.normal(0, 0.03, S0.shape) - 0.004 * (gains > 0) + np.where(plant[:, None] & (gains > 0), 0.08, 0.0)
            nd0, h0 = nd_hit(S0, gains, idcg)
            ndq, hq = nd_hit(SQ, gains, idcg)
            wl[m][0] += int((hq & ~h0).sum())
            wl[m][1] += int((h0 & ~hq).sum())
            sd = os.path.join(nb15, "scores", m)
            os.makedirs(sd, exist_ok=True)
            np.savez(os.path.join(sd, f"{c}.npz"), M0__S=S0.astype(np.float32), q_len=np.full(Qn, 12))
            S0f = np.load(os.path.join(sd, f"{c}.npz"))["M0__S"].astype(np.float64)
            assert np.array_equal(S0f, S0, equal_nan=True)
            rd = os.path.join(nb18[m], "runs", "QT_tau07_s0")
            os.makedirs(rd, exist_ok=True)
            for ck in ("best", "last"):
                open(os.path.join(rd, f"{ck}.pt"), "wb").write(b"x")
            np.save(os.path.join(rd, f"scores_{CK[m]}_{c}.npy"), SQ)
            np.save(os.path.join(rd, f"ndcg10_{CK[m]}_{c}.npy"), ndq)
            np.save(os.path.join(rd, f"scores_init_{c}.npy"), S0f + 1e-8)
            ev = os.path.join(nb15, "inputs", m, "eval_inputs") if m == "colpali" else os.path.join(nb18[m], "eval_inputs")
            os.makedirs(ev, exist_ok=True)
            np.save(os.path.join(ev, f"{c}_gains.npy"), gains)
            np.save(os.path.join(ev, f"{c}_idcg.npy"), idcg)
            G = groups[c]
            for i, q in enumerate(qids):
                qm = meta["Q"][q]
                rows.append(dict(model=m, corpus=c, qid=q, row=i, lang=qm["lang"], text=qm["text"], qtype=qm["qtype"],
                                 ctype=qm["ctype"], fmt=qm["fmt"], group=qm["group"], n_tok=int(rng.integers(5, 30)) + mi,
                                 has_digit=any(ch.isdigit() for ch in qm["text"]), **lf[q], qgroup=G["qgroup"].get(q),
                                 cluster=G["cluster"][q], pcomp=G["pcomp"][q], split=G["split"][q],
                                 m0_gap12=float(rng.random()), m0_std=float(rng.random()), m0_s1=float(rng.random()),
                                 m0_sibling_err=bool(rng.random() < 0.3), inbox_M0=float(rng.random()), nonimg_M0=float(rng.random()),
                                 hit_M0=bool(h0[i]), nd_M0=float(nd0[i]), is_en=qm["lang"] == "english"))
    pd.DataFrame(rows).to_pickle(os.path.join(nb15, "per_query.pkl"))
    return V3, {m: tuple(v) for m, v in wl.items()}, plant_n


def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run(tmp, cfg_over, setup_over):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    for src in cells(NB):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/")))
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            os.makedirs(os.path.dirname(head.split(None, 1)[1].strip()), exist_ok=True)
            with open(head.split(None, 1)[1].strip(), "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("PINS ="):
            continue
        if src.lstrip().startswith("MODELS_TO_RUN"):
            src += "\n" + cfg_over
        if "import qmvu_subset as qs" in src:
            src += "\n" + setup_over
        exec(compile(src, "<cell>", "exec"), g)
    return g


def check(g, V3, wl, plant_n, n_null):
    qs = g["qs"]
    PERQ, Q, RES, models = g["PERQ"], g["Q"], g["RES"], g["MODELS"]
    assert models == MODELS and len(PERQ) == 3 * len(Q), (models, len(PERQ), len(Q))
    assert g["d_m0"] < 1e-9 and g["h_m0"] == 0 and g["d_qt"] < 1e-9 and g["d_init"] < 1e-6
    srcs = {m: {g["PATHS"][m][c]["src"] for c in bl.CORPORA} for m in MODELS}
    assert srcs == {"colqwen2.5": {"notebook 18"}, "colpali": {"notebook 15"}, "colsmol": {"notebook 18"}}, srcs
    assert {g["PATHS"][m][bl.CORPORA[0]]["ck"] for m in MODELS} == {"last", "best"}
    feats = {c["feat"] for c, _ in g["CONDS"]}
    assert not feats & set(qs.MODEL_DEP) and not feats & set(qs.DROP) and {"lang", "ctype", "x_overlap"} <= feats, feats
    plant = ((Q["lang"] == "english") & Q["ctype"].apply(lambda xs: "Chart" in xs)).values
    assert plant.sum() == plant_n
    key = pd.MultiIndex.from_frame(Q[["corpus", "qid"]])
    for name, r in RES.items():
        U = r["U"]
        if not U.any():
            continue
        for m in MODELS:                                          # tính lại độc lập từ PERQ
            x = PERQ[PERQ.model == m].set_index(["corpus", "qid"]).reindex(key)
            v = (x[f"{r['y']}_QT"] - x[f"{r['y']}_M0"]).values[U]
            W, L = int((v > 1e-9).sum()), int((v < -1e-9).sum())
            assert W > L, (name, m, W, L)
            if r["level"] == "B":
                assert W >= 1.5 * L, (name, m, W, L)
            if r["level"] == "C":
                mu, lo, hi = qa.cluster_ci(v, Q["cluster"].values[U], 2000)
                assert mu > 0, (name, m, mu)
        if r["pool"] == "visual":
            assert all(qs.is_visual_rule(s) for s in [dict(conds=st["conds"]) for st in r["steps"]])
    U = RES["hit1_A_all"]["U"]
    assert (U & plant).sum() >= 0.8 * plant.sum() and U.sum() < len(Q), ((U & plant).sum(), plant.sum(), U.sum())
    assert any("ctype has Chart" in r["rule"] and "lang == english" in r["rule"] for r in g["POOL"]["hit1"])
    assert len(g["NULL"]) == n_null * 2 * 3 and len(g["NULLC"]) == 6
    exp = os.path.join(g["WORK"], "subsets")
    assert os.path.isfile(os.path.join(exp, "INDEX.md"))
    for name, r in RES.items():
        d = os.path.join(exp, name)
        if not r["U"].any():
            assert not os.path.isdir(d)
            continue
        sq = pd.read_csv(os.path.join(d, "subset_questions.csv"), dtype={"query_id": str})
        assert len(sq) == int(r["U"].sum()) and (sq["step"] >= 1).all()
        for c, x in sq.groupby("corpus"):
            qdir = os.path.join(d, f"vidore_v3_{c}")
            qt = pq.read_table(os.path.join(qdir, "queries", "test-00000-of-00001.parquet"))
            assert sorted(map(str, qt.column("query_id").to_pylist())) == sorted(x["query_id"]), (name, c)
            orig = pq.read_table(os.path.join(V3[c], "qrels", "test-00000-of-00001.parquet")).to_pandas()
            rt = pq.read_table(os.path.join(qdir, "qrels", "test-00000-of-00001.parquet"))
            assert rt.num_rows == int(orig["query_id"].astype(str).isin(set(x["query_id"])).sum())
            assert qt.column_names == pq.read_table(os.path.join(V3[c], "queries", "test-00000-of-00001.parquet")).column_names
        rd = open(os.path.join(d, "README.md"), encoding="utf-8").read()
        assert "CHỌN RA SAU KHI PHÂN TÍCH" in rd and "toàn bộ bộ test" in rd
        rj = json.load(open(os.path.join(d, "rules.json"), encoding="utf-8"))
        assert len(rj["rules"]) == len(r["steps"])
    assert os.path.isfile(os.path.join(g["WORK"], "summary22.json"))
    print("[sim] tập con:", {k: int(v["U"].sum()) for k, v in RES.items()}, "| nhóm cài sẵn", int(plant.sum()), "câu")


def main():
    base = os.environ.get("SIM_TMP") or tempfile.gettempdir()
    tmp = tempfile.mkdtemp(prefix="sim22_", dir=base)
    try:
        rng = np.random.default_rng(0)
        V3, wl, plant_n = build(tmp, rng)
        print("[sim] dữ liệu giả xong | thắng / thua Hit@1:", wl)
        n_null = 3
        g = run(tmp, f"N_NULL = {n_null}\nN_BOOT = 200\nMIN_N = 60\nMIN_CL = 10",
                f"qs.NB19_HIT_WL = {wl!r}")
        check(g, V3, wl, plant_n, n_null)
        # chạy lại khi thiếu output notebook 18 của một model -> phải dừng với thông báo rõ
        shutil.rmtree(os.path.join(tmp, "input", "datasets", "u", "colsmol"))
        try:
            run(tmp, "N_NULL = 0\nN_BOOT = 50\nMIN_N = 60\nMIN_CL = 10", f"qs.NB19_HIT_WL = {wl!r}")
            raise SystemExit("[sim] LỖI: thiếu notebook 18 ColSmol mà không dừng")
        except AssertionError as e:
            assert "cần output notebook 18" in str(e), e
            print("[sim] thiếu output notebook 18 ColSmol -> dừng đúng:", str(e)[:100])
        print("[sim] notebook 22: OK")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
