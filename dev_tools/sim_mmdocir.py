"""Mô phỏng notebook 25 -> 26 (MMDocIR) trên CPU: chạy ĐÚNG các cell của notebook đã sinh, thay /kaggle/... bằng thư mục tạm,
"cuda" -> "cpu", 2 tiến trình CPU giả lập nhiều GPU, ColSmol thật.

Dữ liệu: vài tài liệu ĐẦU (theo thứ tự trang) của bộ test MMDocIR thật (đọc từ file parquet + annotations đã tải về máy).
Output notebook 12 mô phỏng có 1 trang trùng ảnh + 1 câu trùng chữ (phải bị đếm). Output notebook 18 mô phỏng: QT có decoder
nhiễu ngẫu nhiên (T ≠ I); các biến thể khác (TA, QMVU τ0,07, QT τ0,02) phải bị bỏ qua (user chỉ chạy QT). Output notebook 13
mô phỏng: QMVU_s0 = checkpoint khởi tạo (phải cho đúng điểm M0), QMVU_s1/s2 nhiễu. Số đo KHÔNG có ý nghĩa nghiên cứu.

Chạy: SIM_TMP=<thư mục ngắn> PYTHONPATH=<colpali-engine 0.3.18 + peft + torchvision>
      python -X utf8 dev_tools/sim_mmdocir.py <thư mục model (smolb/, smol/)> <thư mục có MMDocIR_pages.parquet + annotations> [số tài liệu]
"""
import json
import os
import shutil
import sys
import tempfile

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
NB = lambda name: os.path.join(HERE, "notebooks", name)


def cells(path):
    nb = json.load(open(path, encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def run_nb(path, tmp, overrides):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    first = True
    for src in cells(path):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/"))
               .replace("/tmp/mmdocir_raw", os.path.join(tmp, "raw").replace("\\", "/"))
               .replace('"cuda"', '"cpu"'))
        src = src.replace('assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"', "")
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            # CPU: lô 16 trang ColSmol (13 mảnh ảnh / trang) x 2 tiến trình làm tràn RAM -> chỉ khi mô phỏng giảm còn 2
            body = body.replace('page_bs=16, label="ColSmol-256M"', 'page_bs=2, label="ColSmol-256M"')
            with open(head.split(None, 1)[1].strip(), "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("PINS") or "pip" in src.split("\n", 1)[0]:
            continue                                         # không cài thư viện khi mô phỏng
        if first:
            src += "\n" + overrides
            first = False
        exec(compile(src, "<cell>", "exec"), g)
    return g


def mini_raw(src_dir, raw, n_docs):
    """n_docs tài liệu đầu theo thứ tự trang (page_indices bắt đầu từ 0, giữ nguyên)."""
    docs = [json.loads(l) for l in open(os.path.join(src_dir, "MMDocIR_annotations.jsonl"), encoding="utf-8")]
    docs = sorted(docs, key=lambda d: d["page_indices"][0])[:n_docs]
    limit = docs[-1]["page_indices"][1] + 1
    os.makedirs(raw, exist_ok=True)
    with open(os.path.join(raw, "MMDocIR_annotations.jsonl"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(json.dumps(d, ensure_ascii=False) for d in docs))
    t = pq.read_table(os.path.join(src_dir, "MMDocIR_pages.parquet")).slice(0, limit)
    pq.write_table(t, os.path.join(raw, "MMDocIR_pages.parquet"))
    return docs, limit, t


def fake_nb12(inp, page_bytes, question):
    import qmv_update as qmvu
    d = os.path.join(inp, "notebooks", "u", "nb12", "qmvu_enc", "colsmol", "train")
    os.makedirs(d, exist_ok=True)
    man = dict(fingerprint="sim", pages=[dict(hash=qmvu.bytes_hash(page_bytes)), dict(hash="x" * 40)],
               queries=[dict(text=question.upper() + "  "), dict(text="unrelated question")])
    qmvu.write_json(os.path.join(d, "manifest.json"), man)


def fake_nb18(inp):
    import torch
    import qmv_update as qmvu
    P, _ = torch.linalg.qr(torch.randn(128, 128, generator=torch.Generator().manual_seed(1)))
    jobs = [("nb18", n, k, z, ("best", "last")) for n, k, z in [("QT_tau07_s0", "QT", True), ("TA_tau07_s0", "TA", True),
                                                               ("QMVU_tau07_s0", "QMVU", False), ("QT_tau02_s0", "QT", True)]] + \
           [("nb13", f"QMVU_s{i}", "QMVU", i > 0, ("best",)) for i in range(3)]       # notebook 13: QMVU cũ τ0,02
    for nb, name, kind, noisy, cks in jobs:
        root = os.path.join(inp, "notebooks", "u", nb, "qmvu_runs", "colsmol", "runs")
        os.makedirs(os.path.join(root, name), exist_ok=True)
        for ck, step in (("best", 499), ("last", 4999)):
            if ck not in cks:
                continue
            torch.manual_seed(step + len(name) + (int(name[-1]) if name[-1].isdigit() else 0))
            net = qmvu.build_net(kind, P, qmvu.CFG["model"])
            if noisy:
                with torch.no_grad():
                    for n_, p in net.named_parameters():
                        if any(k in n_ for k in ("dec_u.fc2", "dec_v.fc2", "dU", "dV")):
                            p.normal_(0, 0.02)
            torch.save(dict(model=net.state_dict(), step=step, val=dict(val_ndcg10=0.5)), os.path.join(root, name, f"{ck}.pt"))


def main():
    model_root, src_dir = sys.argv[1], sys.argv[2]
    n_docs = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    tmp = tempfile.mkdtemp(prefix="simm_", dir=os.environ.get("SIM_TMP"))
    print("tmp =", tmp)
    inp = os.path.join(tmp, "input")
    os.makedirs(os.path.join(inp, "datasets", "u", "qb-offline-core", "wheels"), exist_ok=True)
    blm = os.path.join(inp, "datasets", "u", "colpali-colsmol", "bl_models")
    os.makedirs(blm, exist_ok=True)
    shutil.copytree(os.path.join(model_root, "smolb"), os.path.join(blm, "ColSmolVLM-Instruct-256M-base"))
    shutil.copytree(os.path.join(model_root, "smol"), os.path.join(blm, "colSmol-256M"))
    docs, limit, t = mini_raw(src_dir, os.path.join(tmp, "raw"), n_docs)
    nq = sum(len(d["questions"]) for d in docs)
    print(f"dữ liệu mô phỏng: {n_docs} tài liệu, {limit} trang, {nq} câu")
    fake_nb12(inp, t.column("image_binary")[1].as_py(), docs[0]["questions"][0]["Q"])
    fake_nb18(inp)

    print("\n######## notebook 25 ########")
    g = run_nb(NB("25_mmdocir_download.ipynb"), tmp, "EXPECT = None")
    au = g["AUDIT"]
    assert (au["docs"], au["questions"], au["pages"]) == (n_docs, nq, limit), au
    assert au["row_checks"] == ["doc_name", "domain", "passage_id"]
    ov = g["OV"]
    assert ov["pages_same_image"] == 1 and ov["questions_same_text"] >= 1 and 0 in ov["docs_affected"], ov
    shutil.move(os.path.join(tmp, "working", "mmdocir_beir"), os.path.join(inp, "notebooks", "u", "nb25", "mmdocir_beir"))

    print("\n######## notebook 26 (ColSmol) ########")
    ov26 = 'DTYPE = "float32"; DEVICES = ["cpu", "cpu"]; N_BOOT = 200'
    g = run_nb(NB("26_mmdocir_eval_colsmol.ipynb"), tmp, ov26)
    PQ, SC, Q = g["PQ"], g["SC"], g["Q"]
    assert len(Q) == nq and set(SC) == {"M0", "M0raw", "QT_tau07_s0@best", "QT_tau07_s0@last"} | {f"QMVU_s{i}@best" for i in range(3)}, set(SC)
    assert len(PQ) == nq * (len(SC) + 1) and "QMVU_TB3@best" in set(PQ.method)         # + QMVU cũ TB 3 seed
    for i, r in enumerate(Q.itertuples()):
        assert len(SC["M0"][i]) == r.page_end - r.page_start + 1
    import numpy as np
    a = PQ[PQ.method == "M0"].set_index("qidx")
    b = PQ[PQ.method == "QMVU_s0@best"].set_index("qidx")
    assert np.allclose(a[["R1", "nd10"]].values, b[["R1", "nd10"]].values), "kính khởi tạo phải cho đúng điểm M0"
    assert max(float(np.abs(x - y).max()) for x, y in zip(SC["M0"], SC["QMVU_s0@best"])) < 1e-4
    assert max(float(np.abs(x - y).max()) for x, y in zip(SC["M0"], SC["QMVU_s1@best"])) > 1e-4, "QMVU nhiễu phải khác M0"
    t3 = PQ[PQ.method == "QMVU_TB3@best"].set_index("qidx")["nd10"]
    m3 = sum(PQ[PQ.method == f"QMVU_s{i}@best"].set_index("qidx")["nd10"] for i in range(3)) / 3
    assert np.allclose(t3.values, m3.loc[t3.index].values)
    q = PQ[PQ.method == "QT_tau07_s0@best"].set_index("qidx")
    assert max(float(np.abs(x - y).max()) for x, y in zip(SC["M0"], SC["QT_tau07_s0@best"])) > 1e-4, "QT nhiễu phải khác M0"
    assert g["same_top1"] >= 0.98 and g["OV"]["pages_same_image"] == 1
    S = json.load(open(os.path.join(g["RD"], "summary.json"), encoding="utf-8"))
    assert S["n_questions"] == nq and S["ref_ck"] == "best"
    m0 = 100 * a["R1"].mean()
    print(f"\n[mô phỏng] R@1 M0 {m0:.1f} | QT {100 * q['R1'].mean():.1f} (số trên {n_docs} tài liệu, không có ý nghĩa nghiên cứu)")

    print("\n######## notebook 26 chạy lại -> phải dùng lại embedding, không encode lại ########")
    g2 = run_nb(NB("26_mmdocir_eval_colsmol.ipynb"), tmp, ov26)
    assert all(np.array_equal(x, y) for x, y in zip(g2["SC"]["M0"], SC["M0"]))
    print("\nSIM MMDOCIR OK")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
