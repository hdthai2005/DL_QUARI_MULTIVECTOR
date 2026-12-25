"""Mô phỏng notebook 16 (vì sao đúng/sai) trên CPU, cho cả 3 model, bằng dữ liệu GIẢ + processor THẬT.

Dựng cây input giả giống Kaggle (dùng lại các hàm của dev_tools/sim_analysis.py), chạy notebook 15 để có output của nó
(file điểm + per_query.pkl), gắn output đó làm input, rồi chạy ĐÚNG các cell của notebook 16 và kiểm tra:
  - nDCG@10 tính lại khớp notebook 15; điểm toàn kho tại 100 ứng viên khớp điểm notebook 15;
  - mỗi corpus giả chỉ có 8 trang nên "toàn kho" = mọi ứng viên: thước đo toàn kho phải TRÙNG thước đo rerank;
  - có đủ bảng phần 1–6; chạy lại thì dùng lại kết quả GPU (không chấm lại).
Số đo KHÔNG có ý nghĩa nghiên cứu.

Chạy: PYTHONPATH=<colpali-engine 0.3.18 + torchvision> python -X utf8 dev_tools/sim_why.py <HF_HOME có snapshot 3 model>
"""
import glob
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "baselines"))
sys.path.insert(0, os.path.join(HERE, "dev_tools"))
import qmvu_analysis as qa  # noqa: E402
import qmvu_why as qw  # noqa: E402
import sim_analysis as sa  # noqa: E402
import vidore_bl as bl  # noqa: E402

NB15 = os.path.join(HERE, "notebooks", "15_qmvu_winloss_analysis.ipynb")
NB16 = os.path.join(HERE, "notebooks", "16_qmvu_why_analysis.ipynb")


def run(path, tmp, overrides, first="MODELS_TO_RUN"):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    for src in sa.cells(path):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/"))
               .replace('"cuda"', '"cpu"'))
        if src.startswith("%%writefile"):
            head, body = src.split("\n", 1)
            with open(head.split(None, 1)[1].strip(), "w", encoding="utf-8") as fh:
                fh.write(body)
            continue
        if src.lstrip().startswith("PINS ="):
            continue
        if src.lstrip().startswith(first):
            src += "\n" + overrides
        exec(compile(src, "<cell>", "exec"), g)
    return g


def main():
    hf = sys.argv[1]
    snap = {m: glob.glob(os.path.join(hf, "hub", f"models--vidore--{r}", "snapshots", "*"))[0] for m, r in sa.REPO.items()}
    tmp = tempfile.mkdtemp(prefix="simw_", dir=os.environ.get("SIM_TMP"))
    print("tmp =", tmp)
    rng = np.random.default_rng(0)
    torch.manual_seed(0)
    inp = os.path.join(tmp, "input")
    core, evald = (os.path.join(inp, "datasets", "u", n) for n in ("qb-offline-core", "qb-offline-eval"))
    v3 = {c: sa.fake_v3(os.path.join(core if c == "hr" else evald, "data"), c, rng) for c in bl.CORPORA}
    shutil.copytree(snap["colqwen2.5"], os.path.join(core, "colqwen2.5-v0.2"))
    for m in ("colpali", "colsmol"):
        shutil.copytree(snap[m], os.path.join(inp, "datasets", "u", "colpali-colsmol", "bl_models", sa.REPO[m]))
    os.makedirs(os.path.join(core, "wheels"), exist_ok=True)
    nb11 = os.path.join(inp, "notebooks", "u", "nb11")
    for m in sa.REPO:
        print(f"[sim] dữ liệu giả cho {m}")
        lay = qa.Layouts(m, snap[m])
        sa.fake_nb11(nb11, m, lay, v3, rng)
        res = sa.fake_nb12(os.path.join(inp, "notebooks", "u", f"nb12-{m}"), m, rng)
        sa.fake_nb13(os.path.join(inp, "notebooks", "u", f"nb13-{m}"), m, v3, inp, res, rng, version1=(m == "colqwen2.5"))

    small = json.dumps(sa.SMALL)
    print("\n######## notebook 15 (để có output của nó) ########")
    run(NB15, tmp, f'DEVICES = ["cpu", "cpu"]; MIN_N = 5; MIN_CL = 2; N_BOOT = 50; N_EXAMPLES = 2; CFG_MODEL = {small}; '
                   'ALLOW_CPU_SCORING = True')
    shutil.move(os.path.join(tmp, "working", "qmvu_analysis"), os.path.join(inp, "notebooks", "u", "nb15", "qmvu_analysis"))

    ov = f'DEVICES = ["cpu", "cpu"]; MIN_N = 5; MIN_CL = 2; TOP_RULES = 3; N_BOOT = 50; CFG_MODEL = {small}; ALLOW_CPU_SCORING = True'
    print("\n######## notebook 16 ########")
    g = run(NB16, tmp, ov)
    work = os.path.join(tmp, "working", "qmvu_why")
    A = g["ALL"]
    assert g["MODELS"] == list(sa.REPO) and len(A) == 3 * 8 * 4 * 6, len(A)
    assert max(g["CHK"].values()) < 1e-4, g["CHK"]
    for n in qa.CKPTS:                                                    # 8 trang/corpus -> toàn kho = mọi ứng viên
        for k in ("nd10", "rec10", "hit1", "all10", "ap"):
            a, b = A[f"full_{k}_{n}"].values, A[f"{k}_{n}"].values
            same = np.isclose(a, b, atol=1e-9) | (np.isnan(a) & np.isnan(b))
            assert same.mean() > 0.97, (n, k, same.mean())                # chỉ khác khi hai trang hoà điểm
        assert (A[f"full_new100_{n}"].fillna(0) == 0).all()
    for a_ in qw.ABL:
        assert A[f"abl_{a_}_nd10_Q"].notna().all()
    for s in qa.SEEDS:
        assert (A[f"diag_tdev_{s}"] > 0).all() and A[f"diag_erank_{s}"].between(1, 128).all()
        assert A[f"diag_spec_{s}"].between(0, 5).all()
    assert set(g["VAL2"]) == set(sa.REPO) | {"gộp 3 model"} and len(g["REG"]) == 6
    assert any(v is not None and len(v) for v in g["DEC"].values()), "thiếu bảng mảnh từ"
    for m in sa.REPO:
        assert len(g["SCALE"][m]) >= 3 and set(g["LAB"][m].columns) == {"nd10", "rec10", "hit1", "all10"}
    assert os.path.isfile(os.path.join(work, "summary16.json")) and os.path.isfile(os.path.join(work, "rules2_frozen.json"))
    lab = A.lab_nd10.value_counts().to_dict()
    print("[sim] nhãn ΔnDCG@10:", lab)

    print("\n######## notebook 16 chạy lại, dùng kết quả GPU của 'lần trước' ########")
    full_ref, chk = A["full_nd10_Q"].values.copy(), max(g["CHK"].values())
    g.clear()                                                             # Windows: đóng các file npz còn mở trước khi chuyển
    del A
    import gc
    gc.collect()
    shutil.move(work, os.path.join(inp, "notebooks", "u", "nb16", "qmvu_why"))
    g2 = run(NB16, tmp, ov)
    assert g2["codes"] == [], g2["codes"]
    assert np.allclose(g2["ALL"]["full_nd10_Q"].values, full_ref, equal_nan=True)
    print(f"\nSIM NOTEBOOK 16 OK — 3 model, {len(full_ref)} câu hỏi giả | lệch điểm toàn kho/rerank tối đa {chk:.1e}"
          " | số đo giả, không có ý nghĩa nghiên cứu")
    if os.environ.get("SIM_KEEP"):
        print("giữ thư mục tạm (SIM_KEEP):", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
