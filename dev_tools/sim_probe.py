"""Mô phỏng notebook 17 (soi tiếp, CPU) và notebook 18 (train biến thể τ / chỉ T) trên CPU, bằng dữ liệu GIẢ + processor THẬT.

Dựng cây input giả giống Kaggle (hàm của dev_tools/sim_analysis.py), chạy notebook 15 để có output của nó, gắn làm input, rồi:
  - notebook 17: kiểm tra ΔnDCG tính lại khớp notebook 15; có bảng A1/A2/A3 và kết luận; ánh xạ ô -> vị trí khớp số token;
  - notebook 18 (ColSmol, rồi ColQwen để đi nhánh last.pt): train 4 biến thể rất nhỏ, M0 của notebook 18 khớp M0 của
    notebook 15, biến thể QT giữ q' = q suốt lúc train (dec_q vẫn = 0, qshift = 0), TA có T chung (spec = 0), có bảng so
    sánh / chẩn đoán / kết luận; chạy lại thì KHÔNG train lại.
Số đo KHÔNG có ý nghĩa nghiên cứu.

Chạy: SIM_TMP=<thư mục ngắn> PYTHONPATH=<colpali-engine 0.3.18 + torchvision> python -X utf8 dev_tools/sim_probe.py <HF_HOME>
"""
import gc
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
import sim_analysis as sa  # noqa: E402
import vidore_bl as bl  # noqa: E402

NB = lambda name: os.path.join(HERE, "notebooks", name)


def run(path, tmp, overrides, first):
    g = {"display": lambda x: print(x.to_string() if hasattr(x, "to_string") else x), "__name__": "__main__"}
    for src in sa.cells(path):
        src = (src.replace("/kaggle/input", os.path.join(tmp, "input").replace("\\", "/"))
               .replace("/kaggle/working", os.path.join(tmp, "working").replace("\\", "/"))
               .replace('"cuda"', '"cpu"'))
        src = src.replace('assert torch.cuda.is_available(), "Không có GPU — bật Accelerator GPU trong Settings"', "")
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


def check_nb17(g, work):
    A = g["ALL"]
    assert g["MODELS"] == list(sa.REPO) and len(A) == 3 * 8 * 4 * 6, len(A)
    assert len(g["FIT"]) == 3 * 3 and g["FIT"]["R² trung vị"].between(-1, 1.0001).all()
    assert len(g["CTL"]) == 4 * (len(g["qp"].MET) + 1) and len(g["A1_VERDICT"]) == 4 + 3, g["A1_VERDICT"]
    assert any(v is not None and len(v) for v in g["DEC2"].values()), "thiếu bảng A2"
    for v in g["DEC2"].values():
        if v is not None:
            tot = v.loc["tổng đã bỏ nén", "góp vào phần dư (×100)"]
            parts = v.loc[[k for k in g["qw"].TOK_CLASSES], "góp vào phần dư (×100)"].sum()
            assert abs(tot - parts) < 1e-6 * max(1, abs(tot)), (tot, parts)      # tổng các loại = tổng
    assert g["MST"]["ok"] == g["MST"]["pages"] > 0, g["MST"]
    assert len(g["LT2"]) >= 1 and g["LT2_VERDICT"][-1].startswith("KẾT LUẬN CHUNG"), g["LT2_VERDICT"]
    a3 = g["A3"]
    hf = a3[[c for c in a3.columns if c.startswith("hf_")]].stack()
    assert hf.between(0, 1).all() and a3["chance_0"].dropna().between(0.05, 0.5).all()
    assert os.path.isfile(os.path.join(work, "summary17.json"))
    print("[sim] nb17:", g["A1_VERDICT"][0][:120], "|", g["LT2_VERDICT"][-1])


def check_nb18(g, work, model):
    qmvu = g["qmvu"]
    names = g["NAMES"]
    assert names == ["QMVU_tau07_s0", "QT_tau02_s0", "QT_tau07_s0", "TA_tau07_s0"]
    for n in names:
        fj = qmvu.read_json(os.path.join(work, "runs", n, "final.json"))
        assert fj["name"] == n and fj["evals"]["best"]["step"] >= 0
        for c in bl.CORPORA:
            assert os.path.isfile(os.path.join(work, "runs", n, f"ndcg10_last_{c}.npy")), (n, c)
    taus = {n: qmvu.run_cfg(qmvu.CFG, qmvu.run_spec(r)["over"])["train"]["tau"] for n, r in zip(names, g["RUNS"])}
    assert taus == {"QMVU_tau07_s0": 0.07, "QT_tau02_s0": 0.02, "QT_tau07_s0": 0.07, "TA_tau07_s0": 0.07}, taus
    for n in ("QT_tau02_s0", "QT_tau07_s0"):                             # q' = q suốt lúc train
        st = torch.load(os.path.join(work, "runs", n, "best.pt"), map_location="cpu", weights_only=False)
        assert st["kind"] == "QT" and float(st["model"]["dec_q.fc2.weight"].abs().max()) == 0.0
        recs = [json.loads(x) for x in open(os.path.join(work, "runs", n, "log.jsonl"), encoding="utf-8")]
        assert all(abs(r["qshift"]) < 1e-5 for r in recs if "qshift" in r), "QT phải có qshift = 0"
    st = torch.load(os.path.join(work, "runs", "QMVU_tau07_s0", "best.pt"), map_location="cpu", weights_only=False)
    assert float(st["model"]["dec_q.fc2.weight"].abs().max()) > 0, "QMVU phải học q'"
    D = g["DIAG"]
    qt = D[D["lần chạy"].str.startswith("QT_")]
    assert len(qt) == 4 and (qt["qshift"].abs() < 1e-5).all(), qt
    ta = D[D["lần chạy"] == "TA_tau07_s0"]
    assert len(ta) == 2 and (ta["spec"].abs() < 1e-4).all(), ta
    assert (D["lần chạy"] == "[cũ] QMVU_s0 (τ0,02)").any()
    gap = (g["D"]["nd_M0_new"] - g["D"]["nd_M0"]).abs().max()
    assert gap < 1e-6, gap
    assert g["REF_CK"] == ("last" if model == "colqwen2.5" else "best")
    assert len(g["CMP"]) == 3 * len(g["COMPS"]) and len(g["VERDICT"]) == 3, g["VERDICT"]
    assert os.path.isfile(os.path.join(work, "results", "summary18.json"))
    print(f"[sim] nb18 {model}: M0 lệch nb15 {gap:.1e} |", " || ".join(v[:110] for v in g["VERDICT"]))


def check_nb19(g, cmp18, ver18):
    assert g["MODELS"] == ["colqwen2.5", "colsmol"], g["MODELS"]                     # ColPali không có output nb18 -> bỏ qua
    assert g["d15"] < 1e-9 and g["d18"] < 1e-9 and g["m0d"] < 1e-6, (g["d15"], g["d18"], g["m0d"])
    for m in g["MODELS"]:
        a, b = g["CMP"][m], cmp18[m]
        assert list(a["so sánh"]) == list(b["so sánh"]) and np.allclose(a["Δ (điểm)"], b["Δ (điểm)"], atol=1e-9, equal_nan=True)
        assert list(a["CI95 theo cụm"]) == list(b["CI95 theo cụm"]), "CI phải trùng notebook 18 (cùng dữ liệu, cùng seed)"
        assert g["VERDICT"][m] == ver18[m], (g["VERDICT"][m], ver18[m])
        assert len(g["MULTI"][m]) == 13 and set(g["LANGT"][m].columns) == set(bl.LANGS) and len(g["WLT"][m]) == 6
        assert len(g["CTRL"][m]) == 8 and len(g["DIAG"][m]) == 8 + 4
    assert len(g["POOLED"]) == 3 and all("2/2 model" in p or "không kết luận chung" in p for p in g["POOLED"]), g["POOLED"]
    assert os.path.isfile(os.path.join(g["WORK"], "summary19.json"))
    print("[sim] nb19:", " || ".join(p[:120] for p in g["POOLED"]))


def main():
    hf = sys.argv[1]
    snap = {m: glob.glob(os.path.join(hf, "hub", f"models--vidore--{r}", "snapshots", "*"))[0] for m, r in sa.REPO.items()}
    tmp = tempfile.mkdtemp(prefix="simp_", dir=os.environ.get("SIM_TMP"))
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
    run(NB("15_qmvu_winloss_analysis.ipynb"), tmp, f'DEVICES = ["cpu", "cpu"]; MIN_N = 5; MIN_CL = 2; N_BOOT = 50; '
        f'N_EXAMPLES = 2; CFG_MODEL = {small}; ALLOW_CPU_SCORING = True', "MODELS_TO_RUN")
    shutil.move(os.path.join(tmp, "working", "qmvu_analysis"), os.path.join(inp, "notebooks", "u", "nb15", "qmvu_analysis"))

    print("\n######## notebook 20 (luật trên toàn bộ dữ liệu, CPU) ########")
    g = run(NB("20_qmvu_rules_fulldata.ipynb"), tmp, "MIN_N = 5; MIN_CL = 2; TOP = 5; N_RAND = 20", "MODELS_TO_RUN")
    assert g["MODELS"] == list(sa.REPO) and len(g["ALL"]) == 3 * 8 * 4 * 6
    for (y, k), v in g["RES"].items():
        assert v["tried"] > 50 and v["lb"] <= v["pos"] <= v["tried"], (y, k, v["tried"], v["pos"], v["lb"])
        if len(v["table"]):
            assert (v["table"][f"Δ {y} (điểm)"] > 0).all()
    A = g["ALL"]
    for f in ("x_gen", "x_ans_len", "x_relpos", "x_md_pipe", "x_overlap", "x_box_cy", "x_box_edge"):
        assert f in A and A[f].notna().mean() > 0.5, f
    assert A["x_box_cy"].between(0, 1).all() and A["x_overlap"].between(0, 1).all()
    assert len(g["WS"]["gộp 3 model"]) > 50 and set(g["STABLE"]) == {"d_nd", "d_hit"} and set(g["PROF"]) == {"d_nd", "d_hit"}
    assert os.path.isfile(os.path.join(tmp, "working", "qmvu_rules20", "summary20.json"))
    print("[sim] nb20:", {f"{y}|{k}": (v["tried"], v["pos"], v["lb"]) for (y, k), v in g["RES"].items()})
    g.clear()
    gc.collect()
    print("\n######## notebook 21 (nhóm cả 3 model thắng > thua, CPU) ########")
    g = run(NB("21_qmvu_consensus_3models.ipynb"), tmp, "MIN_N = 5; MIN_CL = 2; TOP = 10; N_RAND = 20", "MODELS_TO_RUN")
    assert g["TRIED"] > 100 and len(g["WL0"]) == 3
    for r in g["FOUND"]:
        assert all(p["W"] > p["L"] and p["n"] >= 5 for p in r["per"].values()) and len(r["per"]) == 3
    assert os.path.isfile(os.path.join(tmp, "working", "qmvu_consensus21", "summary21.json"))
    print("[sim] nb21: thử", g["TRIED"], "| đạt", len(g["FOUND"]), "| Hit@1 đạt", len(g["FOUND_H"]))
    g.clear()
    gc.collect()
    if os.environ.get("SIM_ONLY") == "nb20":
        print("\nSIM NOTEBOOK 20 OK — số đo giả, không có ý nghĩa nghiên cứu")
        shutil.rmtree(tmp, ignore_errors=True)
        return

    print("\n######## notebook 17 (CPU) ########")
    g = run(NB("17_qmvu_probe_cpu.ipynb"), tmp, "N_PERM = 3; N_BOOT = 50", "MODELS_TO_RUN")
    check_nb17(g, os.path.join(tmp, "working", "qmvu_probe"))
    g.clear()
    gc.collect()

    small18 = dict(d=32, layers=1, heads=4, ffn=64, L=1)
    ov = (f'DEVICES = ["cpu", "cpu"]; N_BOOT = 50; OVERRIDES = dict(model={small18}, '
          'train=dict(steps=6, eval_every=3, batch=4, val_q=8, log_every=2))')
    cmp18, ver18 = {}, {}
    for m, short in (("colsmol", "colsmol"), ("colqwen2.5", "colqwen")):
        print(f"\n######## notebook 18 — {m} ########")
        g = run(NB(f"18_qmvu_tau_qt_{short}.ipynb"), tmp, ov, "MODEL =")
        work = os.path.join(tmp, "working", "qmvu_runs", m)
        check_nb18(g, work, m)
        if m == "colsmol":
            print("\n######## notebook 18 — colsmol chạy lại: không được train lại ########")
            g.clear()
            gc.collect()
            g = run(NB(f"18_qmvu_tau_qt_{short}.ipynb"), tmp, ov, "MODEL =")
            logs = "".join(open(f, encoding="utf-8").read() for f in glob.glob(os.path.join(work, "logs", "train_*.log")))
            assert logs.count("đã xong ở phiên trước, bỏ qua") >= 4, "chạy lại phải bỏ qua cả 4 lần train"
            check_nb18(g, work, m)
        cmp18[m], ver18[m] = g["CMP"].copy(), list(g["VERDICT"])
        g.clear()
        gc.collect()
        shutil.move(work, os.path.join(inp, "notebooks", "u", f"nb18-{short}", "qmvu_runs", m))   # gắn làm input cho nb19
    print("\nSIM NOTEBOOK 17 + 18 OK — số đo giả, không có ý nghĩa nghiên cứu")

    print("\n######## notebook 19 — gắn output nb18 của ColSmol + ColQwen (ColPali không có -> phải bỏ qua) ########")
    g = run(NB("19_qmvu_eval_nb18.ipynb"), tmp, "N_PERM = 3; N_BOOT = 50", "MODELS_TO_RUN")
    check_nb19(g, cmp18, ver18)
    ref = {m: g["CMP"][m].copy() for m in g["MODELS"]}
    g.clear()
    gc.collect()
    print("\n######## notebook 19 — xoá bớt file điểm của nb18 -> phải chấm lại từ checkpoint, kết quả y hệt ########")
    vd = os.path.join(inp, "notebooks", "u", "nb18-colsmol", "qmvu_runs", "colsmol", "runs", "QT_tau07_s0")
    gone = glob.glob(os.path.join(vd, "scores_last_*.npy")) + glob.glob(os.path.join(vd, "scores_best_hr.npy"))
    for f in gone:
        os.remove(f)
    shutil.rmtree(os.path.join(tmp, "working", "qmvu_eval19"), ignore_errors=True)
    g = run(NB("19_qmvu_eval_nb18.ipynb"), tmp, f'N_PERM = 3; N_BOOT = 50; ALLOW_CPU_SCORING = True; DEVICES = ["cpu", "cpu"]; '
                                                 f'CFG_MODEL = {small18}', "MODELS_TO_RUN")
    resc = os.path.join(tmp, "working", "qmvu_eval19", "rescore", "colsmol", "runs", "QT_tau07_s0")
    assert len(glob.glob(os.path.join(resc, "scores_*.npy"))) >= len(gone), "không chấm lại"
    check_nb19(g, cmp18, ver18)
    for m in g["MODELS"]:
        assert (g["CMP"][m]["Δ (điểm)"].values == ref[m]["Δ (điểm)"].values).all()
    print(f"\nSIM NOTEBOOK 19 OK — chấm lại {len(gone)} file điểm, kết quả khớp | số đo giả, không có ý nghĩa nghiên cứu")
    if os.environ.get("SIM_KEEP"):
        print("giữ thư mục tạm (SIM_KEEP):", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
