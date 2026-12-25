"""Regenerate the ViDoRe v3 matched-temperature report from NB19 and the frozen B split."""
from io import StringIO
from pathlib import Path
import numpy as np
import pandas as pd
from v4_2000_extra import DOC_LANG

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ket_qua_local"
NB = ROOT / "results-nb19"
KEY = ["corpus", "qid"]
MODELS = {"ColPali v1.3": "colpali", "ColSmol-256M": "colsmol"}
METRICS = {"Hit@1": "hit1", "nDCG@10": "nd10"}
U, T = "QMVU_tau07_s0@", "QT_tau07_s0@"
FILES = [("V4_2000_QT_detail.csv", "SO_LIEU_V4_2000.md", "## 4. QMVU"),
         ("V4_2000_extra_QT.csv", "SO_LIEU_V4_2000_THEM.md", "## QMVU")]


def load():
    raw = pd.read_pickle(NB / "qmvu_eval19/per_query19.pkl")
    flags = pd.read_csv(OUT / "vidore_v4_balance/phan_bo_cau_hoi.csv", dtype={"qid": str})
    labels = pd.read_pickle(ROOT / "du_lieu_nb22/qmvu_subset22/questions22.pkl")
    meta = flags[KEY + ["cluster", "lang", "loại B", "H1", "H2"]].merge(
        labels[KEY + ["qtype", "ctype"]], on=KEY, validate="1:1")
    result = {}
    for model, code in MODELS.items():
        d = raw[raw.model == code].merge(meta, on=KEY + ["cluster", "lang"], validate="1:1")
        assert len(d) == 14514 and d.cluster.nunique() == 2341
        keep = d["loại B"] == 0
        a, b = d.H1 == 1, d.H2 == 1
        assert [int((keep & x).sum()) for x in [True, a, b, a & b, ~(a | b)]] == [12498,4327,2775,1234,6630]
        result[model] = d
    return result


def select(d, part, name):
    k, a, b = d["loại B"] == 0, d.H1 == 1, d.H2 == 1
    if part == "tham chiếu":
        return d
    if part == "bộ con":
        mask = d.corpus == name
    elif part == "ngôn ngữ":
        mask = d.lang != "english" if name.startswith("5 ") else d.lang == name
    elif part == "cùng / khác":
        mask = (d.lang == d.corpus.map(DOC_LANG)) == name.startswith("cùng")
    elif part in ("qtype", "ctype"):
        mask = d[part].map(lambda items: name in items)
    elif name.startswith("Cả tập"):
        mask = True
    elif name.startswith("Hàng 1:"):
        mask = a
    elif name.startswith("Hàng 2:"):
        mask = b
    elif name == "Hàng 1 + 2":
        mask = a | b
    elif name == "Khác":
        mask = ~(a | b)
    else:
        raise ValueError(name)
    return d.loc[k & mask]


def bootstrap(d, vectors):
    """Cluster resampling jointly for every paired contrast, with query weighting."""
    idx = np.unique(d.cluster, return_inverse=True)[1]
    n = np.bincount(idx)
    sums = np.stack([np.bincount(idx, weights=v) for v in vectors])
    rng = np.random.default_rng(0)
    samples = []
    for _ in range(20):
        take = rng.integers(len(n), size=(100, len(n)))
        samples.append(np.stack([s[take].sum(1) for s in sums]) / n[take].sum(1))
    return np.percentile(np.hstack(samples) * 100, [2.5, 97.5], axis=1).T


def compare(d):
    out = {}
    contrasts = {}
    for title, key in METRICS.items():
        m, u, t, ul, tl = [d[key+"_"+x].to_numpy(dtype=float) for x in (
            "M0", U+"best", T+"best", U+"last", T+"last")]
        assert np.isfinite([m,u,t,ul,tl]).all()
        for name, v in zip(["M0","QMVU","QT","QMVU_last","QT_last"], [m,u,t,ul,tl]):
            out[title+" "+name] = v.mean()*100
        for label, values in zip(["U-M0","T-M0","T-U","last T-U","growth"],
                                 [u-m,t-m,t-u,tl-ul,(tl-ul)-(t-u)]):
            field = title+" "+label
            contrasts[field] = values
            w, l = int((values>1e-9).sum()), int((values< -1e-9).sum())
            out[field] = values.mean()*100
            out[field+" W/T/L"] = f"{w}/{len(d)-w-l}/{l}"
    for field, (lo,hi) in zip(contrasts, bootstrap(d, contrasts.values())):
        out[field+" low"], out[field+" high"] = lo, hi
    return out


def ci(r,key,p=2):
    return f"[{r[key+' low']:+.{p}f}, {r[key+' high']:+.{p}f}]"


def legacy(r):
    row = {k:r[k] for k in ("nhóm","bước","model","số câu","số cụm")}
    for m in METRICS:
        w,t,l = r[m+" U-M0 W/T/L"].split("/")
        row[m+" thắng/thua/hoà"] = f"{w}/{l}/{t}"
        for x in ("M0","QMVU"):
            row[m+" "+x] = r[m+" "+x]
        row["Δ"+m] = r[m+" U-M0"]
        row["CI Δ"+m] = ci(r,m+" U-M0").replace(",",";")
    return dict(row, **{"phương pháp":"QMVU"})


def table(header,rows):
    line = lambda a: "| "+" | ".join(map(str,a))+" |"
    return "\n".join([line(header),line(["---"]*len(header)),*map(line,rows)])+"\n"


def supplement(rows,main):
    heading = "## 4. QMVU" if main else "## QMVU"
    out = [heading+" τ = 0,07 · seed 0 · best trên validation",
           "NB19 có đủ cặp trên ColPali và ColSmol. ColQwen2.5 chỉ có M0 và QT trong các bảng hiện hành. "
           "U = QMVU, T = QT. W/H/L ghi thắng, hòa, thua theo thứ tự của hiệu. Khoảng 95% cho từng hiệu dùng bootstrap theo cụm. "
           "Các bảng trên B đã qua chọn mẫu theo QT. Xem [đối chiếu toàn tập](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md)."]
    for m in reversed(METRICS):
        out.append("### "+m+" · cùng nhiệt độ")
        data = []
        for r in rows:
            line = [r["nhóm"],r["model"],r["số câu"]]
            line += [f"{r[m+' '+x]:.2f}" for x in ("M0","QMVU","QT")]
            for x in (" U-M0"," T-U"):
                line.extend([f"{r[m+x]:+.2f} {ci(r,m+x)}",r[m+x+" W/T/L"]])
            data.append(line)
        out.append(table(["Nhóm","Model","N","M0","U","T","U − M0 [95%]","W/H/L","T − U [95%]","W/H/L"],data))
    if main:
        out.append("## 5. So sánh nhanh\n\nTrên B, QT − QMVU đạt +0,31 và +0,63 điểm nDCG@10. "
                   "Trên toàn bộ 14.514 lượt, hai hiệu còn +0,077 và +0,055 điểm, với cả hai khoảng 95% chứa 0. "
                   "Thứ tự là ColPali rồi ColSmol. [Xem số liệu, công thức và hướng sửa báo cáo](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md).")
    return "\n\n".join(out).rstrip()+"\n"


def diagnostic(data,results):
    out = ["## 9. So sánh ghép cặp trên toàn bộ dữ liệu và hai checkpoint",
           "Các hiệu tính bằng điểm trên thang 0–100. W/H/L theo chiều QT so với QMVU ở best. "
           "Khoảng 95% dùng cùng quy trình ở mục 8. G = QT − QMVU. D = G(last) − G(best), tính từng lượt trước khi bootstrap."]
    rows = []
    for scope, group in results.items():
        for r in group:
            for m in reversed(METRICS):
                x = m+" T-U"
                rows.append([scope,r["model"],m,r[x+" W/T/L"],f"{r[x]:+.3f}",ci(r,x,3)])
    out.append(table(["Tập","Model","Metric","W/H/L","G(best)","CI 95%"],rows))
    rows = []
    for r in results["Full"]:
        for cp in ("best","last"):
            s = "" if cp=="best" else "_last"
            x = "nDCG@10 "+("T-U" if cp=="best" else "last T-U")
            rows.append([r["model"],cp,*[f"{r['nDCG@10 '+j+s]-r['nDCG@10 M0']:+.4f}" for j in ["QMVU","QT"]],
                         f"{r[x]:+.4f}",ci(r,x,3)])
    out.append(table(["Full","Checkpoint","U − M0","T − M0","G nDCG@10","CI 95%"],rows))
    rows = []
    for r in results["Full"]:
        d = data[r["model"]]
        q, last = [d["qshift_"+U+i] for i in ("best","last")]
        k = "nDCG@10 growth"
        rows.append([r["model"],f"{r[k]:+.4f}",ci(r,k,3),f"{q.mean():.6f}",f"{last.mean():.6f}",
                     f"{last.mean()/q.mean():.2f}×", "/".join(f"{d['c_'+i+'best'].median():.3f}" for i in [U,T])])
        delta = 100*(d["nd10_"+U+"best"]-d.nd10_M0)
        rows[-1].append(" / ".join(f"{v:+.2f}" for v in delta.groupby(pd.qcut(q,4,labels=False)).mean()))
    out.append(table(["Full","D nDCG@10","CI 95%","qshift U best","qshift U last","Tỷ số","c trung vị U/T best","U − M0 theo tứ phân vị qshift tăng dần ở best"],rows))
    out.append("Trong bảng này, c là hệ số góc khi hồi quy điểm của phương pháp theo điểm M0 với hệ số chặn trên 100 ứng viên của mỗi lượt. "
               "Bảng ghi trung vị theo lượt. Hệ số gần 1 không đủ để kết luận hai phương pháp có cùng thứ hạng.")
    out.append("Theo log NB18, best của U/T lần lượt ở bước 499/499 trên ColPali và 499/1499 trên ColSmol. "
               "Last ở bước 4999. QT giữ nguyên truy vấn. qshift của U là trung bình 1 − cosine giữa token gốc và token cập nhật, lấy trung bình theo lượt. "
               "Điểm nDCG@10 của QT thay đổi ít hơn từ best đến last trong hai lần chạy ghép cặp. "
               "Không suy ra quan hệ nhân quả từ hai checkpoint, đặc biệt khi bước best khác nhau. "
               "Các tứ phân vị không ủng hộ kết luận rằng dịch chuyển nhiều hơn luôn làm điểm thấp hơn.\n\n"
               "Tái tính bằng `python -X utf8 local_tools/nb19_tau07_report.py`. [CSV chi tiết](ViDoRe_v3_QMVU_vs_QT_tau07.csv) "
               "dùng U cho QMVU, T cho QT, growth cho D và W/T/L cho thắng/hòa/thua. "
               "[Prompt sửa báo cáo](../PROMPT_SUA_REPORT_QMVU_QT_TAU07.md) có chứng minh bất biến và giới hạn diễn giải.")
    return "\n\n".join(out)+"\n"


def main():
    data = load()
    cache = {}
    def get(model,part,name):
        if (name,model) not in cache:
            d = data[model]
            g = d[d["loại B"]==1] if part=="loại" else select(d,part,name)
            cache[name,model] = {"nhóm":name,"bước":part,"model":model,"số câu":len(g),
                                 "số cụm":g.cluster.nunique(),**compare(g)}
        return dict(cache[name,model], **{"bước":part})
    files = {}
    for csv,md,marker in FILES:
        rows = []
        for ref in pd.read_csv(OUT/csv).to_dict("records"):
            if ref["model"] not in MODELS:
                continue
            r = get(ref["model"],ref["bước"],ref["nhóm"])
            for key in ("số câu","số cụm","Hit@1 QT","nDCG@10 QT","Hit@1 M0","nDCG@10 M0"):
                assert abs(r[key]-ref[key])<0.00006,(r["nhóm"],key,r[key],ref[key])
            rows.append(r)
        files[OUT/csv.replace("_QT","_QMVU")] = pd.DataFrame(map(legacy,rows)).to_csv(index=False)
        prefix = (ROOT/md).read_text(encoding="utf8").split(marker)[0].rstrip()
        files[ROOT/md] = prefix+"\n\n"+supplement(rows,marker.startswith("## 4"))
    results = {"Full":[r for r in cache.values() if r["số câu"]==14514],
               "B":[r for r in cache.values() if r["số câu"]==12498],
               "Loại":[get(m,"loại","Bị loại khỏi B") for m in MODELS]}
    assert all(len(v)==2 for v in results.values())
    for f,b,e in zip(*results.values()):
        for metric in METRICS:
            field = metric+" T-U"
            assert abs(f[field]-(12498*b[field]+2016*e[field])/14514)<1e-9
    source = NB/"ViDoRe_v3_QMVU_vs_QT_tau07.md"
    files[source.with_suffix(".csv")] = pd.DataFrame(cache.values()).to_csv(index=False)
    files[source] = source.read_text(encoding="utf8").split("## 9. ")[0].rstrip()+"\n\n"+diagnostic(data,results)
    prompt = ROOT / "PROMPT_SUA_REPORT_QMVU_QT_TAU07.md"
    marker = "<!-- DATA-NB19 -->"
    intro = prompt.read_text(encoding="utf8").split(marker)[0].rstrip()
    details = files[source].split("## 1. ",1)[1].split("## 7. ",1)[0]
    blocks = [intro,marker,"## 1. "+details.rstrip(),
              diagnostic(data,results).split("Tái tính bằng")[0].strip().replace("## 9.", "## 7.").replace("ở mục 8", "đã nêu trên"),
              "## 8. Các dòng kết quả so với MaxSim cho bảng chính và phụ lục",
              "B là tập 12.498 lượt. Các nhóm, corpus và nhãn đều tính trên B, trừ dòng Full. "
              "Các hàng đếm dùng thứ tự thắng/hòa/thua so với M0. Các nhãn có thể trùng nhau."]
    for m in reversed(METRICS):
        main_rows = []
        for csv,md,_ in FILES[:1]:
            for method in ("QT","QMVU"):
                if method == "QT":
                    frame = pd.read_csv(OUT/csv)
                else:
                    frame = pd.read_csv(StringIO(files[OUT/csv.replace("_QT","_QMVU")]))
                for ref in frame.to_dict("records"):
                    w,l,h = ref[m+" thắng/thua/hoà"].split("/")
                    if ref["số câu"] in (12498,14514):
                        main_rows.append(["B" if ref["số câu"]==12498 else "Full",ref["model"],method,
                            f"{ref[m+' M0']:.2f}",f"{ref[m+' '+method]:.2f}",f"{ref['Δ'+m]:+.2f}",
                            ref["CI Δ"+m].replace(";",","),f"{w}/{h}/{l}"])
        blocks += ["### "+m+" so với M0",table(["Tập","Backbone","Phương pháp","M0","Điểm","Δ","CI 95%","W/H/L"],main_rows)]
    sub_rows = []
    refs = pd.concat([pd.read_csv(OUT/x[0]) for x in FILES]).drop_duplicates(["nhóm","model"])
    for name,g in refs.groupby("nhóm",sort=False):
        if g.iloc[0]["số câu"] in (12498,14514):
            continue
        u = "— / "+" / ".join(f"{cache[name,model]['nDCG@10 U-M0']:+.2f}" for model in MODELS)
        t = " / ".join(f"{v:+.2f}" for v in g["ΔnDCG@10"])
        sub_rows.append([name,g.iloc[0]["số câu"],u,t])
    blocks += ["### ΔnDCG@10 so với M0 theo nhóm trên B",
               "Thứ tự ColQwen2.5 / ColPali / ColSmol. Hàng 1 + 2 là hợp.",
               table(["Nhóm","N","QMVU","QT"],sub_rows)]
    files[prompt] = "\n\n".join(x.strip() for x in blocks)+"\n"
    for path,content in files.items():
        path.write_text(content,encoding="utf8")
    print(len(cache),"group/model pairs verified",len(files),"outputs")


if __name__ == "__main__":
    main()
