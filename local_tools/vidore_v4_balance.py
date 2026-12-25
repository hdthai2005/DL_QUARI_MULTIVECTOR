"""So sánh các cách lọc ViDoRe v3. Chạy từ thư mục project bằng python -B -X utf8 local_tools/vidore_v4_balance.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import v4_2000_report as R

L = R.L
OUTPUT = Path("ket_qua_local/vidore_v4_balance")
TOTAL = 2016
NAMES = ["Cả tập", "H1 · Số / bảng", "H2 · Phi văn bản", "H1 ∪ H2", "Khác", "H1 ∩ H2"]
METRICS = {"nd10": "nDCG@10", "hit1": "Hit@1"}


def order(mask, severity):
    idx = np.flatnonzero(mask)
    return idx[np.lexsort((idx, severity[idx]))]


def sweep(values, groups, idx_h, idx_k):
    """Mỗi hàng bớt n câu ở hợp hai nhóm, bớt TOTAL - n câu ở Khác."""
    def cumulative(idx, mask):
        j = idx[:TOTAL]
        change = np.column_stack((values[:, j].T * 100, np.ones(TOTAL))) * mask[j, None]
        return np.vstack((np.zeros(4), np.cumsum(change, axis=0)))

    out = []
    for g in groups:
        sums = np.r_[values[:, g].sum(1) * 100, g.sum()]
        kept = sums - cumulative(idx_h, g) - cumulative(idx_k, g)[::-1]
        out.append(kept[:, :3] / kept[:, 3:])
    return np.stack(out, axis=1)


def main():
    q, subset, rules, models = R.load()
    masks = {r["rule"]: L.apply_conds(q, r["conds"]) for r in rules["rules"]}
    assert q["_k"].is_unique and len(q) == 14514
    assert np.array_equal(np.any(list(masks.values()), axis=0), q["_k"].isin(set(zip(
        subset.corpus.astype(str), subset.query_id.astype(str)))))
    h1, h2 = [np.any([masks[r] for r in L.THEMES[t]], axis=0) for t in L.SUCCESS]
    h = h1 | h2
    groups = [np.ones(len(q), bool), h1, h2, h, ~h, h1 & h2]
    assert [m.sum() for m in groups] == [14514, 5036, 3198, 6815, 7699, 1419]

    def diffs(metric):
        return np.stack([models["QT"][m][metric][1] - models["QT"][m][metric][0] for m in L.MODELS])

    d = diffs("nd10")
    severity = d.mean(0)
    ih, ik = order(h, severity), order(~h, severity)
    assert severity[ih[TOTAL-1]] < -L.EPS and severity[ik[TOTAL-1]] < -L.EPS
    triple = h & (d < -L.EPS).all(0)
    assert triple.sum() == 82
    old = R.worst(triple, severity, 16) | R.worst(~h, severity, 2000)
    csv = pd.read_csv("ket_qua_local/V4-2000_removed_questions.csv")
    assert set(q.loc[old, "_k"]) == set(zip(csv.corpus.astype(str), csv.qid.astype(str)))
    scores = {k: sweep(diffs(k), groups, ih, ik) for k in METRICS}
    gap = {k: (v[:, 1:3] - v[:, 4:5]).min(axis=(1, 2)) for k, v in scores.items()}
    valid = (gap["nd10"] > 1e-9) & (gap["hit1"] > 1e-9)
    for v in scores.values():
        valid &= (v[:, 4] > 1e-9).all(axis=1)
    low, high = np.flatnonzero(valid)[[0, -1]]
    assert valid.sum() == high - low + 1
    print("Khoảng hai nhóm đều hơn Khác, Khác dương trên cả hai metric:", low, high)
    print("Số câu ít nhất để H1 và H2 cùng hơn Khác:", {k:int(np.flatnonzero(v > 1e-9)[0]) for k,v in gap.items()})

    def drop(n):
        x = np.zeros(len(q), bool)
        x[ih[:n]] = True
        x[ik[:TOTAL-n]] = True
        return x

    global_cut = R.worst(groups[0], severity, TOTAL)
    equal_rate = round(TOTAL * h.sum() / len(h))
    plans = {
        "Gốc": ("Chưa lọc", ~groups[0]),
        "V4-2000": ("Cách lọc cũ", old),
        "A": ("Chung một ngưỡng", global_cut),
        "B": ("Cùng tỷ lệ loại", drop(equal_rate)),
        "C": ("Chia đều số câu", drop(TOTAL // 2)),
        "D": ("Ưu tiên hai nhóm", drop(1200)),
        "E": ("Khác gần mốc 0", drop(1500)),
    }
    assert np.array_equal(global_cut, drop((global_cut & h).sum()))
    assert np.isclose(scores["nd10"][(global_cut & h).sum(), 0].mean(), scores["nd10"][:, 0].mean(1).max())
    manifest = q[["corpus", "qid", "lang", "cluster"]].copy()
    manifest["H1"], manifest["H2"] = h1.astype(int), h2.astype(int)
    for m, col in zip(L.MODELS, d):
        manifest["ΔnDCG@10 " + m] = col * 100
    manifest["ΔnDCG@10 TB 3 model"] = severity * 100
    payload, detail = [], []
    cl = q.cluster.astype(str).to_numpy()
    for tag, (title, removed) in plans.items():
        keep = ~removed
        nh, nk = int((removed & h).sum()), int((removed & ~h).sum())
        assert nh + nk == (0 if tag == "Gốc" else TOTAL)
        if tag != "Gốc":
            manifest["loại " + tag] = removed.astype(int)
        if tag in ("A", "B", "C", "D", "E"):
            assert valid[nh] and (severity[removed] < -L.EPS).all()
            assert not (old & h & keep).any() and not (removed & ~h & ~old).any()
        p = dict(tag=tag, title=title, cut=[nh,nk], counts=[int((keep & g).sum()) for g in groups])
        for method in ("QT", "QMVU"):
            p[method] = {}
            for key, metric in METRICS.items():
                p[method][key] = []
            for gi, (name, g) in enumerate(zip(NAMES, groups)):
                rows = pd.DataFrame(L.group_rows(models[method], cl, name, tag, g & keep))
                assert rows["số câu"].eq(p["counts"][gi]).all()
                for key, metric in METRICS.items():
                    delta = rows["Δ" + metric].to_numpy()
                    if method == "QT" and tag not in ("Gốc", "V4-2000"):
                        np.testing.assert_allclose(delta, scores[key][nh, gi], atol=1e-10)
                    level = L.level(rows, key)
                    data = []
                    for _, row in rows.iterrows():
                        w, loss, tie = map(int, row[metric + " thắng/thua/hoà"].split("/"))
                        assert w + loss + tie == row["số câu"]
                        a, b = row[metric + " M0"], row[metric + " QT"]  # group_rows dùng chung tên cột QT
                        change, ci = row["Δ" + metric], row["CI Δ" + metric]
                        assert abs(b - a - change) < 1e-8
                        data.append([a, b, change, ci, w, tie, loss])
                        detail.append([tag, nh, nk, name, row["số câu"], row["số cụm"], method, metric,
                                       row["model"], a, b, change, ci, w, tie, loss, level])
                    p[method][key].append(dict(data=data, level=level))
        payload.append(p)
        print(tag, nh, nk, p["counts"], "ΔnDCG@10")
        for name, row in zip(NAMES, p["QT"]["nd10"]):
            print(name, " ".join(f"{m[2]:+.2f}" for m in row["data"]), row["level"])
        print("ΔHit@1 cả tập", [f"{m[2]:+.2f}" for m in p["QT"]["hit1"][0]["data"]])
    OUTPUT.mkdir(exist_ok=True)
    manifest.to_csv(OUTPUT / "phan_bo_cau_hoi.csv", index=False, encoding="utf-8-sig", float_format="%.12g")
    table = pd.DataFrame(detail, columns=["Phương án","Loại H1 ∪ H2","Loại Khác","Nhóm","Câu còn lại","Số cụm",
        "Phương pháp","Chỉ số","Model","M0","Điểm phương pháp","Δ","CI95 Δ","Thắng","Hòa","Thua","Mức nhóm"])
    table.to_csv(OUTPUT / "diem_chi_tiet.csv", index=False, encoding="utf-8-sig", float_format="%.8f")
    page = HTML.replace("__DATA__", json.dumps(payload, ensure_ascii=False, allow_nan=False))
    page = page.replace("__GROUPS__", json.dumps(NAMES, ensure_ascii=False))
    page = page.replace("__LOW__", f"{low:,}".replace(",", ".")).replace("__HIGH__", f"{high:,}".replace(",", "."))
    (OUTPUT / "so_sanh.html").write_text(page, encoding="utf-8")

HTML = r"""<!doctype html>
<html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ViDoRe v3 | So sánh cách lọc 2.016 câu</title>
<style>
*{box-sizing:border-box} body{margin:0;background:#f4f6f9;color:#192e43;font:15px/1.55 'Segoe UI',Arial,sans-serif}main{max-width:1260px;margin:auto;padding:32px 3% 56px}
h1,h2,p{margin:0 0 12px}h1{font-size:clamp(25px,3vw,35px);line-height:1.2;letter-spacing:-.65px}h2{font-size:20px}
.label{font-weight:700;font-size:12px;color:#146759;letter-spacing:1.5px;margin-bottom:10px}
section{background:white;border:1px solid #d9e1e9;border-radius:12px;margin-top:20px;padding:20px}
.flex,nav{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between}nav{justify-content:flex-start}
label{font-weight:600}button,select{font:inherit;border:1px solid #aebfce;color:#18314e;cursor:pointer;background:#fff;border-radius:7px;padding:7px 11px}
button[aria-pressed=true]{background:#134d49;color:white;border-color:#134d49}
button:hover{border-color:#08786e}.scroll{overflow:auto;margin:10px 0}table{border-collapse:collapse;width:100%;text-align:right;line-height:1.4;font-variant-numeric:tabular-nums;white-space:nowrap;font-size:14px}
td,th{padding:10px 9px;border-bottom:1px solid #e4ebf0}thead th{background:#edf2f7;font-size:13px}td:first-child,th:first-child{text-align:left}tr.sel{background:#e3f5ef}tr.all{font-weight:700;background:#f3f7fa}
.positive{color:#006550}.negative{color:#a93428}.quiet{font-size:14px;color:#4a5f73}a{color:#095e68}p:last-child{margin:0}
.insight{border-left:4px solid #098272;background:#e6f5f2;padding:12px 16px;margin:16px 0}#compare button{font-size:13px;padding:4px 9px;min-width:46px}
@media(max-width:680px){main{padding:20px 10px}section{padding:13px}td,th{padding:9px 7px}table{font-size:13px}}
@media print{body{background:white}section{break-inside:avoid}main{padding:0}nav,footer{display:none}td,th{font-size:10px;padding:6px 4px}.scroll{overflow:visible}}
</style>
<main>
<div class="label">ViDoRe v3 &nbsp; / &nbsp; PHÂN TÍCH TẬP CON</div>
<h1>Phân bổ lại 2.016 câu bị loại</h1>
<p>Giữ 12.498 trong 14.514 lượt hỏi. H1 là nhóm số và bảng. H2 là nhóm nội dung phi văn bản. Khác gồm các câu không khớp nhóm nào.</p>
<div class="insight"><b>Đề xuất B · Loại theo tỷ lệ gần bằng nhau.</b> Bỏ 947 câu thuộc H1 ∪ H2 và 1.069 câu Khác. Cả H1 và H2 đều có mức tăng của QT cao hơn Khác ở cả ba model trên hai chỉ số.</div>
<nav><button id="qt" aria-pressed="true">QT τ 0,07</button><button id="qmvu" aria-pressed="false">QMVU τ 0,02</button>
<label for="metric">Chỉ số</label><select id="metric"><option value="nd10">nDCG@10</option><option value="hit1">Hit@1</option></select></nav>
<section><h2 id="heading"></h2>
<p class="quiet">Mỗi ô lần lượt là ColQwen · ColPali · ColSmol. Hai số ở cột loại là số câu thuộc hợp hai nhóm và số câu Khác. Chọn phương án để xem chi tiết.</p>
<div class="scroll" id="compare"></div>
<p class="quiet">A dùng cùng ngưỡng cho toàn bộ câu hỏi. B chia theo quy mô hai phía. C chia đôi số câu bị loại. D và E tăng dần số câu bị loại ở H1 ∪ H2. Cả năm phương án dùng chung danh sách câu cho QT, QMVU và M0.</p>
</section>
<section><h2 id="selected"></h2><p id="sizes"></p><div id="summary" class="scroll"></div>
<p class="quiet">H1 ∩ H2 là phần giao. Mỗi câu thuộc phần giao được tính trong từng nhóm riêng và chỉ tính một lần trong H1 ∪ H2. A, B, C ở cột mức là tiêu chí của nb22, độc lập với tên phương án.</p>
</section>
<section><div class="flex"><h2>Điểm và số câu theo model</h2><select aria-label="Chọn nhóm" id="group"></select></div>
<div class="scroll" id="detail"></div><p class="quiet">Khoảng tin cậy 95% của Δ dùng bootstrap 2.000 lần theo cụm câu hỏi trên tập đã chọn. Các khoảng này mô tả tập đang xem, chưa tính đến việc chọn tập theo điểm.</p></section>
<section><h2>Cách tính và cách đọc</h2>
<p><b>Chọn câu.</b> Tính ΔnDCG@10 = QT − M0 cho từng lượt hỏi rồi lấy trung bình đều ba model. Trong mỗi phía, loại các lượt có Δ trung bình thấp nhất theo số lượng đã chọn. Khi trùng điểm, ưu tiên loại dòng xuất hiện trước trong questions22.pkl. Từng bản dịch tính riêng. Một câu có thể thua trung bình dù thắng trên một model.</p>
<p><b>V4-2000 cũ.</b> Trong H1 ∪ H2 chỉ xét 82 câu thua cả ba model rồi loại 16 câu nặng nhất. Trong Khác loại 2.000 câu có Δ trung bình thấp nhất. Năm phương án mới đều giữ nguyên 16 câu đã loại ở hai nhóm, đồng thời đưa một phần câu Khác trở lại.</p>
<p><b>Khoảng lựa chọn.</b> Trong 2.017 cách chia mới, khi loại từ __LOW__ đến __HIGH__ câu ở H1 ∪ H2 và phần còn lại ở Khác, QT có Δ của H1 và H2 đều cao hơn Khác, đồng thời Δ của Khác vẫn dương trên cả ba model ở cả hai chỉ số. Điều kiện này xét điểm trung bình chưa làm tròn.</p>
<p><b>Điểm.</b> Trung bình theo lượt hỏi trên thang 0–100. QT dùng seed 0. QMVU dùng trung bình điểm ba seed theo câu. Các nhóm được xác định từ 16 luật nb22. Điểm của mỗi câu được giữ nguyên. Các phương án đều được chọn sau khi xem kết quả QT.</p>
<p><b>Mức của nb22.</b> Xét đồng thời trên ba model. Mức A yêu cầu thắng nhiều hơn thua. Mức B yêu cầu thắng ít nhất 1,5 lần số thua và đạt A. Mức C yêu cầu đạt A và cận dưới khoảng tin cậy của Δ dương. Dấu gạch ngang nghĩa là chưa đạt A.</p></section>
<footer><p style="margin-top:18px"><a href="diem_chi_tiet.csv">Tải điểm chi tiết</a> &nbsp; · &nbsp; <a href="phan_bo_cau_hoi.csv">Tải danh sách câu theo phương án</a> &nbsp; (1 = loại, 0 = giữ)</p></footer>
</main><script>
const plans=__DATA__,groups=__GROUPS__,names=['ColQwen','ColPali','ColSmol'];
const el=id=>document.getElementById(id),num=x=>x.toLocaleString('vi-VN'),fixed=x=>x.toFixed(2).replace('.',',');
const delta=x=>'<span class="'+(x<0?'negative':'positive')+'">'+(x<0?'−':'+')+fixed(Math.abs(x))+'</span>';
const table=(head,rows)=>'<table><thead><tr>'+head.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+rows.map(([cls,...r])=>'<tr class="'+cls+'">'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
let method='QT',selected=3;
el('group').innerHTML=groups.map((s,i)=>'<option value="'+i+'">'+s+'</option>').join('');
function render(){
 const key=el('metric').value,metric=key==='nd10'?'nDCG@10':'Hit@1',p=plans[selected],v=p[method][key];
 const triple=r=>r.data.map(m=>delta(m[2])).join(' · ');
 el('heading').textContent='Δ'+metric+' của '+method+' so với M0';
 el('compare').innerHTML=table(['Phương án','Loại · Hợp / Khác','Cả tập','H1 · Số / bảng','H2 · Phi văn bản','Khác'],plans.map((z,i)=>[i===selected?'sel':'','<button aria-pressed="'+(i===selected)+'" onclick="choose('+i+')">'+z.tag+'</button>',z.cut.map(num).join(' / '),...[0,1,2,4].map(j=>triple(z[method][key][j]))]));
 el('selected').textContent=p.tag+' · '+p.title+' · '+method+' · Δ'+metric;
 el('sizes').textContent='Còn '+num(p.counts[0])+' câu. Tỷ lệ loại ở H1 ∪ H2 là '+fixed(100*p.cut[0]/6815)+'% và ở Khác là '+fixed(100*p.cut[1]/7699)+'%.';
 el('summary').innerHTML=table(['Nhóm','Còn lại','Đã loại',...names,'Mức nb22'],groups.map((g,i)=>[i===0?'all':'',g,num(p.counts[i]),num(plans[0].counts[i]-p.counts[i]),...v[i].data.map(m=>delta(m[2])),v[i].level]));
 el('detail').innerHTML=table(['Model · '+metric,'M0',method,'Δ','CI 95%','Thắng','Hòa','Thua'],v[+el('group').value].data.map(([a,b,d,c,w,t,l],i)=>['',names[i],fixed(a),fixed(b),delta(d),c.replaceAll('.',','),num(w),num(t),num(l)]));
 el('qt').setAttribute('aria-pressed',String(method==='QT'));el('qmvu').setAttribute('aria-pressed',String(method==='QMVU'));
}
function choose(i){selected=i;render()}
el('qt').onclick=()=>{method='QT';render()};el('qmvu').onclick=()=>{method='QMVU';render()};
el('metric').onchange=el('group').onchange=render;render();
</script></html>"""

if __name__ == "__main__":
    main()

