# Historical NB15 outputs only. For the current comparison run nb19_tau07_report.py.
"""Phân tích QMVU trên ViDoRe v3 từ dữ liệu đã lưu. Chạy bằng python -X utf8 từ thư mục gốc dự án."""
from pathlib import Path
import json, re
import numpy as np
import pandas as pd

base = Path('results_nb15/qmvu_analysis')
md = pd.read_pickle(base / 'per_query.pkl')
qt = pd.read_pickle('du_lieu_nb22/qmvu_subset22/per_query22.pkl')
selection = pd.read_csv('ket_qua_local/vidore_v4_balance/phan_bo_cau_hoi.csv', dtype={'qid':str})
key = ['corpus','qid']
models = {'colqwen2.5': 'ColQwen2.5', 'colpali':'ColPali', 'colsmol':'ColSmol'}
results = {}
def scores(s, gains, ideal):
    idx = np.argsort(-s,axis=1,kind='stable')[:,:10]
    g = np.take_along_axis(gains,idx,axis=1)
    return (g / np.log2(np.arange(2,12))).sum(axis=1) / np.where(ideal>0,ideal,1)

def ci(d, cluster):
    _, code = np.unique(cluster,return_inverse=True)
    n = np.bincount(code)
    sums = np.bincount(code,weights=d)
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(20):
        j = rng.integers(len(n),size=(100,len(n)))
        draws.extend(sums[j].sum(1)/n[j].sum(1))
    return np.quantile(draws,[.025,.975])

def evaluate_model(model):
    d=md[md.model==model].copy()
    d=d.merge(qt[qt.model==model][key+['nd10_M0','nd10_QT']],on=key,validate='1:1')
    d=d.merge(selection[key+['loại B']],on=key,validate='1:1')
    assert len(d)==14514 and sum(d['loại B']==0)==12498
    assert np.allclose(d.nd_M0,d.nd10_M0,atol=1e-7,rtol=0)
    frames=[]
    for corpus,part in d.groupby('corpus'):
        df=part.sort_values('row').copy()
        assert np.array_equal(df.row,np.arange(len(df)))
        ep=base/'inputs'/model/'eval_inputs'
        gains=np.load(ep/f'{corpus}_gains.npy')
        ideal=np.load(ep/f'{corpus}_idcg.npy')
        with np.load(base/'scores'/model/f'{corpus}.npz') as archive:
            x=archive['M0__S'].astype(float)
            assert x.shape==(len(df),100) and np.isfinite(x).all()
            assert np.allclose(scores(x,gains,ideal),df.nd_M0,atol=1e-7,rtol=0)
            xc=x-x.mean(1,keepdims=True)
            for seed in range(3):
                y=archive[f'QMVU_s{seed}__S'].astype(float)
                assert np.isfinite(y).all()
                assert np.allclose(scores(y,gains,ideal),df[f'nd_QMVU_s{seed}'],atol=1e-7,rtol=0)
                yc=y-y.mean(1,keepdims=True)
                c=(xc*yc).sum(1)/(xc*xc).sum(1)
                residual=yc-c[:,None]*xc
                df[f'c{seed}']=c
                df[f'restore{seed}']=scores(xc+residual,gains,ideal)
                df[f'blend{seed}']=scores(.5*x+.5*y,gains,ideal)
                df[f'flip{seed}']=(x.argmax(1)!=y.argmax(1))
                df[f'flip_restore{seed}']=(x.argmax(1)!=(xc+residual).argmax(1))
        frames.append(df)
    d=pd.concat(frames,ignore_index=True)
    for prefix in ['restore','blend','flip','flip_restore']:
        d[prefix]=d[[prefix+str(s) for s in range(3)]].mean(1)
    d['U']=100*(d.nd_Q-d.nd_M0)
    d['T']=100*(d.nd10_QT-d.nd_M0)
    d['rest']=100*(d.restore-d.nd_M0)
    d['half']=100*(d.blend-d.nd_M0)
    d['U0']=100*(d.nd_QMVU_s0-d.nd_M0)
    assert np.allclose(d.U,100*d.d_nd)
    return d
for model,label in models.items():
    results[label]=evaluate_model(model)

def output(notebook,i):
    return ''.join(''.join(o.get('text',o.get('data',{}).get('text/plain',[]))) for o in notebook['cells'][i].get('outputs',[]))
def nb18(path):
    nb=json.loads(Path(path).read_text('utf-8'))
    txt=output(nb,22)
    rows={}
    for line in txt.split('=== Bảng 9')[0].splitlines():
        match=re.match(r'^(\d+)\s+(.+?)\s+([+-]?\d+\.\d+)\s+\[([+-]?\d+\.\d+); ([+-]?\d+\.\d+)\]\s+(\d)/8',line)
        if match:
            i,desc,u,lo,hi,n=match.groups()
            rows[int(i)]=(float(u),float(lo),float(hi),desc)
    assert len(rows)==13 and 'QMVU' in rows[7][3] and 'QMVU' in rows[12][3]
    diag=output(nb,24)
    ck='last' if '425480' in str(path) else 'best'
    diagrow=next(l for l in diag.splitlines() if 'QMVU_tau07_s0' in l and ck in l).split()
    oldrow=next(l for l in diag.splitlines() if 'QMVU_s0' in l).split()
    return rows, (float(oldrow[-6]),float(diagrow[3]),float(oldrow[-4]),float(diagrow[5]))

def interval(v):
    return f'{v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]'
def boot(v,cluster):
    return interval([np.mean(v),*ci(v,cluster)])

nb16=json.loads(Path('result_notebook-16-qmv-update.ipynb').read_text('utf8'))
ablation=[]
for ln in output(nb16,27).split('biến thể  Δ so với M0')[0].splitlines():
    vals=re.findall(r'[-+]?\d+\.\d+',ln)
    if len(vals)>=4: ablation.append(float(vals[-4]))
assert len(ablation)==15
report=[]
def par(line):
    report.append(line+'\n')
def row(*cols):
    report.append('| '+' | '.join(map(str,cols))+' |')
def head(*cols):
    report.append('')
    row(*cols)
    row(*(['---']*len(cols)))
paths=['425480','colpali','colsmol']
nbdata={l:nb18(f'result-notebook-18-qmv-update-{fn}.ipynb') for l,fn in zip(results,paths)}
par('# Vì sao QMVU giảm điểm trên ViDoRe v3?')
par('**Kết luận.** Nhiệt độ lúc train giải thích phần lớn chênh lệch quan sát được giữa hai cấu hình của dự án theo phép so ở seed 0. Với cùng τ = 0,07, lợi ích khi bỏ cập nhật query khá nhỏ. Ở τ = 0,02, bỏ cập nhật query rồi train lại còn làm kết quả giảm sâu hơn. Không đủ cơ sở kết luận cập nhật query luôn gây hại.')
par('Các bảng đo Δ nDCG@10 so với MaxSim (M0) trên cùng top 100, thang 0–100. ColQwen2.5 dùng checkpoint cuối. ColPali và ColSmol dùng checkpoint tốt nhất theo validation. Mọi so sánh ở đây dành cho QMVU và QT của dự án. QuARI gốc không được chạy trực tiếp. Không có dữ liệu MMDocIR trong phân tích.')
par('## 1. Đối chiếu bốn cấu hình đã chạy')
par('NB18, ô kết quả 22, Bảng 1. Dùng seed 0 cho cả bốn cấu hình, trên đủ 14.514 truy vấn, trung bình đều 8 corpus. QMVU τ = 0,02 là lần train cũ được ghép theo truy vấn. QT giữ nguyên query, QMVU cập nhật query. Mỗi cặp mô hình được train riêng.')
head('Backbone','QMVU 0,02','QT 0,02','QMVU 0,07','QT 0,07')
for l,d in results.items():
    rows,diag=nbdata[l]
    assert abs(d.groupby('corpus').U0.mean().mean()-rows[4][0])<.006
    assert abs(d.groupby('corpus')['T'].mean().mean()-rows[2][0])<.006
    row(l,*(f'{rows[i][0]:+.2f}' for i in (4,1,0,2)))
head('Backbone','Tăng τ trong QMVU','Tăng τ trong QT','Bỏ cập nhật query ở τ 0,07','Bỏ cập nhật query ở τ 0,02 (xấp xỉ)')
for l,(rows,_) in nbdata.items():
    u,lo,hi,_=rows[12]
    row(l,interval(rows[7]),interval(rows[10]),interval((-u,-hi,-lo)),f'{rows[1][0]-rows[4][0]:+.2f}')
par('\nKhoảng trong ngoặc là CI 95% của chênh lệch ghép cặp theo cụm truy vấn từ NB18. Đảo dấu và đổi thứ tự hai cận khi chuyển từ QMVU − QT sang QT − QMVU. Cột cuối trừ các số đã làm tròn. Khoảng tin cậy này không tính biến động qua seed. Với τ = 0,07, chỉ ColQwen2.5 có khoảng của QT − QMVU nằm hoàn toàn trên 0. Lợi ích của thay đổi kiến trúc phụ thuộc nhiệt độ. Không quy một tỷ lệ phần trăm cố định cho mỗi nguyên nhân.')
par('## 2. Thay đổi query và tác động lên biểu diễn')
par('Ở τ nhỏ, cùng một chênh lệch điểm tạo ra chênh lệch logit lớn hơn. Với khoảng cách điểm 0,04, tỉ số xác suất softmax của hai ứng viên là exp(0,04/τ), khoảng 7,39 khi τ = 0,02 và 1,77 khi τ = 0,07. Nhiệt độ đi vào loss khi train. Chia toàn bộ điểm inference cho cùng một số dương sẽ giữ nguyên thứ hạng.')
par('Với từng câu và 100 trang, khớp y = a + c x + ε bằng bình phương tối thiểu. x là điểm MaxSim, y là điểm QMVU. c là hệ số của thành phần tuyến tính theo M0. qshift là trung bình 1 − cosine giữa token trước và sau cập nhật. Giá trị c bên dưới là trung vị theo câu ở seed 0. qshift cũ đối chiếu trực tiếp NB16 ô 29, số mới theo NB18 ô 24.')
head('Backbone','c tại 0,02','c tại 0,07','qshift tại 0,02','qshift tại 0,07')
for i,(l,d) in enumerate(results.items()):
    diag=nbdata[l][1]
    assert abs(d.c0.median()-diag[0])<.00051,(diag,d.c0.median())
    assert float([line for line in output(nb16,29).splitlines() if 'QMVU_s0' in line][i].split()[-1])==diag[2]
    row(l,*(f'{x:.3f}' for x in diag))
par('\nKhi c dương, phần a + c x giữ nguyên thứ tự của M0. Hai trang có thể đảo hạng nếu phần dư chênh đủ lớn để vượt c lần khoảng cách gốc. Hệ số c nhỏ làm ngưỡng đảo hạng thấp hơn khi giữ nguyên phần dư. Dữ liệu phù hợp với khả năng mô hình đã thay đổi thang điểm để thích nghi với loss. Chưa xác định được yếu tố trung gian gây ra toàn bộ mức giảm.')
par('## 3. Tắt từng nhánh sau khi train')
par('NB16, ô 27. QMVU τ = 0,02, trung bình chỉ số ba seed, mỗi truy vấn có cùng trọng số, toàn bộ 14.514 truy vấn. Dùng trọng số đã học chung rồi tắt riêng một nhánh ở inference.')
head('Backbone','Cả hai nhánh','Chỉ sửa query, T = I','Giữ T, dùng query gốc','Query đã sửa và T trung bình')
for i,(l,d) in enumerate(results.items()):
    vals=ablation[5*i:5*i+4]
    assert abs(vals[0]-d.U.mean())<.006
    row(l,*(f'{x:+.2f}' for x in vals))
par('\nHai nhánh đã học cùng nhau. Giữ query đã sửa nhưng bỏ T gây sụt mạnh ở ColQwen2.5 và ColPali. Giữ T và đưa query về ban đầu đưa điểm gần M0. Điều này gợi ý hai nhánh phụ thuộc nhau, nhưng tắt một nhánh có thể tạo đầu vào khác hẳn lúc train. Không được gọi cột “Giữ T” là QT được train từ đầu. Đây là lý do bảng 1 và bảng 3 có thể cho hướng kết quả khác nhau.')
par('## 4. Phép thử mới trên điểm từng trang')
par('Từ 100 ứng viên mỗi truy vấn, thay y bằng x + ε, tức giữ phần dư và đưa hệ số của M0 về 1. Vì a là hằng số trong một câu, cách này tương đương cộng (1 − c) x vào điểm QMVU khi xếp hạng. Đây là phép trộn điểm với M0 để chẩn đoán. Làm thêm đối chứng trộn 50% M0 và 50% QMVU. Tính riêng từng seed rồi lấy trung bình chỉ số, trên toàn bộ 14.514 truy vấn. Đã kiểm tra thứ hạng tính ra cho M0 và ba seed khớp nDCG gốc ở từng câu.')
head('Backbone','QMVU 0,02','Đưa c về 1','Thay đổi so với QMVU [CI 95%]','Trộn 50/50','Đổi trang đầu so M0, gốc → đưa c về 1')
for l,d in results.items():
    row(l,f'{d.U.mean():+.2f}',f'{d.rest.mean():+.2f}',boot(d.rest-d.U,d.cluster),f'{d.half.mean():+.2f}',f'{d.flip.mean():.1%} → {d.flip_restore.mean():.1%}')
par('\nTrộn 50/50 cũng phục hồi phần lớn điểm, nên không thể dùng phép thử này để khẳng định riêng hiện tượng nén điểm là nguyên nhân. Kết quả cho thấy giảm mức can thiệp lên thứ hạng M0 có ích. Bootstrap 2.000 lần theo cluster, seed 0. Tỷ lệ đổi trang đầu kể cả trường hợp cả hai trang đều đúng hoặc cùng sai.')
par('## 5. Kiểm tra cùng một câu qua sáu ngôn ngữ')
par('Ghép theo 2.419 nhóm câu gốc, mỗi nhóm gồm đủ sáu bản ngôn ngữ. So Δ của năm bản ngoài tiếng Anh lấy trung bình với Δ của bản tiếng Anh trong cùng nhóm. Bootstrap 2.000 lần theo cụm, kể cả khi nhiều nhóm chia sẻ trang đúng. Các số bên dưới đều tính từ toàn bộ 14.514 truy vấn.')
head('Backbone','QMVU 0,02 tiếng Anh','QMVU 0,02 ngoài tiếng Anh','Ngoài Anh trừ Anh [CI 95%]','QT 0,07 ngoài Anh trừ Anh [CI 95%]')
for l,d in results.items():
    en=d[d.lang=='english'].set_index('qgroup')
    others=d[d.lang!='english'].groupby('qgroup')[['U','T']].mean().reindex(en.index)
    assert en.index.is_unique and len(en)==2419 and (d.groupby('qgroup').lang.nunique()==6).all()
    assert (d.groupby('qgroup').cluster.nunique()==1).all()
    row(l,f'{en.U.mean():+.2f}',f'{others.U.mean():+.2f}',*[boot(others[k]-en[k],en.cluster) for k in ['U','T']])
par('\nMẫu này phù hợp với khả năng QMVU train trên dữ liệu tiếng Anh chuyển sang ngôn ngữ khác kém hơn. Cần kiểm soát chất lượng bản dịch, tokenization, ngôn ngữ tài liệu và nhiệt độ trước khi kết luận về nguyên nhân.')
par('## 6. Đối chiếu với bảng chính của báo cáo')
par('Dùng cùng cách trung bình theo từng câu ở cả hai tập. QMVU 0,02 lấy trung bình ba seed. QT 0,07 dùng seed 0. Danh sách 12.498 câu lấy đúng cột “loại B” đã có trong dự án. Không chọn hay loại thêm câu.')
head('Backbone','QMVU 14.514','QT 14.514','QMVU 12.498','QT 12.498','QMVU 2.016 câu còn lại','QT 2.016 câu còn lại')
for l,d in results.items():
    row(l,*(f'{sub[k].mean():+.2f}' for sub in [d,d[d['loại B']==0],d[d['loại B']==1]] for k in ['U','T']))
par('\nTập 12.498 được chọn theo điểm QT. QT tăng trên tập này nhưng có Δ âm trên cả ba backbone khi tính đủ 14.514 câu. Bảng 1 dùng trung bình đều theo corpus nên không thay số trực tiếp vào bảng 6. Nếu bổ sung ablation vào báo cáo, ghi rõ tập, đơn vị lấy trung bình, seed và checkpoint. Các file cục bộ có đầy đủ điểm từng câu cho QMVU 0,02 và QT 0,07. Hai cấu hình còn lại ở đây dùng kết quả tổng hợp từ NB18.')
par('## Đoạn thảo luận gợi ý cho báo cáo')
par('On the full set of 14,514 queries, we compared four configurations using seed 0 and equal weights across eight corpora. Raising the training temperature from 0.02 to 0.07 improved QMVU by 2.96, 1.11 and 1.09 nDCG@10 points on ColQwen2.5, ColPali and ColSmol, respectively. Removing the query update at 0.07 yielded smaller gains of 0.33, 0.10 and 0.04 points. At 0.02, removing the update reduced performance on all three backbones. These observations suggest that the effect of the query update depends on the training temperature. Both architectures remained below MaxSim on average on the full set. The positive QT gains in the main table apply to the subset selected using QT scores.')
par('Tái tạo bằng cách chạy python -X utf8 local_tools/chan_doan_qmvu.py từ thư mục gốc. Dữ liệu dùng results_nb15/qmvu_analysis, du_lieu_nb22/qmvu_subset22/per_query22.pkl, ket_qua_local/vidore_v4_balance/phan_bo_cau_hoi.csv và output NB16, NB18. Mã chỉ ghi tệp Markdown chẩn đoán này.')
Path('ket_qua_local/luu_tru_tau02').mkdir(parents=True, exist_ok=True)
Path('ket_qua_local/luu_tru_tau02/CHAN_DOAN_QMVU_NHIET_DO_VA_QUERY.md').write_text('\n'.join(report)+'\n',encoding='utf-8')

