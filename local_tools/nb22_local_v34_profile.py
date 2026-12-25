"""Mô tả cho V3/V4-3000 (2026-12-12): (1) câu Khác đã bỏ so với câu giữ, theo từng đặc trưng; (2) xếp hạng luật 1–2 điều kiện
(≥ 300 câu, ≥ 20 cụm) trong V4-3000 theo ΔnDCG@10 nhỏ nhất trong 3 model. Chạy từ thư mục hypernetwork:
    python -X utf8 local_tools/nb22_local_v34_profile.py   → ket_qua_local/R34_removed_khac_profile_*.csv, R34_v4_rules_rank.csv
"""
import sys, os, json, numpy as np, pandas as pd
sys.path.insert(0,'local_tools'); sys.path.insert(0,'baselines')
import nb22_local as L, qmvu_subset as qs
from nb22_local_v34_rules import worst
pd.set_option("display.width",250); pd.set_option("display.max_colwidth",80)
D='du_lieu_nb22/qmvu_subset22'
PERQ=pd.read_pickle(D+'/per_query22.pkl'); Q=pd.read_pickle(D+'/questions22.pkl').reset_index(drop=True)
RJ=json.load(open(D+'/subsets/nd10_C_all/rules.json',encoding='utf-8'))
key=lambda c,q: list(zip(c.astype(str),q.astype(str))); Q['_k']=key(Q.corpus,Q.qid)
DN=[]
for m in L.MODELS:
    x=PERQ[PERQ.model==m].copy(); x['_k']=key(x.corpus,x.qid); x=x.set_index('_k').reindex(Q['_k'])
    DN.append(x.nd10_QT.values-x.nd10_M0.values)
DN=np.stack(DN); SEV=DN.mean(0); LOSE3=(DN<-1e-9).all(0)
RM={r['rule']:L.apply_conds(Q,r['conds']) for r in RJ['rules']}
H12=np.any([RM[r] for t in L.SUCCESS for r in L.THEMES[t]],axis=0); K=~H12
RK=worst(K,SEV,3000); RM12=worst(H12&LOSE3,SEV,16); V4=~RK&~RM12
CL=Q.cluster.astype(str).values
out=[]
print("=== Phần 1: câu Khác ĐÃ BỎ (3000) vs GIỮ (4699): tỉ lệ theo giá trị (chỉ giá trị có ≥150 câu Khác) ===")
for f in ['corpus','x_qtg','lang','fmt','x_pipe']:
    t=pd.crosstab(Q.loc[K,f].astype(str), RK[K]); t.columns=['giữ','bỏ']; t=t[t.sum(1)>=150]
    t['% bỏ']=100*t['bỏ']/t.sum(1); print(f"\n[{f}] (nền 39,0%)"); print(t.sort_values('% bỏ',ascending=False).round(1).to_string())
    t2=t.reset_index(); t2.insert(0,'đặc trưng',f); out.append(t2.rename(columns={f:'giá trị'}))
for f in ['ctype','qtype']:
    vals=sorted({v for xs in Q.loc[K,f] for v in xs}); rows=[]
    for v in vals:
        mk=K&Q[f].apply(lambda xs:v in xs).values
        if mk.sum()>=150: rows.append({'giá trị':v,'giữ':int((mk&~RK).sum()),'bỏ':int((mk&RK).sum())})
    t=pd.DataFrame(rows); t['% bỏ']=100*t['bỏ']/(t['giữ']+t['bỏ']); print(f"\n[{f}] (nền 39,0%)"); print(t.sort_values('% bỏ',ascending=False).round(1).to_string(index=False))
    t.insert(0,'đặc trưng',f); out.append(t)
print("\n[số] trung vị giữ vs bỏ")
rows=[]
for f in ['n_rel','n_boxes','box_area','md_len','x_qwords','x_ans_len','x_pno','x_docpages','x_md_digit','x_md_pipe','x_overlap']:
    a=Q.loc[K&~RK,f].astype(float); b=Q.loc[RK,f].astype(float)
    rows.append({'đặc trưng':f,'trung vị giữ':a.median(),'trung vị bỏ':b.median(),'TB giữ':a.mean(),'TB bỏ':b.mean()})
NUM=pd.DataFrame(rows); print(NUM.round(3).to_string(index=False))
pd.concat(out).round(2).to_csv('ket_qua_local/R34_removed_khac_profile_cat.csv',index=False); NUM.round(4).to_csv('ket_qua_local/R34_removed_khac_profile_num.csv',index=False)

print("\n=== Phần 2: trong V4-3000 (11498 câu), luật 1–2 điều kiện ≥300 câu, ≥20 cụm ===")
conds=qs.conditions(Q); idx=np.where(V4)[0]
sub=[(c,m[idx]) for c,m in conds if m[idx].any() and not m[idx].all()]
A=np.stack([m for _,m in sub]).astype(np.float32); n=A@A.T
S=[A@(A*d[idx]).T for d in DN]; W=[(A*(d[idx]>1e-9))@A.T for d in DN]; Lo=[(A*(d[idx]<-1e-9))@A.T for d in DN]
feats=np.array([c['feat'] for c,_ in sub]); rows=[]; seen=set()
H12v=H12[idx]; CLv=CL[idx]
for i in range(len(sub)):
    for j in range(i,len(sub)):
        if n[i,j]<300 or (i!=j and feats[i]==feats[j]): continue
        mk=sub[i][1]&sub[j][1] if i!=j else sub[i][1]; k=qs._key(mk)
        if k in seen or len(np.unique(CLv[mk]))<20: continue
        seen.add(k)
        d=[100*S[t][i,j]/n[i,j] for t in range(3)]
        rows.append({'luật':" & ".join(sorted({qs.qa.cond_text(sub[i][0]),qs.qa.cond_text(sub[j][0])})),'số câu':int(n[i,j]),
                     '% hàng 1+2':100*H12v[mk].mean(),'ΔnDCG':" · ".join(f"{v:+.2f}" for v in d),'Δ nhỏ nhất':min(d),
                     'thắng/thua':" · ".join(f"{int(W[t][i,j])}/{int(Lo[t][i,j])}" for t in range(3)),
                     'thua>thắng ở':sum(int(Lo[t][i,j]>W[t][i,j]) for t in range(3))})
R=pd.DataFrame(rows); print(len(R),"luật")
print("\n-- 15 luật có Δ nhỏ nhất (trong 3 model) CAO nhất --"); print(R.sort_values('Δ nhỏ nhất',ascending=False).head(15).round(1).to_string(index=False))
print("\n-- 15 luật Δ nhỏ nhất THẤP nhất (QT yếu nhất trong V4) --"); print(R.sort_values('Δ nhỏ nhất').head(15).round(1).to_string(index=False))
print("\nsố luật thua > thắng ở cả 3 model:",(R['thua>thắng ở']==3).sum(),"; ở ≥1 model:",(R['thua>thắng ở']>=1).sum())
R.round(3).to_csv('ket_qua_local/R34_v4_rules_rank.csv',index=False)
# theo corpus
print("\n-- V4-3000 theo corpus --")
rows=[]
for c in sorted(Q.corpus.unique()):
    mk=V4&(Q.corpus==c).values
    rows.append({'corpus':c,'số câu':int(mk.sum()),'còn lại / gốc':f"{mk.sum()}/{(Q.corpus==c).sum()}",'ΔnDCG':" · ".join(f"{100*DN[t][mk].mean():+.2f}" for t in range(3))})
print(pd.DataFrame(rows).to_string(index=False))
