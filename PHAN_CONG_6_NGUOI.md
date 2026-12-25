# Phân công 6 người · QuARI cho multi-vector (QMVU τ0,07 và QT τ0,07)

**Bài toán.** Cho một câu hỏi bằng chữ, tìm trang tài liệu (ảnh) chứa bằng chứng. Mốc so sánh là **M0**: MaxSim gốc của mô
hình nền, không có hypernetwork.

**Ý tưởng.** Paper QuARI cho một hypernetwork đọc câu hỏi rồi sinh phép chiếu T riêng cho câu đó, nhưng chỉ làm cho
single-vector. Nhóm đưa ý tưởng này sang multi-vector (ColPali, MaxSim) với 2 kiến trúc:
- **QMVU:** sinh T và sửa từng token câu hỏi.
- **QT:** chỉ sinh T.

**Phạm vi:** 3 mô hình nền đóng băng (ColQwen2.5, ColPali v1.3, ColSmol-256M) và 2 bộ dữ liệu (ViDoRe v3, MMDocIR).

| # | Người | Phần việc |
|---|---|---|
| 1 | **Thái** | Survey phương pháp + chuyển kiến trúc từ single sang multi-vector |
| 2 | **Quang** | Survey benchmark + tìm và chuẩn bị dữ liệu |
| 3 | **Dũng** | Tìm mô hình nền + encode |
| 4 | **Tú** | Train + eval trên ViDoRe v3 |
| 5 | **Mai** | Train + eval trên MMDocIR |
| 6 | **Hòa** | Metric + phân tích kết quả |

## Luồng bàn giao

```text
 Quang (dữ liệu) ──► Dũng (encode, M0) ──┬──► Tú  (train + eval ViDoRe v3) ──┐
                                          │                                   ├──► Hòa (metric + phân tích)
 Thái (kiến trúc) ────────────────────────┴──► Mai (train + eval MMDocIR) ────┘
```

Hòa định nghĩa metric và tiêu chí ngay từ đầu, để Tú và Mai chấm theo cùng một chuẩn.

---

## 1. Thái: survey + chuyển kiến trúc single → multi-vector

**Survey phương pháp**
- QuARI (arXiv 2505.21647):
  - hypernetwork Transformer 4 lớp đọc câu hỏi, sinh $T = UV^\top$ hạng 64, chuẩn hoá $Td$ rồi tính cosine;
  - train: τ = 0,07, batch 320, nhiễu vào câu hỏi, semi-positive.
  - Điểm cốt lõi cần nêu: nếu không chuẩn hoá $Td$ thì $q \cdot Td = (T^\top q)\cdot d$, tức T chỉ đang sửa câu hỏi.
- Retrieval multi-vector: ColBERT / ColPali, late interaction, MaxSim; các baseline TA (một T chung cho mọi câu) và Hypencoder
  để định vị đóng góp.

**Chuyển kiến trúc** (code [baselines/qmv_update.py](baselines/qmv_update.py), lớp `QMVU`)

| | QuARI (single-vector) | Nhóm (multi-vector) |
|---|---|---|
| Đầu vào hypernetwork | 1 vector câu hỏi | m token câu hỏi (m × 128) + 128 token U + 128 token V |
| Áp T | lên 1 vector ảnh | lên **mọi token** của trang, chuẩn hoá lại từng $T d_j$ |
| Điểm | $\cos(q, Td)$ | $\frac1m\sum_i \max_j \cos(q'_i, T d_j)$ |
| Câu hỏi | giữ nguyên | QMVU: $q'_i = \mathrm{normalize}(q_i+\Delta_i)$; QT: $q' = q$ |
| Hạng T, khởi tạo | 64, ngẫu nhiên | 128, U = V = PCA nên T = I và điểm ban đầu = M0 |

- Kích thước: d = 256, 8 head, FFN 1024, lặp L = 4. Tham số học: QMVU 3.689.600, QT 3.590.400.
- Bảng lệch so với QuARI phải luôn nêu:
  - multi-vector, hạng 128, khởi tạo T = I;
  - token U/V không khởi tạo 0, positional học được, q′ dạng residual;
  - σ = 0,1, batch 32, có hard negative, L = 4 là giả định, dữ liệu nhỏ hơn paper.
- Giải thích vì sao chọn τ = 0,07 thay vì 0,02 (NB16–NB18). Ở τ = 0,02, mạng đẩy q′ lệch xa q để nén mọi điểm. τ = 0,07 bỏ được
  đường vòng này ở cả 3 mô hình.

**Sản phẩm**
- Mục "Related work" và "Method" của báo cáo.
- Sơ đồ kiến trúc ([figures/qmvu_architecture.png](figures/qmvu_architecture.png), mô tả
  [MO_TA_qmvu_architecture.md](figures/MO_TA_qmvu_architecture.md)).
- `qmv_update.selftest()` chạy OK; giao lớp `QMVU` cho Tú và Mai.

## 2. Quang: survey benchmark + tìm dữ liệu

**Survey benchmark**
- ViDoRe v3 (arXiv 2601.08620): 8 corpus công khai, 6 ngôn ngữ, cách chấm MTEB v1, Bảng 1 / 9 / 10.
- MMDocIR (arXiv 2501.08828):
  - tài liệu dài, mỗi câu hỏi chỉ tìm trong trang của tài liệu mình;
  - paper có 2 bài: tìm trang và tìm layout. Nhóm chỉ làm tìm trang.

**Tìm và chuẩn bị dữ liệu**

| | ViDoRe v3 | MMDocIR |
|---|---|---|
| Test | 14.514 lượt hỏi (một câu hỏi ở một ngôn ngữ), 2.341 cụm câu hỏi | NB25: 313 tài liệu, 1.658 câu, 20.395 trang, 10 lĩnh vực |
| Train | NB12 (phần chọn dữ liệu): ColPali train + VDR tiếng Anh, 30k câu, 36k trang | NB27: 7 nguồn train MMDocIR trên HF, chọn 29.929 câu (28.407 train / 1.522 val), 36.000 trang |
| Chống trùng với test | Loại nhóm tài liệu trùng khớp chính xác (ảnh hoặc câu hỏi) với ViDoRe v3 | Chặn tài liệu gần trùng (thumbnail 32 × 32, cos ≥ 0,99) |
| Vân tay dữ liệu | `e7a69473…` | `190c3b8c…` |

- **Nêu rõ trong báo cáo:**
  - lệch giữa paper MMDocIR và dữ liệu trên HF: 73.843 câu so với 65.319 câu đếm được, CUAD không có trên HF;
  - ViDoRe chưa kiểm near-duplicate.
- **Code:** [mmdocir.py](baselines/mmdocir.py), [mmdocir_train.py](baselines/mmdocir_train.py), `qmv_update.build_manifest`.
- **Sản phẩm:**
  - mục "Datasets" của báo cáo (bảng số đếm);
  - thư mục dữ liệu đã chuẩn hoá giao cho Dũng: `mmdocir_beir/`, `mmdocir_train/`, manifest.

## 3. Dũng: tìm mô hình + encode

**Tìm mô hình nền** (NB10)
- 3 mô hình:
  - ColQwen2.5-v0.2 (LoRA trên base, tối đa 768 token ảnh, 10 token đệm ở câu hỏi);
  - ColPali v1.3;
  - ColSmol-256M.
- Cả 3 đều train truy hồi trên ColPali train set (tiếng Anh).
- Môi trường cố định: `colpali-engine==0.3.18`, `transformers==5.14.1`, `peft==0.20.0`, cài offline.
- Bẫy đã gặp, phải ghi lại:
  - tên key adapter của ColPali / ColQwen không khớp, nếu không ánh xạ thì mô hình âm thầm chạy bản base;
  - ColQwen chạy fp16 trên L4 cho NaN, nên dùng bf16.

**Encode**

| Notebook | Encode gì | Kết quả đã đo |
|---|---|---|
| NB11 | Test ViDoRe + top-100 của M0 | 2,28 giờ; M0 Bảng 1 nDCG@10: 55,2 / 43,9 / 27,7 |
| NB12 | Train ViDoRe | ColQwen 6,9 GB |
| NB26 | Test MMDocIR | M0 nDCG@10 micro: 78,90 / 74,39 / 76,07 |
| NB28 mục 5 | Train MMDocIR | 50,6 / 34,7 / 104,1 phút |

Thứ tự số liệu ở mọi bảng: ColQwen2.5 / ColPali / ColSmol.

- **So với paper ViDoRe v3:** ColPali tái lập được (+0,97). ColQwen và ColSmol cao hơn paper (+2,8 / +6,95), chưa rõ nguyên nhân.
  Điều này không ảnh hưởng kết luận, vì mọi phép so đều với M0 trong cùng pipeline.
- **Sản phẩm:**
  - vector trang / câu hỏi và top-100, giao cho Tú (ViDoRe) và Mai (MMDocIR);
  - mục "Backbones & encoding" của báo cáo.

## 4. Tú: train + eval ViDoRe v3

**Train** (NB13 → NB18; code `build_resources`, `TrainData`, `loss_fn`, `train_worker`)
- **Tài nguyên:** PCA, đào hard negative (trang anh em, negative VDR, M0 hạng 4–100), semi-positive (softmax trên 100 láng giềng).
- **Cấu hình:**
  - mỗi bước 32 câu hỏi, mỗi câu so với 41 trang (32 trang đúng + 7 hard negative + 2 semi-positive);
  - loss đối xứng (chiều câu hỏi → trang có mục tiêu mềm, chiều trang → câu hỏi là CE), τ = 0,07;
  - AdamW lr 1e-5 → 2e-7, 5000 bước; val mỗi 500 bước; `best.pt` = val cao nhất.
- **Lần chạy chính (NB18, seed 0):** `QMVU_tau07_s0`, `QT_tau07_s0`. Mốc lịch sử: QMVU τ0,02 (NB13, 3 seed).
- **Thời gian đo thật:** NB18 1,44 / 2,03 / 1,74 giờ.

**Eval** (NB18, NB19; tổng hợp lại bằng [local_tools/nb19_tau07_report.py](local_tools/nb19_tau07_report.py))
- Xếp lại top-100 của M0; Bảng 1 / 9 / 10; điểm từng lượt hỏi để giao cho Hòa.
- **Số hiện hành:** [results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md).
  - ΔnDCG@10 so với M0 trên tập B: QT +0,85 / +0,66 / +1,28; QMVU — / +0,35 / +0,65. ColQwen chưa có điểm từng lượt của QMVU.
  - Tập B (12.498 lượt) được chọn sau khi xem kết quả QT, phải ghi rõ.
  - QT − QMVU trên toàn bộ 14.514 lượt: +0,077 / +0,055 (ColPali / ColSmol), CI95 chứa 0.
- **Sản phẩm:** checkpoint, file điểm từng lượt, bảng kết quả ViDoRe; mục "Experiments – ViDoRe v3" của báo cáo.

## 5. Mai: train + eval MMDocIR

**Train** (cùng cấu hình với Tú, dữ liệu train MMDocIR của Quang, vector của Dũng)

| Notebook | Lần chạy | Trạng thái |
|---|---|---|
| NB28 | QT τ0,07, seed 0–3 (`MMD_QT_tau07_s0..s3`) | Đã chạy cả 3 mô hình (1,88 / 1,90 / 3,09 giờ) |
| NB30 | QMVU τ0,07, seed 0–3 (`MMD_QMVU_tau07_s0..s3`) | **Chưa chạy** |

- **Chạy NB30:** gắn output NB28 + NB26 cùng mô hình để dùng lại encode và tài nguyên. Trên RTX 6000 một card, 4 seed chạy song
  song (`RUNS_PER_GPU = 4`), báo hết bộ nhớ thì đặt 2. Ước lượng 1–2 giờ mỗi mô hình (chỉ là ước lượng).
- NB30 tự chấm lại QT-MMD trên cùng GPU để so công bằng.

**Eval** (cách chấm của paper MMDocIR: mỗi câu xếp hạng mọi trang trong tài liệu của nó)
- Recall@1/3/5 (macro theo 10 lĩnh vực, micro theo câu), nDCG@10, Hit@1, MRR.
- **Số đã có** (ΔnDCG@10 micro so với M0):
  - QT train MMDocIR, TB 4 seed: +0,27 / −0,20 / +0,27 ([KET_QUA_NB28_MMDOCIR.md](KET_QUA_NB28_MMDOCIR.md));
  - QMVU train ViDoRe chấm trên MMDocIR (NB29, chỉ để tham khảo): +0,00 / −0,25 / +0,14, CI95 chứa 0 ở cả 3.
- **Sản phẩm:**
  - bảng QMVU-MMD so với QT-MMD (TB 4 seed và từng seed), file điểm từng câu giao cho Hòa;
  - mục "Experiments – MMDocIR" của báo cáo;
  - làm lại slide MMDocIR khi có NB30.

## 6. Hòa: metric + phân tích kết quả

**Metric** (viết thành một mục riêng, giải thích được cho người mới)
- **Thước đo:**
  - nDCG@10 (gain tuyến tính, IDCG tính trên toàn bộ qrels);
  - Hit@1, Recall@k, MRR;
  - macro / micro.
- **CI95 bootstrap theo cụm:**
  - ViDoRe: theo cụm câu hỏi (một câu + các bản dịch);
  - MMDocIR: theo tài liệu, 2.000 lần.
  - Không bootstrap theo từng câu, vì CI sẽ hẹp hơn 1,5–1,8 lần.
- **Tiêu chí đặt trước:**
  - ĐẠT: Δ ≥ +0,5 và cận dưới CI > 0;
  - HẠI: cận trên CI < 0;
  - còn lại là KHÔNG ĐẠT.
  - Kết luận chung cần ≥ 2/3 mô hình.
- Mô tả: [figures/MO_TA_qmvu_train_eval.md](figures/MO_TA_qmvu_train_eval.md).

**Phân tích kết quả**
- **ViDoRe:**
  - theo bộ con ([vidore_per_corpus.py](local_tools/vidore_per_corpus.py)), theo ngôn ngữ;
  - theo nhóm câu: con số / bảng, không phải chữ, khác (NB22, NB23, `local_tools/nb22_local*.py`);
  - tập B ([SO_LIEU_V4_2000.md](SO_LIEU_V4_2000.md), [SO_LIEU_V4_2000_THEM.md](SO_LIEU_V4_2000_THEM.md)).
- **MMDocIR:**
  - theo loại bằng chứng (Bảng 451, Biểu đồ / hình 492, Chữ 544, meta 153 câu) và lĩnh vực;
  - trang sai lặp ([MMDOCIR_NB28_H2_TRANG_SAI_LAP.md](MMDOCIR_NB28_H2_TRANG_SAI_LAP.md)).
- **Bẫy thống kê phải tránh:**
  - nhóm chọn theo dấu thắng / thua thì tổng thay đổi tự cùng dấu;
  - luật tìm trên một nửa dữ liệu phải kiểm chứng ở nửa kia;
  - bảng có nhiều phép so chỉ để mô tả.

**Sản phẩm:** mục "Metrics" và "Analysis" của báo cáo, bảng gộp QMVU / QT × 2 bộ dữ liệu × 3 mô hình.

---

## Quy tắc chung

1. Mỗi lần bàn giao ghi đủ: notebook + version Kaggle, vân tay dữ liệu, mô hình nền, seed, checkpoint (`best` / `last`).
2. Người nhận kiểm tra đầu vào trước khi làm: số đếm khớp, M0 chấm lại khớp số cũ.
3. Chỉ báo số của mô hình đã train, không để checkpoint khởi tạo (= M0) thay cho kết quả.
4. Không trộn ViDoRe và MMDocIR (dữ liệu, checkpoint, cách chấm). Nếu chấm chéo thì ghi rõ "train trên bộ nào".
5. Ghi rõ mọi lựa chọn làm sau khi xem kết quả: tập B, seed đưa lên slide.
