# Kiến trúc model, train, test và loss trên ViDoRe v3 và MMDocIR

Viết ngày 17/12/2026, dựa trên code hiện tại trong `baselines/` và các notebook kết quả. Hai kiến trúc chính là **QMVU τ0,07** và **QT τ0,07**.

---

## 1. Cấu trúc model

Code: lớp `QMVU` ở [baselines/qmv_update.py:574-632](baselines/qmv_update.py#L574-L632). QMVU và QT dùng chung lớp này. QT chỉ khác ở `q_mode="fixed"`.

```
Câu hỏi Q: m token × 128 (từ backbone đóng băng, độ dài 1)
   │  (chỉ khi train) + nhiễu σ·u·ε, với σ = 0,1, u ~ U(0,1) theo câu, ε ~ N(0, I). Nhiễu chỉ vào đầu vào hypernetwork
   ▼
MLP 128→256→256 + LayerNorm + positional embedding học được + type embedding (chữ / token đệm)
   │
[ m token câu hỏi | 128 token U | 128 token V ]   (token U/V = type embedding + embedding chỉ số cột)
   │
Lặp L = 4 vòng: Transformer encoder 4 lớp (d = 256, 8 head, FFN 1024, pre-LN, GELU, dropout 0,1)
   - mỗi vòng cộng thêm embedding của vòng t vào token câu hỏi
   - token U/V được thay bằng output của vòng trước (tinh chỉnh dần)
   │
   ├─ dec_u (MLP) → U = Δ_U + P  (128 × 128)
   ├─ dec_v (MLP) → V = Δ_V + P  (128 × 128)      T_q = U Vᵀ  (một T cho cả câu hỏi)
   └─ dec_q (MLP) → q′ᵢ = normalize(qᵢ + Δᵢ)       (chỉ QMVU; QT: q′ᵢ = qᵢ, dec_q bị đóng băng)
```

**Điểm của một trang:**

s = (1/m) Σᵢ maxⱼ cos(q′ᵢ, T_q dⱼ)

Hàm `sim_matrix` ([qmv_update.py:635](baselines/qmv_update.py#L635)) tính trong không gian r chiều cho nhanh:
- z = Vᵀd;
- tử số = (Uᵀq′)·z;
- ‖Td‖² = zᵀ(UᵀU)z.

**Khởi tạo:**
- P là cơ sở PCA đủ 128 chiều của vector trang (`pca_basis`), nên PPᵀ = I.
- Lớp cuối của 3 decoder được đặt bằng 0. Vì vậy lúc bắt đầu U = V = P, T = I và q′ = q.
- Kết quả: điểm ban đầu **đúng bằng MaxSim (M0)**.

**So sánh các biến thể:**

| | QMVU τ0,07 | QT τ0,07 |
|---|---|---|
| Sinh T_q theo câu hỏi | Có | Có |
| Sửa token câu hỏi (q′) | Có | Không (q′ = q) |
| Số tham số học | Cùng mạng | 3.590.400 (log nb28); `dec_q` có trong mạng nhưng không học |

TA (một T dùng chung cho mọi câu) chỉ còn được dùng làm M0 khi chấm MMDocIR, dưới dạng `identity_net`.

**Các điểm lệch so với paper QuARI:**
- Dùng multi-vector + MaxSim thay vì single-vector.
- Hạng r = 128 thay vì 64; khởi tạo T = I.
- Token U/V ban đầu không bằng 0.
- σ = 0,1 thay vì 1; batch 32 thay vì 320.
- Thêm hard negative; số vòng L = 4 là giả định của dự án (paper không ghi).
- QT là biến thể riêng của dự án; QuARI có sinh q′.

---

## 2. Loss (dùng chung cho cả hai bộ dữ liệu)

Code: `loss_fn` ở [qmv_update.py:939](baselines/qmv_update.py#L939).

Mỗi batch có B = 32 câu. Mỗi câu được chấm với **41 cột trang**:

| Số cột | Loại trang |
|---|---|
| 32 | Trang đúng của 32 câu trong batch (in-batch) |
| 7 | Hard negative |
| 2 | Semi-positive |

Cột trùng trang được che bằng −1e4. Gọi S[b, c] là điểm của câu b với trang c, và logits = S / τ với **τ = 0,07**.

- **Vế hàng (câu hỏi → trang), mục tiêu mềm:**
  L_row = −Σ_c α[b,c] · log softmax(logits[b])_c
  - α = 1 ở trang đúng của chính câu đó.
  - α = w ở 2 trang semi-positive, với w lấy từ softmax(cos / 0,05) trên 100 láng giềng. Trọng số này không chuẩn hoá lại.
- **Vế cột (trang đúng → câu hỏi):** cross-entropy trên khối 32 × 32. Với mỗi trang đúng, mạng phải chọn ra đúng câu hỏi của nó. Các câu có cùng trang đúng bị che.
- **Loss = ½ (L_row + L_col).**

Lưu ý: vế cột so điểm giữa các T_q **khác nhau** (mỗi câu có kính riêng). Lúc test không bao giờ có phép so này. Đây là một rủi ro đã được nêu từ trước nhưng chưa kiểm chứng.

**Hard negative** (`build_resources`, [qmv_update.py:774](baselines/qmv_update.py#L774)), theo thứ tự ưu tiên:
1. ≤ 3 trang anh em khó nhất (cùng tài liệu, xếp theo điểm M0).
2. Negative có sẵn trong dữ liệu.
3. Các trang M0 xếp hạng 4..100. Bỏ top 3 để tránh gặp trang thực ra đúng nhưng thiếu nhãn.

**Semi-positive:** 2 trang gần trang đúng nhất, tính theo vector trung bình của trang, không lấy trang cùng tài liệu.

**Tối ưu:**

| Mục | Giá trị |
|---|---|
| Optimizer | AdamW, betas (0,9; 0,98), weight decay 0,01, clip grad 1,0 |
| Learning rate | 1e-5; warmup tuyến tính 5% (250 bước), sau đó cosine xuống 2e-7 |
| Số bước, độ chính xác | 5.000 bước; autocast bf16 (phần tính điểm giữ fp32) |
| Validation | Đo mỗi 500 bước (499, 999, …) |
| Chọn checkpoint | `best.pt` = checkpoint đã train có val nDCG@10 cao nhất; không bao giờ chọn bước khởi tạo |

---

## 3. ViDoRe v3

### 3.1 Train (nb12 → nb13 → nb18)

| Mục | Chi tiết |
|---|---|
| Dữ liệu | ColPali train set (≤ 15k câu) + VDR **tiếng Anh** (≤ 15k câu), ≤ 36k trang. Đây là dữ liệu train ngoài ViDoRe, không lấy từ bộ test |
| Chống rò rỉ | Loại cả nhóm tài liệu nếu ảnh hoặc câu hỏi trùng khớp chính xác với ViDoRe v3 (6 ngôn ngữ). Chưa kiểm gần trùng |
| Validation | 5%, chia theo nhóm tài liệu; mỗi lần đo dùng 1.024 câu. Ứng viên = top-100 M0 trên toàn bộ trang train/val; chỉ có 1 trang đúng |
| Batch | 16 câu ColPali + 16 câu VDR |
| Các lần chạy | `QMVU_tau07_s0` và `QT_tau07_s0` (nb18), seed 0. Encode dùng lại từ nb12, tài nguyên dùng lại từ nb13 |
| Bước được chọn (QMVU / QT) | ColQwen2.5 2.999 / 4.999 · ColPali 499 / 499 · ColSmol 499 / 1.499 |

### 3.2 Test (nb18 / nb19, `eval_checkpoint`)

- 8 corpus công khai, 19.252 trang, câu hỏi ở 6 ngôn ngữ.
- **Rerank:** lấy top-100 của M0 theo cách chấm MTEB (từ nb11), cho QMVU / QT chấm lại đúng 100 trang đó. Trang nằm ngoài top-100 thì không cứu được.
- **Thước đo:**
  - nDCG@10, gain tuyến tính theo mức liên quan. IDCG tính trên **toàn bộ qrels**, kể cả trang ngoài top-100.
  - Hit@1.
- **Tập báo cáo:** tập B, 12.498 câu, lấy trung bình theo câu. Bảng 1 theo paper (trung bình đều 6 ngôn ngữ × 8 corpus) chỉ dùng khi so với paper ViDoRe.
- **CI:** bootstrap theo cụm câu hỏi (6 bản dịch + các câu có cùng tập trang đúng), 2.000 lần.
- **Nhóm câu:**

  | Nhóm | Số câu |
  |---|---|
  | Luật 1 (số / bảng) | 4.327 |
  | Luật 2 (bằng chứng phi văn bản) | 2.775 |
  | Thuộc cả hai luật | 1.234 |
  | Khác | 6.630 |

---

## 4. MMDocIR (chỉ xét MMDocIR)

### 4.1 Train (nb27 → nb28): chỉ QT τ0,07

| Mục | Chi tiết |
|---|---|
| Nguồn | 7 tập train MMDocIR trên Hugging Face (ArxivQA, DUDE, MP-DocVQA, SciQAG, SlideVQA, TAT-DQA, Wiki-ss), chia đều để lấy 30k câu |
| Lọc | Bỏ câu trùng chữ với câu test, câu cùng chữ nhưng khác trang đúng, câu lặp. **Chặn cả tài liệu** nếu có trang gần trùng test (thumbnail xám 32 × 32, cos ≥ 0,99): 46 tài liệu bị chặn, còn **29.929 câu**. Ảnh thu về cạnh dài 1.024 px |
| Chia | 36.000 trang; 28.407 câu train / 1.522 câu val (mỗi lần đo dùng 1.024) |
| Nhãn mỗi câu | 1 trang đúng + 1 negative có sẵn; hard negative đào thêm như mục 2 |
| Cài đặt trong code | `ct_max_queries=0, vdr_max_queries=30000` ([build_mmdocir_notebooks.py:623](build_mmdocir_notebooks.py#L623)). Dữ liệu MMDocIR đi qua nhánh mang tên kỹ thuật "vdr", nên cả 32 câu của batch đều từ MMDocIR, và log in `val_ct = NaN` |
| Loss, siêu tham số | Giống hệt mục 2 (τ 0,07, 5.000 bước) |
| Seed | 4 seed `MMD_QT_tau07_s0..s3`, mỗi GPU một seed |
| Validation | **Tìm chéo tài liệu**: top-100 M0 trên toàn bộ 36k trang train. Ở 90,6% câu val, trang đúng nằm trong top-100 |

- Cách tìm ở val (chéo tài liệu) khác cách tìm ở test (trong một tài liệu). Vì vậy val chỉ là tín hiệu gần đúng để chọn checkpoint.
- **QMVU τ0,07 không được train trên MMDocIR.** Trên MMDocIR, mốc QMVU duy nhất là QMVU τ0,02 cũ (từ nb13, chấm trong nb26).

### 4.2 Test (nb26 / nb28)

- 313 tài liệu, 1.658 câu, 20.395 trang.
- **Mỗi câu chỉ xếp hạng mọi trang trong tài liệu của nó**, theo đúng code `search.py` của paper. Không có bước top-100.
- M0 = kính T = I chạy qua cùng đường chấm. nb26 kiểm thêm: ≥ 98% câu phải có cùng trang hạng 1 với MaxSim tính trực tiếp.
- **Thước đo** (`query_metrics`, [mmdocir.py:312](baselines/mmdocir.py#L312)):
  - Recall@1/3/5 = |top-k ∩ đúng| / |đúng|, khớp `metric_eval.py`.
  - Hit@1, nDCG@10 nhãn nhị phân, MRR.
  - Hai trang hoà điểm thì trang đứng trước thắng.
- **Gộp:**
  - micro = trung bình mọi câu; macro = trung bình đều 10 lĩnh vực.
  - CI bootstrap theo **tài liệu**, 2.000 lần.
  - TB4 = trung bình điểm từng câu của 4 seed (tiêu chí đặt trước). Slide 10 dùng seed tốt nhất theo nDCG test.

---

## 5. Bảng tóm tắt

| | ViDoRe v3 | MMDocIR |
|---|---|---|
| Dữ liệu train | ColPali train + VDR EN (ngoài benchmark) | 7 nguồn train MMDocIR, khoảng 30k câu |
| Kiến trúc đã train | QMVU τ0,07 + QT τ0,07, seed 0 | Chỉ QT τ0,07, seed 0–3 |
| Loss | Tương phản đối xứng, 41 cột, mục tiêu mềm, τ 0,07 | Giống ViDoRe |
| Test | Rerank top-100 M0, toàn corpus, 6 ngôn ngữ | Xếp mọi trang trong tài liệu, tiếng Anh |
| Thước đo chính | nDCG@10 (gain tuyến tính), Hit@1 | nDCG@10, Recall@1/3/5 (macro / micro) |
| CI | Theo cụm câu hỏi | Theo tài liệu |
| Tập báo cáo | B: 12.498 câu | Đủ 1.658 câu |
