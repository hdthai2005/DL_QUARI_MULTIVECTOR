# QMV-Update: phương pháp hiện tại (QuARI cho multi-vector)

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

> Viết ngày 2026-11-21, cập nhật 2026-11-23, mô tả đúng code trong [baselines/qmv_update.py](baselines/qmv_update.py) (`VERSION = 2`),
> [baselines/vidore_bl.py](baselines/vidore_bl.py) và các notebook 11, 12, 13 do
> [build_baseline_notebooks.py](build_baseline_notebooks.py) / [build_qmvu_notebooks.py](build_qmvu_notebooks.py) sinh ra.
> Nếu file này mâu thuẫn với code, **tin code**.
>
> **Trạng thái:** tiến độ và kết quả mới nhất xem [CLAUDE.md](CLAUDE.md). Mọi siêu tham số dưới đây là lựa chọn thiết
> kế, chưa được tinh chỉnh.

---

## 0. Tóm tắt

Backbone multi-vector (ColQwen2.5 / ColPali / ColSmol) được giữ **đóng băng**. Với mỗi câu hỏi, một hypernetwork nhỏ
(transformer 4 lớp) đọc các vector token của câu hỏi và sinh ra hai thứ:

- **q′**: phiên bản đã chỉnh của từng vector token câu hỏi;
- **T = U Vᵀ**: một phép biến đổi tuyến tính 128×128 **riêng cho câu hỏi đó**, áp lên mọi vector token của trang.

Điểm trang là MaxSim giữa q′ và T·d. Lúc khởi tạo, q′ = q và T = I, nên điểm **trùng đúng với baseline M0**. Việc train
chỉ có thể dịch chuyển khỏi điểm xuất phát đó.

Model dùng để **xếp lại top-100** của M0 trên ViDoRe v3, so với M0 trên **cùng đường chấm**, có thêm một đối chứng TA
(một T học được dùng chung cho mọi câu hỏi).

---

## 1. Bài toán và ký hiệu

- Câu hỏi được encode thành m vector token q₁..q_m ∈ ℝ¹²⁸. Các vector đã chuẩn hoá L2 và gồm **mọi** token:
  prefix `"Query: "`, phần văn bản và 10 token augmentation ở cuối, giống MTEB.
- Trang được encode thành n vector token d₁..d_n ∈ ℝ¹²⁸. Các vector đã chuẩn hoá L2 và gồm mọi token: token ảnh và
  token prompt.
- **M0n** (baseline, MaxSim của ColBERT/ColPali):

  s₀(q, d) = Σᵢ maxⱼ ⟨qᵢ, dⱼ⟩

  Trong code huấn luyện, điểm được chia thêm cho m (lấy trung bình thay vì tổng). Thứ hạng trong cùng một câu hỏi không
  đổi, vì m cố định với mỗi câu hỏi.

- **"M0n (MTEB, nb11)"** là M0n chấm trên toàn kho theo đúng cách MTEB. Cách này đệm vector 0 cho trang ngắn hơn trang
  dài nhất, nên một trang có đệm sẽ có maxⱼ ≥ 0. Trên notebook 11, cách này lệch cách chấm "raw" 0,00 điểm.

---

## 2. QuARI gốc (arXiv 2505.21647v1), phần được giữ lại

QuARI là một hypernetwork sinh phép chiếu tuyến tính riêng cho từng câu hỏi, cho backbone **single-vector**.

- Đầu vào: embedding câu hỏi (cộng nhiễu khi train).
- Transformer nhận token điều kiện (câu hỏi) cùng 2r token U/V, lặp L lần để tinh chỉnh U và V.
- Đầu ra: q′ và T = Σₖ uₖ vₖᵀ = U Vᵀ, hạng r.
- Điểm là cos(q′, T d) sau khi chuẩn hoá T d.
- Loss: tương phản đối xứng, có semi-positive (mục tiêu mềm lấy từ láng giềng gần trong không gian backbone).

QMV-Update giữ dạng **T = U Vᵀ** (không cộng thêm I) cùng toàn bộ các khối trên, và mở rộng sang multi-vector.

---

## 3. Mô hình QMV-Update

### 3.1 Điểm số

Với câu hỏi q (m token) và trang d (n token):

```
s(q, d) = (1/m) · Σᵢ  maxⱼ  cos( q′ᵢ , T dⱼ )        T = U Vᵀ,  U, V ∈ ℝ^{128×r},  r = 128
```

- **Mỗi token câu hỏi có q′ᵢ riêng.** T dùng chung cho mọi token của **một** câu hỏi và áp lên **mọi** token trang.
- Tính toán diễn ra trong không gian r chiều (`sim_matrix`):
  - zⱼ = Vᵀ dⱼ;
  - tử số = (Uᵀ q′ᵢ)ᵀ zⱼ = q′ᵢᵀ T dⱼ;
  - mẫu số = ‖T dⱼ‖ = √(zⱼᵀ UᵀU zⱼ), kẹp ≥ 1e-6 **trước** khi lấy căn.
  - q′ᵢ đã chuẩn hoá nên kết quả là cos. Giá trị được kẹp vào [−1, 1], token trang là đệm bị gán −1e4.
- T phụ thuộc câu hỏi nên **không tính sẵn chỉ mục được**. Vì vậy model chỉ dùng để rerank, chi phí là
  100 trang × n token × phép nhân 128×r cho mỗi câu hỏi.

### 3.2 Hypernetwork (`QMVU`, kind `qmvu`)

| Khối | Chi tiết |
|---|---|
| Mã hoá token câu hỏi | `Linear(128→256) → GELU → Linear(256→256) → LayerNorm`, cộng positional embedding **học được** (tối đa 256 vị trí), cộng type embedding (0 = token văn bản, 1 = token augmentation) |
| Token U/V | 2r = 256 token. Giá trị ban đầu = type embedding (2 = U, 3 = V) + embedding chỉ số cột (0..255), cả hai đều học được |
| Transformer | `nn.TransformerEncoder` 4 lớp, d = 256, 8 head, FFN 1024, dropout 0,1, GELU, pre-norm, có LayerNorm cuối |
| Lặp L = 4 | Mỗi vòng t: đầu vào = [token câu hỏi + timestep embedding t ; token U/V hiện tại]. Token U/V lấy đầu ra của vòng trước. Token câu hỏi luôn là bản gốc cộng timestep (chỉ làm điều kiện) |
| Mask | Token câu hỏi là đệm bị mask. Token U/V không bị mask |
| Decoder | 3 MLP 2 lớp (`LayerNorm → Linear 256→256 → GELU → Linear 256→128`): `dec_q`, `dec_u`, `dec_v` |
| q′ | q′ᵢ = normalize(qᵢ + dec_q(hᵢ)). **Dạng residual trên q sạch**, với hᵢ là đầu ra token câu hỏi ở vòng cuối |
| U, V | cột k của U = Pₖ + dec_u(f_{U,k}), cột k của V = Pₖ + dec_v(f_{V,k}) |

### 3.3 Khởi tạo sao cho T = I (sửa #2)

- **P** là cơ sở trực giao **đủ 128 chiều** (`pca_basis`). Cách tính: lấy mẫu 200.000 vector token trang train, chuẩn
  hoá, tính mô-men bậc 2 XᵀX/N (không trừ trung bình), phân rã trị riêng, rồi sắp các vector riêng theo năng lượng giảm dần.
- Lớp cuối (`fc2`) của cả 3 decoder được khởi tạo **bằng 0**, nên lúc đầu U = V = P và T = P Pᵀ = **I** (vì r = 128 = E
  và P trực giao), đồng thời q′ = q.
  Kết quả: điểm lúc khởi tạo **đúng bằng M0** (`initial.pt`). Mô phỏng CPU đã kiểm: lệch notebook 11 0,0000 điểm.
- Vì r = E, thứ tự PCA không ảnh hưởng điểm lúc đầu. P chỉ là "điểm neo" để tham số hoá U và V.

### 3.4 Nhiễu (sửa #1)

Khi train, **chỉ đầu vào của hypernetwork** bị cộng nhiễu:

```
x_in = q + σ · u · ε,     u ~ U[0,1] (một giá trị mỗi câu hỏi),  ε ~ N(0, I) (mỗi token),  σ = 0,1
```

Câu hỏi dùng để tính q′ và tính điểm là **q sạch**. Khi eval, nhiễu được tắt.

### 3.5 Đối chứng TA (`QMVU`, kind `ta`)

- Một T = (P + dU)(P + dV)ᵀ **dùng chung mọi câu hỏi**, với dU = dV = 0 lúc đầu nên T = I.
- q′ = q, không có hypernetwork.
- TA là baseline mà paper QuARI so trực tiếp. Nó trả lời câu hỏi: lợi ích (nếu có) đến từ việc **thích nghi theo câu hỏi**,
  hay chỉ từ việc học **một** phép chiếu tốt hơn cho miền dữ liệu.

---

## 4. Dữ liệu train (notebook 12, `build_manifest`)

Bước chọn dữ liệu **không phụ thuộc model**: ba notebook 12 phải in cùng một `fingerprint`.

| Bước | Chi tiết |
|---|---|
| Nguồn | ColPali train set (`qb-offline-train`, 16 shard, chỉ file `train-*`) và VDR multilingual **tiếng Anh** (`qb-offline-vdr`) |
| Làm sạch câu hỏi | Bỏ dòng hướng dẫn kiểu DocVQA (chỉ giữ dòng đầu). Khi so khớp: chuẩn hoá NFKC, casefold, gộp khoảng trắng |
| Nhóm tài liệu | ColPali: arxiv → mã bài, pdf/tatdqa → file `.pdf`, docvqa → chính ảnh. VDR: hash trong `id`. Hai tài liệu có chung một ảnh (sha1 bytes) thì gộp nhóm bằng union-find |
| **Chặn trùng bài test** | Nếu một hàng có ảnh (sha1 bytes) hoặc câu hỏi chuẩn hoá trùng **khớp chính xác** với 8 corpus ViDoRe v3 (câu hỏi lấy cả 6 ngôn ngữ), thì **cả nhóm tài liệu** chứa hàng đó bị bỏ. Không bắt near-duplicate |
| Câu hỏi mâu thuẫn | Cùng văn bản chuẩn hoá nhưng trỏ tới ảnh khác nhau: bỏ hết. Trùng hoàn toàn: giữ bản đầu |
| Chọn | Mỗi nguồn tối đa 15.000 câu hỏi, thứ tự xác định bằng hash (seed 0). Hai nguồn xen kẽ nhau cho tới khi đủ ngân sách **36.000 trang** |
| Negative của VDR | Giữ negative có sẵn của VDR nếu trang đó thuộc split train và còn ngân sách trang. Trang VDR không có câu hỏi chỉ dùng làm negative |
| Chia train/val | 95/5 **theo nhóm tài liệu gốc**, nên các trang anh em không bị tách qua hai split |

Encode dùng chính `bl.Encoder` của notebook 11 (`DTYPE="auto"`: ColQwen bf16, ColPali/ColSmol fp16), giữ mọi token, lưu
fp16. Code kiểm tra token augmentation đúng là 10 token cuối. Trang chia theo **file parquet** cho 4 GPU; câu hỏi chia theo
khối 2048.

---

## 5. Tài nguyên train (notebook 13, `build_resources`)

1. **Đào bằng M0 (4 GPU):** chấm M0 (MaxSim trung bình theo token) mọi câu hỏi với **mọi** trang train và val, giữ top-100.
2. **Hard negative** (7 cho mỗi câu hỏi train, theo thứ tự ưu tiên):
   - tối đa **3 trang anh em** (cùng nhóm tài liệu) có điểm M0 cao nhất (sửa #4);
   - negative có sẵn của VDR;
   - các trang M0 xếp hạng **4..100**. Bỏ 3 hạng đầu (`skip_top = 3`) để tránh false negative.

   Mọi nguồn đều loại trang đúng, loại trang anh em đã xét ở mục đầu, chỉ lấy trang train, rồi loại trùng. Nếu thiếu thì
   lúc dựng batch bù bằng trang train ngẫu nhiên.
3. **Semi-positive** (sửa #4):
   - Vector đại diện của mỗi trang = trung bình các token đã chuẩn hoá, chuẩn hoá lại.
   - Với mỗi trang đúng: lấy 100 láng giềng cosine gần nhất trong các trang train, **bỏ trang cùng tài liệu**.
   - Trọng số = softmax(cos / 0,05) trên 100 láng giềng; giữ 2 trang đầu kèm trọng số làm mục tiêu mềm.
   - Code ghi thống kê `old_semi_that_were_siblings`: tỉ lệ semi-positive kiểu cũ (không bỏ anh em) thực ra là trang anh em.
4. **Validation:** tối đa 1024 câu hỏi val. Ứng viên = top-100 M0 trên toàn bộ trang và **không ép trang đúng vào**.
   Metric là nDCG@10 với một trang đúng. Code ghi thêm `val_gold_in_top100`.

---

## 6. Batch và loss

- **Batch 32 câu hỏi** = 16 ColPali + 16 VDR. RNG của từng bước seed theo (seed, step).
- Mỗi câu hỏi b được chấm với **41 trang**:
  - 32 trang đúng trong batch (dùng chung cho các câu hỏi);
  - 7 hard negative riêng;
  - 2 semi-positive riêng.
- Mask và mục tiêu:
  - câu hỏi khác cùng trang đúng: cột đó bị mask;
  - hard negative trùng một trang đúng trong batch: bị mask;
  - semi trùng trang đúng của câu hỏi khác: không thêm cột, cộng trọng số vào cột sẵn có;
  - semi trùng hard negative: bỏ cột hard negative, giữ cột semi.
- **Mục tiêu mềm** α: 1 cho trang đúng, trọng số softmax ở mục 5 cho semi-positive. α **không** chuẩn hoá về tổng 1.
- **Loss tương phản đối xứng** (`loss_fn`), với τ = 0,02:

  ```
  row = − mean_b Σ_c α[b,c] · log softmax_c( S[b,c]/τ )                           (câu hỏi → trang, 41 cột)
  col = CE( (S[:, :32]/τ)ᵀ , đường chéo ),  bỏ cặp cùng trang đúng                  (trang đúng → câu hỏi)
  loss = ½ (row + col)
  ```

---

## 7. Tối ưu và chọn checkpoint

| Mục | Giá trị |
|---|---|
| Optimizer | AdamW, betas (0,9; 0,98), weight decay 0,01 |
| Lịch learning rate | warmup tuyến tính 5% số bước, sau đó cosine từ **1e-5** xuống **2e-7** |
| Số bước | 5000; clip gradient 1,0; autocast bf16 |
| Bước NaN/Inf | bỏ qua bước đó; dừng hẳn nếu quá max(3; 20%) số bước |
| Validation | ở bước −1 (khởi tạo, = M0), sau đó mỗi 500 bước và ở bước cuối |
| `best.pt` | checkpoint có val nDCG@10 cao nhất **trong các checkpoint đã train** (VERSION 2; khởi tạo không tham gia) |
| Log | loss, chuẩn gradient, ‖T − I‖_F trung bình mỗi 100 bước |
| Resume | `last.pt` mang fingerprint (dữ liệu + cấu hình). Khác fingerprint thì train lại từ đầu (sửa #5) |

VERSION 1 (bản đã chạy ColQwen ngày 2026-11-22) cho checkpoint khởi tạo tham gia chọn. Val tụt nên `best.pt` =
`initial.pt` và bảng test in lại đúng M0, che mất số thật của model đã train. VERSION 2 sửa điều đó; nếu `best.pt`
vẫn là bước −1 thì notebook dừng với lỗi. Validation không bảo đảm test tăng: notebook 08 từng có val +0,0104 nhưng test giảm.

**4 GPU = 4 lần chạy song song:** QMVU seed 0, 1, 2 và TA seed 0.

---

## 8. Đánh giá

### 8.1 Protocol ViDoRe v3 (notebook 11, theo MTEB)

- 8 corpus công khai: tiếng Anh gồm computer_science, finance_en, pharmaceuticals, hr, industrial; tiếng Pháp gồm
  physics, energy, finance_fr. Nuclear và Telecom là tập riêng, không có.
- Mỗi câu hỏi có 6 bản dịch (en, fr, es, de, it, pt); mỗi bản là một query_id riêng.
- Qrels có mức 1 và 2. nDCG@10 dùng **gain tuyến tính** (pytrec_eval).
- **Bảng 1** = trung bình đều 6 ngôn ngữ (mỗi ngôn ngữ = trung bình các câu hỏi của nó), **gồm cả ngôn ngữ gốc**. Đã xác
  minh với kết quả MTEB chính thức.
  **Bảng 9** = câu hỏi tiếng Anh trên 5 corpus tiếng Anh. **Bảng 10** = câu hỏi tiếng Pháp trên 3 corpus tiếng Pháp.
- Trung bình qua các corpus là trung bình đều (macro).

### 8.2 Rerank (notebook 13, `prepare_eval` và `train_worker`)

- Ứng viên = **top-100 của M0n (cách MTEB)**, lấy từ output notebook 11. Lấy từ cùng file embedding trang và câu hỏi,
  có kiểm tra thứ tự id.
- Mức liên quan của ứng viên lấy từ qrels. IDCG tính từ **toàn bộ** qrels, nên trang đúng nằm ngoài top-100 vẫn làm giảm
  điểm: trần của rerank là recall@100 của M0n.
- Mỗi lần chạy chấm `best.pt` trên 8 corpus. Lần chạy rank 0 chấm thêm `initial.pt`, đó là mốc
  **"M0 (cùng đường chấm)"**.

### 8.3 So sánh và ngưỡng (`report`, `outcome`)

- Mốc tham chiếu là **M0 (cùng đường chấm)**. "M0n (MTEB, nb11)" in kèm để kiểm tra; hai mốc phải gần như trùng nhau.
- Δ = trung bình macro theo corpus của hiệu nDCG@10 từng câu hỏi.
- CI95 bootstrap: lấy mẫu lại câu hỏi **trong từng corpus**, độc lập giữa các corpus, rồi trung bình đều qua corpus;
  10.000 lần.
- "thắng" = số corpus có điểm cao hơn M0.
- `QMVU (TB 3 seed)` = trung bình nDCG từng câu hỏi qua 3 seed. Đây là trung bình **điểm đánh giá**, không phải ensemble điểm.
- **Ngưỡng đặt trước** (trên Bảng 1, 6 ngôn ngữ): Δ ≥ **+0,5 điểm**, thắng ≥ nửa số corpus, **và** cận dưới CI95 > 0.

---

## 9. Bảng siêu tham số (`CFG`)

| Nhóm | Tham số | Giá trị |
|---|---|---|
| data | câu hỏi tối đa ColPali / VDR | 15.000 / 15.000 |
| | số trang tối đa | 36.000 |
| | tỉ lệ val | 0,05 (theo nhóm tài liệu) |
| model | r | 128 (= E) |
| | L (số vòng lặp) | 4 |
| | d, số lớp, số head, FFN | 256, 4, 8, 1024 |
| | dropout | 0,1 |
| | max_len câu hỏi | 256 token |
| | σ nhiễu | 0,1 |
| train | số bước, batch | 5000, 32 (16 + 16) |
| | lr | 1e-5 → 2e-7, warmup 5% |
| | τ | 0,02 |
| | hard negative / tối đa anh em / semi | 7 / 3 / 2 |
| | semi_k, semi_tau | 100, 0,05 |
| | skip_top, mine_k | 3, 100 |
| | eval_every, số câu hỏi val | 500, 1024 |
| | amp | bf16 |
| eval | R (số ứng viên rerank), số lần bootstrap | 100, 10.000 |

---

## 10. So với QMV_A: các chỗ đã sửa và nguồn phát hiện

| # | QMV_A (cũ) | QMV-Update | Bằng chứng |
|---|---|---|---|
| 1 | Nhiễu σ·u·ε cộng vào cả q dùng để **chấm điểm** khi train, gây lệch train/test | Nhiễu chỉ vào đầu vào hypernetwork | Bạn user (`noise_leak`) |
| 2 | Hạng 64, khởi tạo PCA (T = P₆₄P₆₄ᵀ), mất điểm ngay từ trước khi học | Hạng 128, T = I lúc đầu | Notebook 08: nén PCA làm mất −0,0167, thua 9/9 corpus |
| 3 | Chỉ dùng token ảnh | Dùng mọi token như M0n/MTEB | Notebook 08: mất −0,0073 |
| 4 | Không có hard negative cùng tài liệu; semi-positive hay chính là trang anh em | ≤ 3 trang anh em làm hard negative, bỏ anh em khỏi semi-positive | Bạn user (`sib_neg`). Con số "khoảng 26% lỗi hạng 1 là trang anh em" do bạn ấy ghi, **chưa kiểm** |
| 5 | Có thể resume checkpoint của thiết kế khác | Fingerprint chặn resume sai | Bạn user |

Phần thứ ba của Δ −0,0411 trong notebook 08 là bản thân việc train (−0,0170): train làm test giảm dù validation tăng.
**Các sửa trên không trực tiếp nhắm vào phần này.** Sửa #1 và #4 có thể liên quan, nhưng chưa có bằng chứng.

Không chọn tuỳ chọn `ident` (T = I + UVᵀ) của bạn user, vì nó lệch dạng QuARI.

---

## 11. Các chỗ lệch so với paper QuARI

| Mục | Paper QuARI (v1) | QMV-Update | Ghi chú |
|---|---|---|---|
| Kiểu backbone | single-vector | **multi-vector**: q′ riêng cho từng token, MaxSim, T dùng chung trong một câu hỏi | lệch cốt lõi, có chủ ý |
| Hạng r / E | 64 / 512–1152 (khoảng 6–12%) | 128 / 128 (đủ hạng) | để T = I chính xác |
| Khởi tạo | ngẫu nhiên | decoder lớp cuối = 0 ⇒ T = I, q′ = q | để điểm xuất phát = M0 |
| Token U/V ban đầu | 0 | type embedding + embedding chỉ số cột (học được) | **lệch**. Docstring đầu `qmv_update.py` ghi "token U/V khởi tạo 0", sai so với code |
| Positional encoding | sinusoidal | học được | |
| q′ | decode trực tiếp từ token điều kiện | residual: normalize(q + Δ) | để q′ = q lúc đầu |
| Nhiễu | q + U[0,1]·N(0,1) (σ = 1) | σ = 0,1 trên vector 128 chiều đã chuẩn hoá | |
| τ, batch | 0,07; 320 | 0,02; 32 (16 + 16) | |
| Độ giống lúc train | công thức ghi q′·d/τ, không rõ có chuẩn hoá | cos (chuẩn hoá T d) cả lúc train | |
| Hard negative đào sẵn | không thấy mô tả trong bản v1 | 7 cho mỗi câu hỏi (anh em, VDR, M0 hạng 4..100) | thêm vào |
| L (số vòng lặp) | không ghi | 4 | giả định |
| Dữ liệu | COCO, CC12M, BioTrove (hàng triệu ảnh) | khoảng 30k câu hỏi, 36k trang tài liệu | nhỏ hơn rất nhiều |
| Chọn checkpoint | không mô tả | theo validation, chỉ trong các checkpoint đã train | |
| Dùng lúc inference | | rerank top-100 của M0 | T theo câu hỏi nên không lập chỉ mục được |

---

## 12. Pipeline và file

```
notebook 10 (Internet ON)    tải ColPali + ColSmol (sha ghim)             -> dataset colpali-colsmol
notebook 11 (L4 ×4, offline) baseline M0n, 3 model × 8 corpus             -> bl/emb (embedding test), bl/results (top-100, nDCG)
notebook 12_<model>          chọn dữ liệu train + encode                  -> qmvu_enc/<model>/train
notebook 13_<model>          PCA, đào negative, train 4 lần, rerank, báo cáo -> qmvu_runs/<model>/{runs,results}
```

| File | Vai trò |
|---|---|
| [baselines/vidore_bl.py](baselines/vidore_bl.py) | nạp model và tự merge LoRA, encode nhiều GPU, MaxSim kiểu MTEB, nDCG, bảng so với paper |
| [baselines/qmv_update.py](baselines/qmv_update.py) | dữ liệu train, encode, model QMVU/TA, tài nguyên, train, rerank, báo cáo |
| [build_baseline_notebooks.py](build_baseline_notebooks.py) | sinh notebook 10, 11 |
| [build_qmvu_notebooks.py](build_qmvu_notebooks.py) | sinh notebook 12, 13 (cho từng model) |
| [dev_tools/sim_notebook11.py](dev_tools/sim_notebook11.py), [dev_tools/sim_qmvu.py](dev_tools/sim_qmvu.py) | mô phỏng CPU chuỗi 11 → 12 → 13 với dữ liệu giả |

Notebook chỉ sinh bằng builder, không sửa tay file `.ipynb`.

---

## 13. Mốc baseline đã đo (notebook 11, 2026-11-21)

nDCG@10 (×100), trung bình 8 corpus (Bảng 1) / 5 corpus (Bảng 9) / 3 corpus (Bảng 10):

| Model | dtype | Bảng 1 (6 ngôn ngữ) | Bảng 9 (EN) | Bảng 10 (FR) |
|---|---|---|---|---|
| ColQwen2.5-v0.2 | bf16 | 55,2 | 63,3 | 52,8 |
| ColPali v1.3 | fp16 | 43,9 | 55,2 | 41,3 |
| ColSmol-256M | fp16 | 27,7 | 55,6 | 37,5 |

So từng ô (8 corpus × 6 ngôn ngữ) với kết quả MTEB chính thức. Số trong paper ViDoRe v3 chính là kết quả MTEB v1,
mteb 2.1.4:

| Model | Chênh (mình − MTEB) | Ô mình thấp hơn MTEB |
|---|---|---|
| ColPali | +0,97 | 13/48. Coi là tái lập được |
| ColQwen2.5 | +2,80 | 0/48 |
| ColSmol | +6,95 | 1/48 |

- Đã loại trừ các nguyên nhân sau: dữ liệu (qrels, văn bản câu hỏi, số trang, kích thước ảnh trùng khớp), trọng số adapter
  (cùng hash), độ phân giải trong `preprocessor_config`.
- Nguyên nhân chưa rõ. Giả thuyết cho ColQwen (chưa kiểm): MTEB chạy fp16 mà không kiểm NaN, trong khi fp16 đã gây
  NaN/Inf trên L4.
- **Không ảnh hưởng kết luận QMV-Update**, vì mọi so sánh nằm trong cùng pipeline.

---

## 14. Giới hạn, rủi ro và điều chưa biết

1. **Lệch miền giữa train và test.**
   - Train: câu hỏi tiếng Anh, một trang đúng, dữ liệu ColPali/VDR.
   - Test: 6 ngôn ngữ, nhiều trang đúng có mức 1/2, tài liệu dài kiểu doanh nghiệp.
   - Validation đo trên miền train, nên checkpoint tốt nhất theo val có thể không tốt trên ViDoRe v3.
2. **Việc train từng làm hại test** (notebook 08, −0,0170) với nguyên nhân chưa kiểm tra. Các sửa hiện tại chỉ loại bỏ
   chắc chắn phần mất do khởi tạo (PCA, cắt token).
3. **Chỉ chặn trùng khớp chính xác.** Trang hoặc câu hỏi gần giống bài test (ảnh nén lại, câu chữ hơi khác) vẫn có thể lọt.
4. **Dữ liệu nhỏ** so với QuARI (khoảng 30k câu hỏi so với hàng triệu). Paper không đo QuARI ở quy mô này.
5. **σ, τ, L, số bước, lr** chưa được tinh chỉnh. Chưa có ablation, kể cả các ablation mà paper QuARI làm (bỏ lặp, bỏ semi,
   bỏ nhiễu).
6. **Trần rerank** = recall@100 của M0n. Trang đúng nằm ngoài top-100 không thể cứu được.
7. **Chi phí:** T phụ thuộc câu hỏi nên phải nhân T với mọi token của 100 trang ứng viên cho từng câu hỏi. Thời gian chạy
   trên L4 chưa đo.
8. **Docstring và code lệch nhau** về token U/V ban đầu (xem mục 11). Code là thứ thực sự chạy.
9. Thời gian chạy notebook 12 và 13 trên L4 **chưa đo**. Con số 1–1,5 giờ cho notebook 12 chỉ là ước lượng.
