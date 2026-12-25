# Hướng dẫn đọc lại phần việc của Thái (MMDocIR · ColSmol-256M · demo)

Người đọc: Hoàng Danh Thái. File này giải thích từng bước 5 việc ghi trong [my_work.txt](my_work.txt): làm gì, code nằm ở đâu, vì sao làm như vậy, và số đo thật thu được. Mọi số trong file đều chép từ notebook kết quả hoặc tài liệu kết quả của dự án (có ghi nguồn). Chỗ nào chưa có số đo thì ghi rõ.

Đường dẫn trong file tính từ thư mục `Thai's_work/`, nên code nằm ở `../baselines/…`.

| # | Việc trong my_work.txt | Notebook / code chính | Mục |
|---|---|---|---|
| 1 | Preprocessed and standardized the MMDocIR evaluation dataset | nb25, [mmdocir.py](../baselines/mmdocir.py) | 2 |
| 2 | Implemented retrieval evaluation metrics and statistical analysis | [mmdocir.py](../baselines/mmdocir.py) `query_metrics`, `paper_table`, `cluster_ci`, `delta_table` | 3 |
| 3 | Conducted experiments with ColSmol-256M on MMDocIR | nb26 ColSmol, nb27, nb28 ColSmol | 4 |
| 4 | Analyzed recurring false-positive pages and retrieval errors | [MMDOCIR_NB28_H2_TRANG_SAI_LAP.md](../MMDOCIR_NB28_H2_TRANG_SAI_LAP.md) + `.csv` | 5 |
| 5 | Tested and validated the QuARI demo | [HUONG_DAN_APP_QT.html](../HUONG_DAN_APP_QT.html) mục 11, slide 13–14 | 6 |

Thứ tự nên đọc: mục 1 (kiến thức nền) → 2 → 3 → 4 → 5 → 6 → mục 7 (tự kiểm tra).

---

## 1. Kiến thức nền cần nắm trước

### 1.1 Ba cách chấm điểm trang

Một câu hỏi được encoder biến thành m vector q₁…q_m (128 chiều, độ dài 1). Một trang ảnh thành n vector d₁…d_n (mỗi vector ứng với một mảnh ảnh, gọi là patch). Backbone (ColQwen2.5, ColPali, ColSmol) luôn đóng băng.

| Tên | Công thức điểm trang | Ý nghĩa |
|---|---|---|
| **M0** (MaxSim gốc) | s = (1/m) Σᵢ maxⱼ cos(qᵢ, dⱼ) | Mỗi token câu hỏi tìm patch giống nó nhất, rồi lấy trung bình |
| **QT** | s = (1/m) Σᵢ maxⱼ cos(qᵢ, T·dⱼ) | Giữ nguyên câu hỏi. Hypernetwork đọc câu hỏi, sinh ma trận T = U Vᵀ (128 × 128) riêng cho câu đó, áp lên mọi patch, rồi chuẩn hoá lại |
| **QMVU** | s = (1/m) Σᵢ maxⱼ cos(q′ᵢ, T·dⱼ) | Như QT, nhưng sửa thêm vector câu hỏi: q′ᵢ = normalize(qᵢ + Δᵢ) |

- Khi khởi tạo, T = I và q′ = q, nên điểm QT / QMVU **đúng bằng M0**. Mọi thay đổi đều do quá trình train.
- Hypernetwork: transformer 4 lớp, lặp 4 vòng, khoảng 3,59 triệu tham số học (log nb28 ColSmol in đúng `3,590,400 tham số học`).
- Train: loss tương phản đối xứng, τ = 0,07, 5.000 bước AdamW. Mỗi câu so với 41 trang (32 trang đúng của các câu trong batch, 7 trang khó, 2 trang gần đúng). Chọn `best.pt` theo điểm validation.
- Code: lớp `QMVU` trong [qmv_update.py](../baselines/qmv_update.py#L574), hàm chấm `net_score` ở [qmv_update.py:652](../baselines/qmv_update.py#L652).

### 1.2 MMDocIR khác ViDoRe ở đâu

Khi làm MMDocIR, chỉ xét MMDocIR (quy ước của dự án).

| | MMDocIR (bài tìm trang) |
|---|---|
| Quy mô | 313 tài liệu, 1.658 câu hỏi, 20.395 trang, 2.107 nhãn trang đúng (trung bình 1,27 trang đúng mỗi câu), 10 lĩnh vực |
| Cách tìm | Mỗi câu **chỉ tìm trong các trang của tài liệu chứa nó** và xếp hạng mọi trang của tài liệu đó. Không có bước lọc top-100 |
| Thước đo của paper | Recall@1 / 3 / 5, macro (trung bình đều 10 lĩnh vực) và micro (trung bình mọi câu) |
| Paper | arXiv 2501.08828; code chấm gốc `search.py`, `metric_eval.py` (github.com/mmdocrag/mmdocir) |
| Giới hạn | Paper dùng ColPali v1.1, không có ColSmol, nên chỉ so gần đúng với bảng của paper |

MMDocIR còn có bài tìm layout (vùng trên trang). Dự án **chỉ làm bài tìm trang**.

---

## 2. Việc 1: Tiền xử lý và chuẩn hoá bộ test MMDocIR (notebook 25)

**Mục tiêu:** đổi dữ liệu gốc của MMDocIR sang cùng định dạng BEIR mà pipeline của dự án đã dùng (corpus / queries / qrels), mà vẫn giữ đúng cách đánh số trang của code chấm gốc.

**Đầu vào:** `MMDocIR_pages.parquet` (1,6 GB, mỗi dòng một trang, có cột ảnh `image_binary`) và file annotations (JSON lines, mỗi dòng một tài liệu kèm danh sách câu hỏi).

**Code:** notebook 25 sinh từ `download_nb()` ở [build_mmdocir_notebooks.py:19](../build_mmdocir_notebooks.py#L19). Logic nằm trong [mmdocir.py](../baselines/mmdocir.py).

### Bước 2.1: Đọc annotations thành bảng câu hỏi Q

Hàm `load_annotations` ([mmdocir.py:81](../baselines/mmdocir.py#L81)) tạo một dòng cho mỗi câu hỏi:

- `qidx`: số thứ tự câu, 0 → 1.657, theo đúng thứ tự trong file.
- `doc_idx`, `doc_name`, `domain`.
- `page_start`, `page_end`: khoảng dòng của tài liệu trong file parquet (lấy từ `page_indices`), `n_pages = page_end − page_start + 1`.
- `gold`: danh sách trang đúng, tính theo **vị trí trong tài liệu, đếm từ 0** (lấy từ `page_id`, đã sắp xếp và bỏ trùng).
- Các cột nhãn loại bằng chứng (bước 2.3).

Điểm cần nhớ: trong code chấm của paper, `page_id` là vị trí trang **trong tài liệu**, không phải chỉ số dòng toàn cục. Chỉ số toàn cục = `page_start + page_id`.

### Bước 2.2: Kiểm các giả định ngầm của code chấm gốc

Hàm `check_annotations` ([mmdocir.py:96](../baselines/mmdocir.py#L96)) dừng ngay (assert) nếu:

1. Khoảng trang của các tài liệu không liền nhau, hoặc không bắt đầu từ 0.
2. Có lĩnh vực nằm ngoài 10 lĩnh vực của `metric_eval.py` (danh sách `DOMAINS`, [mmdocir.py:31](../baselines/mmdocir.py#L31)).
3. Có câu không có trang đúng, hoặc trang đúng nằm ngoài tài liệu.

Hàm trả về số tài liệu, số câu, số trang, số nhãn trung bình mỗi câu, số câu theo lĩnh vực và theo nhóm bằng chứng. Kết quả được ghi vào `audit.json`.

### Bước 2.3: Gán nhãn loại bằng chứng

Trường `type` của câu hỏi có **hai bộ nhãn khác nhau**, vì MMDocIR gom câu hỏi từ hai nguồn:

| Nguồn | Dạng | Ví dụ |
|---|---|---|
| MMLongBench-Doc | list viết trong chuỗi | `"['Chart', 'Pure-text (Plain-text)']"` |
| DocBench | một chuỗi | `text-only`, `multimodal-t` (bảng), `multimodal-f` (hình), `meta-data` |

Hàm `evidence` ([mmdocir.py:53](../baselines/mmdocir.py#L53)) đổi cả hai về một cách chia 5 nhóm. Một câu có thể mang nhiều nhãn, nên phải xét **theo thứ tự ưu tiên**:

1. Có bảng (`Table` hoặc `multimodal-t`) → **Bảng**
2. Nếu không, có biểu đồ / hình → **Biểu đồ / hình**
3. Nếu không, có nhãn chữ → **Chữ**
4. Nếu không, có `meta-data` → **Thông tin tài liệu**
5. Còn lại → **Không ghi**

Số câu mỗi nhóm: Bảng 451, Biểu đồ / hình 492, Chữ 544, Thông tin tài liệu 153, Không ghi 18. Đây là cách chia **của dự án**, không phải của paper, nên khi báo cáo phải nói rõ.

### Bước 2.4: Đổi sang BEIR và kiểm thứ tự dòng

Hàm `convert_to_beir` ([mmdocir.py:111](../baselines/mmdocir.py#L111)) đọc parquet theo lô 256 dòng (không nạp cả 1,6 GB vào RAM), rồi ghi:

| File | Nội dung |
|---|---|
| `corpus/corpus-xxxxx.parquet` | `corpus_id` = chỉ số dòng toàn cục, `image` = byte ảnh; mỗi file 1.000 trang |
| `queries/queries.parquet` | `query_id = qidx`, câu hỏi, `language = english` |
| `qrels/qrels.parquet` | `(query_id, corpus_id = page_start + p, score = 1)` cho mọi trang đúng p |
| `questions.pkl` | Bảng Q đầy đủ (lĩnh vực, nhóm bằng chứng, gold, khoảng trang) |
| `page_hashes.npy` | sha1 byte ảnh của từng trang, dùng để kiểm trùng |
| `audit.json`, `DONE.json` | Kết quả kiểm tra; file đánh dấu đã chạy xong |

**Phép kiểm quan trọng nhất:** với mỗi dòng g của parquet, so `doc_name` (bỏ đuôi `.pdf`), `domain` và `passage_id` với giá trị suy ra từ annotations. Nếu có dòng lệch thì dừng. Lý do: code chấm gốc lấy trang bằng `encoded_page[start:end+1]`, tức là **giả định thứ tự dòng của parquet khớp tuyệt đối với `page_indices`**. Lệch một dòng thì mọi nhãn bị dịch, điểm vẫn ra nhưng vô nghĩa. Trên dữ liệu thật (12/12/2026), cả 20.395 dòng đều khớp.

### Bước 2.5: Kiểm trùng với dữ liệu train

Hàm `overlap_check` ([mmdocir.py:223](../baselines/mmdocir.py#L223)) đếm số trang test có **cùng sha1 ảnh** với trang train và số câu test có **cùng chữ** (sau `norm_query`) với câu train, rồi liệt kê các tài liệu bị ảnh hưởng. Đây chỉ là kiểm trùng **khớp chính xác**: ảnh bị mã hoá lại thì không phát hiện được. Phần kiểm gần trùng làm sau, ở notebook 27 (mục 4.2).

### Bước 2.6: Bản nhỏ để chạy thử

`make_subset` ([mmdocir.py:184](../baselines/mmdocir.py#L184)) cắt n tài liệu đầu, giữ nguyên id trang, đánh số lại câu hỏi. Dùng để chạy thử trên CPU trước khi chạy GPU thật (`dev_tools/sim_mmdocir.py`).

**Tự hỏi lại:** vì sao không ghi thẳng `page_id` vào qrels mà phải cộng `page_start`? Vì sao phải kiểm `passage_id` từng dòng?

---

## 3. Việc 2: Thước đo truy hồi và thống kê

### Bước 3.1: Thước đo cho một câu hỏi

Hàm `query_metrics(s, gold)` ([mmdocir.py:312](../baselines/mmdocir.py#L312)). Đầu vào là mảng điểm của mọi trang trong tài liệu và danh sách trang đúng.

1. **Xếp hạng:** `argsort(-s, kind="stable")`. "Stable" nghĩa là hai trang bằng điểm thì trang đứng trước thắng, giống `top_k_indices` của paper.
2. **Recall@k** (k = 1, 3, 5, 10) = |top-k ∩ đúng| / |đúng|. Công thức giống hệt `metric_eval.py`.
3. **Hit@1** = 1 nếu trang hạng 1 đúng.
4. **nDCG@10** nhãn nhị phân: DCG = Σ 1/log₂(hạng + 1) trên các trang đúng trong top 10; IDCG tính với min(10, số trang đúng) trang đúng xếp đầu.
5. **MRR** = 1 / hạng của trang đúng đầu tiên; `rank1` = hạng đó.

Ví dụ: câu có 2 trang đúng {2, 5}. Thứ tự xếp: 5, 0, 2, …

| Thước đo | Giá trị | Giải thích |
|---|---|---|
| Recall@1 | 0,5 | top 1 = {5}, trúng 1/2 |
| Hit@1 | 1 | trang hạng 1 đúng |
| Recall@3 | 1,0 | top 3 = {5, 0, 2} |
| nDCG@10 | (1 + 1/log₂4) / (1 + 1/log₂3) = 1,5 / 1,631 ≈ 0,92 | trang đúng ở hạng 1 và 3 |
| MRR | 1 | trang đúng đầu tiên ở hạng 1 |

Điểm dễ nhầm: khi câu có nhiều trang đúng, **Recall@1 cho điểm một phần, còn Hit@1 thì không.** Vì vậy hai thước đo này khác nhau trên MMDocIR.

Phép tự kiểm trong `selftest`: `_paper_recall` ([mmdocir.py:415](../baselines/mmdocir.py#L415)) chép lại đúng logic `metric_eval.py` (sort + cắt top-k), và selftest so nó với `query_metrics` (log nb28: `mmdocir selftest OK (Recall@k == metric_eval.py, …)`).

### Bước 3.2: Gộp thành bảng kiểu paper

`paper_table` ([mmdocir.py:338](../baselines/mmdocir.py#L338)):

- **micro** = trung bình mọi câu (1.658 câu có trọng số như nhau).
- **macro** = trung bình theo từng lĩnh vực, rồi trung bình đều 10 lĩnh vực. Lĩnh vực ít câu có trọng số bằng lĩnh vực nhiều câu. Ví dụ "Tin tức" chỉ có 1 tài liệu nhưng 137 câu.

Bảng còn chèn thêm số của paper (ColPali v1.1, DSE, Col-Phi3) để tham khảo. Các model này khác phiên bản với dự án.

### Bước 3.3: Khoảng tin cậy bootstrap theo cụm tài liệu

`cluster_ci(d, cl)` ([mmdocir.py:356](../baselines/mmdocir.py#L356)), với d là chênh lệch từng câu và cl là tài liệu của câu.

**Vì sao theo tài liệu:** các câu cùng một tài liệu tìm trên cùng tập trang, nên kết quả của chúng liên quan với nhau. Nếu coi 1.658 câu là độc lập thì CI hẹp hơn thực tế (dự án từng mắc lỗi này ở ViDoRe).

Thuật toán:

1. Gộp theo tài liệu: `s_` = tổng d của tài liệu, `n_` = số câu (`np.bincount`).
2. Lặp 2.000 lần (seed 0): bốc có hoàn lại 313 tài liệu, tính Σs / Σn của mẫu. Đây là trung bình theo câu của mẫu bốc, không phải trung bình các tài liệu.
3. CI95 = phân vị 2,5% và 97,5%. Điểm ước lượng = Σs / Σn trên toàn bộ.

Hệ quả: nhóm chỉ có 1 tài liệu (Tin tức) không có CI theo tài liệu có nghĩa.

### Bước 3.4: Bảng chênh lệch

`delta_table` ([mmdocir.py:370](../baselines/mmdocir.py#L370)), với mỗi cặp (mới, gốc) và mỗi thước đo:

- Δ micro (thang 0–100) và CI95 theo tài liệu;
- **thắng / thua / hoà**: so Δ từng câu với `EPS = 1e-9` ([mmdocir.py:43](../baselines/mmdocir.py#L43)). Phần lớn câu là hoà, vì trang đúng không đổi hạng;
- Δ macro (trung bình đều 10 lĩnh vực, không có CI);
- tham số `sel` để chấm trên một nhóm câu (theo bằng chứng, lĩnh vực…).

### Bước 3.5: Những bẫy thống kê cần nhớ

1. Bảng theo nhóm có rất nhiều phép so. CI của từng ô **chưa hiệu chỉnh** cho việc thử nhiều nhóm, nên chỉ dùng để mô tả.
2. "Số câu tốt hơn ít hơn số câu kém hơn" vẫn có thể đi cùng Δ trung bình dương, nếu câu tốt hơn tăng nhiều điểm hơn. Ví dụ ColSmol: 276 / 279 nhưng Δ = +0,27.
3. Nhóm chọn sau khi xem kết quả (như mục 5) là phân tích mô tả, không phải phép kiểm định đặt trước.

---

## 4. Việc 3: Thí nghiệm ColSmol-256M trên MMDocIR

Gồm 3 notebook nối tiếp: nb26 (chấm kính đã train trên dữ liệu khác) → nb27 (chọn dữ liệu train MMDocIR, dùng chung cho 3 model) → nb28 (train QT trên MMDocIR và chấm).

### 4.1 Notebook 26 ColSmol: chấm M0 và các kính cũ

Builder: `eval_nb` ở [build_mmdocir_notebooks.py:121](../build_mmdocir_notebooks.py#L121).

1. Encode 20.395 trang và 1.658 câu bằng ColSmol (fp16), cùng cách encode với ViDoRe. Lưu embedding để nb28 dùng lại.
2. Với mỗi câu, chấm mọi trang trong tài liệu bằng `doc_scores` ([mmdocir.py:272](../baselines/mmdocir.py#L272)): chia trang thành khối 192 trang để vừa bộ nhớ GPU. Các phương pháp:
   - **M0** = kính khởi tạo T = I đi qua đúng đường chấm của kính (`identity_net`, [mmdocir.py:258](../baselines/mmdocir.py#L258));
   - **M0raw** = MaxSim tính trực tiếp bằng tích vô hướng, để đối chiếu;
   - QT τ0,07 đã train ở nb18 (dữ liệu ColPali train + VDR, không phải MMDocIR);
   - QMVU τ0,02 cũ (nb13, 3 seed).
3. **Phép kiểm an toàn:** tỉ lệ câu có M0 và M0raw cùng trang hạng 1 phải ≥ 98% ([build_mmdocir_notebooks.py:286-289](../build_mmdocir_notebooks.py#L286-L289)). Nếu không, notebook dừng. Phép kiểm này bảo đảm đường chấm của kính, khi T = I, cho đúng MaxSim.

Kết quả kính cũ trên ColSmol (in lại trong nb28, mục 8b):

| So sánh | ΔnDCG@10 | CI95 theo tài liệu | Thắng / thua / hoà |
|---|---|---|---|
| QT cũ (nb18) − M0 | −0,35 | [−0,93; +0,20] | 168 / 198 / 1.292 |
| QMVU cũ τ0,02 (TB 3 seed) − M0 | −0,37 | [−1,09; +0,43] | 302 / 324 / 1.032 |

Kính train trên dữ liệu khác chưa giúp được ColSmol trên MMDocIR. Đó là lý do dự án làm tiếp giai đoạn 2: train trên dữ liệu MMDocIR.

### 4.2 Notebook 27: chọn dữ liệu train MMDocIR (dùng chung 3 model)

Builder: `select_nb` ([build_mmdocir_notebooks.py:365](../build_mmdocir_notebooks.py#L365)); module [mmdocir_train.py](../baselines/mmdocir_train.py).

1. **7 nguồn** trên Hugging Face ([mmdocir_train.py:34](../baselines/mmdocir_train.py#L34)): ArxivQA, DUDE, MP-DocVQA, SciQAG, SlideVQA, TAT-DQA, Wiki-ss (7 parquet, khoảng 49 GB). Paper ghi 73.843 câu và có thêm CUAD, nhưng CUAD không có trên HF.
2. `quotas` ([mmdocir_train.py:58](../baselines/mmdocir_train.py#L58)) chia đều 30.000 câu cho 7 nguồn (dư thêm 5% để bù câu bị loại).
3. `candidates` ([mmdocir_train.py:84](../baselines/mmdocir_train.py#L84)) bỏ câu trùng chữ với câu test, câu cùng chữ nhưng khác trang đúng, câu lặp.
4. **Chặn tài liệu gần trùng test** (`thumb`, `near_dup`, `block_docs`, [mmdocir_train.py:141-296](../baselines/mmdocir_train.py#L141)): thu mọi trang về ảnh xám 32×32, chuẩn hoá, tính cos. Trang train có cos ≥ 0,99 với một trang test thì **cả tài liệu train** bị loại. Trang trắng (độ lệch chuẩn < 5) được bỏ qua, vì trang trắng nào cũng giống nhau. Kết quả: **46 tài liệu bị chặn**, còn **29.929 câu**.
5. `shrink` ([mmdocir_train.py:152](../baselines/mmdocir_train.py#L152)) thu ảnh về cạnh dài 1.024 px, JPEG q90 (không phóng to ảnh nhỏ).

### 4.3 Notebook 28 ColSmol: train QT trên MMDocIR

Builder: `train_nb` ([build_mmdocir_notebooks.py:527](../build_mmdocir_notebooks.py#L527)). Kết quả: [result-notebook-28-mmdocir-colsmol-train.ipynb](../result-notebook-28-mmdocir-colsmol-train.ipynb). Số dưới đây đọc từ notebook này.

| Bước | Số đo thật (ColSmol) |
|---|---|
| Encode dữ liệu train | 36.000 trang (9,5 GB) + 29.929 câu, **104,1 phút** |
| Fingerprint dữ liệu | `190c3b8c…8df21a97`, cả 3 notebook 28 phải in cùng giá trị |
| Chia train / val | 28.407 / 1.522 câu (mỗi lần đo val dùng 1.024 câu) |
| Tài nguyên (PCA, đào negative, trang anh em, semi-positive) | 17,8 phút; 23.972 câu có trang anh em; trang đúng nằm trong top-100 ở 90,6% câu val |
| Train | 4 seed song song (`MMD_QT_tau07_s0..s3`), 4 GPU, mỗi seed 5.000 bước |
| Val trước train (= M0) | nDCG@10 0,6547 |
| Bước `best` theo val | 999 / 999 / 999 / 2999 (seed 0 / 1 / 2 / 3); seed 0 đạt 0,6622 ở bước 999 |
| M0 nb28 so với nb26 | lệch lớn nhất 0 |

Cấu hình đáng chú ý: `CFG["data"].update(ct_max_queries=0, vdr_max_queries=30000)` ([build_mmdocir_notebooks.py:623](../build_mmdocir_notebooks.py#L623)). Code cũ có 2 nguồn train (ColPali train set, VDR). Ở đây nguồn ColPali đặt 0, dữ liệu MMDocIR đi vào nhánh mang tên kỹ thuật "vdr". Vì vậy log in `val_ct = NaN` là bình thường.

**Kết quả trên bộ test** (1.658 câu, thang 0–100; TB4 = trung bình điểm từng câu của 4 seed):

| | M0 | QT-MMD | Δ | CI95 theo tài liệu | Thắng / thua / hoà |
|---|---|---|---|---|---|
| nDCG@10, TB4 | 76,07 | 76,34 | +0,27 | [−0,21; +0,75] | 276 / 279 / 1.103 |
| nDCG@10, seed 0 / 1 / 2 / 3 | | | +0,07 / +0,23 / +0,19 / +0,57 | seed 3: [−0,01; +1,16] | |
| Recall@1 / 3 / 5 macro, TB4 | 56,9 / 76,9 / 83,3 | 57,7 / 76,3 / 83,4 | | | |
| Hit@1 micro, TB4 | 62,48 | 62,77 | +0,29 | [−0,85; +1,42] | 105 / 102 / 1.451 |

- Tiêu chí đặt trước (Δ ≥ +0,50 và cận dưới CI > 0) **chưa đạt** ở ColSmol, giống 2 backbone còn lại (0/3).
- Slide 10 dùng seed 3 (seed có nDCG@10 test cao nhất): nDCG 76,07 → 76,64 (+0,57), Recall macro @1 / @3 / @5 thay đổi +1,60 / −0,58 / −0,41.
- So với kính cũ trên cùng bộ test: QT-MMD TB4 − QT cũ = **+0,61 [+0,14; +1,14]** nDCG@10. Đây là phép so duy nhất có CI hoàn toàn dương ở ColSmol. Nhưng hai lần train khác cả dữ liệu, số seed và cách chọn checkpoint, nên chưa quy hết mức tăng cho dữ liệu.

**Theo loại bằng chứng** (TB4 − M0, nDCG@10):

| Nhóm | Câu | Δ | CI95 | Thắng / thua / hoà |
|---|---|---|---|---|
| Bảng | 451 | **+1,39** | **[+0,57; +2,23]** | 89 / 58 / 304 |
| Biểu đồ / hình | 492 | −0,12 | [−1,02; +0,76] | 79 / 99 / 314 |
| Chữ | 544 | −0,51 | [−1,51; +0,33] | 62 / 93 / 389 |
| Thông tin tài liệu | 153 | +0,62 | [−1,80; +3,13] | 42 / 27 / 84 |
| Không ghi | 18 | +3,27 | [−2,99; +9,59] | 4 / 2 / 12 |

Nhóm Bảng của ColSmol là ô duy nhất trong 3 backbone có cận dưới CI dương. Hướng thay đổi ở nhóm Bảng dương ở cả 3 backbone. Đây là bảng mô tả nhiều phép so (xem mục 3.5).

Tổng hợp 3 backbone: [KET_QUA_NB28_MMDOCIR.md](../KET_QUA_NB28_MMDOCIR.md).

---

## 5. Việc 4: Phân tích trang sai lặp lại (recurring false positives)

Tài liệu chính: [MMDOCIR_NB28_H2_TRANG_SAI_LAP.md](../MMDOCIR_NB28_H2_TRANG_SAI_LAP.md), danh sách câu: [MMDOCIR_NB28_H2_TRANG_SAI_LAP.csv](../MMDOCIR_NB28_H2_TRANG_SAI_LAP.csv) (405 dòng, `qidx` đếm từ 0, số trang hiển thị đếm từ 1). Trong `local_tools/` chưa có script riêng cho phân tích này.

**Câu hỏi:** có những trang sai mà MaxSim **lặp đi lặp lại** xếp cao cho nhiều câu trong cùng tài liệu không (ví dụ trang mục lục, trang bìa, trang tổng hợp có rất nhiều chữ)? Nếu có, QT có đẩy chúng xuống không? Đây là cách kiểm giả thuyết TM2 (lọc nhiễu, slide 4) ở mức trang.

### Bước 5.1: Luật nhận diện (chỉ dùng M0 và nhãn, không dùng điểm QT)

1. Với từng backbone, từng câu: lấy các trang nằm trong **top 3 của M0** nhưng **không phải trang đúng**.
2. Đánh dấu trang đó nếu nó cũng sai và nằm trong top 3 ở **ít nhất 2 câu khác** cùng tài liệu (bỏ câu hiện tại; gộp các câu trùng chữ sau khi viết thường và chuẩn hoá khoảng trắng).
3. Chọn câu nếu **cùng một trang** được đánh dấu ở **ít nhất 2/3 backbone**.

Kết quả: **405 / 1.658 câu (24,43%)**, 72 tài liệu, 10 lĩnh vực, 523 cặp câu – trang sai, 155 trang khác nhau. Riêng tài liệu `news_combined.pdf` đóng góp 97/405 câu.

Checkpoint: `best` theo val, seed chọn theo nDCG@10 test như slide (ColQwen2.5 seed 2, ColPali seed 1, ColSmol seed 3).

### Bước 5.2: Điểm trên 405 câu (ColSmol)

| Thước đo | M0 → QT | Δ | Thắng / hoà / thua | CI95 |
|---|---|---|---|---|
| nDCG@10 | 74,33 → 74,87 | +0,54 | 60 / 294 / 51 | [−0,52; +1,92] |
| Recall@1 | 55,39 → 55,82 | +0,43 | 13 / 379 / 13 | [−1,39; +2,98] |
| Recall@3 | 74,81 → 74,65 | −0,16 | 13 / 379 / 13 | [−2,57; +3,15] |
| Recall@5 | 83,16 → 82,42 | −0,74 | 9 / 383 / 13 | [−2,53; +1,91] |

Hai backbone còn lại (nDCG@10): ColQwen2.5 +0,67, ColPali +0,16. Cả 3 CI đều chứa 0.

### Bước 5.3: Theo dõi từng cặp câu – trang sai

Cố định 523 cặp, xem hạng của trang sai thay đổi thế nào sau QT:

| Backbone | Tụt hạng | Giữ hạng | Lên hạng | Rời top 3 | Mới vào top 3 |
|---|---|---|---|---|---|
| ColQwen2.5 | 73 | 398 | 52 | 23 | 10 |
| ColPali | 66 | 395 | 62 | 25 | 8 |
| **ColSmol** | **117** | **326** | **80** | **54** | **16** |

ColSmol là backbone mà QT làm thay đổi hạng nhiều nhất.

### Bước 5.4: Phép so công bằng: cùng hạng xuất phát

Trang đang ở top 3 thì dễ tụt hơn dễ lên (không còn nhiều chỗ để lên). Vì vậy phải so trang sai lặp với **trang sai khác cùng hạng M0 ban đầu**. Tỉ lệ bị QT đẩy xuống ở ColSmol:

| Hạng M0 | Trang sai lặp | Trang sai khác |
|---|---|---|
| 1 | 48/159 (30,2%) | 139/463 (30,0%) |
| 2 | 99/342 (28,9%) | 277/1.012 (27,4%) |
| 3 | 100/328 (30,5%) | 396/1.174 (33,7%) |

Trên cả 3 backbone, trang lặp bị đẩy xuống nhiều hơn chỉ ở **4/9** tổ hợp backbone × hạng. Kết luận: **chưa thấy QT ưu tiên loại trang sai lặp một cách nhất quán.** Bằng chứng cho TM2 còn hạn chế (đúng như slide 12).

### Bước 5.5: Giao với nhóm Bảng và độ nhạy (ColSmol, nDCG@10)

| Nhóm | Câu | M0 → QT (Δ) |
|---|---|---|
| Lặp và có bảng | 137 | 77,56 → 79,51 (+1,96) |
| Lặp và không bảng | 268 | 72,67 → 72,49 (−0,18) |
| Bảng ngoài luật lặp | 314 | 73,17 → 74,59 (+1,42) |
| Khác (ngoài cả hai) | 939 | 77,80 → 78,09 (+0,29) |
| Lặp, bỏ riêng `news_combined.pdf` | 308 | 77,19 → 77,93 (+0,74) |

Nhận xét: phần dương của nhóm lặp ở ColSmol chủ yếu đến từ các câu **có bảng**. Phần lặp không có bảng gần như không đổi.

Các phép kiểm thêm:

- **Đổi ngưỡng** (top k, số câu khác tối thiểu): Δ của ColSmol dương ở mọi ngưỡng trong bảng của tài liệu. Ví dụ top 3 + ≥ 1 câu khác: 832 câu, +0,08; top 5 + ≥ 2: 810 câu, +0,61. Kết quả không chỉ đúng ở một ngưỡng duy nhất.
- **Chọn bằng chính backbone được chấm:** ColSmol 541 câu, +0,49. **Chọn bằng 2 backbone còn lại** (để tránh chọn theo lỗi của chính model đang chấm): 243 câu, +0,63.

### Bước 5.6: Ví dụ thật, qidx 424

Câu hỏi hỏi ngày ở đầu trang 1. Trang 3 là trang sai lặp (cũng lọt top 3 M0 ở các câu 425 và 426 trên ColSmol). Trên ColSmol, trang sai tụt từ hạng 1 xuống 3 và trang đúng lên từ hạng 14 lên 1. Trên ColPali, trang sai giữ hạng 10 nhưng trang đúng vẫn lên từ 5 lên 1. Bài học: điểm của câu có thể tăng mà trang sai đang theo dõi không đổi hạng, nên "điểm câu tăng" không chứng minh "QT khử trang nhiễu".

**Kết luận của phân tích:** cả 3 Δ nDCG trên 405 câu đều dương nhưng CI chứa 0; Recall không tăng đồng đều; tác động phụ thuộc phần giao với nhóm Bảng. Chưa đủ cơ sở để nói QT khử nhiễu ở mức patch.

---

## 6. Việc 5: Kiểm thử demo

**App làm gì** (theo [HUONG_DAN_APP_QT.html](../HUONG_DAN_APP_QT.html), mục 1 và 5):

1. **Lập chỉ mục (một lần):** PDF → ảnh từng trang (PyMuPDF, khoảng 150 dpi) → encoder → lưu vector trang dạng phẳng (`pages_emb.npy`, `pages_off.npy`) + metadata.
2. **Mỗi câu hỏi:** encode câu hỏi → M0 chấm toàn kho, lấy top-100 → kính QT sinh T, chấm lại 100 trang → trả về top-k kèm thay đổi hạng.
3. Có thể thêm: đưa 1–3 trang đầu cho một mô hình thị giác – ngôn ngữ để viết câu trả lời.

**Danh sách kiểm tra app chạy đúng** (mục 11 của tài liệu app):

| # | Kiểm gì | Đạt khi |
|---|---|---|
| 1 | Encoder đã áp adapter | `bl.Encoder` khởi tạo không lỗi. Nạp sai adapter với transformers 5.14.1 thì model âm thầm chạy bản base |
| 2 | Không có NaN | ColQwen phải chạy bf16 (fp16 cho NaN / Inf trên GPU L4) |
| 3 | Nạp `initial.pt` (T = I) | Thứ tự QT trùng hoàn toàn M0 trên top-100 |
| 4 | Checkpoint đã train thật sự đổi thứ hạng | Với vài chục câu, có câu mà thứ tự khác M0 |
| 5 | Tái lập một corpus | QT − M0 cùng cỡ với số đo của dự án trên corpus đó |

Lỗi hay gặp: quên `net.eval()` (dropout làm điểm đổi giữa các lần chạy); sai nhãn loại token câu hỏi; dùng checkpoint của model này cho embedding của model khác (vẫn ra số nhưng vô nghĩa).

**Demo trong slide (slide 13–14):**

- Bộ tài liệu demo: 24 trang từ 2 báo cáo phát triển bền vững. Backbone ColQwen2.5, QT xếp lại.
- Câu hỏi: *"How much did McDonald's reduce virgin fossil fuel-based plastic in Happy Meal toys by the end of 2023 compared to 2018?"*
- Kết quả đầu tiên mở trang 21 của báo cáo McDonald's. QT đưa trang 17 của báo cáo RBI từ hạng 4 lên hạng 3. Qwen2.5-VL trả lời 63,7%.

Ghi chú: trong thư mục dự án không có code của app demo, nên mục này dựa vào tài liệu app và slide. Câu demo là ví dụ minh hoạ, không phải phép đo trên bộ test.

---

## 7. Tự kiểm tra sau khi đọc

1. Vì sao điểm QT ở checkpoint khởi tạo bằng đúng M0? Phép kiểm nào trong nb26 dựa vào tính chất này?
2. Câu có 3 trang đúng, hạng 1 là trang đúng. Recall@1 và Hit@1 bằng bao nhiêu?
3. Vì sao bootstrap theo tài liệu chứ không theo câu? Nhóm "Tin tức" gặp vấn đề gì?
4. Macro và micro khác nhau thế nào? Khi nào hai số lệch nhau nhiều?
5. Vì sao chặn cả tài liệu train khi chỉ một trang gần trùng test? Vì sao bỏ qua trang trắng?
6. Vì sao `val_ct = NaN` trong log nb28 không phải lỗi?
7. Trong phân tích trang sai lặp, vì sao phải so với trang sai khác **cùng hạng ban đầu**?
8. Vì sao chọn câu bằng 2 backbone còn lại lại là phép kiểm hữu ích?
9. ColSmol nDCG@10 TB4 +0,27, seed 3 +0,57. Slide dùng số nào, và tiêu chí đặt trước dùng số nào?

Gợi ý đáp án nằm ở các mục 1.1, 3.1, 3.3, 3.2, 4.2, 4.3, 5.4, 5.5 và 4.3.

## 8. Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| Backbone | Model gốc đóng băng (ColQwen2.5-v0.2, ColPali v1.3, ColSmol-256M) |
| M0 / MaxSim | Cách chấm gốc của ColPali: mỗi token câu hỏi lấy patch giống nhất |
| QT | Kính T riêng theo câu, giữ nguyên câu hỏi |
| QMVU | QT + sửa vector câu hỏi |
| τ (temperature) | Nhiệt độ trong loss lúc train; app và lúc chấm không dùng τ |
| best / last | Checkpoint có val cao nhất / checkpoint ở bước cuối |
| TB4 | Trung bình điểm từng câu của 4 seed |
| CI95 theo cụm | Khoảng tin cậy bootstrap, bốc mẫu theo tài liệu |
| Hard negative / semi-positive | Trang sai khó / trang gần đúng dùng trong loss |
| BEIR | Định dạng corpus / queries / qrels dùng chung cho các benchmark truy hồi |
