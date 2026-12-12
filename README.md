# QT: kính chiếu riêng từng câu hỏi cho truy hồi multi-vector (ColPali / ColQwen / ColSmol) trên ViDoRe v3

**Demo web RAG** · [Hướng dẫn chạy](demo/README.md) · [Notebook 24 để import vào Kaggle](notebooks/24_quari_rag_kaggle.ipynb). Bản Kaggle dùng ColQwen2.5-v0.2, QT tùy chọn và vLLM trên ảnh trang. Dữ liệu mẫu là ViDoRe **v2**, tách biệt với các thí nghiệm v3 bên dưới.

Repo này chứa các notebook Kaggle của project. Ý tưởng lấy từ **QuARI** (arXiv 2505.21647): một hypernetwork nhỏ (khoảng 3,7
triệu tham số) đọc câu hỏi và sinh ra một phép chiếu tuyến tính **T riêng cho câu hỏi đó**. Phép chiếu này được áp lên vector
của trang tài liệu trước khi chấm điểm. QuARI gốc làm cho model single-vector (CLIP / SigLIP). Ở đây mình đưa sang model
**multi-vector** chấm bằng MaxSim (ColQwen2.5-v0.2, ColPali v1.3, ColSmol-256M), cho bài *câu hỏi văn bản → trang tài liệu*
trên **ViDoRe v3** (8 corpus, câu hỏi 6 ngôn ngữ).

## Thuật ngữ

| Tên | Nghĩa |
|---|---|
| **M0** | Model gốc, chấm bằng MaxSim, không có hypernetwork. Mọi so sánh đều so với M0 chấm trong cùng pipeline. |
| **QT** | Biến thể chính: hypernetwork **chỉ sinh T** (câu hỏi giữ nguyên, q′ = q), τ = 0,07. Điểm trang = (1/m) Σᵢ maxⱼ cos(qᵢ, T·dⱼ). Tên lần chạy: `QT_tau07_s0`. |
| **TA** | Đối chứng: một T **dùng chung** cho mọi câu hỏi, học được. |
| **QMVU** | Bản đầy đủ, sinh cả q′ lẫn T. Ở đây chỉ xuất hiện như bước chuẩn bị và làm biến thể so sánh trong nb18. |

**Chỗ khác QuARI:** multi-vector + MaxSim; hạng 128 thay vì 64; khởi tạo T = I (nên lúc bắt đầu train, điểm đúng bằng M0);
batch 32 thay vì 320; thêm hard negative; dữ liệu train nhỏ hơn paper nhiều. Backbone luôn đóng băng, chỉ train hypernetwork.

## Thứ tự chạy

```
10 → 11 → 12 (×3 model) → 13 (×3) → 15 → 18 (×3) → 19 → 22 → 23
```

Mỗi notebook đã nhúng sẵn code Python cần dùng: cell `%%writefile` ghi `vidore_bl.py`, `qmv_update.py`… vào
`/kaggle/working/bl_src/`. Vì vậy không cần cài thêm gì ngoài các input liệt kê bên dưới. Output của notebook trước được gắn
vào notebook sau qua **Add Input → tab Notebooks**.

**Môi trường:** Kaggle, GPU L4 ×4, **Internet OFF** (trừ nb10). Thư viện cố định, cài offline từ wheels:
`colpali-engine==0.3.18`, `transformers==5.14.1`, `peft==0.20.0`.

**Kaggle Datasets cần có** (tự chuẩn bị; notebook tự tìm theo tên dưới `/kaggle/input`):

| Dataset | Nội dung |
|---|---|
| `qb-offline-core` | `wheels/`, ColQwen2.5 (base + adapter v0.2), corpus `vidore_v3_hr` |
| `qb-offline-eval` | 7 corpus ViDoRe v3 còn lại (finance_en, finance_fr, computer_science, energy, industrial, pharmaceuticals, physics) |
| `qb-offline-train` | ColPali train set (parquet) |
| `qb-offline-vdr` | `llamaindex/vdr-multilingual-train`, phần tiếng Anh |
| `colpali-colsmol` | Output nb10: trọng số ColPali v1.3 + ColSmol-256M |

## Từng notebook

Thời gian ghi trong bảng là thời gian đo được ở lần chạy thật của project (GPU L4 ×4).
Note: Cái nào có bước chuẩn bị cho qt tức là chỉ lấy kết quả ở đó cbi cho qt chứ ko dùng qmvu:

| Notebook | Tác dụng | Cần gắn | Phần cứng / thời gian |
|---|---|---|---|
| `10_vidore_v3_models_download_online` | Tải trọng số ColPali v1.3 và ColSmol-256M, lưu thành output để làm dataset `colpali-colsmol`. | — | CPU, **Internet ON** |
| `11_vidore_v3_baselines_offline` | Chạy 3 model gốc (M0) theo cách chấm của MTEB trên 8 corpus × 6 ngôn ngữ, so với Bảng 1 / 9 / 10 của paper ViDoRe v3. Lưu embedding và **top-100 ứng viên** của mỗi câu hỏi; các bước sau xếp hạng lại 100 ứng viên này. | core, eval, colpali-colsmol | GPU, 2,28 giờ |
| `12_qmvu_encode_{colqwen,colpali,colsmol}` | Chọn dữ liệu train (ColPali train + VDR tiếng Anh; bỏ cả nhóm tài liệu nếu trùng ảnh hoặc câu hỏi với ViDoRe v3), encode trang + câu hỏi bằng model tương ứng. Mỗi model một notebook. | core, eval, train, vdr, (colpali-colsmol cho ColPali / ColSmol) | GPU |
| `13_qmvu_train_eval_{colqwen,colpali,colsmol}` | **Bước chuẩn bị cho QT:** tạo tài nguyên train (cơ sở PCA, đào hard negative / semi-positive, tập val). nb18 dùng lại các tài nguyên này. Notebook này cũng train và chấm bản QMVU cũ (τ = 0,02), nhưng kết quả đó không dùng cho QT. | core, eval, output nb12 cùng model, output nb11 | GPU, khoảng 1,2 giờ |
| `15_qmvu_winloss_analysis` | **Bước chuẩn bị cho QT:** tạo bảng theo từng câu hỏi gồm điểm M0, cụm câu hỏi (6 bản dịch + các câu có cùng trang đúng, dùng cho khoảng tin cậy) và đặc trưng câu / trang. nb18 và nb22 đọc bảng này. Phần phân tích thắng / thua của notebook này là cho QMVU cũ. | core, eval, colpali-colsmol, output nb11, output nb13 của cả 3 model, (output nb12) | GPU, 1,13 giờ |
| `18_qmvu_tau_qt_{colqwen,colpali,colsmol}` | **Train QT.** 4 GPU train song song 4 biến thể, đều seed 0: `QT_tau07_s0` (biến thể chính), `QT_tau02_s0`, `QMVU_tau07_s0`, `TA_tau07_s0`. Chấm checkpoint best + last trên ViDoRe v3, CI bootstrap theo cụm câu hỏi, chẩn đoán T. Lưu điểm từng câu. | core, eval, output nb12 + nb13 cùng model, output nb11, output nb15 | GPU, 1,4–2 giờ mỗi model |
| `19_qmvu_eval_nb18` | Đánh giá output nb18 của mọi model được gắn: Bảng 1 / 9 / 10, nhiều thước đo (Hit@1, MRR, nDCG, Recall…), theo ngôn ngữ, thắng / thua theo câu, so với nhiễu cùng cỡ; kết luận từng model và gộp 3 model. | core, eval, output nb11, output nb15, output nb18 của từng model | CPU, vài phút |
| `22_qt_subset_3models` | Tìm **tập con** câu hỏi mà QT τ0,07 thắng M0 nhiều hơn thua ở **cả 3 model**: ghép các luật 1–2 điều kiện trên metadata không phụ thuộc model (loại trang, loại câu hỏi, mật độ chữ số / bảng, ngôn ngữ, corpus…), theo 3 mức A / B / C. Có đối chứng đổi dấu, và xuất tập con theo định dạng ViDoRe v3 (queries + qrels). Tập chính là `nd10_C_all` (8.661 / 14.514 câu, 30 luật). Lưu `per_query22.pkl` (điểm từng câu) và `questions22.pkl` (đặc trưng từng câu). | core, eval, output nb15, output nb18 của cả 3 model, (output nb11 nếu notebook báo thiếu) | CPU, khoảng 8 phút |
| `23_nd10C_themes` | Chia tập `nd10_C_all` thành 4 nhóm chủ đề: con số / bảng; nội dung không phải chữ; vùng bằng chứng sát mép trên / dưới; khác. Tính điểm từng nhóm: Hit@1, nDCG@10, Δ so với M0, CI theo cụm, thắng / thua / hoà, mức A / B / C ở cả 3 model. | chỉ output nb22 | CPU, dưới 1 phút |

**Mức A / B / C** (dùng ở nb22, nb23), xét ở cả 3 model:
- **A:** số câu thắng > số câu thua;
- **B:** thắng ≥ 1,5 × thua;
- **C:** đạt A và cận dưới của CI95 bootstrap theo cụm > 0.

Thắng / thua tính theo dấu của Δ = QT − M0 ở từng câu.

## Ghi chú

- Phần chọn tập con (nb22, nb23) được làm **sau khi** xem kết quả. Khi trích số trên tập con, nên kèm số trên toàn bộ bộ test
  (nb19).
- Lần chạy ColQwen của nb13 dùng bản code cũ hơn (cách chọn checkpoint VERSION 1). Notebook trong repo là bản mới nhất.
