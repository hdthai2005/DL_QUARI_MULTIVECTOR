# MMDocIR: cách test và train (viết lại 2026-12-14)

**Nguồn đã đọc:**
- paper arXiv 2501.08828 v3: nguyên văn từ phần abstract đến mục 5.2 và Bảng 1–6; phụ lục chưa đọc nguyên văn;
- dataset card trên HuggingFace của bộ Train và bộ Evaluation;
- README trên GitHub `mmdocrag/mmdocir`, và code chấm `search.py` / `metric_eval.py` (đã đọc trước đó);
- file nhãn tải về máy: số liệu ở mục 1–2 là **đếm thật** trên các file này.

**Cập nhật 14/12/2026** Đã chạy và kiểm tra [3 kết quả nb28 trên MMDocIR](KET_QUA_NB28_MMDOCIR.md). Khi làm tiếp chỉ xét MMDocIR theo yêu cầu của user. Phần dưới ghi lại thiết kế ban đầu của các notebook đã chạy.

**Chú thích:**
- **M0:** model gốc chấm bằng MaxSim.
- **QT:** kính chỉ có T riêng từng câu (q′ = q).
- 3 backbone (ColQwen2.5-v0.2, ColPali v1.3, ColSmol-256M) luôn đóng băng.
- Từ 2026-12-12 chỉ chạy QT. QMVU cũ τ0,02 giữ làm mốc so sánh.

---

## 1. MMDocIR có hai bài: tìm TRANG và tìm LAYOUT

| | Tìm trang (page-level) | Tìm layout (layout-level) |
|---|---|---|
| Đơn vị cần tìm | cả trang tài liệu | một phần tử trên trang: đoạn văn, tiêu đề, công thức, bảng, hình, biểu đồ |
| Nguồn đơn vị | 20.395 ảnh trang (`MMDocIR_pages.parquet`) | 170.338 layout do MinerU tách (`MMDocIR_layouts.parquet`); khoảng 7% nhãn được vẽ bbox bằng tay |
| Cách biểu diễn | ảnh trang (hoặc chữ OCR / chữ do VLM sinh) | ảnh cắt của layout, chữ OCR, hoặc chữ do VLM sinh |
| Nhãn đúng | 2.107 trang (`page_id`) | 2.638 layout (`layout_mapping`: số trang + bbox) |
| Thước đo của paper | Recall@1 / 3 / 5 | Recall@1 / 5 / 10; khớp layout dựa trên độ chồng bbox |
| ColPali (bản v1.1), macro / micro | R@1 53,0 / 52,7; R@3 74,7 / 75,0; R@5 80,8 / 81,0 | R@1 32,7 / 32,5; R@5 54,0 / 54,3; R@10 62,0 / 63,2 |

Bộ test chung cho cả hai bài: 313 tài liệu (trung bình 65,1 trang), 1.658 câu, 10 lĩnh vực. Abstract ghi 1.685 câu, nhưng
bảng số liệu và file nhãn đều là 1.658.

**→ Mình chỉ làm bài TÌM TRANG, không làm bài tìm layout.**

Lý do:
- Kính QT được train và thiết kế cho embedding **cả trang** (giống ViDoRe v3).
- Làm bài tìm layout thì phải encode thêm 170.338 ảnh cắt và cài cách chấm theo độ chồng bbox. Ngưỡng chồng mình **chưa
  tìm thấy** trong phần paper đã đọc.

Nếu muốn làm thêm bài tìm layout, đây là việc mới cần bạn quyết.

## 2. Bộ train: có bao nhiêu câu, mình lấy bao nhiêu

**Số câu theo paper (Bảng 4):** 73.843 câu / 6.878 tài liệu, từ 7 nguồn:

| Nguồn | Tài liệu | Câu |
|---|---|---|
| MP-DocVQA | 875 | 15.266 |
| SlideVQA | 2.011 | 11.066 |
| TAT-DQA | 163 | 15.814 |
| arXivQA | 1.579 | 12.314 |
| SciQAG | 1.197 | 4.976 |
| DUDE | 779 | 3.173 |
| CUAD | 274 | 11.234 |

Abstract lại ghi "173.843", số này mâu thuẫn với chính Bảng 4 của paper.

**File thật trên HuggingFace thì khác paper:** 7 file nhãn `annotations_top1_negative/*.jsonl`, tổng **65.319 câu**, với:
**không có CUAD**, **có Wiki-ss** (paper chỉ coi Wiki-ss là benchmark có sẵn), và ảnh trang nặng 49 GB.

| Nguồn | Câu (file HF) | Còn lại sau khi lọc | Mình lấy |
|---|---|---|---|
| ArxivQA | 10.838 | 9.003 | 4.615 |
| DUDE | 2.715 | 2.430 | 2.430 (lấy hết) |
| MP-DocVQA | 6.122 | 5.087 | 4.615 |
| SciQAG | 4.496 | 4.496 | 4.496 (lấy hết) |
| SlideVQA | 11.606 | 9.326 | 4.615 |
| TAT-DQA | 14.249 | 12.413 | 4.615 |
| Wiki-ss | 15.293 | 14.968 | 4.614 |
| **Tổng** | **65.319** | **57.723** | **30.000** (46% file HF, 52% số còn lại sau lọc) |

**Bước lọc** đã bỏ 45 câu trùng chữ với câu test MMDocIR, 5.430 câu cùng chữ nhưng khác trang đúng, và 2.121 câu lặp.

**Vì sao chỉ lấy 30.000 câu:** để **bằng cỡ dữ liệu train cũ** (nb12 / nb18: 30k câu, tối đa 36k trang). Như vậy, khi so với
QT cũ, phần khác nhau chỉ nằm ở *loại* dữ liệu, không ở *lượng* dữ liệu. Ổ `/kaggle/working` cũng chỉ có khoảng 20 GB.
Nếu muốn dùng hết 57.723 câu, cần đổi `max_queries` (và giới hạn trang), và thời gian encode sẽ tăng theo.

**Nhãn train chỉ ở mức trang:**
- Mỗi câu trong file HF có đúng 1 trang đúng và 1 trang negative (`positive_passages` / `negative_passages`, gồm `doc_name` +
  `page_id`).
- Paper nói 4 nguồn có thêm nhãn layout (TAT-DQA, arXivQA, SciQAG, DUDE), nhưng file nhãn trên HF **không có** nhãn layout.
  Parquet ảnh trang có cột `layouts` (bbox của MinerU), nhưng mình không dùng.
- Script mẫu `train_dataset.py` của tác giả mặc định đọc 6 nguồn và **không có MP-DocVQA**; mình dùng cả 7 file có trên HF.
- Code train của tác giả ghi "coming soon", chưa công bố.

## 3. Giai đoạn 1: chỉ test kính đã train (nb25 → nb26)

**Cách chấm theo code gốc của MMDocIR:**
- Mỗi câu chỉ tìm trong các trang **của tài liệu chứa nó** (`encoded_page[start:end+1]`), trung bình khoảng 65 trang.
- Recall@k = (số trang đúng nằm trong top-k) / (số trang đúng), với k = 1, 3, 5.
- Báo cả **macro** (trung bình đều 10 lĩnh vực) và **micro** (trung bình mọi câu).
- Thêm nDCG@10 và Hit@1 cho giống phần ViDoRe.

**Phương pháp được chấm:** encode toàn bộ 20.395 trang và 1.658 câu một lần (như nb11), rồi chấm:

| Phương pháp | Lấy từ | Checkpoint |
|---|---|---|
| M0 | kính T = I, chấm cùng đường với các kính khác | — |
| QT τ0,07 | output nb18 | `best` và `last`; checkpoint chính: ColQwen `last`, ColPali / ColSmol `best` |
| QMVU cũ τ0,02 (3 seed và trung bình) | output nb13, nếu gắn | checkpoint chính |

**Notebook in ra:**
- bảng kiểu Bảng 5 của paper;
- Δ so với M0, có CI95 bootstrap **theo cụm tài liệu**;
- Δ theo loại bằng chứng (Bảng 451 câu, Biểu đồ / hình 492, Chữ 544, meta-data 153, không ghi 18) và theo lĩnh vực;
- số trang / câu trùng khớp chính xác với dữ liệu train cũ.

**So với paper chỉ gần đúng**, vì paper dùng ColPali **v1.1** và ColQwen2 v1.0, không có ColSmol.

## 4. Giai đoạn 2: train trên MMDocIR rồi test (nb27 → nb28)

**Chọn dữ liệu (nb27):**
- Lấy 30.000 câu như mục 2.
- **Chặn trang gần trùng với bộ test** (cả MMDocIR lẫn ViDoRe v3):
  - mỗi trang thu về ảnh xám 32×32 rồi so cos ≥ 0,99; trang gần trắng không xét;
  - trùng thì bỏ **cả tài liệu**;
  - không so byte được, vì ảnh train là PNG khoảng 1551×2000 còn ảnh test là JPEG 612×792;
  - đã hiệu chỉnh trên ảnh thật: cùng một trang khi đổi độ phân giải hoặc nén vẫn cho cos ≥ 0,996.
- Paper MMDocIR không kiểm trùng giữa train và test.
- Thu nhỏ ảnh về cạnh dài 1024 px, JPEG q90, để vừa ổ Kaggle.

**Train (nb28):** cùng code và cấu hình với nb18, chỉ thay dữ liệu.
- Kính **QT τ0,07**, 4 lần train = seed 0, 1, 2, 3.
- Batch 32, toàn bộ là câu MMDocIR.
- Mỗi câu có 7 negative khó và 2 semi-positive. Negative khó gồm trang anh em, negative có sẵn của MMDocIR, và trang M0 xếp
  hạng 4..100.
- 5.000 bước, AdamW lr 1e-5 → 2e-7. Val 5% chia theo tài liệu; checkpoint chính là `best.pt`.

**Khác cách paper tự train model của họ (Col-Phi3 / DPR-Phi3, train cả backbone Phi3-Vision):**
- Mình **giữ backbone đóng băng** và chỉ train kính.
- Phần còn lại lấy từ tóm tắt phụ lục C, **chưa đọc nguyên văn**: batch 64, 1 epoch, 1 trang đúng + 1 negative khó.

**Test sau khi train:**
- MMDocIR: tìm trang như giai đoạn 1, dùng lại embedding của nb26.
- ViDoRe v3: Bảng 1 / 9 / 10, rerank top-100 của nb11, CI theo cụm câu hỏi (cần output nb15).
- So "QT-MMD trung bình 4 seed" với M0, với QT cũ (nb18) và với QMVU cũ τ0,02.

**Tiêu chí đặt trước (QT-MMD TB 4 seed − M0, nDCG@10):**
- **MMDocIR:** ĐẠT nếu Δ ≥ +0,5 và cận dưới CI > 0; HẠI nếu cận trên CI < 0; ngược lại là KHÔNG ĐẠT.
- **ViDoRe Bảng 1:** ĐẠT nếu Δ ≥ +0,5, cận dưới CI > 0 và thắng ≥ 4/8 corpus.
- Các phép so khác chỉ để mô tả. Kết luận chung cần ≥ 2/3 model.
- Không có TA, nên "ĐẠT" chỉ có nghĩa là QT hơn M0.

## 5. Thứ tự chạy trên Kaggle (thời gian chỉ là ước lượng, tính cho L4 ×4)

| Notebook | Chạy | Ước lượng |
|---|---|---|
| nb25: tải bộ test (chỉ phần trang), đổi sang dạng BEIR | CPU, Internet ON | 15–45 phút |
| nb26 ×3 (ColQwen / ColPali / ColSmol) | GPU, offline | 0,9 / 0,4 / 1,2 giờ |
| nb27: chọn dữ liệu train | CPU, Internet ON | 1–2,5 giờ |
| nb28 ×3 | GPU, offline | 3–4,5 / 2–3 / 3,5–5 giờ |

- ColPali / ColSmol **bắt buộc** gắn dataset `colpali-colsmol`.
- Chạy trên 1 GPU (RTX 6000) hoặc T4 ×2 vẫn được, nhưng chậm hơn và các ước lượng trên không còn đúng.

## 6. Chỗ lệch cần nhớ khi viết

- **Chỉ làm bài tìm trang.** Không so được với Bảng 6 (tìm layout) của paper.
- **Dữ liệu train là bản trên HF**: 65.319 câu, có Wiki-ss, không có CUAD. Paper ghi 73.843 câu. Mình lấy 30.000 câu
  chia đều 7 nguồn.
- Lệch so với QuARI: kính QT không đổi q (q′ = q); multi-vector MaxSim; batch 32 thay vì 320; dữ liệu nhỏ hơn.
- Ảnh train đã thu nhỏ; kiểm trùng train / test chỉ là gần trùng theo hình.
- Model khác bản paper dùng, nên số tuyệt đối không so trực tiếp với paper.
