# Phân công 6 người theo pipeline · QMVU τ0,07 và QT τ0,07

**Bài toán.** Cho một câu hỏi bằng chữ, tìm trang tài liệu (ảnh) chứa bằng chứng. Mốc so sánh là **M0**: MaxSim gốc của mô
hình nền, không có hypernetwork. Nhóm thử hai kiến trúc hypernetwork, cùng nhiệt độ τ = 0,07:

| | QMVU | QT |
|---|---|---|
| Kính trang $T_q = UV^\top$ (128 × 128, riêng từng câu hỏi) | có | có |
| Sửa từng token câu hỏi $q'_i = \mathrm{normalize}(q_i + \Delta_i)$ | có | không ($q' = q$) |
| Tham số học | 3.689.600 | 3.590.400 |

Ba mô hình nền luôn đóng băng: ColQwen2.5, ColPali v1.3, ColSmol-256M. Có hai bộ dữ liệu, **không trộn dữ liệu, checkpoint hay
cách chấm giữa hai bộ**:
- **ViDoRe v3:** xếp lại 100 trang M0 lấy từ cả kho;
- **MMDocIR:** xếp hạng mọi trang trong tài liệu chứa câu hỏi.

## 1. Pipeline 6 khâu

```text
 K1 Dữ liệu ─────► K2 Encode + M0 ─────┐
   (Hòa)             (Mai)             ▼
                                   K4 Huấn luyện ─────► K5 Đánh giá ─────► K6 Phân tích + trình bày
 K3 Kiến trúc ─────────────────────►  (Quang)             (Tú)                (Thái)
   (Dũng)
```

- K3 làm song song với K1–K2 vì code mô hình không phụ thuộc dữ liệu.
- **Người ở khâu sau nghiệm thu đầu vào của khâu trước** (cột "Người nghiệm thu"). Bước cuối, Hòa đối chiếu sản phẩm của K6 với
  dữ liệu gốc.

| Khâu | Người chủ trì | Nhận từ khâu trước | Giao cho khâu sau | Người nghiệm thu |
|---|---|---|---|---|
| K1 Dữ liệu | **Hòa** | Dữ liệu gốc trên Kaggle | Danh sách câu / trang train, val, test có vân tay dữ liệu | Mai |
| K2 Encode + M0 | **Mai** | Danh sách của K1 | Vector trang / câu hỏi, top-100 của M0, điểm M0 | Quang, Tú |
| K3 Kiến trúc | **Dũng** | Không (song song) | Lớp `QMVU` (2 kiểu QMVU / QT), selftest "khởi tạo = M0" | Quang |
| K4 Huấn luyện | **Quang** | Vector K2 + mô hình K3 | Checkpoint `best.pt` / `last.pt` của từng lần chạy | Tú |
| K5 Đánh giá | **Tú** | Checkpoint K4 + vector test K2 | Bảng điểm từng câu + bảng tổng có CI95 | Thái |
| K6 Phân tích + trình bày | **Thái** | Bảng của K5 | Phân tích nhóm câu, hình, slide, báo cáo | Hòa |

## 2. Chi tiết từng khâu

### K1 · Dữ liệu (Hòa)

| | ViDoRe v3 | MMDocIR |
|---|---|---|
| Tập test | 8 corpus công khai × 6 ngôn ngữ = 14.514 lượt hỏi; 2.341 cụm câu hỏi (một câu + các bản dịch) | [NB25](notebooks/25_mmdocir_download.ipynb): 313 tài liệu, 1.658 câu, 20.395 trang, 10 lĩnh vực; kiểm thứ tự dòng, đổi sang định dạng BEIR, xuất `questions.pkl` |
| Tập train | NB12, phần chọn dữ liệu (`qmv_update.build_manifest`): ColPali train + VDR tiếng Anh, tối đa 15k câu mỗi nguồn, tối đa 36k trang, loại nhóm tài liệu trùng khớp chính xác với ViDoRe v3, val 5% chia theo tài liệu | [NB27](notebooks/27_mmdocir_train_select.ipynb): 30k câu chia đều 7 nguồn, chặn tài liệu gần trùng tập test (thumbnail 32 × 32, cos ≥ 0,99), thu nhỏ ảnh về 1024 px. Danh sách cuối: 29.929 câu (28.407 train, 1.522 val), 36.000 trang |
| Vân tay dữ liệu | `e7a69473…` | `190c3b8c…` |

- **Giao:** thư mục `mmdocir_beir/`, `mmdocir_train/` và `manifest.json` của từng bộ.
- **Kiểm tra trước khi giao:**
  - các số đếm khớp bảng trên;
  - 3 mô hình in **cùng một vân tay**;
  - mỗi câu test MMDocIR có trang đúng nằm trong phạm vi tài liệu của nó.
- **Code:** [mmdocir.py](baselines/mmdocir.py) (`convert_to_beir`), [mmdocir_train.py](baselines/mmdocir_train.py).

### K2 · Encode và mốc M0 (Mai)

| Việc | Notebook | Kết quả đã đo |
|---|---|---|
| Tải mô hình nền | [NB10](notebooks/10_vidore_v3_models_download_online.ipynb) | ColQwen2.5 có sẵn trong `qb-offline-core` |
| Encode test ViDoRe, lấy top-100 của M0 (24 tổ hợp = 3 mô hình × 8 corpus) | [NB11](notebooks/11_vidore_v3_baselines_offline.ipynb) | M0 Bảng 1 nDCG@10: 55,2 / 43,9 / 27,7 |
| Encode train ViDoRe | NB12 (`12_qmvu_encode_<model>`) | 30k câu, 36k trang (ColQwen 6,9 GB) |
| Encode test MMDocIR | NB26 (`26_mmdocir_eval_<model>`) | M0 nDCG@10 micro: 78,90 / 74,39 / 76,07 |
| Encode train MMDocIR | NB28 mục 5 (chạy trong lần train của K4) | 36.000 trang, 29.929 câu |

- Thứ tự số liệu ở mọi bảng: ColQwen2.5 / ColPali / ColSmol.
- **Giao:**
  - vector `bl/emb/…`, `qmvu_enc/<model>/train/`, `mmdocir_run/<model>/emb/`;
  - top-100 `bl/results/units/*.npz`.
- **Kiểm tra trước khi giao:**
  - M0 chấm bằng đường chấm của kính khớp M0 kiểu MTEB (nb13 ColQwen: 55,25 so với 55,24);
  - trên MMDocIR, M0 và MaxSim tích vô hướng cùng trang hạng 1 ở ≥ 98% câu.
- **Code:** [vidore_bl.py](baselines/vidore_bl.py) (`Encoder`, `maxsim_all`, `ndcg_at_k`).

### K3 · Kiến trúc QMVU / QT (Dũng)

- **Đường đi của câu hỏi:**
  1. token câu hỏi (m × 128) qua MLP (128 → 256), cộng thêm vị trí và loại token;
  2. ghép với 2 × 128 token U / V, đi qua Transformer 4 lớp (d = 256, 8 head, FFN 1024), lặp 4 vòng;
  3. các decoder sinh ra U, V (128 × 128) và Δ của câu hỏi;
  4. $T_q = UV^\top$.
- **Điểm trang:** $s = \frac1m\sum_i \max_j \cos(q'_i,\, T_q d_j)$, trong đó $T_q d_j$ được chuẩn hoá lại độ dài. QT giữ $q' = q$.
- **Khởi tạo:** U = V = cơ sở PCA và lớp cuối decoder bằng 0, nên ban đầu $T_q = I$ và điểm **đúng bằng M0**.
- **Giao:**
  - `qmv_update.selftest()` OK (khởi tạo = M0, biến thể QT giữ q′ = q);
  - sơ đồ [figures/qmvu_architecture.png](figures/qmvu_architecture.png) và mô tả [MO_TA_qmvu_architecture.md](figures/MO_TA_qmvu_architecture.md);
  - bảng các chỗ lệch so với QuARI: multi-vector, hạng 128 thay vì 64, khởi tạo T = I, token U/V không khởi tạo 0, σ = 0,1,
    batch 32, L = 4 là giả định.
- **Thêm:** đường chấm điểm của app demo ([HUONG_DAN_APP_QT.html](HUONG_DAN_APP_QT.html)).
- **Code:** [qmv_update.py](baselines/qmv_update.py) (`QMVU`, `build_net`, `sim_matrix`, `page_scores`).

### K4 · Huấn luyện (Quang)

- **Cấu hình chung của mọi lần chạy:**
  - mỗi bước 32 câu hỏi, mỗi câu so với 41 trang: 32 trang đúng trong batch + 7 hard negative + 2 semi-positive;
  - loss đối xứng (chiều câu hỏi → trang có mục tiêu mềm, chiều trang đúng → câu hỏi), τ = 0,07;
  - AdamW, lr 1e-5 → 2e-7 theo cosine, 5000 bước;
  - đo val mỗi 500 bước trên 1.024 câu; `best.pt` = bước có val cao nhất trong các bước đã train.
- **Các lần chạy:**

| Bộ dữ liệu | Notebook | QMVU τ0,07 | QT τ0,07 | Trạng thái |
|---|---|---|---|---|
| ViDoRe v3 | NB18 (`18_qmvu_tau_qt_<model>`) | `QMVU_tau07_s0` | `QT_tau07_s0` | Đã chạy cả 3 mô hình |
| MMDocIR | NB28 (`28_mmdocir_train_<model>`) | — | `MMD_QT_tau07_s0..s3` | Đã chạy cả 3 mô hình |
| MMDocIR | NB30 (`30_mmdocir_train_qmvu_<model>`) | `MMD_QMVU_tau07_s0..s3` | — | **Chưa chạy** |

- **Mốc lịch sử:** NB13 (QMVU τ0,02, 3 seed). NB18 còn có QT τ0,02 và TA: chỉ dùng để giải thích vì sao chọn τ = 0,07.
- **NB30:**
  - dùng lại dữ liệu đã encode và tài nguyên train của NB28: gắn output NB28 + NB26 cùng mô hình;
  - chạy được trên RTX 6000 một card: 4 seed chạy song song trên cùng card (`RUNS_PER_GPU = 4`), báo hết bộ nhớ thì đặt 2.
- **Giao:** thư mục `qmvu_runs/<model>/runs/<tên>/` gồm `best.pt`, `last.pt`, `final.json` và log; kèm bảng "bước của best +
  val" cho từng lần chạy.
- **Kiểm tra trước khi giao:**
  - `best.pt` không phải bước khởi tạo;
  - vân tay dữ liệu đúng như K1;
  - checkpoint QMVU có decoder q′ khác 0, QT thì không.
- **Code:** [qmv_update.py](baselines/qmv_update.py) (`build_resources`, `TrainData`, `loss_fn`, `train_worker`). Loss xem
  [MO_TA_qmvu_loss_vs_quari.md](figures/MO_TA_qmvu_loss_vs_quari.md).

### K5 · Đánh giá (Tú)

| | ViDoRe v3 | MMDocIR |
|---|---|---|
| Cách chấm | Xếp lại top-100 của M0 | Xếp hạng mọi trang trong tài liệu của câu hỏi (như paper) |
| Thước đo | nDCG@10 (gain tuyến tính, nhãn 1 / 2), Hit@1; Bảng 1 / 9 / 10 | Recall@1/3/5 (macro theo 10 lĩnh vực, micro theo câu), nDCG@10, Hit@1, MRR |
| CI95 | Bootstrap theo cụm câu hỏi | Bootstrap theo tài liệu, 2.000 lần |
| Notebook / code | NB18 + [NB19](notebooks/19_qmvu_eval_nb18.ipynb), [nb19_tau07_report.py](local_tools/nb19_tau07_report.py) | NB26, NB28 mục 8, [NB29](notebooks/29_mmdocir_eval_qmvu07.ipynb), NB30 mục 7, [mmdocir.py](baselines/mmdocir.py) |

- **Tiêu chí đặt trước** (Δ so với M0, nDCG@10):
  - **ĐẠT:** Δ ≥ +0,5 điểm và cận dưới CI95 > 0;
  - **HẠI:** cận trên CI95 < 0;
  - còn lại là **KHÔNG ĐẠT**.
  - Kết luận chung cần ≥ 2/3 mô hình.
- **Số đã có trên MMDocIR** (Δ nDCG@10 micro so với M0):

| Phương pháp | ColQwen2.5 | ColPali | ColSmol | Nguồn |
|---|---:|---:|---:|---|
| QT train MMDocIR, TB 4 seed | +0,27 | −0,20 | +0,27 | [KET_QUA_NB28_MMDOCIR.md](KET_QUA_NB28_MMDOCIR.md) |
| QMVU τ0,07 train ViDoRe, seed 0 (không train MMDocIR) | +0,00 | −0,25 | +0,14 | `resultsnb29/` (CI chứa 0 ở cả 3) |
| QMVU train MMDocIR, TB 4 seed | chờ NB30 | | | |

- **Số ViDoRe hiện hành:** [results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và
  [SO_LIEU_V4_2000.md](SO_LIEU_V4_2000.md). Có tập đầy đủ 14.514 lượt và tập B 12.498 lượt; **tập B được chọn sau khi xem kết
  quả QT**, mọi bảng dùng B phải ghi rõ điều này.
- **Giao:**
  - bảng điểm từng câu (`*.pkl`) và bảng tổng (`summary.json`) cho từng mô hình;
  - một bảng gộp QMVU / QT × 2 bộ dữ liệu.
- **Kiểm tra trước khi giao:**
  - M0 chấm lại phải khớp số cũ: NB29 khớp NB26, lệch 0;
  - ghi rõ seed và checkpoint của từng dòng. Nếu chỉ đưa một seed lên slide thì ghi seed nào và chọn theo tiêu chí gì.

### K6 · Phân tích và trình bày (Thái)

- **ViDoRe, theo nhóm câu hỏi:**
  - nhóm con số / bảng, nhóm không phải chữ và nhóm còn lại ([NB22](notebooks/22_qt_subset_3models.ipynb),
    [NB23](notebooks/23_nd10C_themes.ipynb), các file `local_tools/nb22_local*.py`);
  - cách lập tập B ([v4_2000_report.py](local_tools/v4_2000_report.py)).
- **MMDocIR:**
  - theo loại bằng chứng (Bảng 451, Biểu đồ / hình 492, Chữ 544, meta 153 câu);
  - trang sai lặp ([MMDOCIR_NB28_H2_TRANG_SAI_LAP.md](MMDOCIR_NB28_H2_TRANG_SAI_LAP.md)).
- **Giải thích vì sao chọn τ = 0,07:** chuỗi NB16–NB19 (τ = 0,02 làm q′ lệch xa q và nén mọi điểm; τ = 0,07 bỏ được đường vòng
  này).
- **Hình và slide:**
  - script `figures/draw_*.py` và các file mô tả `figures/MO_TA_*.md`;
  - slide MMDocIR riêng [slide/slide_mmdocir_qmvu.pdf](slide/slide_mmdocir_qmvu.pdf), **phải làm lại khi có NB30**: đặt QMVU
    và QT cùng train trên MMDocIR cạnh nhau.
- **Giao:** bảng / hình / slide cuối, mỗi số dẫn về đúng file của K5.

## 3. Quy tắc bàn giao

1. **Mỗi lần bàn giao ghi 5 thứ:** notebook + version Kaggle, vân tay dữ liệu, mô hình nền, seed, checkpoint (`best` / `last`).
2. **Người nhận kiểm tra đầu vào trước khi làm.** Đối chiếu số đếm và M0, không khớp thì trả lại khâu trước.
3. **Báo số của mô hình đã train**, không bao giờ để checkpoint khởi tạo (= M0) thay cho kết quả.
4. **Không trộn ViDoRe và MMDocIR.** Kính train trên ViDoRe mà chấm trên MMDocIR (NB29) phải ghi rõ "train ViDoRe".
5. **Ghi rõ mọi lựa chọn làm sau khi xem kết quả:** tập B, seed đưa lên slide.

## 4. Việc còn mở theo thứ tự pipeline

| Bước | Người | Việc | Chờ |
|---|---|---|---|
| 1 | Quang | Chạy NB30 cho 3 mô hình (gắn output NB28 + NB26 cùng mô hình), tải `results_mmd_qmvu/` về | — |
| 2 | Tú | Kiểm tra hợp lệ (vân tay, M0 khớp, `best.pt` đã train), chấm theo tiêu chí đặt trước, lập bảng QMVU-MMD so với QT-MMD | Bước 1 |
| 3 | Thái | Làm lại slide MMDocIR và cập nhật phần MMDocIR của báo cáo | Bước 2 |
| 4 | Hòa | Nghiệm thu: mọi số trên slide / báo cáo khớp file của K5 | Bước 3 |
