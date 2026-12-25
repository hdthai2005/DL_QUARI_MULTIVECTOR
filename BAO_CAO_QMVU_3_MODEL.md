# Báo cáo: QMV-Update so với baseline trên ViDoRe v3 (ColQwen2.5, ColPali v1.3, ColSmol-256M)

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

Ngày: 2026-11-24. Mọi số trong báo cáo là **số đo thật trên Kaggle** (GPU L4 ×4) của **model đã train**. Không dòng
QMVU/TA nào là checkpoint khởi tạo.

**Kết luận ngắn:** QMV-Update (hypernetwork sinh T theo từng câu hỏi) **làm giảm** nDCG@10 trên **cả 3 model**:

| Model | Δ Bảng 1 | CI95 | Corpus thắng |
|---|---|---|---|
| ColQwen2.5 | −3,25 | nằm hẳn dưới 0 | 0/8 |
| ColPali v1.3 | −1,32 | nằm hẳn dưới 0 | 0/8 |
| ColSmol-256M | −1,66 | nằm hẳn dưới 0 | 0/8 |

- Kết quả ổn định giữa 3 seed.
- **Lưu ý về CI95 (thêm 2026-11-30):** CI trong báo cáo này **nhiều khả năng quá hẹp**, xem ghi chú ở mục 3. Các số Δ không đổi.
- Đối chứng TA (một T chung cho mọi câu hỏi) gần như **không đổi** so với model gốc (|Δ| ≤ 0,15).
- **Không phương pháp nào đạt ngưỡng đặt trước.**

---

## 1. Nguồn số liệu và kiểm tra hợp lệ

| Model | Notebook kết quả | Checkpoint QMVU được chấm | Checkpoint TA | Thời gian |
|---|---|---|---|---|
| ColQwen2.5 | `result-nb14-eval-fixed-colqwen2-5.ipynb` (chấm checkpoint từ nb13 bản VERSION 1) | `last.pt` (bước 5000) | `best.pt` (bước 4499) | train 1,24 giờ + chấm 0,26 giờ |
| ColPali v1.3 | `result-13-qmvu-train-eval-colpali.ipynb` (VERSION 2) | `best.pt` đã train (bước 1999 / 2499 / 4499) | `best.pt` (bước 2499) | 1,51 giờ |
| ColSmol-256M | `result-13-qmvu-train-eval-colsmol.ipynb` (VERSION 2) | `best.pt` đã train (bước 3999 / 3999 / 4999) | `best.pt` (bước 4499) | 1,63 giờ |

Kiểm tra đã làm cho cả 3 file:
- Selftest `vidore_bl` và `qmv_update` đều OK. Cả 4 tiến trình thoát với mã 0, không có lỗi.
- Cùng dữ liệu train: fingerprint `e7a69473…`, 30k câu hỏi (15k ColPali + 15k VDR EN), 36k trang.
- **Đường chấm khớp baseline:** |M0 − M0n| trung bình 0,01 điểm ở cả 3 model; corpus lệch nhiều nhất là 0,09 (ColQwen),
  0,02 (ColPali) và 0,03 (ColSmol). Ngưỡng dừng là 0,5 / 1 điểm, nên kết quả **được phép diễn giải**.

Khác biệt về quy trình: QMVU của ColQwen được chấm bằng `last.pt`, vì bản VERSION 1 không lưu checkpoint tốt nhất đã train.
Theo val, `last.pt` chỉ kém checkpoint tốt nhất 0 / 0,09 / 0,34 điểm val, nên khác biệt này không đủ để đổi kết luận.

**Ký hiệu**
- **M0n:** model gốc chấm theo MTEB, lấy từ nb11.
- **M0:** model gốc chấm bằng cùng code với QMVU (checkpoint khởi tạo, T = I). Đây là mốc so sánh chính.
- **QMVU:** trung bình theo câu hỏi của 3 seed.
- **TA:** 1 seed.
- **Δ:** tính bằng điểm nDCG@10 × 100. CI95 là bootstrap theo câu hỏi, trung bình đều theo corpus.

---

## 2. Tổng hợp: baseline, paper và model đã train (nDCG@10)

### Bảng 1: câu hỏi 6 ngôn ngữ, 8 corpus (chỉ số chính)

| Model | Paper ViDoRe v3 | M0n (nb11) | M0 | **QMVU** | **TA** |
|---|---|---|---|---|---|
| ColQwen2.5 | 52,5 | 55,24 | 55,25 | **52,00** | 55,19 |
| ColPali v1.3 | 43,0 | 43,93 | 43,92 | **42,60** | 43,84 |
| ColSmol-256M | — | 27,69 | 27,68 | **26,02** | 27,74 |

### Bảng 9: câu hỏi tiếng Anh, 5 corpus tiếng Anh

| Model | Paper | M0n | M0 | **QMVU** | **TA** |
|---|---|---|---|---|---|
| ColQwen2.5 | 61,2 | 63,34 | 63,28 | **62,67** | 63,36 |
| ColPali v1.3 | 54,8 | 55,24 | 55,21 | **54,80** | 55,37 |
| ColSmol-256M | 48,2 | 55,55 | 55,54 | **55,01** | 55,59 |

### Bảng 10: câu hỏi tiếng Pháp, 3 corpus tiếng Pháp

| Model | Paper | M0n | M0 | **QMVU** | **TA** |
|---|---|---|---|---|---|
| ColQwen2.5 | 51,2 | 52,79 | 52,84 | **51,13** | 52,96 |
| ColPali v1.3 | 39,1 | 41,32 | 41,32 | **40,72** | 41,42 |
| ColSmol-256M | — | 37,50 | 37,48 | **35,34** | 37,34 |

Lưu ý: baseline của mình cao hơn paper với ColQwen và ColSmol (đã ghi nhận ở nb11). Điều này không ảnh hưởng kết luận,
vì QMVU và TA được so với M0 chấm **trong cùng pipeline**.

---

## 3. Δ so với M0, kèm CI95 và số corpus thắng

> **Ghi chú về CI95 (thêm 2026-11-30).** Bootstrap trong báo cáo này bốc mẫu **từng câu hỏi**, tức là coi 6 bản dịch của cùng
> một câu hỏi là 6 câu độc lập. Giả định đó sai, nên CI của Bảng 1 **nhiều khả năng quá hẹp** (mức độ chưa đo). Bảng 9 và Bảng 10 mỗi bảng chỉ có một ngôn ngữ nên không
> dính lỗi bản dịch, nhưng các câu hỏi chung trang đúng vẫn không độc lập. Số Δ không bị ảnh hưởng.
>
> *Ước lượng thô, chưa phải số đo:* nếu 6 bản dịch giống hệt nhau thì CI rộng ra √6 lần. Khi đó CI Bảng 1 của QMVU (TB 3
> seed) khoảng: ColQwen [−3,81; −2,71], ColPali [−1,79; −0,88], ColSmol [−2,17; −1,17]. Cả ba vẫn nằm dưới 0. Ước lượng này
> chưa tính các câu hỏi chung trang. CI đúng (theo cụm câu hỏi) sẽ lấy từ notebook 15 bản 2, mục 8b.

### QMV-Update (trung bình 3 seed)

| Model | Bảng 1 | Bảng 9 (EN) | Bảng 10 (FR) |
|---|---|---|---|
| ColQwen2.5 | **−3,25** [−3,48; −3,03], 0/8 | −0,62 [−1,11; −0,13], 0/5 | −1,71 [−2,47; −0,98], 0/3 |
| ColPali v1.3 | **−1,32** [−1,51; −1,14], 0/8 | −0,41 [−0,91; +0,08], 1/5 | −0,60 [−1,29; +0,09], 0/3 |
| ColSmol-256M | **−1,66** [−1,87; −1,46], 0/8 | −0,53 [−1,10; +0,05], 1/5 | −2,15 [−3,00; −1,29], 0/3 |

Từng seed (Bảng 1):

| Model | s0 | s1 | s2 |
|---|---|---|---|
| ColQwen2.5 | −3,33 | −3,08 | −3,34 |
| ColPali v1.3 | −1,44 | −1,42 | −1,10 |
| ColSmol-256M | −1,39 | −1,95 | −1,63 |

Cả 9 lần chạy QMVU đều có CI95 nằm hoàn toàn dưới 0 (theo cách tính CI cũ, xem ghi chú đầu mục 3).

### TA (một T chung cho mọi câu hỏi)

| Model | Bảng 1 | Bảng 9 (EN) | Bảng 10 (FR) |
|---|---|---|---|
| ColQwen2.5 | −0,06 [−0,13; +0,01], 3/8 | +0,08 [−0,10; +0,27], 3/5 | +0,12 [−0,09; +0,33], 3/3 |
| ColPali v1.3 | −0,08 [−0,17; +0,00], 3/8 | +0,15 [−0,10; +0,40], 4/5 | +0,10 [−0,26; +0,45], 2/3 |
| ColSmol-256M | +0,06 [−0,01; +0,13], 7/8 | +0,05 [−0,15; +0,26], 2/5 | −0,15 [−0,50; +0,19], 1/3 |

### QMVU so trực tiếp với TA (Bảng 1, bootstrap ghép cặp)

| Model | Δ QMVU − TA | Corpus thắng |
|---|---|---|
| ColQwen2.5 | −3,19 [−3,42; −2,98] | 0/8 |
| ColPali v1.3 | −1,24 [−1,42; −1,06] | 0/8 |
| ColSmol-256M | −1,71 [−1,91; −1,52] | 0/8 |

### So với ngưỡng đặt trước (Bảng 1: Δ ≥ +0,5, thắng ≥ 4/8, cận dưới CI95 > 0)

| Model | QMVU | TA |
|---|---|---|
| ColQwen2.5 | Không đạt | Không đạt |
| ColPali v1.3 | Không đạt | Không đạt |
| ColSmol-256M | Không đạt | Không đạt (Δ +0,06 dù thắng 7/8) |

---

## 4. Chi tiết theo corpus (Bảng 1, câu hỏi 6 ngôn ngữ)

Mỗi ô ghi giá trị nDCG@10, trong ngoặc là Δ so với M0.

### ColQwen2.5

| | C.S. | Fin.EN | Phar. | H.R. | Ind. | Phys. | Ener. | Fin.FR | TB |
|---|---|---|---|---|---|---|---|---|---|
| M0 | 73,30 | 55,07 | 61,47 | 54,06 | 47,09 | 46,89 | 62,06 | 42,05 | 55,25 |
| QMVU | 71,27 (−2,03) | 50,08 (−4,99) | 58,53 (−2,94) | 47,73 (**−6,33**) | 44,11 (−2,98) | 45,12 (−1,77) | 59,33 (−2,73) | 39,80 (−2,25) | 52,00 (−3,25) |
| TA | 73,14 | 55,05 | 61,51 | 54,20 | 46,96 | 46,92 | 61,81 | 41,92 | 55,19 |

### ColPali v1.3

| | C.S. | Fin.EN | Phar. | H.R. | Ind. | Phys. | Ener. | Fin.FR | TB |
|---|---|---|---|---|---|---|---|---|---|
| M0 | 66,12 | 36,09 | 54,66 | 44,72 | 34,54 | 42,78 | 47,68 | 24,75 | 43,92 |
| QMVU | 64,10 (−2,02) | 34,73 (−1,36) | 53,24 (−1,42) | 43,46 (−1,26) | 32,46 (−2,08) | 41,69 (−1,09) | 46,98 (−0,70) | 24,12 (−0,63) | 42,60 (−1,32) |
| TA | 65,98 | 36,47 | 54,36 | 44,79 | 34,55 | 42,58 | 47,67 | 24,30 | 43,84 |

### ColSmol-256M

| | C.S. | Fin.EN | Phar. | H.R. | Ind. | Phys. | Ener. | Fin.FR | TB |
|---|---|---|---|---|---|---|---|---|---|
| M0 | 39,71 | 32,01 | 33,24 | 18,02 | 16,47 | 24,60 | 34,23 | 23,14 | 27,68 |
| QMVU | 35,47 (**−4,24**) | 30,49 (−1,52) | 33,14 (−0,10) | 17,01 (−1,01) | 15,30 (−1,17) | 21,83 (−2,77) | 32,95 (−1,28) | 22,00 (−1,14) | 26,02 (−1,66) |
| TA | 39,84 | 32,15 | 33,53 | 18,13 | 16,47 | 24,66 | 33,94 | 23,16 | 27,74 |

QMVU tụt trên **24/24 cặp (model, corpus)** ở mức trung bình 3 seed. Chỉ có vài seed lẻ thắng được 1 corpus, ví dụ
ColSmol s0 trên Pharmaceuticals.

---

## 5. Diễn biến khi train (tập val, nDCG@10 trên 1024 câu hỏi cùng nguồn với dữ liệu train)

| Model | Val của M0 | QMVU ở bước 499 (3 seed) | QMVU tốt nhất đã train (3 seed) | QMVU vượt M0? | TA tốt nhất |
|---|---|---|---|---|---|
| ColQwen2.5 | 0,9010 | 0,866–0,870 | 0,8962 / 0,8986 / 0,8985 | Không | 0,9032 |
| ColPali v1.3 | 0,8683 | 0,827–0,833 | 0,8653 / 0,8651 / 0,8638 | Không | 0,8706 |
| ColSmol-256M | 0,8257 | 0,809–0,820 | 0,8383 / 0,8347 / 0,8360 | **Có (+0,9 đến +1,3 điểm)** | 0,8344 (+0,87) |

‖T − I‖ của QMVU:

| Model | Đỉnh trong warmup (bước 200–400) | Ổn định về khoảng | ‖T − I‖ của TA cuối cùng |
|---|---|---|---|
| ColQwen2.5 | 4–8 | 2,3 | 0,73 |
| ColPali v1.3 | 4,3–6,4 | 2,5 | 1,32 |
| ColSmol-256M | 2,6–3,1 | 2,9–3,0 | 0,80 |

---

## 6. Nhận xét

1. **Âm tính và lặp lại được.** Cả 3 backbone, cả 3 seed, cả 3 bảng đều cùng chiều. *(Sửa 2026-11-30)* Bản trước viết "đây
   không phải nhiễu" dựa trên CI coi các bản dịch là độc lập. Nói chính xác hơn: chiều âm nhất quán ở mọi lần chạy, còn độ chắc chắn thống kê
   của từng model phải chờ CI theo cụm (ghi chú mục 3).
2. **Ảnh hưởng của ngôn ngữ câu hỏi** *(viết lại 2026-11-30, dùng số theo ngôn ngữ của notebook 15 trên cùng 8 corpus)*. Dữ
   liệu train **chỉ có tiếng Anh**. ΔnDCG@10 của QMVU (TB 3 seed) so với M0, trung bình theo câu hỏi:

   | Model | EN | FR | DE | IT | PT | ES | TB 5 ngôn ngữ ngoài EN |
   |---|---|---|---|---|---|---|---|
   | ColQwen2.5 | −1,14 | −3,76 | −4,56 | −3,78 | −3,38 | −3,21 | −3,74 |
   | ColPali v1.3 | −0,61 | −1,14 | −1,80 | −1,55 | −1,09 | −1,51 | −1,42 |
   | ColSmol-256M | −1,09 | −2,13 | −1,87 | −1,50 | −0,93 | −1,58 | −1,60 |

   - Câu "tiếng Anh **luôn** tụt ít nhất" ở bản trước là **sai**: với ColSmol, tiếng Bồ tụt ít hơn tiếng Anh. Nếu đo bằng
     Hit@1 thì ở ColSmol, tiếng Anh tụt **nhiều hơn** trung bình các ngôn ngữ khác (−1,63 so với −1,02).
   - Giả thuyết "hỏng vì train toàn tiếng Anh" hợp với ColQwen, yếu ở ColPali, và không rõ ở ColSmol. Nó **không** giải
     thích hết: ngay ở tiếng Anh, cả 3 model vẫn âm.
   - Chưa có CI theo cụm cho bảng này (chờ notebook 15 bản 2, mục 8 và 8c).
3. **Val không dự báo được kết quả test.** Với ColSmol, cả QMVU lẫn TA đều tăng khoảng +0,9 đến +1,3 điểm val, nhưng test
   thì QMVU −1,66 và TA chỉ +0,06. Như vậy val (cùng nguồn ColPali/VDR với dữ liệu train) không đại diện được cho ViDoRe v3.
   Hiện tượng "val tăng, test giảm" này giống nb08 của các giai đoạn trước.
4. **Hai model mạnh (ColQwen, ColPali) bị "phá" ngay từ đầu.** Val tụt 3–4 điểm sau 500 bước, ‖T − I‖ vọt lên 4–8 trong
   warmup, rồi không bao giờ hồi về mức của M0. ColSmol, model yếu nhất, là trường hợp duy nhất mà train cải thiện được val.
5. **TA gần như không làm gì.** Một phép chiếu tuyến tính chung không cải thiện được nDCG trên cả 3 model. QMVU kém TA từ
   1,2 đến 3,2 điểm, tức là phần "riêng cho từng câu hỏi" đang **gây hại** chứ không giúp.

---

## 7. Các chỗ lệch so với QuARI (arXiv 2505.21647)

| Mục | QuARI | QMV-Update |
|---|---|---|
| Kiểu retrieval | Single-vector, cosine | Multi-vector, MaxSim; mỗi token câu hỏi có q′ riêng |
| Hạng của T | 64 | 128 (= full) |
| Khởi tạo T | Ngẫu nhiên | T = I (U = V = P, cơ sở PCA) |
| Token U/V ban đầu | 0 | type embedding + embedding chỉ số cột (docstring ghi "0" là sai so với code) |
| Positional embedding | Sinusoidal | Học được |
| Cập nhật câu hỏi | — | q′ dạng residual |
| Nhiễu σ | 1 | 0,1 |
| τ | 0,07 | 0,02 |
| Batch | 320 | 32 |
| Negative | Trong batch + semi-positive | Thêm 7 hard negative mỗi câu hỏi |
| Số vòng lặp L | Paper không ghi | 4 (giả định) |
| Dữ liệu train | Lớn hơn rất nhiều | 30k câu hỏi, chỉ tiếng Anh |

---

## 8. Giới hạn của các lần đo này

- Chỉ thử **một** cấu hình siêu tham số, chưa tinh chỉnh.
- TA chỉ chạy 1 seed.
- QMVU của ColQwen chấm `last.pt`, không phải checkpoint tốt nhất đã train (xem mục 1).
- Dữ liệu train chỉ có tiếng Anh, trong khi Bảng 1 gồm câu hỏi 6 ngôn ngữ.
- Loại trùng với ViDoRe v3 mới chỉ kiểm khớp chính xác; near-duplicate chưa kiểm.
- Kết quả hiện chưa tách theo từng ngôn ngữ câu hỏi.

---

## 9. Giả thuyết vì sao QMVU tụt (đều chưa kiểm)

1. **Lệch ngôn ngữ giữa train và test** (mục 6.2): train chỉ có tiếng Anh, test có 6 ngôn ngữ.
2. **Vế cột của loss** so sánh điểm giữa các T_q khác nhau. Lúc test không bao giờ có phép so sánh này, nên mô hình có thể
   "lách". TA dùng T chung nên không bị.
3. **LR 1e-5 quá lớn** với hypernetwork: T bị đẩy đi xa ngay trong warmup (mục 5).
4. **Val không đại diện cho test** (mục 6.3), nên việc chọn checkpoint theo val không bảo vệ được kết quả test.

## 10. Đề xuất bước tiếp

1. **Tách kết quả theo từng ngôn ngữ câu hỏi** trên cả 8 corpus, bằng output đã có (không cần train lại). Việc này rẻ
   nhất và kiểm trực tiếp giả thuyết 1.
2. Tuỳ kết quả của bước 1:
   - Nếu chỉ các ngôn ngữ ngoài tiếng Anh tụt mạnh: thêm câu hỏi đa ngôn ngữ vào dữ liệu train (VDR có 5 ngôn ngữ).
   - Nếu ngôn ngữ nào cũng tụt: chạy vòng ablation 4 biến thể (chỉ loss hàng / LR 1e-6 + warmup dài / đo val dày ở 1000
     bước đầu / TA chỉ loss hàng).
3. Cân nhắc lấy một phần dữ liệu khác nguồn làm val, để việc chọn checkpoint phản ánh được tình huống ngoài phân phối.
