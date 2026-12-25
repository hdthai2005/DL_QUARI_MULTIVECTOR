# M0, QMVU τ0,02 cũ và QT τ0,07 trên 3 model: nDCG@10 theo Bảng 1 / 9 / 10 của paper ViDoRe v3

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

> Viết 2026-12-06. Mọi số là **số đo thật** trên Kaggle, chép từ file kết quả (nguồn ở cuối file). Không có số ước lượng.

## Cách đọc

**Ba dòng được so:**

| Tên | Là gì |
|---|---|
| **M0** | Model gốc, chấm bằng MaxSim bình thường, chạy trong cùng pipeline với các biến thể. Đây là mốc so |
| **QMVU τ0,02 cũ** | Hypernetwork vừa sửa câu hỏi (q′) vừa sinh kính T riêng theo câu cho trang; train với τ = 0,02 (nb13 / nb14). **Trung bình 3 seed** |
| **QT τ0,07** | Chỉ sinh kính T riêng theo câu cho trang, **giữ nguyên câu hỏi** (q′ = q); train với τ = 0,07 như QuARI (nb18). **1 seed** (seed 0). Bỏ q′ là một chỗ lệch QuARI |

**Thước đo:** nDCG@10 (thang 0–100), đúng thước đo và cách chia bảng của paper ViDoRe v3.
- **Bảng 1:** câu hỏi ở 6 ngôn ngữ, 8 corpus; cột TB = trung bình đều theo corpus.
- **Bảng 9:** câu hỏi tiếng Anh, 5 corpus tiếng Anh.
- **Bảng 10:** câu hỏi tiếng Pháp, 3 corpus tiếng Pháp.

**Mỗi ô:**
- Cột corpus: `nDCG@10 (Δ so với M0)`. Các file kết quả **không in CI cho từng corpus**, nên cột corpus không có CI.
- Cột TB: `nDCG@10 (Δ so với M0) [CI95]`. CI95 là bootstrap **theo cụm câu hỏi** (6 bản dịch của một câu là một cụm), lấy
  từ nb18.
- Cột "Corpus thắng": số corpus mà biến thể hơn M0.
- Δ ở cột TB lấy từ notebook (tính trên số chưa làm tròn), nên có thể lệch 0,01 so với phép trừ hai số đã làm tròn.

**Cách hiểu CI:** cả khoảng dưới 0 → kém M0 thật; chứa 0 → không phân biệt được với M0; cả khoảng trên 0 → hơn M0 thật.

**Checkpoint** (đã chốt trước khi chạy nb18):

- ColQwen2.5: QMVU cũ: `last.pt` (nb14); QT τ0,07: `last`.
- ColPali v1.3: QMVU cũ: `best.pt` (nb13 V2); QT τ0,07: `best`.
- ColSmol-256M: QMVU cũ: `best.pt` (nb13 V2); QT τ0,07: `best`.

**Phép so đặt trước chỉ có Bảng 1.** Bảng 9 / 10 và cột từng corpus chỉ để mô tả. Có nhiều phép so, nên vài ô "đẹp" có thể do
ngẫu nhiên.

---

## Tóm tắt (Δ nDCG@10 so với M0, cột TB)

| Model | Bảng | QMVU τ0,02 cũ | QT τ0,07 |
|---|---|---|---|
| ColQwen2.5 | Bảng 1 | −3,25 [−3,65; −2,86] · 0/8 | −0,04 [−0,18; +0,09] · 4/8 |
| ColQwen2.5 | Bảng 9 | −0,62 [−1,07; −0,12] · 0/5 | +0,26 [+0,00; +0,52] · 4/5 |
| ColQwen2.5 | Bảng 10 | −1,71 [−2,49; −0,97] · 0/3 | +0,30 [−0,05; +0,65] · 3/3 |
| ColPali v1.3 | Bảng 1 | −1,32 [−1,62; −1,02] · 0/8 | −0,23 [−0,36; −0,10] · 1/8 |
| ColPali v1.3 | Bảng 9 | −0,41 [−0,88; +0,07] · 1/5 | −0,19 [−0,50; +0,14] · 1/5 |
| ColPali v1.3 | Bảng 10 | −0,60 [−1,28; +0,06] · 0/3 | +0,03 [−0,37; +0,44] · 2/3 |
| ColSmol-256M | Bảng 1 | −1,66 [−1,97; −1,33] · 0/8 | −0,26 [−0,43; −0,10] · 2/8 |
| ColSmol-256M | Bảng 9 | −0,53 [−1,10; +0,07] · 1/5 | −0,13 [−0,51; +0,23] · 2/5 |
| ColSmol-256M | Bảng 10 | −2,15 [−2,99; −1,34] · 0/3 | −0,13 [−0,68; +0,44] · 1/3 |

Đọc:
- **QMVU τ0,02 cũ kém M0:** Δ âm ở mọi model và mọi bảng. Ở Bảng 1, CI dưới 0 ở cả 3 model và thắng 0/8 corpus. Ở Bảng 9 / 10
  thì 3 CI chứa 0 (ColPali Bảng 9 và 10, ColSmol Bảng 9).
- **QT τ0,07 tốt hơn hẳn QMVU cũ**, nhưng **không hơn M0**:
  - Bảng 1: ngang M0 ở ColQwen (CI chứa 0), kém M0 một chút ở ColPali và ColSmol (CI dưới 0).
  - Bảng 9 / 10: ColQwen dương (+0,26 / +0,30) nhưng CI chạm hoặc chứa 0; ColPali, ColSmol quanh 0. Mức dương của ColQwen
    **không lặp lại** ở hai model kia.
- Theo tiêu chí đặt trước (Δ Bảng 1 ≥ +0,5, cận dưới CI > 0, thắng ≥ 4/8, và hơn kính chung TA), QT τ0,07 **đạt 0/3 model**.

---

## ColQwen2.5

### Bảng 1: câu hỏi 6 ngôn ngữ, 8 corpus

| | Computer Science | Finance EN | Pharmaceuticals | HR | Industrial | Physics | Energy | Finance FR | TB | Corpus thắng |
|---|---|---|---|---|---|---|---|---|---|---|
| M0 (gốc) | 73,30 | 55,07 | 61,47 | 54,06 | 47,09 | 46,89 | 62,06 | 42,05 | 55,25 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 71,27 (−2,03) | 50,08 (−4,99) | 58,53 (−2,94) | 47,73 (−6,33) | 44,11 (−2,98) | 45,12 (−1,77) | 59,33 (−2,73) | 39,80 (−2,25) | 52,00 (−3,25) [−3,65; −2,86] | 0/8 |
| QT τ0,07 (chỉ kính cho trang) | 72,93 (−0,37) | 55,23 (+0,16) | 61,13 (−0,34) | 54,02 (−0,04) | 47,22 (+0,13) | 47,05 (+0,16) | 62,22 (+0,16) | 41,86 (−0,19) | 55,21 (−0,04) [−0,18; +0,09] | 4/8 |

### Bảng 9: câu hỏi tiếng Anh, 5 corpus tiếng Anh

| | Computer Science | Finance EN | Pharmaceuticals | HR | Industrial | TB | Corpus thắng |
|---|---|---|---|---|---|---|---|
| M0 (gốc) | 75,82 | 61,90 | 64,49 | 60,07 | 54,13 | 63,28 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 75,22 (−0,60) | 61,06 (−0,84) | 64,10 (−0,39) | 59,01 (−1,06) | 53,93 (−0,20) | 62,67 (−0,62) [−1,07; −0,12] | 0/5 |
| QT τ0,07 (chỉ kính cho trang) | 75,94 (+0,12) | 62,51 (+0,61) | 64,31 (−0,18) | 60,70 (+0,63) | 54,22 (+0,09) | 63,54 (+0,26) [+0,00; +0,52] | 4/5 |

### Bảng 10: câu hỏi tiếng Pháp, 3 corpus tiếng Pháp

| | Physics | Energy | Finance FR | TB | Corpus thắng |
|---|---|---|---|---|---|
| M0 (gốc) | 48,21 | 64,76 | 45,56 | 52,84 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 47,43 (−0,78) | 62,52 (−2,24) | 43,44 (−2,12) | 51,13 (−1,71) [−2,49; −0,97] | 0/3 |
| QT τ0,07 (chỉ kính cho trang) | 48,38 (+0,17) | 65,06 (+0,30) | 46,00 (+0,44) | 53,15 (+0,30) [−0,05; +0,65] | 3/3 |

---

## ColPali v1.3

### Bảng 1: câu hỏi 6 ngôn ngữ, 8 corpus

| | Computer Science | Finance EN | Pharmaceuticals | HR | Industrial | Physics | Energy | Finance FR | TB | Corpus thắng |
|---|---|---|---|---|---|---|---|---|---|---|
| M0 (gốc) | 66,12 | 36,09 | 54,66 | 44,72 | 34,54 | 42,78 | 47,68 | 24,75 | 43,92 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 64,10 (−2,02) | 34,73 (−1,36) | 53,24 (−1,42) | 43,46 (−1,26) | 32,46 (−2,08) | 41,69 (−1,09) | 46,98 (−0,70) | 24,12 (−0,63) | 42,60 (−1,32) [−1,62; −1,02] | 0/8 |
| QT τ0,07 (chỉ kính cho trang) | 65,90 (−0,22) | 35,55 (−0,54) | 54,35 (−0,31) | 44,91 (+0,19) | 34,16 (−0,38) | 42,72 (−0,06) | 47,63 (−0,05) | 24,27 (−0,48) | 43,69 (−0,23) [−0,36; −0,10] | 1/8 |

### Bảng 9: câu hỏi tiếng Anh, 5 corpus tiếng Anh

| | Computer Science | Finance EN | Pharmaceuticals | HR | Industrial | TB | Corpus thắng |
|---|---|---|---|---|---|---|---|
| M0 (gốc) | 71,84 | 45,51 | 58,81 | 53,69 | 46,22 | 55,21 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 70,62 (−1,22) | 44,99 (−0,52) | 58,57 (−0,24) | 53,86 (+0,17) | 45,97 (−0,25) | 54,80 (−0,41) [−0,88; +0,07] | 1/5 |
| QT τ0,07 (chỉ kính cho trang) | 71,58 (−0,26) | 45,03 (−0,48) | 58,70 (−0,11) | 53,18 (−0,51) | 46,65 (+0,43) | 55,03 (−0,19) [−0,50; +0,14] | 1/5 |

### Bảng 10: câu hỏi tiếng Pháp, 3 corpus tiếng Pháp

| | Physics | Energy | Finance FR | TB | Corpus thắng |
|---|---|---|---|---|---|
| M0 (gốc) | 44,46 | 51,39 | 28,11 | 41,32 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 44,02 (−0,44) | 50,44 (−0,95) | 27,69 (−0,42) | 40,72 (−0,60) [−1,28; +0,06] | 0/3 |
| QT τ0,07 (chỉ kính cho trang) | 44,91 (+0,45) | 51,55 (+0,16) | 27,60 (−0,51) | 41,35 (+0,03) [−0,37; +0,44] | 2/3 |

---

## ColSmol-256M

### Bảng 1: câu hỏi 6 ngôn ngữ, 8 corpus

| | Computer Science | Finance EN | Pharmaceuticals | HR | Industrial | Physics | Energy | Finance FR | TB | Corpus thắng |
|---|---|---|---|---|---|---|---|---|---|---|
| M0 (gốc) | 39,71 | 32,01 | 33,24 | 18,02 | 16,47 | 24,60 | 34,23 | 23,14 | 27,68 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 35,47 (−4,24) | 30,49 (−1,52) | 33,14 (−0,10) | 17,01 (−1,01) | 15,30 (−1,17) | 21,83 (−2,77) | 32,95 (−1,28) | 22,00 (−1,14) | 26,02 (−1,66) [−1,97; −1,33] | 0/8 |
| QT τ0,07 (chỉ kính cho trang) | 38,20 (−1,51) | 31,53 (−0,48) | 33,98 (+0,74) | 18,51 (+0,49) | 15,87 (−0,60) | 24,05 (−0,55) | 34,10 (−0,13) | 23,08 (−0,06) | 27,42 (−0,26) [−0,43; −0,10] | 2/8 |

### Bảng 9: câu hỏi tiếng Anh, 5 corpus tiếng Anh

| | Computer Science | Finance EN | Pharmaceuticals | HR | Industrial | TB | Corpus thắng |
|---|---|---|---|---|---|---|---|
| M0 (gốc) | 66,66 | 58,54 | 56,82 | 51,29 | 44,39 | 55,54 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 64,80 (−1,86) | 58,61 (+0,07) | 56,52 (−0,30) | 51,14 (−0,15) | 43,98 (−0,41) | 55,01 (−0,53) [−1,10; +0,07] | 1/5 |
| QT τ0,07 (chỉ kính cho trang) | 65,64 (−1,02) | 58,15 (−0,39) | 57,02 (+0,20) | 51,93 (+0,64) | 44,31 (−0,08) | 55,41 (−0,13) [−0,51; +0,23] | 2/5 |

### Bảng 10: câu hỏi tiếng Pháp, 3 corpus tiếng Pháp

| | Physics | Energy | Finance FR | TB | Corpus thắng |
|---|---|---|---|---|---|
| M0 (gốc) | 32,63 | 48,04 | 31,78 | 37,48 | — |
| QMVU τ0,02 cũ (TB 3 seed) | 29,91 (−2,72) | 45,70 (−2,34) | 30,41 (−1,37) | 35,34 (−2,15) [−2,99; −1,34] | 0/3 |
| QT τ0,07 (chỉ kính cho trang) | 32,38 (−0,25) | 48,16 (+0,12) | 31,52 (−0,26) | 37,35 (−0,13) [−0,68; +0,44] | 1/3 |

---

## Nguồn số liệu

| Số | File kết quả |
|---|---|
| M0, QT τ0,07 (từng corpus + TB), CI theo cụm của mọi dòng | nb18: `result-notebook-18-qmv-update-425480.ipynb` (ColQwen), `result-notebook-18-qmv-update-colpali.ipynb`, `result-notebook-18-qmv-update-colsmol.ipynb` |
| QMVU τ0,02 cũ, từng corpus (TB 3 seed) | `result-nb14-eval-fixed-colqwen2-5.ipynb` (ColQwen), `result-13-qmvu-train-eval-colpali.ipynb`, `result-13-qmvu-train-eval-colsmol.ipynb` |

- M0 của nb18 trùng M0 của nb13 / nb14 / nb15 (cùng đường chấm; lệch 0).
- CI in trong nb13 / nb14 là CI cũ theo từng câu hỏi (quá hẹp), nên **không dùng**; file này dùng CI theo cụm do nb18 tính lại
  cho cùng các lần train cũ.
- Chi tiết thêm (TA, QMVU τ0,07, QT τ0,02, chẩn đoán): [KET_QUA_NB18_3MODEL.md](KET_QUA_NB18_3MODEL.md),
  [KET_QUA_NB19_3MODEL.md](KET_QUA_NB19_3MODEL.md).
