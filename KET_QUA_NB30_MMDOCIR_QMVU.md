# Kết quả notebook 30: QMVU τ0,07 train trên MMDocIR (nhận 2026-12-24)

Nguồn: `colqwen/`, `colpali/`, `colsmol/` (per-query pkl, `questions.pkl`, `summary.txt` = `summary.json`, scores `.zip` = `.npz`,
notebook đã chạy). Chỉ MMDocIR, không dùng ViDoRe v3.

## Kiểm tra hợp lệ (đều đạt)

| Kiểm tra | ColQwen2.5 | ColPali | ColSmol |
|---|---|---|---|
| Tên model trong pkl / summary / notebook / đường dẫn checkpoint | colqwen2.5 ở cả 4 | colpali ở cả 4 | colsmol ở cả 4 |
| Lỗi trong notebook | 0 | 0 | 0 |
| SMOKE | False | False | False |
| Vân tay dữ liệu train | `190c3b8c…` | như bên trái | như bên trái |
| Dùng lại encode + tài nguyên NB28 | có | có | có |
| Exit code 4 tiến trình train | 0, 0, 0, 0 | 0, 0, 0, 0 | 0, 0, 0, 0 |
| Bước `best.pt` (s0 / s1 / s2 / s3) | 1499 / 2999 / 1499 / 1499 | 499 / 499 / 499 / 1499 | 999 / 3999 / 1999 / 2999 |
| M0 chấm lại so với NB26 / NB28 | lệch 0, 0 / 1.658 câu khác | như bên trái | như bên trái |
| QT-MMD chấm lại so với NB28 (8 checkpoint + TB4) | lệch 0 | lệch 0 | lệch 0 |
| Số câu | 1.658 | 1.658 | 1.658 |
| Thời gian (RTX PRO 6000, 1 card; train) | 0,86 giờ (50,5 phút) | 0,95 giờ (55,5 phút) | 1,11 giờ (65,0 phút) |

- `questions.pkl` giống hệt nhau ở 3 thư mục, còn M0 khác nhau giữa các model, tức là không có thư mục nào bị chép nhầm.
- QMVU khác QT ở 181–403 câu mỗi seed, nên checkpoint đúng là QMVU, không phải QT.
- M0 nDCG@10 / Hit@1 khớp NB26 / NB29 (78,90 / 74,39 / 76,07; 66,59 / 60,43 / 62,48). QT TB4 − M0 khớp NB28 (+0,27 / −0,20 / +0,27).
- Chạy trên RTX 6000 (bf16) cho ra đúng số QT của NB28 (chạy trên L4).

## Bảng chính (micro, thang 0–100, checkpoint `best`, TB4 = trung bình theo câu của 4 seed)

| | ColQwen2.5 | ColPali | ColSmol |
|---|---|---|---|
| nDCG@10 M0 | 78,90 | 74,39 | 76,07 |
| nDCG@10 QMVU-MMD TB4 | 79,19 | 74,43 | 76,41 |
| nDCG@10 QT-MMD TB4 | 79,17 | 74,19 | 76,34 |
| Hit@1 M0 | 66,59 | 60,43 | 62,48 |
| Hit@1 QMVU-MMD TB4 | 67,10 | 60,31 | 62,56 |
| Hit@1 QT-MMD TB4 | 67,14 | 59,94 | 62,77 |

## Δ, CI95 bootstrap theo cụm tài liệu (2.000 lần)

| So sánh (nDCG@10) | ColQwen2.5 | ColPali | ColSmol |
|---|---|---|---|
| QMVU-MMD TB4 − M0 | +0,29 [−0,15; +0,74] | +0,05 [−0,45; +0,57] | +0,34 [−0,22; +0,94] |
| QMVU-MMD TB4 − QT-MMD TB4 | +0,02 [−0,20; +0,24] | +0,24 [−0,00; +0,51] | +0,08 [−0,23; +0,41] |
| QT-MMD TB4 − M0 | +0,27 [−0,16; +0,72] | −0,20 [−0,66; +0,28] | +0,27 [−0,21; +0,75] |
| [last] QMVU-MMD TB4 − M0 | +0,42 [−0,11; +1,00] | −0,32 [−0,94; +0,32] | +0,58 [−0,06; +1,24] |
| Seed QMVU có Δ > 0 so với M0 | 3/4 | 2/4 | 4/4 |

| So sánh (Hit@1) | ColQwen2.5 | ColPali | ColSmol |
|---|---|---|---|
| QMVU-MMD TB4 − M0 | +0,51 [−0,41; +1,46] | −0,12 [−1,08; +0,90] | +0,08 [−1,17; +1,38] |
| QMVU-MMD TB4 − QT-MMD TB4 | −0,05 [−0,60; +0,51] | +0,38 [−0,23; +0,93] | −0,21 [−0,92; +0,51] |

**Từng seed, nDCG@10 (QMVU / QT):**

| Seed | ColQwen2.5 | ColPali | ColSmol |
|---|---|---|---|
| s0 | 78,86 / 78,90 | 74,41 / 74,02 | 76,18 / 76,14 |
| s1 | 79,45 / 79,23 | 74,39 / 74,33 | 76,72 / 76,31 |
| s2 | 79,36 / 79,48 | 74,38 / 74,27 | 76,08 / 76,27 |
| s3 | 79,10 / 79,09 | 74,56 / 74,14 | 76,67 / 76,64 |

## Kết luận theo tiêu chí đặt trước (QMVU-MMD TB4 − M0, nDCG@10 micro, best)

- **KHÔNG ĐẠT ở cả 3 model**: Δ dương nhưng nhỏ (+0,05 đến +0,34), mọi CI95 chứa 0, không model nào đạt ngưỡng +0,5. Không
  model nào HẠI. Kết luận chung: **KHÔNG ĐẠT**.
- **Mô tả:** QMVU-MMD và QT-MMD gần như bằng nhau (+0,02 / +0,24 / +0,08, CI chứa 0; ColPali cận dưới −0,00).

## Theo loại bằng chứng (mô tả, nhiều phép so; QMVU-MMD TB4, nDCG@10)

| Nhóm (số câu) | − M0: ColQwen2.5 / ColPali / ColSmol | − QT-MMD TB4: ColQwen2.5 / ColPali / ColSmol |
|---|---|---|
| Bảng (451) | +0,61 [−0,42; +1,72] / **+1,16 [+0,21; +2,12]** / **+2,22 [+1,10; +3,41]** | −0,12 / **+0,82 [+0,22; +1,40]** / **+0,84 [+0,25; +1,46]** |
| Biểu đồ / hình (492) | −0,08 / **−1,00 [−1,73; −0,23]** / −0,48 | +0,17 / −0,17 / −0,36 |
| Chữ (544) | +0,12 / −0,55 / −0,47 | −0,14 / +0,13 / +0,05 |
| Thông tin tài liệu (153) | +1,01 / +2,29 / −0,20 (CI rộng) | +0,56 / +0,27 / −0,82 |

Nhóm Bảng dương ở cả 3 model, CI > 0 ở ColPali / ColSmol. Đây chỉ là quan sát mô tả: bảng có nhiều phép so, nên không phải
kết luận.
