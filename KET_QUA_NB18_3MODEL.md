# Kết quả notebook 18 trên cả 3 model (QMVU τ0,07 / chỉ-T / TA)

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

> Viết 2026-12-06. Mọi số là **số đo thật** lấy từ output Kaggle. Mỗi biến thể chỉ có **1 seed (seed 0)**.
> CI95 là bootstrap **theo cụm câu hỏi**. Δ là nDCG@10 tính theo điểm (thang 0–100), so với **M0 chạy cùng pipeline**.
> File nguồn:
> - `result-notebook-18-qmv-update-425480.ipynb` (ColQwen2.5)
> - `result-notebook-18-qmv-update-colpali.ipynb` (ColPali v1.3)
> - `result-notebook-18-qmv-update-colsmol.ipynb` (ColSmol-256M)
> - `result-notebook-19-qmv-update-425480.ipynb` (nb19, mới chạy với ColQwen)

---

## 0. Kết luận trong 5 dòng

1. **τ = 0,07 (như QuARI) sửa được phần lớn mức hại của QMVU cũ ở cả 3/3 model**. H_τ được ỦNG HỘ.
2. **Lõi QuARI (QT = chỉ đeo kính T riêng theo câu cho trang, giữ nguyên câu hỏi, τ0,07) KHÔNG ĐẠT ở model nào.**
   - ColQwen: không khác M0.
   - ColPali, ColSmol: **kém M0** và **kém kính dùng chung TA** (CI dưới 0).
   - Theo tiêu chí ≥ 2/3 model, nhãn chung là **HẠI**.
3. Kính dùng chung (TA τ0,07) không bao giờ kém M0. Ở ColSmol nó nhích +0,17 [+0,06; +0,27], nhưng chưa tới ngưỡng +0,5.
4. Dấu hiệu "QT > M0 ở Bảng 9 (tiếng Anh)" của ColQwen (+0,26) **không lặp lại** ở ColPali (−0,19) và ColSmol (−0,13).
5. Trả lời câu hỏi chính: **trên ViDoRe v3, với dữ liệu train hiện có, kính riêng theo câu không làm MaxSim tốt hơn**. Nó
   cũng không tốt hơn một kính chung cho mọi câu. Vấn đề "trên lý thuyết QMV > MaxSim" **chưa được giải quyết**.

---

## 1. Kiểm tra hợp lệ

| | ColQwen2.5 | ColPali v1.3 | ColSmol-256M |
|---|---|---|---|
| selftest (5 module) | OK | OK | OK |
| fingerprint dữ liệu train | `e7a69473…` | `e7a69473…` | `e7a69473…` |
| exit code train / chấm last | 0 / 0 | 0 / 0 | 0 / 0 |
| M0 nb18 − M0 nb15 (điểm) | lệch 0 | lệch 0 | lệch 0 |
| \|M0 − M0n\| TB / lớn nhất 1 corpus | 0,01 / 0,09 | 0,01 / 0,02 | 0,01 / 0,03 |
| Thời gian thật | 1,44 giờ | 2,03 giờ | 1,74 giờ |
| Checkpoint dùng để so (đặt trước) | `last` | `best` | `best` |

- Ước lượng trước khi chạy là khoảng 1,5 giờ mỗi model. Ước lượng này **thấp** với ColPali (2,03 giờ).
- Không có lỗi hay traceback. Tất cả đều trong ngưỡng của quy tắc dừng (|M0 − M0n| ≤ 0,5).

---

## 2. Tiêu chí đặt trước (chép lại, không đổi)

- **H_τ** ("q′ thay cho nhiệt độ"):
  - P1: c trung vị ≥ 0,85 **và** qshift ≤ 0,5 × qshift của QMVU_s0 cũ. Ngưỡng qshift: 0,272 / 0,213 / 0,103.
  - P2: Δ(QMVU τ0,07 − QMVU_s0 τ0,02) ở Bảng 1 có cận dưới CI > 0.
  - P1 + P2 đều đúng → ỦNG HỘ.
- **Lõi QuARI (QT)** ĐẠT khi hội đủ:
  - Δ(QT − M0) ≥ +0,5;
  - cận dưới CI > 0;
  - thắng ≥ 4/8 corpus;
  - QT − TA (cùng τ) có cận dưới CI > 0.
- **Kết luận chung** cần ≥ 2/3 model cùng nhãn.
- Chỉ Bảng 1 là phép so đặt trước. Bảng 9 / 10, nhiều thước đo và theo ngôn ngữ chỉ để **mô tả**.

---

## 3. Bảng 1 (6 ngôn ngữ, 8 corpus): Δ nDCG@10 so với M0, CI theo cụm, số corpus thắng

| So sánh | ColQwen2.5 (last) | ColPali v1.3 (best) | ColSmol-256M (best) |
|---|---|---|---|
| QMVU τ0,02 cũ (TB 3 seed) − M0 | −3,25 [−3,69; −2,85] · 0/8 | −1,32 [−1,62; −1,02] · 0/8 | −1,66 [−1,97; −1,33] · 0/8 |
| **QMVU τ0,07 − M0** | −0,37 [−0,57; −0,17] · 1/8 | −0,34 [−0,50; −0,17] · 1/8 | −0,30 [−0,47; −0,13] · 3/8 |
| QMVU: τ0,07 − τ0,02 (seed 0) | **+2,96** [+2,57; +3,36] · 8/8 | **+1,11** [+0,78; +1,45] · 7/8 | **+1,09** [+0,76; +1,41] · 7/8 |
| QT τ0,02 − M0 | −6,96 [−7,60; −6,27] · 0/8 | −4,48 [−5,03; −3,96] · 0/8 | −1,90 [−2,26; −1,56] · 0/8 |
| **QT τ0,07 − M0** | −0,04 [−0,17; +0,10] · 4/8 | **−0,23** [−0,36; −0,10] · 1/8 | **−0,26** [−0,43; −0,10] · 2/8 |
| **QT τ0,07 − TA τ0,07** | −0,06 [−0,18; +0,07] · 4/8 | **−0,21** [−0,36; −0,06] · 1/8 | **−0,43** [−0,57; −0,30] · 2/8 |
| TA τ0,07 − M0 | +0,02 [−0,07; +0,11] · 5/8 | −0,02 [−0,13; +0,08] · 4/8 | **+0,17** [+0,06; +0,27] · 6/8 |
| Thêm q′ ở τ0,07 (QMVU − QT) | −0,33 [−0,48; −0,17] · 1/8 | −0,10 [−0,22; +0,02] · 4/8 | −0,04 [−0,17; +0,10] · 4/8 |
| QT: τ0,07 − τ0,02 | +6,92 · 8/8 | +4,25 · 8/8 | +1,64 · 8/8 |

**Checkpoint còn lại** (ColQwen: best; ColPali / ColSmol: last), Bảng 1, Δ so với M0:

| | ColQwen (best) | ColPali (last) | ColSmol (last) |
|---|---|---|---|
| QMVU τ0,07 | −0,23 | −0,93 | −2,08 |
| QT τ0,07 | −0,04 | −0,37 | −0,64 |
| TA τ0,07 | 0,00 | +0,01 | +0,16 |

Ở ColPali / ColSmol, `last` kém hơn `best` rõ rệt với các biến thể **riêng theo câu**, còn TA gần như không đổi.
Nghĩa là train càng lâu thì kính riêng theo câu càng hại.

Độ dao động giữa 3 seed cũ (QMVU τ0,02 − M0): ColQwen 0,27; ColPali 0,34; ColSmol 0,56 điểm. Mỗi biến thể mới chỉ có 1
seed, nên những chênh lệch nhỏ hơn mức này cần đọc thận trọng.

---

## 4. nDCG@10 tuyệt đối (TB đều theo corpus)

"QMVU τ0,02 cũ" = M0 + Δ (TB 3 seed). Các dòng còn lại đọc trực tiếp từ nb18. ColQwen dùng `last`, ColPali / ColSmol dùng
`best`.

| Model | Biến thể | Bảng 1 (6 ngôn ngữ) | Bảng 9 (EN) | Bảng 10 (FR) |
|---|---|---|---|---|
| ColQwen2.5 | **M0** | **55,25** | **63,28** | **52,84** |
| | QMVU τ0,02 cũ | 52,00 | 62,66 | 51,13 |
| | QMVU τ0,07 | 54,88 | 63,42 | 53,00 |
| | QT τ0,02 | 48,29 | 57,27 | 46,61 |
| | QT τ0,07 | 55,21 | 63,54 | 53,15 |
| | TA τ0,07 | 55,26 | 63,44 | 53,08 |
| ColPali v1.3 | **M0** | **43,92** | **55,21** | **41,32** |
| | QMVU τ0,02 cũ | 42,60 | 54,80 | 40,72 |
| | QMVU τ0,07 | 43,58 | 54,96 | 41,11 |
| | QT τ0,02 | 39,43 | 51,29 | 37,10 |
| | QT τ0,07 | 43,69 | 55,03 | 41,35 |
| | TA τ0,07 | 43,90 | 55,16 | 41,37 |
| ColSmol-256M | **M0** | **27,68** | **55,54** | **37,48** |
| | QMVU τ0,02 cũ | 26,02 | 55,01 | 35,33 |
| | QMVU τ0,07 | 27,38 | 55,39 | 37,50 |
| | QT τ0,02 | 25,78 | 53,94 | 34,83 |
| | QT τ0,07 | 27,42 | 55,41 | 37,35 |
| | TA τ0,07 | 27,85 | 55,65 | 37,74 |

---

## 5. Chấm theo tiêu chí đặt trước

| Giả thuyết | ColQwen2.5 | ColPali v1.3 | ColSmol-256M | **Kết luận chung (≥ 2/3)** |
|---|---|---|---|---|
| H_τ: P1 (c / qshift) | 1,022 / 0,020 → đạt | 1,005 / 0,005 → đạt | 1,013 / 0,009 → đạt | |
| H_τ: P2 (τ0,07 − τ0,02) | +2,96 → đạt | +1,11 → đạt | +1,09 → đạt | |
| **H_τ** | ỦNG HỘ | ỦNG HỘ | ỦNG HỘ | **ỦNG HỘ (3/3)** |
| **Lõi QuARI, QT τ0,07** | không khác M0 | HẠI | HẠI | **HẠI (2/3); ĐẠT 0/3** |
| Lõi QuARI, QT τ0,02 | HẠI | HẠI | HẠI | **HẠI (3/3)** |

**Đọc kết quả:**
- **H_τ:** khi τ = 0,02, mạng dùng q′ để "hạ âm lượng" mọi điểm thay cho nhiệt độ (c ≈ 0,41–0,65). Khi τ = 0,07, đường vòng
  đó biến mất (c ≈ 1, qshift ≤ 0,02) và phần lớn mức hại cũng mất theo. Đây là **lỗi chọn siêu tham số của QMVU cũ**, không
  phải lỗi của ý tưởng QuARI.
- **Lõi QuARI:** khi đã bỏ lỗi đó, kính riêng theo câu vẫn **không thêm được gì**:
  - ColQwen: ngang M0.
  - ColPali, ColSmol: kém M0 khoảng 0,2–0,3 điểm, và kém cả kính chung.
- **QT τ0,02:** không có q′ để hạ âm lượng thì mạng làm méo T. ‖T − I‖ trong lúc train lên khoảng 7–9,5 ở ColPali (8–13 ở ColQwen).

---

## 6. Chẩn đoán (checkpoint dùng để so)

| | c trung vị | qshift | tdev = ‖T − I‖/√128 | spec (phần riêng theo câu) | erank |
|---|---|---|---|---|---|
| ColQwen QMVU τ0,07 (last) | 1,022 | 0,020 | 0,176 | 0,369 | 126,2 |
| ColQwen QT τ0,07 | 1,017 | 0 | 0,149 | 0,359 | 126,5 |
| ColQwen TA τ0,07 (last) | 1,004 | 0 | 0,090 | 0 | 127,8 |
| ColPali QMVU τ0,07 (best) | 1,005 | 0,005 | 0,138 | 0,267 | 127,3 |
| ColPali QT τ0,07 (best) | 0,995 | 0 | 0,139 | 0,251 | 127,3 |
| ColPali TA τ0,07 (best) | 0,998 | 0 | 0,114 | 0 | 127,7 |
| ColSmol QMVU τ0,07 (best) | 1,013 | 0,009 | 0,156 | 0,243 | 127,3 |
| ColSmol QT τ0,07 (best) | 1,027 | 0 | 0,186 | 0,347 | 126,6 |
| ColSmol TA τ0,07 (best) | 1,016 | 0 | 0,092 | 0 | 127,7 |
| *Cũ: QMVU_s0 τ0,02 (ColQwen / ColPali / ColSmol)* | *0,41 / 0,48 / 0,65* | *0,544 / 0,426 / 0,207* | | | |

**Diễn giải (mô tả):**
- Ở cả 3 model, kính QT τ0,07 **có thay đổi theo từng câu thật sự**: 25–36% độ lệch của T là phần riêng theo câu.
- Kính QT cũng lệch khỏi I nhiều hơn TA.
- Vậy vấn đề **không phải** "mạng không học được kính riêng". Mạng có học, nhưng kính riêng **không biến thành thứ hạng tốt
  hơn** trên ViDoRe v3.

---

## 7. Val (cùng phân phối với dữ liệu train) so với test

| | M0 (khởi tạo) | QMVU τ0,07 best | QT τ0,07 best | TA τ0,07 best | QT τ0,02 best |
|---|---|---|---|---|---|
| ColQwen | 0,9010 | 0,9008 (bước 2999) | 0,9004 (bước 4999) | **0,9036** (bước 1499) | 0,8822 (bước 1499) |
| ColPali | 0,8683 | 0,8661 (bước 499) | 0,8686 (bước 499) | **0,8707** (bước 1999) | 0,8392 (bước 499) |
| ColSmol | 0,8257 | 0,8309 (bước 499) | **0,8338** (bước 1499) | 0,8326 (bước 4499) | 0,8276 (bước 4999) |

- **ColQwen, ColPali:** biến thể riêng theo câu không vượt M0 ngay cả trên val. Ở ColPali, val tốt nhất rơi vào bước 499,
  rồi giảm dần. Học riêng theo câu bắt đầu hại từ rất sớm.
- **ColSmol:** mọi biến thể vượt M0 trên val. QT τ0,07 còn cao nhất (+0,008). Nhưng trên test, QT lại **kém** M0 (−0,26) và
  kém TA. Đây là khoảng cách train / test. Dữ liệu train là ColPali train + VDR, **chỉ tiếng Anh**, trong khi test là ViDoRe
  v3 với 6 ngôn ngữ và corpus khác. Phần kính riêng theo câu học được không mang sang test.
- TA vượt M0 trên val ở cả 3 model, nhưng trên test chỉ ColSmol có nhích (+0,17).

---

## 8. Mô tả thêm (không phải tiêu chí, không dùng để tuyên bố thắng)

**Bảng 9 (EN) và Bảng 10 (FR), QT τ0,07 − M0:**

| | ColQwen (last) | ColPali (best) | ColSmol (best) |
|---|---|---|---|
| Bảng 9 | +0,26 [−0,01; +0,52] | −0,19 [−0,50; +0,14] | −0,13 [−0,51; +0,23] |
| Bảng 10 | +0,30 [−0,03; +0,63] | +0,03 [−0,37; +0,44] | −0,13 [−0,68; +0,44] |
| QT − TA, Bảng 9 | +0,09 | −0,13 | −0,23 |

- Mức dương ở Bảng 9 / 10 của ColQwen **không lặp lại** ở hai model kia. Điều này khớp với cảnh báo trước đó: nhiều phép so
  thì dễ ra số "đẹp" do ngẫu nhiên.
- Giả thuyết H_EN ("kính riêng giúp khi câu hỏi tiếng Anh") đã được đề xuất ngày 2026-12-05. Nhưng nó **chưa được chốt trước**
  khi kết quả ColPali / ColSmol về, nên ở đây chỉ là kiểm tra sau. Theo số trên, nó cũng không được ủng hộ.

---

## 9. Trả lời câu hỏi chính: "trên lý thuyết QMV > MaxSim", thực tế thì sao?

| Lý thuyết | Dự đoán | Bằng chứng nb18 (3 model) | Kết luận |
|---|---|---|---|
| LT0 (bao hàm: khởi tạo = M0, train tốt thì không kém M0) | QT / QMVU ≥ M0 | QMVU τ0,07 kém M0 ở 3/3; QT kém M0 ở 2/3 | **Vẫn bị vi phạm**: train làm model kém hơn chính điểm khởi đầu |
| Lõi QuARI (kính riêng theo câu áp lên trang) | QT > M0 và QT > TA | QT ≤ M0 ở 3/3; QT < TA ở 2/3 | **Không đạt** |
| H_τ (q′ gây hại vì τ quá nhỏ) | τ0,07 bỏ đường vòng q′ và bớt hại | Đúng ở 3/3 | **Ủng hộ** |

- **Phần đã giải thích được:** mức hại lớn của QMVU cũ (−1,3 đến −3,3 điểm) chủ yếu do τ = 0,02. Theo khung tiêu chí, phần này
  được bằng chứng can thiệp (train lại với τ khác) ủng hộ ở 3/3 model, dù mỗi model chỉ có 1 seed.
- **Phần chưa giải quyết:** sau khi sửa τ, ý tưởng cốt lõi (mỗi câu hỏi một kính cho trang) vẫn không giúp gì. Ở 2/3 model,
  nó còn kém một kính chung.
- **Những gì kết quả này CHƯA loại trừ** (các hướng tiếp theo đều phải hỏi user trước):
  - dữ liệu train lớn hơn và gần ViDoRe v3 hơn (QuARI train trên hàng triệu cặp, mình dùng 30k câu hỏi);
  - batch lớn hơn (QuARI 320, mình 32);
  - chỉ dùng loss hàng (CLAUDE.md mục 8.4);
  - LR nhỏ hơn hoặc dừng sớm (ColPali / ColSmol cho thấy `last` kém hơn `best` khá nhiều);
  - nhiều seed để thu hẹp sai số.

---

## 10. Lưu ý khi trích

- Mỗi biến thể chỉ có **1 seed**.
- ColQwen dùng `last.pt`, ColPali / ColSmol dùng `best.pt`. Chọn như vậy để so được với bản cũ, và đã chốt trước.
- **QT là biến thể lệch QuARI:** QuARI sinh cả q′ lẫn T, còn QT giữ q′ = q. Ngoài ra còn mọi chỗ lệch chung khác (hạng 128,
  khởi tạo T = I, batch 32, σ 0,1, dữ liệu nhỏ…), xem CLAUDE.md mục 3.
- **Chỉ so với M0 chạy cùng pipeline.** Số của paper ViDoRe v3 không dùng để so các biến thể, vì M0 của mình đã lệch sẵn so
  với paper (ColQwen +2,8).
- nb19 đã chạy đủ 3 model (qua 2 lần chạy). Bảng nhiều thước đo, theo ngôn ngữ và đối chứng xáo phần dư ở
  [KET_QUA_NB19_3MODEL.md](KET_QUA_NB19_3MODEL.md). Kết luận đặt trước không đổi.
