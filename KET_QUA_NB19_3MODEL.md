# Kết quả notebook 19 (đánh giá output nb18) trên cả 3 model

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

> Viết 2026-12-06. Mọi số là **số đo thật** trên Kaggle. Mỗi biến thể chỉ có **1 seed**. CI95 là bootstrap **theo cụm câu
> hỏi**. Δ là nDCG@10 hoặc thước đo khác, tính theo điểm (0–100), so với **M0 chạy cùng pipeline**.
> Checkpoint dùng để so (đã chốt trước): ColQwen `last`, ColPali / ColSmol `best`.
>
> nb19 được chạy **hai lần**, vì hai lần gắn input khác nhau:
>
> | Lần chạy | Model | Ngày | Thời gian | File |
> |---|---|---|---|---|
> | A | ColQwen2.5 | 2026-12-05 | 0,04 giờ | `result-notebook-19-qmv-update-425480.ipynb`, **đã bị ghi đè** bởi lần B (trùng tên) |
> | B | ColPali v1.3 + ColSmol-256M | 2026-12-06 | 0,06 giờ | `result-notebook-19-qmv-update-425480.ipynb` (file hiện tại) |
>
> Số của lần A dưới đây được chép từ bản dump đọc ngày 2026-12-05, trước khi file bị ghi đè. Các số đó cũng có ở CLAUDE.md,
> mục 5.10.
>
> Kết luận đặt trước và bảng Bảng 1 / 9 / 10 nằm ở [KET_QUA_NB18_3MODEL.md](KET_QUA_NB18_3MODEL.md). File này bổ sung phần
> **mô tả**: nhiều thước đo, theo ngôn ngữ, thắng / thua, và đối chứng xáo phần dư.

---

## Đọc trước: các ký hiệu trong file này

### A. Các biến thể được so (đều train trên cùng dữ liệu, seed 0, backbone đóng băng)

Hình dung mỗi trang tài liệu là một tờ giấy, còn "kính" T là cặp kính mà hệ thống đeo vào để nhìn trang trước khi chấm điểm.

| Tên | Làm gì | Ví dụ đời thường |
|---|---|---|
| **M0** | Model gốc (ColQwen / ColPali / ColSmol), chấm bằng MaxSim bình thường, không có hypernetwork. Đây là **mốc so** duy nhất | Nhìn trang bằng mắt thường |
| **QMVU** | Hypernetwork đọc câu hỏi rồi làm 2 việc: (1) sửa từng vector câu hỏi thành q′; (2) sinh một kính T **riêng cho câu đó** và áp lên mọi vector của trang | Vừa viết lại câu hỏi, vừa đeo kính riêng cho từng câu |
| **QT** ("chỉ T") | Như QMVU nhưng **giữ nguyên câu hỏi** (q′ = q), chỉ còn kính T riêng theo câu áp lên trang. Đây là phần **lõi** của ý tưởng QuARI. Bỏ q′ là một chỗ **lệch QuARI** đã nêu từ khi thiết kế nb18 | Giữ nguyên câu hỏi, chỉ đeo kính riêng cho từng câu |
| **TA** | Một kính T **dùng chung** cho mọi câu hỏi (học được, nhưng không phụ thuộc câu). Paper QuARI so trực tiếp với loại này | Một cặp kính cố định cho mọi câu |
| **τ0,02 / τ0,07** | Nhiệt độ τ trong hàm loss khi train. τ = 0,02 là bản cũ (nb13 / nb14); τ = 0,07 là giá trị của paper QuARI. τ càng nhỏ, loss càng "khắt khe" với các chênh lệch điểm nhỏ | |
| **QMVU τ0,02 cũ** | Lần train của nb13 / nb14 (seed 0 khi so 1–1, hoặc TB 3 seed khi ghi rõ) | |
| **last / best** | Checkpoint cuối cùng / checkpoint có điểm val cao nhất. Đã chốt trước: ColQwen dùng `last`, ColPali và ColSmol dùng `best` | |

### B. Hai câu hỏi đặt trước (tiêu chí chốt trước khi chạy nb18, không đổi)

**H_τ, "giả thuyết nhiệt độ".**
- Phát biểu: ở τ = 0,02, mạng QMVU đi một **đường vòng**. Nó đẩy câu hỏi q′ lệch xa q, nên mọi điểm bị nén lại (giống vặn nhỏ
  âm lượng); tác dụng tương đương tăng τ. Đường vòng này gây ra phần lớn cái hại của QMVU cũ.
- Dự đoán, nếu train lại ở τ = 0,07:
  - **P1 (đường vòng biến mất):** độ nén c trung vị ≥ 0,85 **và** qshift ≤ một nửa của bản cũ. Ngưỡng qshift: 0,272 (ColQwen)
    / 0,213 (ColPali) / 0,103 (ColSmol).
  - **P2 (bớt hại):** QMVU τ0,07 − QMVU τ0,02 (nDCG@10, Bảng 1) có cận dưới CI > 0.
- Cả P1 và P2 đúng → **ỦNG HỘ**. Chỉ P1 đúng → cái hại không (chỉ) do đường vòng. P1 sai → **BÁC**.

**Lõi QuARI (QT τ0,07), "kính riêng theo câu có giúp MaxSim không".**
- **ĐẠT** khi đủ cả 4 điều:
  1. Δ(QT − M0) ≥ +0,5 điểm (nDCG@10, Bảng 1);
  2. cận dưới CI của Δ đó > 0;
  3. thắng ≥ 4/8 corpus;
  4. QT − TA (cùng τ) có cận dưới CI > 0, tức kính riêng phải hơn kính chung.
- Nếu không đạt thì gán nhãn theo CI của Δ(QT − M0): **HẠI** khi cả CI dưới 0; **không khác M0** khi CI chứa 0.
- **Gộp 3 model:** cần ≥ 2/3 model cùng nhãn.

### C. Thước đo chất lượng tìm kiếm

Mọi thước đo nhân 100 (thang 0–100). **Δ** = biến thể − M0, tính bằng **điểm** trên thang đó. Ví dụ Δ nDCG@10 = −0,23 nghĩa
là kém M0 0,23 điểm trên 100.

| Thước đo | Đo gì (cho một câu hỏi, rồi lấy trung bình) |
|---|---|
| **nDCG@10** | Thước đo **chính** (theo MTEB / paper ViDoRe v3). Chấm top-10: trang đúng nằm càng cao càng được nhiều điểm; chia cho mức tối đa có thể |
| Hit@1 | Trang xếp hạng 1 có đúng không (1 hoặc 0) |
| MRR | 1 / hạng của trang đúng đầu tiên (hạng 1 → 1; hạng 2 → 0,5; …) |
| Recall@k | Tỉ lệ trang đúng nằm trong top-k |
| Lấy đủ @k | Top-k có chứa **tất cả** trang đúng không (1 hoặc 0) |
| R-precision | Câu có R trang đúng: tỉ lệ trang đúng trong top-R |
| AP | Độ chính xác trung bình tại vị trí của từng trang đúng |

**Bảng 1 / 9 / 10** (theo paper ViDoRe v3):
- **Bảng 1:** câu hỏi ở cả 6 ngôn ngữ, 8 corpus, trung bình **đều theo corpus**. Đây là phép so đặt trước duy nhất.
- **Bảng 9:** câu hỏi tiếng Anh trên 5 corpus tiếng Anh.
- **Bảng 10:** câu hỏi tiếng Pháp trên 3 corpus (physics, energy, finance_fr).

### D. Thống kê

- **[a; b]:** khoảng tin cậy 95%, bootstrap theo **cụm câu hỏi** (6 bản dịch của cùng một câu được tính là một cụm).
  - Cả khoảng **trên 0** → tốt hơn thật. Cả khoảng **dưới 0** → kém hơn thật. **Chứa 0** → không phân biệt được với M0.
- **x/8** sau Δ: số corpus (trên 8) mà biến thể hơn M0.
- **Số in đậm** trong các bảng mô tả: ô có CI không chứa 0.
- **p** (bảng thắng / thua): p hai phía của phép kiểm định đổi dấu theo cụm. p nhỏ (< 0,05) → số thắng và thua lệch nhau không
  phải do may. "p 0,00" nghĩa là p < 0,005.

### E. Chỉ số chẩn đoán (đo "kính" làm gì, không phải điểm tìm kiếm)

| Ký hiệu | Định nghĩa | Đọc thế nào |
|---|---|---|
| **c** (độ nén) | Với mỗi câu, khớp trên 100 trang ứng viên: điểm biến thể = a + c × điểm M0 + phần dư. Báo c **trung vị** qua các câu | c = 1: giữ nguyên thang điểm. c = 0,41: mọi khoảng cách điểm co còn 41% (như vặn nhỏ âm lượng). Phần a + c × M0 **không** đổi thứ hạng; chỉ **phần dư** đổi thứ hạng |
| **R²** | Phần điểm của biến thể mà a + c × M0 giải thích được | Gần 1: biến thể gần như chỉ là M0 co giãn. 1 − R² ≈ phần "đổi thứ hạng" |
| **qshift** | 1 − cos(q′, q), trung bình trên token câu hỏi | Câu hỏi bị đẩy lệch bao nhiêu. 0: không đổi. QT và TA luôn bằng 0 vì giữ q′ = q |
| **tdev** | ‖T − I‖ / √128 | Kính khác "kính trong suốt" (T = I, không đổi gì) bao nhiêu |
| **spec** | ‖T − T̄‖ / ‖T − I‖, với T̄ là kính trung bình trên mọi câu | Phần **riêng theo câu** của kính. 0: mọi câu cùng một kính (như TA). Càng lớn: mỗi câu một kính càng khác nhau |
| **Thật − đối chứng** | Δ nDCG@10 thật trừ Δ của bản "đối chứng". Đối chứng = a + c × M0 + phần dư bị **xáo ngẫu nhiên** giữa 100 ứng viên (nhiễu cùng cỡ) | CI > 0: phần đổi thứ hạng **có thông tin hữu ích** (tốt hơn nhiễu cùng cỡ). CI chứa 0: **như nhiễu**. CI < 0: tệ hơn nhiễu |

---

## 0. Tóm tắt

1. **Kiểm tra hợp lệ đạt ở cả hai lần chạy.** nDCG tính lại khớp nb15 / nb18 tuyệt đối. Không chấm lại. Không có lỗi.
2. **Kết luận đặt trước khớp hoàn toàn với nb18.** Gộp 3 model:
   - H_τ ỦNG HỘ 3/3.
   - Lõi QuARI QT τ0,07: HẠI (ColPali, ColSmol), không khác M0 (ColQwen) → **HẠI 2/3, ĐẠT 0/3**.
   - QT τ0,02: HẠI 3/3.
3. **Mô tả mới:**
   - Ở ColPali, phần thay đổi thứ hạng của QT τ0,07 **không phân biệt được với nhiễu ngẫu nhiên cùng cỡ**.
   - Ở ColQwen và ColSmol, phần đó tốt hơn nhiễu nhưng vẫn ≤ 0 so với M0.
4. **Biến thể duy nhất có Δ dương ổn định trên nhiều thước đo là TA τ0,07 ở ColSmol (kính DÙNG CHUNG):** Hit@1 +0,45,
   MRR +0,33, nDCG@10 +0,19, AP +0,18, mọi CI > 0; Hit@1 thắng / thua 194 / 128. Mức này nhỏ, dưới ngưỡng +0,5 đã đặt trước,
   và **không phải** lõi QuARI.
5. **Không có ngôn ngữ nào QT τ0,07 thắng rõ ở ≥ 2 model.** Tín hiệu "tiếng Anh" của ColQwen (+0,23) không lặp lại
   (ColPali −0,17, ColSmol −0,18).

---

## 1. Kiểm tra hợp lệ

| | Lần A (ColQwen) | Lần B (ColPali + ColSmol) |
|---|---|---|
| selftest 5 module | OK | OK |
| Phiên bản | probe 3, analysis 2 | probe 3, analysis 2 |
| Model tìm thấy | ColQwen 4/4 biến thể; ColPali / ColSmol bị bỏ qua | ColPali 4/4 (input `hehesdsd`), ColSmol 4/4 (input `colsmol`); **ColQwen bị bỏ qua** |
| Cảnh báo | — | ColSmol được gắn **2 bản**, notebook dùng bản dataset `colsmol`. Số khớp nb18 tuyệt đối, nên không ảnh hưởng |
| nDCG@10 bản cũ − nb15 | 0 | 0 |
| Biến thể − file ndcg10 của nb18 | 0 | 0 |
| Điểm M0 nb18 − nb15 | 1,2e-7 | 6,0e-8 |
| Chấm lại | không | không |
| Số câu | 14.514 | 29.028 |

- Ở lần B, CI của Bảng 1 lệch so với nb18 ở chữ số thứ hai (ví dụ [−0,50; −0,19] so với [−0,50; −0,17]). Đây là do bootstrap
  ngẫu nhiên, còn Δ thì trùng khớp.
- Lần B in "KẾT LUẬN CHUNG: 2/2 model đã chạy". Khi gộp với lần A (ColQwen), tiêu chí ≥ 2/3 trên 3 model vẫn thoả, cho cùng
  nhãn như nb18.

---

## 2. Kết luận đặt trước, gộp từ 2 lần chạy

**Lưu ý:** H_τ **không phải** một biến thể, và bảng này **không** so QT với H_τ. Bảng trả lời **hai câu hỏi riêng**, mỗi câu
dùng biến thể khác nhau, nên được tách thành 2 bảng dưới đây. Mọi Δ là **nDCG@10 Bảng 1** (6 ngôn ngữ, 8 corpus), tính bằng điểm,
kèm CI95 theo cụm. (A) / (B) là lần chạy nb19 lấy số.

### 2a. Câu hỏi 1, "H_τ": vì sao QMVU cũ hỏng? Có phải do τ = 0,02 không?

Chỉ dùng **QMVU** (cùng kiến trúc, chỉ khác τ). Giả thuyết: τ = 0,02 khiến mạng kéo lệch câu hỏi q′ để nén điểm, và chính việc đó
gây hại. Nếu đúng thì train lại ở τ = 0,07 phải thấy: (P1) mạng thôi kéo lệch câu hỏi; (P2) điểm tăng lại rõ.

| Hàng | Đo trên | ColQwen (A) | ColPali (B) | ColSmol (B) | Gộp 3 model |
|---|---|---|---|---|---|
| P1: độ nén c / độ lệch câu hỏi qshift (cần c ≥ 0,85; qshift ≤ 0,272 / 0,213 / 0,103) | QMVU τ0,07 | 1,022 / 0,020 | 1,005 / 0,005 | 1,013 / 0,009 | |
| P2: Δ nDCG@10 | QMVU τ0,07 − QMVU τ0,02 cũ | +2,96 [+2,57; +3,36] | +1,11 [+0,73; +1,43] | +1,09 [+0,76; +1,40] | |
| **Kết luận câu 1** | P1 và P2 đều đạt | ủng hộ | ủng hộ | ủng hộ | **ỦNG HỘ 3/3** |

Đọc: đổi τ sang 0,07 thì mạng gần như không đổi câu hỏi nữa (qshift ≈ 0, c ≈ 1) và lấy lại +1,1 đến +3,0 điểm. Vậy "đổi câu
hỏi" là **triệu chứng**, còn gốc là τ quá nhỏ.

### 2b. Câu hỏi 2, "lõi QuARI": chỉ đeo kính riêng cho trang (QT) có giúp không?

Dùng **QT** (giữ nguyên câu hỏi, q′ = q), so với M0 (không kính) và TA (kính chung).

| Hàng | ColQwen (A) | ColPali (B) | ColSmol (B) | Gộp 3 model |
|---|---|---|---|---|
| QT τ0,07 − M0 | −0,04 [−0,17; +0,10] | −0,23 [−0,37; −0,10] | −0,26 [−0,43; −0,10] | |
| QT τ0,07 − TA τ0,07 | −0,06 [−0,18; +0,07] | −0,21 [−0,37; −0,06] | −0,43 [−0,57; −0,30] | |
| **Kết luận câu 2 (QT τ0,07)** (đạt cần: Δ − M0 ≥ +0,5, CI > 0, thắng ≥ 4/8 corpus, và hơn TA) | không khác M0 | HẠI | HẠI | **HẠI 2/3, ĐẠT 0/3** |
| QT τ0,02 − M0 (chỉ bỏ q′, giữ τ cũ) | −6,96 [−7,60; −6,27] | −4,48 [−5,03; −3,96] | −1,90 [−2,26; −1,56] | **HẠI 3/3** |

Đọc:
- QT τ0,07: ngang M0 (ColQwen) hoặc kém M0 một chút (ColPali, ColSmol); không hơn kính chung TA ở model nào.
- QT τ0,02: nếu chỉ bỏ q′ mà giữ τ cũ thì còn hại nặng hơn QMVU cũ. Mạng chuyển sang làm méo kính T (‖T − I‖ khoảng 8–13 khi
  train). Đây là lý do câu hỏi 2 phải được chấm ở τ0,07.

---

## 3. Nhiều thước đo (TB mọi câu, Δ so với M0; chỉ mô tả)

**Bảng này là gì:** cùng các biến thể như mục 2, nhưng đo bằng **nhiều thước đo** (định nghĩa ở mục C đầu file). Mỗi ô là
Δ = biến thể − M0 (điểm, thang 0–100), lấy **trung bình trên mọi câu hỏi** của 8 corpus × 6 ngôn ngữ, kèm CI95 theo cụm. Mục
đích: xem cái hại / lợi nằm ở đâu (hạng 1? top-10? lấy đủ trang đúng?).

Lưu ý:
- nDCG@10 ở đây là TB trên mọi câu, nên khác chút với Bảng 1 (TB đều theo corpus).
- Ô không ghi CI là ô mình chỉ chép Δ (CI có trong file kết quả gốc).
- Chỉ để mô tả, không dùng để chấm.

**QT τ0,07 (chỉ kính riêng theo câu):**

| Thước đo | ColQwen (last) | ColPali (best) | ColSmol (best) |
|---|---|---|---|
| Hit@1 | −0,21 [−0,56; +0,16] | −0,23 [−0,62; +0,14] | +0,11 [−0,26; +0,53] |
| MRR | −0,15 [−0,36; +0,07] | −0,22 [−0,45; +0,01] | −0,06 [−0,31; +0,22] |
| nDCG@10 | −0,04 [−0,17; +0,11] | **−0,23** [−0,37; −0,10] | **−0,18** [−0,35; −0,01] |
| Recall@10 | +0,04 [−0,13; +0,20] | **−0,36** [−0,56; −0,18] | −0,20 [−0,46; +0,06] |
| Recall@20 | **−0,27** [−0,42; −0,11] | −0,14 [−0,32; +0,03] | −0,21 [−0,45; +0,03] |
| Lấy đủ @10 | +0,03 [−0,19; +0,25] | **−0,33** [−0,56; −0,11] | −0,10 [−0,37; +0,16] |
| AP | −0,12 [−0,26; +0,03] | **−0,15** [−0,28; −0,02] | −0,16 [−0,30; +0,00] |

**TA τ0,07 (kính dùng chung):**

| Thước đo | ColQwen (last) | ColPali (best) | ColSmol (best) |
|---|---|---|---|
| Hit@1 | −0,10 [−0,36; +0,15] | +0,04 [−0,27; +0,34] | **+0,45** [+0,21; +0,71] |
| MRR | −0,02 | +0,03 | **+0,33** [+0,18; +0,50] |
| nDCG@10 | +0,02 | −0,03 | **+0,19** [+0,09; +0,30] |
| R-precision | −0,02 | −0,06 | **+0,16** [+0,02; +0,32] |
| AP | −0,02 | −0,03 | **+0,18** [+0,09; +0,28] |

**QMVU τ0,07 − M0:**
- ColQwen: âm ở mọi thước đo (Hit@1 −0,79 [−1,35; −0,30]).
- ColPali: nDCG −0,31, Recall@10 −0,48, lấy đủ @10 −0,48 (CI < 0); Hit@1 −0,12 (CI chứa 0).
- ColSmol: nDCG −0,24, MRR −0,34, Recall@20 −0,34 (CI < 0); Hit@1 −0,37 [−0,73; +0,01].

**QT τ0,07 − TA τ0,07:**
- ColQwen: nDCG −0,05; Recall@20 −0,27 (CI < 0).
- ColPali: nDCG −0,21, Recall@10 −0,36, lấy đủ @10 −0,30 (CI < 0).
- ColSmol: nDCG −0,38, MRR −0,39, Recall@5 −0,32, AP −0,34 (CI < 0).

**Thêm q′ ở τ0,07 (QMVU − QT):**
- ColQwen: nDCG −0,32 (CI < 0).
- ColPali: không khác.
- ColSmol: Hit@1 −0,48 [−0,83; −0,18], nDCG −0,05 (CI chứa 0).

---

## 4. Theo ngôn ngữ câu hỏi (ΔnDCG@10 so với M0; chỉ mô tả)

**Bảng này là gì:** Δ nDCG@10 (biến thể − M0, điểm) tách theo **ngôn ngữ của câu hỏi**: mỗi cột lấy trung bình mọi câu viết
bằng ngôn ngữ đó, trên cả 8 corpus; CI95 theo cụm. Mỗi câu hỏi có đủ 6 bản dịch, nên các cột so cùng một tập câu hỏi, chỉ khác
ngôn ngữ.
- EN Anh, FR Pháp, ES Tây Ban Nha, DE Đức, IT Ý, PT Bồ Đào Nha.
- Ô không ghi CI là ô mình chỉ chép Δ; số in đậm là ô có CI không chứa 0.
- Mục đích: xem kính có giúp riêng ngôn ngữ nào không (dữ liệu train chỉ có tiếng Anh).

**QT τ0,07:**

| | EN | FR | ES | DE | IT | PT |
|---|---|---|---|---|---|---|
| ColQwen | +0,23 [−0,01; +0,48] | +0,00 | +0,03 | −0,20 | −0,10 | −0,19 |
| ColPali | −0,17 | −0,17 | **−0,34** | **−0,36** | **−0,44** | +0,07 |
| ColSmol | −0,18 | −0,09 | +0,29 [−0,06; +0,62] | **−0,30** | **−0,62** | −0,20 |

**TA τ0,07:**

| | EN | FR | ES | DE | IT | PT |
|---|---|---|---|---|---|---|
| ColQwen | +0,09 | −0,02 | +0,02 | −0,00 | −0,02 | +0,03 |
| ColPali | −0,12 | +0,12 | −0,24 | −0,03 | −0,15 | **+0,27** |
| ColSmol | +0,12 | **+0,49** | **+0,26** | −0,01 | +0,18 | +0,11 |

**QMVU τ0,07:**
- ColQwen: EN +0,12, 5 ngôn ngữ còn lại −0,31 đến −0,52.
- ColPali: EN −0,19, FR / ES / DE / IT −0,34 đến −0,47 (CI < 0), PT −0,05.
- ColSmol: EN −0,20, FR −0,43, DE −0,32, IT −0,59 (CI < 0), ES +0,05, PT +0,06.

Số in đậm là ô có CI không chứa 0. Bảng có 54 ô, nên vài ô "có ý nghĩa" có thể chỉ do ngẫu nhiên. Không có ngôn ngữ nào
QT τ0,07 dương rõ ở ≥ 2 model. Đức và Ý âm ở cả ColPali lẫn ColSmol.

---

## 5. Thắng / thua Hit@1 so với M0 (số câu)

**Bảng này là gì:** đếm câu hỏi (trên mọi corpus × ngôn ngữ) theo Hit@1.
- **Thắng:** biến thể đưa trang đúng lên hạng 1, còn M0 thì không.
- **Thua:** ngược lại, M0 có trang đúng ở hạng 1, biến thể làm mất.
- Câu mà cả hai cùng đúng hoặc cùng sai (hoà) không được đếm.
- **p:** kiểm định đổi dấu theo cụm (mục D). p nhỏ → thắng và thua lệch nhau thật, không do may.
- Đọc "414 / 529" là 414 câu thắng, 529 câu thua.

| | ColQwen | ColPali | ColSmol |
|---|---|---|---|
| QMVU τ0,07 | 414 / 529 (p 0,00) | 314 / 332 (p 0,58) | 292 / 346 (p 0,05) |
| QT τ0,02 | 901 / 2142 (p 0,00) | 764 / 1497 (p 0,00) | 516 / 818 (p 0,00) |
| **QT τ0,07** | 266 / 296 (p 0,29) | 259 / 292 (p 0,24) | 333 / 317 (p 0,59) |
| TA τ0,07 | 154 / 168 (p 0,50) | 218 / 212 (p 0,83) | **194 / 128 (p 0,00)** |
| QMVU τ0,02 cũ (seed 0) | 678 / 1219 (p 0,00) | 621 / 847 (p 0,00) | 633 / 736 (p 0,03) |

QT τ0,07 làm đổi Hit@1 của khoảng 550–650 câu, nhưng số câu thắng và thua gần cân nhau. Giống như sắp lại kệ sách: đổi chỗ
nhiều cuốn, nhưng tổng thể không gọn hơn.

---

## 6. Độ nén c và đối chứng xáo phần dư (đọc như A1 của nb17)

**Bảng thứ nhất là gì:** trả lời câu hỏi "phần kính làm **đổi thứ hạng** có tốt hơn nhiễu ngẫu nhiên cùng cỡ không".
- Với mỗi câu: điểm biến thể = a + c × điểm M0 + **phần dư**. Phần a + c × M0 giữ nguyên thứ hạng của M0; chỉ phần dư làm đổi
  thứ hạng.
- **Đối chứng:** giữ a + c × M0, nhưng **xáo** phần dư ngẫu nhiên giữa 100 trang ứng viên. Đây là "nhiễu có đúng cỡ như kính
  tạo ra".
- Mỗi ô = ΔnDCG@10 thật − ΔnDCG@10 đối chứng (điểm), CI95 theo cụm.
- **Cách đọc:**
  - CI > 0 → kính đổi thứ hạng **có chủ đích** hơn nhiễu, nhưng điều đó **không** có nghĩa là hơn M0. Ví dụ QT τ0,07 ColSmol:
    +0,53 so với nhiễu, nhưng −0,26 so với M0.
  - CI chứa 0 → **như nhiễu**.
- Ví dụ đời thường: một người xếp lại kệ sách. "Hơn nhiễu" là xếp khá hơn một người xếp bừa cùng số lần đổi chỗ, nhưng vẫn có
  thể kém hơn để nguyên kệ như cũ.

| Biến thể (checkpoint so sánh) | ColQwen (last) | ColPali (best) | ColSmol (best) |
|---|---|---|---|
| QMVU τ0,07 | +0,68 [+0,47; +0,87] | +0,18 [+0,02; +0,33] | +0,39 [+0,25; +0,54] |
| **QT τ0,07** | +0,32 [+0,19; +0,45] | **+0,09 [−0,04; +0,21] → như nhiễu** | +0,53 [+0,37; +0,69] |
| TA τ0,07 | +0,11 [+0,03; +0,19] | +0,19 [+0,08; +0,30] | +0,37 [+0,28; +0,47] |
| QT τ0,02 | +0,72 | +0,39 [−0,07; +0,87] → như nhiễu | +1,12 |

**Chẩn đoán QT τ0,07:**

**Bảng thứ hai là gì:** đo bản thân kính QT τ0,07 (định nghĩa ở mục E đầu file), không phải điểm tìm kiếm.
- **c trung vị:** ≈ 1 nghĩa là không nén thang điểm.
- **R²:** phần điểm giải thích được bởi M0 co giãn; 1 − R² ≈ phần kính đổi thứ hạng (ColSmol đổi nhiều nhất, khoảng 13%).
- **tdev:** kính khác "kính trong suốt" bao nhiêu.
- **spec:** phần kính khác nhau giữa các câu (TA luôn bằng 0).

| | c trung vị | R² | tdev | spec (phần riêng theo câu) |
|---|---|---|---|---|
| ColQwen | 1,017 | 0,976 | 0,149 | 0,359 |
| ColPali | 0,995 | 0,973 | 0,139 | 0,251 |
| ColSmol | 1,027 | 0,868 | 0,186 | 0,347 |

**Đọc:**
- Không có nén (c ≈ 1). Kính riêng theo câu thật sự thay đổi theo câu (spec 0,25–0,36).
- Phần thay đổi thứ hạng mà kính tạo ra:
  - ColPali: **như nhiễu**;
  - ColQwen, ColSmol: có chút thông tin (tốt hơn nhiễu cùng cỡ) nhưng vẫn không vượt M0.
- Theo cùng thước đo, TA có "thông tin hữu ích" ở cả 3 model, và chỉ ColSmol cho ra Δ dương.

---

## 7. Ý nghĩa với câu hỏi chính ("trên lý thuyết QMV > MaxSim")

- nb19 **không đổi** kết luận của nb18. Kính riêng theo câu (lõi QuARI) không giúp MaxSim trên ViDoRe v3: 0/3 model đạt và
  2/3 model hại.
- Điều nb19 thêm vào:
  1. **Thước đo:** cái hại của QT τ0,07 nằm ở nDCG, Recall@10 và "lấy đủ trang đúng", chứ không ở Hit@1. Ở ColPali, kính
     riêng làm **mất trang đúng khỏi top-10**.
  2. **Kính riêng không làm tốt hơn kính chung**, kể cả khi tính trên mọi thước đo. Trường hợp duy nhất có cải thiện ổn
     định là kính **chung** (TA) ở ColSmol. Điều này đi ngược ý tưởng "mỗi câu một kính".
  3. Ở ColPali, những gì kính riêng thay đổi **không khác nhiễu ngẫu nhiên**.

---

## 8. Lưu ý khi trích

- Mục 3–6 là **mô tả**. Có rất nhiều phép so, nên ô nào có CI không chứa 0 cũng không được trích như một phát hiện độc lập.
- 1 seed mỗi biến thể.
- QT là biến thể **lệch QuARI** (giữ q′ = q). Các chỗ lệch chung xem ở CLAUDE.md mục 3.
- **Gắn input lần sau:**
  - mỗi model chỉ gắn **một** bản output nb18 (ColSmol lần này bị gắn 2 bản);
  - kiểm tra mục 4 của notebook hiện đủ 3 model;
  - **đổi tên file kết quả khi tải về**, để không ghi đè lần chạy trước.
