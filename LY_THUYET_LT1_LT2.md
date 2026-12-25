# LT1 và LT2: hai lý do "trên lý thuyết QMV > MaxSim", và dữ liệu nói gì

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

> Cập nhật: 2026-12-05. Mọi số liệu dưới đây là số đo thật trên Kaggle (ViDoRe v3, 8 corpus × 6 ngôn ngữ, 14.514 câu hỏi,
> CI95 bootstrap theo cụm câu hỏi). Model được soi là **QMVU τ = 0,02** (bản train cũ, 3 seed) trên ColQwen2.5, ColPali v1.3,
> ColSmol-256M, trừ khi ghi khác.

---

## 0. Bối cảnh trong 5 dòng

- **MaxSim (M0):** mỗi token câu hỏi tìm ô (patch) giống nó nhất trên trang. Điểm trang = trung bình các mức giống đó.
  Không gian so sánh **giống nhau cho mọi câu hỏi**.
- **QuARI → QMVU:** một mạng nhỏ đọc câu hỏi, sinh ra phép biến đổi `T` riêng cho câu đó (và một câu hỏi chỉnh lại `q′`).
  Điểm trang = (1/m) Σ_i max_j cos(q′_i, T·d_j).
- **LT0 (bao hàm):** lúc khởi tạo T = I, q′ = q, nên QMVU **đúng bằng** M0. Vậy về nguyên tắc, train tốt thì không được
  kém M0.
- **LT1 và LT2** là hai cơ chế cụ thể giải thích *vì sao* QMVU **nên hơn** M0. Cả hai lấy từ đề cương (mục 2.3, 2.5, 3.3)
  và từ tinh thần của paper QuARI.

---

## 1. LT1: "không gian so sánh cố định" và chuyện tách trang na ná nhau

### 1.1. Phát biểu

Với MaxSim, trang được mã hoá **một lần, trước khi biết câu hỏi**. Mỗi vector 128 chiều đo nhiều khía cạnh cùng lúc: chữ,
số, bố cục, màu… Nhưng với một câu hỏi cụ thể, chỉ vài khía cạnh là quan trọng.

LT1 nói: một `T` riêng cho câu hỏi hoạt động như **kính lọc**. Nó nhấn các chiều giúp phân biệt và giảm các chiều không liên
quan. Nhờ đó trang đúng được **tách** khỏi những trang sai trông na ná nó.

### 1.2. Ví dụ đời thường

Bạn tìm "báo cáo doanh thu **2023** của ACME". Trong kho có báo cáo **2023** và báo cáo **2021**, cùng mẫu trình bày, cùng
bảng, chỉ khác vài con số. MaxSim thấy hai trang gần như giống hệt nhau, vì phần lớn nội dung trùng.

Một kính lọc tốt cho câu này sẽ "phóng to" chiều liên quan đến **năm / con số**, nên hai trang được kéo xa nhau.

### 1.3. Dự đoán kiểm được (đặt trước khi có kết quả)

Nếu LT1 đúng thì:
1. QMVU **có lợi nhiều hơn** ở câu M0 khó tách. Cụ thể: khoảng cách điểm hạng 1 – hạng 2 của M0 (`m0_gap12`) nhỏ, hoặc trang
   sai hạng 1 là trang anh em cùng tài liệu / gần trùng. Hệ số hồi quy của `m0_gap12` phải **âm**.
2. Ở các câu QMVU thắng, phần thay đổi phải dồn vào **từ nội dung và số** (những mảnh mang chiều phân biệt), không phải vào
   dấu câu hay token đệm. Chỉ số kiểm: "mỗi mảnh: nội dung − còn lại" > 0, CI > 0.

### 1.4. Đã kiểm thế nào, ra sao

| Phép kiểm | Notebook | Dự đoán của LT1 | Kết quả (ColQwen / ColPali / ColSmol) |
|---|---|---|---|
| Hệ số hồi quy của `m0_gap12` | nb16 | < 0 | +0,57 / +0,21 / −0,12 (ColSmol không có ý nghĩa thống kê): **ngược** |
| Nhóm câu "ít hại hơn" có thắng thật không | nb16 | TB nhóm > 0 | Mọi nhóm "ít hại hơn" vẫn **âm**, CI dưới 0 |
| Coi trang gần trùng là đúng thì còn thua không | nb15 | thua phải biến mất | Δ Hit@1 vẫn −3,72 / −1,56 / −1,27 |
| Mảnh từ, sau khi bỏ phần nén thang điểm (W3) | nb17 A2 | nội dung − còn lại > 0 | −0,15 [−0,23; −0,07] / −0,17 [−0,26; −0,09] / −0,66 [−0,80; −0,52]: **ngược** |
| Độ dốc theo `m0_gap12` có riêng của QMVU không | nb17 A1 | — | Nhiễu ngẫu nhiên cùng cỡ tái tạo 81–98% độ dốc → phần lớn là **hiệu ứng chung** |

Một quan sát thêm ở nb17 A2 (mô tả, chưa kiểm): loại mảnh có phần thay đổi lớn nhất trên mỗi mảnh là **token đệm**
(augmentation), ở cả câu thắng lẫn câu thua, theo hai chiều ngược nhau. Đó là dáng của nhiễu, không phải của một kính lọc
nhắm vào nội dung.

### 1.5. Kết luận hiện tại về LT1

**Không được ủng hộ** trên dữ liệu này, ở cả mức câu hỏi lẫn mức mảnh từ.

Không nên viết "LT1 bị bác". Lý do: nb17 cho thấy độ dốc theo `m0_gap12` mà nb16 dùng để "bác" phần lớn cũng xuất hiện
khi thay QMVU bằng nhiễu ngẫu nhiên cùng cỡ. Vậy phép kiểm đó chủ yếu đo một hiệu ứng chung, không đo riêng cơ chế LT1.

---

## 2. LT2: "khớp giả", MaxSim bị kéo bởi ô không liên quan

### 2.1. Phát biểu

MaxSim lấy **max** trên hàng trăm ô của trang. Càng nhiều ô, càng dễ có một ô không liên quan (nền, lề, **header/footer**,
chữ trang trí) tình cờ đạt điểm cao, và trang sai được điểm cao nhờ những ô đó.

LT2 nói: `T` riêng theo câu có thể **giảm các hướng đặc trưng không liên quan**, nên token câu hỏi khớp vào vùng bằng chứng
nhiều hơn và khớp nhầm ít đi.

Ngay từ đầu, đề cương (mục 4.3) đã cảnh báo LT2 **có thể phản tác dụng**. QuARI chuẩn hoá `T·d` về độ dài 1, nên một ô gần
như rỗng thông tin cũng bị kéo lên độ dài 1, và MaxSim có thể chọn đúng ô đó.

### 2.2. Ví dụ đời thường

Mọi trang báo cáo của một công ty đều có cùng dòng chân trang "ACME Annual Report – Confidential". Câu hỏi có chữ "ACME" sẽ
khớp rất mạnh vào chân trang của **mọi** trang, đúng hay sai đều thế. Điểm của trang sai được "độn" lên.

Một kính lọc tốt sẽ làm mờ phần chân trang lặp lại đó.

### 2.3. Dự đoán kiểm được (đặt trước, nb17 A3, dải 10% trên cùng và dưới cùng trang)

Chỉ xét câu M0 sai ở hạng 1. LT2 **được ủng hộ** ở một model khi cả ba điều sau đúng, mọi CI không chứa 0:
- **(a) Tiền đề:** trang sai của M0 khớp vào header/footer **nhiều hơn** trang đúng. Đây là điều kiện để LT2 có việc để làm.
- **(b) Cơ chế:** QMVU **giảm** khớp vào dải đó trên trang sai, và giảm nhiều hơn trên trang đúng.
- **(c) Hệ quả:** 25% câu có trang sai dựa vào dải nhiều nhất được QMVU giúp nhiều hơn (ΔnDCG@10).

LT2 **bị bác** khi (a) đúng nhưng (b) hoặc (c) ngược chiều. Các trường hợp khác: không kết luận.

### 2.4. Đã kiểm thế nào, ra sao

| Phép kiểm | Notebook | Dự đoán của LT2 | Kết quả (ColQwen / ColPali / ColSmol) |
|---|---|---|---|
| Phép đo có tín hiệu không | nb15 | — | Với bbox ≤ 25% trang, M0 khớp vào vùng bằng chứng gấp 2,3–2,4 lần ngẫu nhiên: **phép đo dùng được** |
| Δ tỉ lệ token khớp vào vùng bằng chứng (trên 100 token) | nb15 | > 0 | −1,4 / +0,2 / −0,8, kể cả ở câu QMVU thắng: **không ủng hộ** |
| (a) Trang sai − trang đúng: % khớp vào dải đầu/cuối | nb17 A3 | > 0 | −0,44 [−0,99; +0,13] / −0,24 [−0,80; +0,24] / −0,84 [−1,26; −0,42]: **tiền đề không đúng** |
| Tỉ lệ khớp dải so với ngẫu nhiên (19%) | nb17 A3 | khớp dải > ngẫu nhiên | Trang sai 19,9 / 15,9 / 15,1%: **không cao hơn ngẫu nhiên** |
| (b) Δ QMVU khớp dải trên trang sai | nb17 A3 | < 0 | +1,20 / −0,16 / +0,79: ColQwen, ColSmol **tăng** (mô tả) |

### 2.5. Kết luận hiện tại về LT2

**Không kết luận (3/3 model), vì tiền đề sai.** Trên ViDoRe v3, trang sai của M0 **không** khớp vào header/footer nhiều
hơn trang đúng. Kịch bản "khớp nhầm header/footer" không phải lý do M0 sai, nên LT2 không có chỗ để giúp.

Phép đo gần nhất với cơ chế (vùng bằng chứng, nb15) cũng đi ngược LT2.

---

## 3. Tóm tắt một bảng

| | LT1: tách trang na ná nhau | LT2: giảm khớp nhầm |
|---|---|---|
| Nguồn | Đề cương 2.3, 3.3 ("không gian so sánh cố định", "phân biệt tinh vi") | Đề cương 2.5, 3.3 ("khớp giả"); cảnh báo ở 4.3 |
| Kịch bản có xảy ra trên dữ liệu không | Có: có câu M0 khó tách, có trang gần trùng (7,7 / 5,9 / 2,8% lỗi M0) | **Không rõ**: trang sai không khớp header/footer nhiều hơn trang đúng |
| QMVU có làm điều lý thuyết dự đoán không | Không: mảnh nội dung không gánh phần thắng; nhóm khó tách không được lợi | Không: khớp vào vùng bằng chứng giảm hoặc không đổi |
| Kết luận | **Không được ủng hộ** | **Không kết luận** (tiền đề sai) |

---

## 4. Lưu ý quan trọng khi đọc

1. **Model được soi gần như không dùng `T` riêng từng câu.** nb16 cho thấy QMVU τ0,02 gây hại chủ yếu qua `q′`: q′ lệch xa
   q (cos ≈ 0,46 / 0,58 / 0,80), mọi điểm bị nén, còn `T` chủ yếu bù lại. Trong khi đó, LT1 và LT2 đều nói về **T**.
   Vì vậy, các phép kiểm ở trên cho biết "QMVU đã train **không** làm điều LT1/LT2 mô tả". Chúng **chưa** cho biết "một T riêng
   theo câu, nếu được train tốt, cũng không thể làm điều đó".
2. **Phép kiểm trực tiếp cho T là nb18 (biến thể "chỉ T", q′ = q, τ = 0,07).** Ở ColQwen, nó không khác M0 (−0,04
   [−0,18; +0,09]) và không hơn T dùng chung (TA). ColPali và ColSmol **chưa chạy**. Kết luận chung cần ≥ 2/3 model.
3. **LT2 mới được kiểm ở một dạng "vùng không liên quan"**: dải 10% đầu/cuối trang, theo ô khớp mạnh nhất (argmax). Nền
   trang, lề trái/phải và chữ trang trí giữa trang chưa được đo riêng.
4. **Chưa soi LT1/LT2 trên QMVU τ0,07** (bản bỏ được đường vòng q′). Đó là model gần QuARI hơn, nhưng vẫn kém M0 −0,37 ở
   ColQwen.
5. Tất cả phân tích theo nhóm và theo mảnh là **mô tả trên model đã train**. Chúng cho biết điều gì "đi kèm" thắng / thua,
   không chứng minh "gây ra".
