# Chia tập "nDCG mức C" thành 2 phần, và các lý thuyết mới về điểm yếu của MaxSim

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

*Báo cáo ngày 10/12/2026. Mọi con số là số đo thật trên Kaggle (notebook 18, 19, 22, 23), trừ những chỗ ghi "tính tay". Điểm
chấm lý thuyết (phần 5) dùng một thang tự đặt, có phần chủ quan; thang được nêu rõ để người đọc tự chấm lại. Báo cáo đi kèm
[BAO_CAO_NB22_LY_THUYET.md](BAO_CAO_NB22_LY_THUYET.md) (LT1 / LT2 bản chung) và không thay thế báo cáo đó.*

> **Lưu ý quan trọng khi trích dẫn.** Tập 8.661 câu và hai phần của nó đều được **chọn ra sau khi xem kết quả**. Mọi bảng điểm
> của chúng phải được trình bày **cùng với** dòng "toàn bộ bộ test", trên đó phương pháp mới không hơn MaxSim. Phần 4 có câu
> mẫu để dùng trong báo cáo.

---

## 1. Tóm tắt

1. **Chia tập 8.661 câu thành 2 phần theo chủ đề của luật** (phần 3):
   - **Phần 1 "con số / bảng":** 4.876 câu. Kính thắng MaxSim ở cả 3 model; ΔnDCG@10 = +0,30 · +0,24 · +0,44, khoảng tin cậy
     (CI) đều trên 0.
   - **Phần 2 "còn lại":** 3.785 câu. Thắng ≈ thua; ΔnDCG@10 ≈ +0,02 · +0,08 · +0,11 (tính tay, chưa có CI).
2. **Năm lý thuyết** (phần 5). Mỗi lý thuyết nêu **điểm yếu cụ thể của MaxSim gốc** và **cách kính riêng theo câu hỏi xử lý nó**,
   kèm dự đoán và điều kiện bác bỏ:

   | Lý thuyết | Điểm yếu của MaxSim | Điểm /10 |
   |---|---|---|
   | **LT8** Sửa đúng hướng nhưng trả giá | MaxSim sai có hệ thống, nhưng điểm các trang sát nhau nên mọi lần sửa đều rủi ro | 8 |
   | **LT3** Encoder yếu | MaxSim không tự tách được khía cạnh khi vector bị trộn lẫn | 8 |
   | **LT-SỐ** Chữ số / ô bảng "đâu cũng có" | Mỗi chữ số của câu hỏi tìm được chỗ khớp ở bất kỳ trang nhiều số nào | 5 |
   | **LT7** Luật chấm không học | MaxSim chấm mọi loại câu hỏi theo cùng một luật cố định | 4 |
   | **LT10** Khác ngôn ngữ | Khớp từng mảnh từ yếu khi câu hỏi và trang khác ngôn ngữ | 2 |

3. **Câu chuyện chung** (phần 6): kính **có** tìm ra một phần lỗi thật của MaxSim, nhất là ở câu hỏi con số trên trang bảng
   (Phần 1). Tuy vậy, cái giá của việc xáo thứ hạng ở những chỗ khác làm tổng thể chỉ hoà.

---

## 2. Thuật ngữ dùng trong báo cáo

| Từ | Nghĩa |
|---|---|
| **MaxSim / M0** | Cách chấm gốc của ColPali: mỗi mảnh từ (token) của câu hỏi tìm **một** ô ảnh giống nó nhất trên trang; điểm trang = trung bình các mức giống đó. M0 là model gốc chấm bằng MaxSim |
| **Kính T / QT** | Phương pháp mới, theo ý tưởng QuARI. Một mạng nhỏ đọc câu hỏi và sinh ra một phép biến đổi T (ma trận 128×128) **riêng cho câu đó**. T được áp lên vector của mọi ô trang, chuẩn hoá lại, rồi mới chấm MaxSim: điểm = trung bình_i max_j cos(q_i, T·d_j). QT là bản "chỉ kính" (giữ nguyên câu hỏi), τ = 0,07, 1 seed |
| **TA** | Kính **chung**: một T học được, dùng cho mọi câu hỏi |
| **Thắng / thua / hoà** | Với từng câu: QT cho điểm cao hơn / thấp hơn / bằng M0 |
| **Δ** | Điểm QT − điểm M0, thang 0–100. Ví dụ +0,30 nghĩa là hơn 0,30 điểm trên 100. Ngưỡng "đạt" đặt trước của dự án là +0,5 |
| **CI** | Khoảng tin cậy 95%, bootstrap theo cụm câu hỏi (6 bản dịch của một câu luôn đi cùng nhau). CI nằm hẳn trên 0 nghĩa là chênh lệch khó do may rủi |
| **Ba model** | Mỗi ô số ghi theo thứ tự ColQwen2.5 (mạnh) · ColPali v1.3 (trung bình) · ColSmol-256M (yếu) |

---

## 3. Cách chia tập 8.661 câu thành 2 phần

### 3.1 Tập 8.661 câu từ đâu ra

- Notebook 22 thử 12.505 luật 1–2 điều kiện. Mỗi luật là một điều kiện trên câu hỏi hoặc trang đúng, ví dụ "câu hỏi trích xuất &
  trang nhiều chữ số". Chỉ dùng đặc trưng **không phụ thuộc model**.
- Các luật được ghép **tham lam**: mỗi bước thêm luật nào làm tập lớn lên nhiều nhất, miễn là ở **cả 3 model** QT thắng > thua và
  cận dưới CI > 0 (mức C). Kết quả là 30 luật, 8.661 câu (59,7% bộ test).
- Đối chứng "tung đồng xu": chạy lại toàn bộ quy trình trên dữ liệu đổi dấu ngẫu nhiên 20 lần. 1/20 lần cho tập lớn bằng hoặc
  hơn, nên p ≈ 0,095, **chưa đạt mức 0,05**.

### 3.2 Quy tắc chia

1. Mỗi luật được xếp vào một trong 4 chủ đề, theo nội dung của điều kiện (bảng dưới).
2. Mỗi câu thuộc chủ đề của **luật đầu tiên** (theo thứ tự ghép) chứa nó, nên không câu nào bị đếm hai lần.
3. **Phần 1 = chủ đề "con số / bảng"** (8 luật). **Phần 2 = ba chủ đề còn lại** (22 luật).

Lý do tách đúng chỗ này: notebook 23 đo từng chủ đề riêng. Chỉ chủ đề "con số / bảng" tự đứng được, tức là đạt mức C ở cả 3 model
(bảng 4.2). Ba chủ đề còn lại không đạt cả khi đứng riêng lẫn khi gộp lại.

**8 luật của Phần 1:**

| Luật (tên trong code) | Nghĩa |
|---|---|
| `x_md_digit > P50 & x_qtg == extractive` | Trang đúng có tỉ lệ chữ số trên trung vị **và** câu hỏi trích xuất (luật lớn nhất, 1.920 câu) |
| `lang == french & x_md_pipe > P50` | Câu tiếng Pháp **và** trang có mật độ ký tự bảng `\|` trên trung vị |
| `qtype has numerical & x_pno <= P25` | Câu hỏi về con số **và** trang đúng nằm ở phần đầu tài liệu |
| `md_len > P50 & x_md_pipe > P75` | Trang dài **và** rất nhiều bảng |
| `n_rel > P50 & qtype has numerical` | Nhiều trang đúng **và** câu hỏi về con số |
| `corpus == hr & qtype has numerical` | Tài liệu nhân sự **và** câu hỏi về con số |
| `x_ans_n > P75 & x_md_pipe > P75` | Nhiều đáp án **và** trang rất nhiều bảng |
| `lang == french & x_md_pipe > P25` | Câu tiếng Pháp **và** trang có bảng |

**Phần 2** gồm 3 chủ đề:
- *nội dung không phải chữ* (biểu đồ, infographic…; 8 luật, 1.767 câu);
- *vùng bằng chứng sát mép trên / dưới* (4 luật, 384 câu);
- *khác* (10 luật, 1.634 câu, ví dụ "vật lý & câu so sánh", "multi-hop & trang ít bảng").

---

## 4. Điểm của 2 phần

### 4.1 Bảng chính

Mỗi ô: ColQwen · ColPali · ColSmol.

| | **Phần 1: con số / bảng** | **Phần 2: còn lại** | Cả tập 8.661 câu | Toàn bộ bộ test |
|---|---|---|---|---|
| Số câu (số cụm) | 4.876 (1.358) | 3.785 | 8.661 (1.824) | 14.514 (2.341) |
| **nDCG@10** thắng / thua / hoà | 1055/888/2933 · 847/833/3196 · 960/836/3080 | 744/753/2288 · 750/704/2331 · 702/752/2331 | 1799/1641/5221 · 1597/1537/5527 · 1662/1588/5411 | 2882/2960/8672 · 2493/2869/9152 · 2511/2892/9111 |
| Tỉ lệ thắng : thua (nDCG) | 1,19 · 1,02 · 1,15 | 0,99 · 1,07 · 0,93 | 1,10 · 1,04 · 1,05 | 0,97 · 0,87 · 0,87 |
| nDCG@10 M0 → QT | 52,95 → 53,25 · 39,41 → 39,65 · 27,78 → 28,22 | 55,8 → 55,8 · 46,6 → 46,6 · 27,6 → 27,7 | 54,20 → 54,38 · 42,53 → 42,70 · 27,71 → 28,01 | 54,73 → 54,69 · 43,32 → 43,09 · 27,41 → 27,22 |
| **ΔnDCG@10** [CI] | **+0,30 [+0,07; +0,54] · +0,24 [+0,03; +0,48] · +0,44 [+0,16; +0,73]** | ≈ +0,02 · +0,08 · +0,11 (chưa có CI) | +0,17 [−0,01; +0,34] · +0,17 [−0,00; +0,35] · +0,29 [+0,07; +0,53] | −0,04 [−0,18; +0,09] · −0,23 [−0,37; −0,10] · −0,18 [−0,35; −0,02] |
| **Hit@1** thắng / thua / hoà | 104/101/4671 · 107/87/4682 · 123/93/4660 | 72/73/3640 · 78/69/3638 · 101/83/3601 | 176/174/8311 · 185/156/8320 · 224/176/8261 | 266/296/13952 · 259/292/13963 · 333/317/13864 |
| Hit@1 M0 → QT | 50,94 → 51,00 · 37,26 → 37,67 · 24,45 → 25,06 | 54,3 → 54,3 · 43,8 → 44,0 · 23,4 → 23,8 | 52,42 → 52,44 · 40,12 → 40,46 · 23,97 → 24,52 | 53,35 → 53,14 · 41,81 → 41,59 · 23,97 → 24,08 |
| **ΔHit@1** [CI] | +0,06 [−0,60; +0,65] · +0,41 [−0,22; +1,05] · +0,62 [−0,04; +1,27] | ≈ −0,03 · +0,24 · +0,48 (chưa có CI) | +0,02 [−0,45; +0,51] · +0,33 [−0,13; +0,82] · +0,55 [+0,07; +1,03] | −0,21 [−0,57; +0,17] · −0,23 [−0,60; +0,14] · +0,11 [−0,28; +0,48] |

**Cách tính Phần 2.**
- Số thắng / thua / hoà là **chính xác**: lấy cả tập trừ Phần 1.
- Điểm trung bình là **tính tay** từ các bảng notebook 23 đã làm tròn 2 chữ số: (8.661 × cả tập − 4.876 × Phần 1) / 3.785. Sai số
  làm tròn khoảng ±0,02 điểm.
- Muốn có CI cho Phần 2 thì phải chạy lại notebook 23 với nhóm mới (CPU, dưới 1 phút). Việc này chưa làm.

### 4.2 Mức đạt ở cả 3 model

- **A:** thắng > thua.
- **B:** thắng ≥ 1,5 × thua.
- **C:** thắng > thua và cận dưới CI > 0.

| | nDCG@10 | Hit@1 |
|---|---|---|
| Phần 1 | **C** | A |
| Phần 2 | không đạt (thua > thắng ở ColQwen, ColSmol) | không đạt (ColQwen 72/73) |
| Cả tập 8.661 câu | A (C nếu dùng CI giải tích như lúc chọn) | A |
| Toàn bộ bộ test | không đạt | không đạt |

### 4.3 Đọc bảng

- **Phần 1 gánh gần như toàn bộ phần thắng.** Đứng riêng, nó dương rõ theo nDCG@10 ở cả 3 model, Δ gần gấp đôi cả tập.
- **Phần 2 đúng là "thắng ≈ thua":** Δ gần 0, tỉ lệ thắng : thua quanh 1.
- **Phần 1 thắng ở nDCG nhưng gần như không thắng ở Hit@1.** Kính hầu như không đổi trang đứng đầu (chỉ khoảng 200 trên 4.876 câu
  có thay đổi Hit@1). Cái nó đổi chủ yếu là thứ tự các trang đúng **ở hạng 2–10**, tức là đưa thêm trang đúng lên top 10.
- **Ở ColPali, số câu thắng của Phần 1 chỉ nhỉnh hơn số câu thua** (847 so với 833). Phần 1 đạt mức C nhờ mức tăng trung bình có
  CI > 0, không phải nhờ số câu thắng áp đảo.
- **Mức tăng của Phần 1 còn dưới ngưỡng +0,5 điểm** đã đặt trước cho dự án. Ví dụ ColQwen 52,95 → 53,25, tăng tương đối khoảng
  0,6%.

### 4.4 Trình bày trung thực (bắt buộc khi đưa vào báo cáo)

Câu mẫu:

> *"Trên toàn bộ ViDoRe v3, kính riêng theo câu hỏi (QT) không hơn MaxSim (ΔnDCG@10 −0,04 / −0,23 / −0,18). Để tìm nơi phương pháp
> có ích, chúng tôi phân tích thêm và ghép 30 luật thành một tập 8.661 câu mà ở cả 3 model QT thắng nhiều hơn thua. Tập này được
> **chọn sau khi xem kết quả** (12.505 luật đã thử; đối chứng ngẫu nhiên p ≈ 0,095; 1 seed). Trong tập đó, phần câu hỏi con số
> trên trang có bảng / nhiều chữ số (4.876 câu) cho ΔnDCG@10 +0,30 / +0,24 / +0,44, CI > 0 ở cả 3 model. Phần còn lại hoà
> (≈ +0,02 / +0,08 / +0,11). Đây là **giả thuyết cần kiểm chứng**, chưa phải kết luận."*

**Không nên** gọi Phần 1 hay cả tập 8.661 câu là "bộ dữ liệu thực nghiệm" mà bỏ mất các ý trong ngoặc ở câu mẫu trên. Lý do: tập
được chọn **vì** QT thắng ở đó. Nếu báo "QT thắng trên tập này" mà không nói rõ thì đó là lập luận vòng tròn, giống như chọn ra
những trận đội nhà thắng rồi báo rằng đội nhà thắng nhiều.

**Cách lấy một con số "đẹp" mà hợp lệ** (chưa làm):
- **Chia đôi theo cụm:** tìm luật trên một nửa bộ test, đo trên nửa kia. Chạy trên CPU, dùng lại output notebook 22; thời gian ước
  lượng vài phút.
- **Chạy thêm seed QT:** GPU, khoảng 1,5–2 giờ mỗi model (ước lượng). Kiểm xem Phần 1 có dương lặp lại không.

---

## 5. Các lý thuyết: điểm yếu của MaxSim và cách kính xử lý

### 5.0 Cách đọc và thang chấm

Mỗi lý thuyết gồm:
- **Điểm yếu của MaxSim:** cơ chế cụ thể, kèm ví dụ.
- **Kính xử lý thế nào:** cơ chế trên công thức điểm = trung bình_i max_j cos(q_i, T·d_j).
- **Dự đoán**, chia 3 mức:
  - (a) **nơi** kính có ích;
  - (b) **triệu chứng** của điểm yếu ở M0;
  - (c) **cơ chế** kính sửa đúng lỗi đó.
- **Kết quả hiện có** và **điều gì sẽ bác bỏ** lý thuyết.

**Thang chấm** (mỗi tiêu chí 0 / 1 / 2, tổng 10, giống [BAO_CAO_NB22_LY_THUYET.md](BAO_CAO_NB22_LY_THUYET.md) mục 6.1):

| Tiêu chí | 0 | 1 | 2 |
|---|---|---|---|
| A. Cơ chế | không rõ | hợp lý nhưng có phản lý lẽ, hoặc điểm yếu nêu chung chung | điểm yếu cụ thể, nối rõ với QuARI / tài liệu cơ sở, dự đoán kiểm được |
| B. Khớp QT τ0,07 | không / ngược | một phần | cùng hướng ở cả 3 model |
| C. Lặp lại ở biến thể khác (QMVU cũ, TA) | không / ngược | yếu hoặc chọn sau | rõ, nhiều model |
| D. Mức (b), (c) đo được | chưa đo / ngược | gián tiếp | trực tiếp, đúng hướng |
| E. Không phải may rủi | chỉ có kết quả chọn sau | có phép so trên toàn bộ bộ test | phép thử có tiêu chí đặt trước, đạt |

**Thứ tự đánh số** giữ như trong trao đổi trước để khỏi lẫn. LT1 / LT2 (bản chung, từ tài liệu cơ sở lý thuyết) nằm ở báo cáo nb22.
Hai lý thuyết không nêu điểm yếu của MaxSim được tách riêng ra mục 5.6.

---

### 5.1 LT-SỐ: chữ số và ô bảng "đâu cũng có" (gắn trực tiếp với Phần 1)

Đây là dạng cụ thể của LT2 ("khớp giả về hình thức", ví dụ *"một khung bảng, một con số bất kỳ"*), cộng thêm ý của LT1 (chi tiết
phân biệt bị chìm).

**Điểm yếu của MaxSim.**
1. **Lấy max trên mọi ô.** Mỗi mảnh từ chỉ cần **một** ô giống nó. Tokenizer của Qwen tách chữ số thành từng ký tự; điều này đã
   kiểm, còn tokenizer của ColPali và ColSmol chưa kiểm. Vì vậy câu hỏi "doanh thu năm 2023" có 4 mảnh từ "2", "0", "2", "3". Trên
   một trang nhiều số, mảnh nào cũng tìm được một ô có chữ số giống nó, **dù trang đó sai**.
2. **Mọi mảnh từ có trọng số bằng nhau (1/m).** Ở câu hỏi con số, các mảnh chữ số chiếm một phần lớn điểm. Trang **nhiều số** được
   cộng điểm vì "nhiều số", không phải vì đúng số. Thông tin thật sự phân biệt (tên hàng / cột đi kèm con số, năm, đơn vị) chỉ là
   phần nhỏ của điểm.
3. **Vector ô được mã hoá trước khi biết câu hỏi**, nên không thể "biết" rằng với câu hỏi này, ô số chỉ đáng điểm khi đứng cạnh
   đúng nhãn.

**Kính xử lý thế nào.** T sinh ra từ chính câu hỏi và được áp lên mọi ô trước khi chuẩn hoá.
- Kính có thể **thu nhỏ** những hướng trong vector mang tính "chung chung kiểu số / kiểu khung bảng", và **phóng to** những hướng
  mang ngữ cảnh mà câu hỏi cần (tên hàng, năm, đơn vị).
- Vì có bước chuẩn hoá cos(q, T·d), một ô chỉ có "dáng số" mà không có ngữ cảnh sẽ mất phần lớn độ giống. Ô số đứng đúng hàng / cột
  thì giữ được.
- MaxSim gốc không làm được việc này vì nó dùng một thước đo cố định cho mọi câu hỏi.

**Dự đoán.**

| Mức | Dự đoán | Kết quả hiện có | Điều gì sẽ bác bỏ |
|---|---|---|---|
| (a) Nơi | Kính có ích ở câu hỏi con số / trích xuất trên trang nhiều số / bảng | **Khớp:** Phần 1 ΔnDCG +0,30 · +0,24 · +0,44, CI > 0 cả 3 model. Tập chọn sau | Ở một nửa dữ liệu chưa dùng để chọn luật, nhóm này không còn dương |
| (b) Triệu chứng ở M0 | Ở các câu này, trang sai đứng cao của M0 nhận **nhiều điểm từ mảnh chữ số** hơn trang đúng | **Chưa đo** | Mảnh chữ số không đóng góp cho trang sai nhiều hơn trang đúng |
| (c) Cơ chế | Qua kính, phần mảnh chữ số khớp **ngoài vùng bằng chứng** giảm, nhất là trên trang sai | **Chưa đo** | Tỉ lệ này không giảm |

**Thêm một quan sát khớp với lý thuyết:** Phần 1 thắng ở nDCG chứ ít thắng ở Hit@1 (mục 4.3). Ở trang bảng, thường có nhiều trang
đúng (ví dụ báo cáo nhiều năm). Kính đẩy thêm trang đúng vào top 10, nhưng ít khi lật trang hạng 1.

**Phép kiểm cũ có liên quan:** dạng "dòng tiêu đề / chân trang lặp lại" của LT2 đã **sai** ở notebook 17. Đó là một dạng khác của
khớp giả, không phải dạng chữ số.

**Điểm: A 2 · B 2 · C 1 · D 0 · E 0 = 5/10.**
- C = 1: QMVU cũ cũng thắng ở vài nhóm con số, nhưng đều là nhóm chọn sau.
- D, E = 0: mới có mức (a), và chỉ trên tập chọn sau.

---

### 5.2 LT3: encoder yếu thì vector bị trộn, MaxSim không tự tách được

**Điểm yếu của MaxSim.** Điểm MaxSim là cos giữa **toàn bộ** hai vector 128 chiều, nên chất lượng phụ thuộc hoàn toàn vào encoder.
- Một encoder nhỏ (ColSmol, 256 triệu tham số) phải nhồi nhiều khía cạnh (chữ, bố cục, màu, kiểu bảng) vào ít chiều. Các khía cạnh
  bị trộn lẫn.
- MaxSim không có cách nào **đánh trọng số lại** các chiều: chiều quan trọng hay không quan trọng đều được tính như nhau.

**Kính xử lý thế nào.** T là một phép chiếu tuyến tính học được, nên nó có thể xoay và co giãn các chiều để tách lại khía cạnh bị
trộn. Kính chung (TA) tách theo kiểu "trung bình mọi câu hỏi". Kính riêng (QT) tách theo từng câu.

Tài liệu cơ sở (mục 13) đã nêu mặt trái: *"MaxSim vốn đã tập trung theo câu hỏi… kính có thể dư thừa, nhất là với mô hình nền
mạnh"*. Vậy dự đoán là: **model càng yếu, kính càng có ích**.

| Mức | Dự đoán | Kết quả hiện có | Điều gì sẽ bác bỏ |
|---|---|---|---|
| (a) Nơi | Lợi ích: ColSmol > ColPali > ColQwen | **Kính chung TA: khớp.** Bảng 1: ColSmol +0,17 [+0,06; +0,27], ColPali −0,02, ColQwen +0,02; Hit@1 toàn bộ +0,45, CI > 0 (notebook 19). **Kính riêng QT: chỉ khớp một phần.** Hit@1 toàn bộ chỉ ColSmol dương (+0,11); Phần 1 ColSmol lớn nhất (+0,44). Nhưng Bảng 1 nDCG ColSmol −0,26, không tốt hơn ColPali (−0,23) và ColQwen (−0,04) | Thứ tự ngược lại ở cả TA lẫn QT |
| (b) Triệu chứng ở M0 | Model yếu: điểm thấp, trang khó tách | Điểm gốc 27,7 / 43,9 / 55,2. Khoảng cách điểm hạng 1–2 là 0,010 / 0,017 / 0,020 (ColSmol / ColPali / ColQwen). Đúng hướng nhưng gián tiếp, vì thang điểm mỗi model khác nhau | Model yếu không khó tách hơn |
| (c) Cơ chế | Ở model yếu, kính đổi thứ hạng nhiều hơn và có chủ đích hơn | **Khớp:** QT ColSmol đổi khoảng 13% thứ hạng (1 − R² = 0,13) so với khoảng 2–3% ở hai model kia. So với nhiễu cùng cỡ, QT ColSmol hơn +0,53, cao nhất trong 3 model (notebook 19) | Kính ở ColSmol chỉ như nhiễu |

**Điểm: A 2 · B 1 · C 2 · D 2 · E 1 = 8/10.**
- B = 1 vì QT ở Bảng 1 không theo đúng thứ tự dự đoán.
- C = 2: QMVU cũ dùng phần kính riêng nhiều nhất ở ColSmol (0,22–0,24 so với 0,10–0,14 ở ColQwen) và có nhiều nhóm thắng nhất ở
  ColSmol (351 / 163 / 24 nhóm).
- E = 1: TA ColSmol dương trên toàn bộ bộ test.

**Giới hạn:**
- Lẫn với "dư địa": model yếu có điểm thấp nên còn nhiều chỗ để sửa. Hai cách giải thích này cho cùng dự đoán.
- Lý thuyết đúng rõ hơn cho **kính chung** so với **kính riêng**. Ở ColSmol, QT còn kém TA (−0,43).

---

### 5.3 LT7: MaxSim chấm mọi câu hỏi theo một luật cố định, không học được

**Điểm yếu của MaxSim.**
- Với backbone đóng băng, MaxSim **không có tham số nào để học**. Câu tra một con số trong bảng, câu hỏi mở, câu nhiều bước đều
  được chấm cùng một cách.
- Nếu một loại câu hỏi cần "nhìn" khác đi (ví dụ chú ý ngữ cảnh của con số), MaxSim không thể thích nghi.

**Kính xử lý thế nào.**
- Mạng sinh kính học từ khoảng 30 nghìn cặp câu hỏi – trang (ColPali train set + VDR tiếng Anh) một ánh xạ "loại câu hỏi → cách
  nhìn trang".
- Nó học tốt nhất **những loại câu có nhiều trong dữ liệu train**. Theo paper ColPali (Claude nhớ từ paper, chưa đối chiếu với tỉ lệ
  trong 15 nghìn câu dự án đã lấy), phần lớn ColPali train set đến từ DocVQA, InfoVQA, TAT-DQA, arXivQA. Đây chủ yếu là câu trích
  xuất, nhiều câu về con số trên bảng / tài liệu tài chính.

| Mức | Dự đoán | Kết quả hiện có | Điều gì sẽ bác bỏ |
|---|---|---|---|
| (a) Nơi | Kính có ích ở loại câu **giống dữ liệu train** | **Khớp một phần:** Phần 1 (câu trích xuất / con số trên trang bảng) đúng là kiểu của DocVQA / TAT-DQA. Tập chọn sau | Đo độ giống giữa từng câu test và câu train gần nhất (embedding M0): Δ **không** tăng theo độ giống |
| (b) Triệu chứng | Khoảng cách phân phối train → test làm kính kém ở test | Gián tiếp: ColSmol, mọi biến thể đều tăng trên val (cùng nguồn với train; QT 0,8338 so với M0 0,8257) nhưng giảm trên ViDoRe v3 | Val và test luôn cùng chiều |
| (c) Cơ chế | — | Chưa đo | — |

**Phân biệt với LT-SỐ:** hai lý thuyết cùng dự đoán Phần 1 thắng, nhưng khác nhau ở chỗ khác.
- LT7 dự đoán Δ đi theo **độ giống với câu train**, kể cả câu không có số.
- LT-SỐ dự đoán Δ đi theo **mức khớp của mảnh chữ số**, kể cả câu không giống dữ liệu train.

Một phép đo trên CPU có thể tách hai lý thuyết này.

**Điểm: A 2 · B 1 · C 1 · D 0 · E 0 = 4/10.**

---

### 5.4 LT8: MaxSim sai có hệ thống, nhưng mọi lần sửa đều có giá

**Điểm yếu của MaxSim.**
1. **Lỗi xếp hạng của MaxSim không hoàn toàn ngẫu nhiên.** Bằng chứng: phần kính làm đổi thứ hạng **tốt hơn** nhiễu ngẫu nhiên cùng
   cỡ (bảng dưới). Nghĩa là có một phần lỗi của MaxSim mà một mạng đọc câu hỏi nhận ra được.
2. **Điểm của các trang ứng viên rất sát nhau.** Khoảng cách hạng 1–2 chỉ khoảng 0,01–0,02 trên thang điểm MaxSim. Vì vậy thứ hạng
   rất "mỏng": chỉ cần đổi nhẹ điểm là đảo chỗ.

**Kính xử lý thế nào.** Kính riêng theo câu chấm lại 100 trang ứng viên với "cách nhìn" của câu hỏi đó, nên sửa được một phần lỗi có
hệ thống. **Nhưng** kính đổi thứ hạng ở rất nhiều câu, kể cả câu M0 đã đúng. Vì thứ hạng mỏng, mỗi thay đổi thừa đều có thể làm
hỏng một câu đang đúng.

> Lý thuyết "kính > MaxSim" đúng về **hướng** (kính chứa thông tin sửa lỗi) nhưng chưa đúng về **độ lớn** (thông tin < cái giá).

Ví dụ đời thường: một người xếp lại kệ sách. Họ xếp khá hơn một người xếp bừa cùng số lần đổi chỗ, nhưng vẫn có thể kém hơn để
nguyên kệ.

| Mức | Dự đoán | Kết quả hiện có | Điều gì sẽ bác bỏ |
|---|---|---|---|
| (a) Nơi | Kính có ích ở nơi lỗi hệ thống tập trung; ở nơi khác kết quả chỉ như nhiễu | Phần 1 dương; Phần 2 ≈ 0. Tập 8.661 câu không tách được khỏi nhiễu ở mức 5% (p ≈ 0,095) | — |
| (b) Lỗi MaxSim có hệ thống | Kính đổi thứ hạng tốt hơn nhiễu cùng cỡ | **Khớp, đo trực tiếp** (thật − nhiễu, ΔnDCG@10): QMVU cũ +1,38 / +1,33 / +1,55 (notebook 17, tiêu chí đặt trước); QT τ0,07 +0,32 / +0,09 (như nhiễu) / +0,53; TA +0,11 / +0,19 / +0,37 (notebook 19) | Thật − nhiễu ≤ 0 |
| (c) Cái giá lớn hơn | Dù hơn nhiễu, Δ so với M0 vẫn ≤ 0 | **Khớp:** QT −0,04 / −0,23 / −0,26 (Bảng 1). QMVU cũ: nhóm "M0 kém chắc thì hại" xuất hiện y như vậy ở nhiễu đối chứng (notebook 17), tức là hiệu ứng chung của mọi lần xáo thứ hạng | Có biến thể vừa hơn nhiễu vừa hơn M0 rõ |

**Dự đoán mới, kiểm được:** một kính "nhẹ tay" hơn, ví dụ T′ = I + α(T − I) với α < 1, hoặc chỉ dùng kính khi mạng đủ chắc, sẽ giữ
phần thông tin mà giảm cái giá. Nếu đúng, sẽ có một α cho Δ > 0. Chưa làm, cần chấm lại bằng GPU.

**Điểm: A 1 · B 1 · C 2 · D 2 · E 2 = 8/10.**
- A chỉ 1 vì điểm yếu "lỗi có hệ thống" mới nêu **chung**, chưa chỉ ra cụ thể đó là lỗi gì. LT-SỐ là một ứng viên cho câu hỏi đó.
- E = 2 nhờ phép đối chứng có tiêu chí đặt trước ở notebook 17.

---

### 5.5 LT10: câu hỏi khác ngôn ngữ với trang

**Điểm yếu của MaxSim.**
- MaxSim khớp **từng mảnh từ**. Một mảnh từ tiếng Đức hiếm khi có ô gần giống hệt trên trang tiếng Anh, nên các khớp mạnh ít đi.
- Gián tiếp: M0 trên câu tiếng Anh với 5 corpus tiếng Anh (Bảng 9) đạt 63,3 so với 55,2 trung bình 6 ngôn ngữ (Bảng 1), ở ColQwen.
  Hai bảng khác tập corpus nên phép so này **không sạch**.

**Kính xử lý thế nào (về lý thuyết).** Kính có thể nhấn các chiều mang **nghĩa**, ít phụ thuộc ngôn ngữ, và làm mờ các chiều mang
"mặt chữ".

**Thực tế:** dữ liệu train của kính chỉ có tiếng Anh, nên kính không có cơ hội học điều này.

| Mức | Dự đoán | Kết quả hiện có | Điều gì sẽ bác bỏ |
|---|---|---|---|
| (a) Nơi | Kính giúp câu không phải tiếng Anh nhiều hơn | **Ngược:** QT tiếng Đức −0,36 / −0,30, tiếng Ý −0,44 / −0,62 ở ColPali / ColSmol (CI < 0). Tiếng Anh cũng không dương ở 2 model này (−0,17 / −0,18) | Đã bị bác ở dạng này |
| (b), (c) | — | Chưa đo | — |

**Điểm: A 1 · B 0 · C 1 · D 0 · E 0 = 2/10.**
- C = 1: với QMVU cũ, tiếng Anh tụt ít hơn trung bình 5 ngôn ngữ ở cả 3 model (ΔnDCG), đúng với ý "kính chỉ học tiếng Anh". Nhưng
  QT không lặp lại điều này.
- Giữ lý thuyết này trong báo cáo để cho thấy dự án có báo cả lý thuyết **bị bác**.

---

### 5.6 Hai lý thuyết quan trọng nhưng không thuộc loại "điểm yếu của MaxSim"

Hai lý thuyết sau giải thích **phương pháp mới**, không chỉ ra điểm yếu của MaxSim, nên không xếp vào danh sách trên. Tuy vậy, chúng
cần thiết để hiểu bức tranh chung.

| Lý thuyết | Nội dung | Bằng chứng | Điểm |
|---|---|---|---|
| **LT9: τ quá nhỏ làm mạng đi đường vòng** | Với τ = 0,02, mạng hạ mọi điểm bằng cách sửa câu hỏi q′ thay vì dùng kính, nên bản cũ (QMVU) thua nặng | Đặt trước, ủng hộ ở 3/3 model: chuyển sang τ0,07 lấy lại +2,96 / +1,11 / +1,09 điểm; độ nén c ≈ 1, độ lệch câu hỏi ≤ 0,02 | 10 |
| **Đ: kính chung là đủ** | Phần "riêng theo câu" chưa thêm gì so với một kính chung | QT − TA: −0,06 / −0,21 / −0,43 (2/3 model CI < 0); kết luận đặt trước ở notebook 18: "lõi QuARI ĐẠT 0/3" | 9 |

---

## 6. Bảng điểm và câu chuyện chung

| Lý thuyết | Điểm yếu của MaxSim | Kính xử lý | A | B | C | D | E | **Tổng** |
|---|---|---|---|---|---|---|---|---|
| **LT8** | Lỗi có hệ thống; điểm các trang sát nhau | Chấm lại theo câu hỏi; sửa được một phần nhưng xáo cả chỗ đúng | 1 | 1 | 2 | 2 | 2 | **8** |
| **LT3** | Vector trộn khía cạnh; không đánh trọng số lại các chiều | Phép chiếu học được tách lại khía cạnh | 2 | 1 | 2 | 2 | 1 | **8** |
| **LT-SỐ** | Chữ số / ô bảng tìm được chỗ khớp ở mọi trang nhiều số; mọi mảnh từ nặng như nhau | Thu nhỏ hướng "dáng số", phóng to hướng ngữ cảnh, chuẩn hoá lại | 2 | 2 | 1 | 0 | 0 | **5** |
| **LT7** | Luật chấm cố định cho mọi loại câu | Học "loại câu → cách nhìn" từ dữ liệu | 2 | 1 | 1 | 0 | 0 | **4** |
| **LT10** | Khớp mặt chữ yếu khi khác ngôn ngữ | Nhấn chiều mang nghĩa (chưa học được vì train chỉ có tiếng Anh) | 1 | 0 | 1 | 0 | 0 | **2** |

**Câu chuyện chung, viết được trong báo cáo:**

1. MaxSim có những điểm yếu cụ thể. Rõ nhất trên dữ liệu này là ở **câu hỏi con số trên trang bảng** (LT-SỐ), và ở **encoder yếu**
   (LT3).
2. Kính riêng theo câu hỏi **có** nhận ra một phần lỗi của MaxSim: tốt hơn nhiễu cùng cỡ (LT8), và dương rõ ở Phần 1.
3. Nhưng kính cũng đổi thứ hạng ở những chỗ MaxSim đã đúng. Vì điểm các trang rất sát nhau, cái giá đó ăn hết phần lợi, nên trên
   toàn bộ bộ test kính chỉ hoà (LT8). Ngoài ra, phần "riêng theo câu" chưa hơn một kính chung (Đ).
4. Bản cũ thua nặng vì một lỗi khi train (τ quá nhỏ, LT9), không phải vì ý tưởng kính.
5. Những gì nói về Phần 1 là **giả thuyết rút ra sau khi phân tích**, cần kiểm chứng (mục 7).

---

## 7. Việc có thể làm tiếp (chưa làm; cần đồng ý và chốt tiêu chí trước khi chạy)

| Việc | Kiểm lý thuyết nào | Chạy trên | Thời gian (ước lượng) |
|---|---|---|---|
| Chia đôi theo cụm: chọn luật trên một nửa, đo trên nửa kia | E của LT-SỐ, LT7 | CPU, output notebook 22 | vài phút |
| Notebook 23 với nhóm "Phần 2" để có CI | Bảng 4.1 | CPU, output notebook 22 | < 1 phút |
| Đóng góp của mảnh chữ số vào điểm trang đúng / sai; khớp trong / ngoài vùng bằng chứng, M0 so với QT | (b), (c) của LT-SỐ | cần embedding + kính T, có thể phải dùng GPU | chưa ước lượng |
| Độ giống câu test với câu train gần nhất, so với Δ | (a) của LT7, tách LT7 với LT-SỐ | CPU, cần embedding câu train (output notebook 12) | chưa ước lượng |
| Kính nhẹ tay T′ = I + α(T − I), vài giá trị α | dự đoán mới của LT8 | GPU (chấm lại) | chưa ước lượng |
| Thêm seed QT | B, C, E của mọi lý thuyết | GPU | khoảng 1,5–2 giờ mỗi model |
