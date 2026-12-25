# Tập con "nDCG mức C" của QT τ0,07: liên hệ với LT1 / LT2 và các lý thuyết khác về "QuARI > MaxSim"

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

*Báo cáo ngày 09/12/2026, bản 2: viết lại LT1 / LT2 theo [CO_SO_LY_THUYET_QT.html](CO_SO_LY_THUYET_QT.html), mục 7–8. Mọi con
số là số đo thật trên Kaggle (notebook 15–22); số nào tính tay thì có ghi "tính tay". Điểm chấm lý thuyết ở phần 6 theo một thang
tự đặt, có phần chủ quan; thang được nêu rõ để người đọc tự chấm lại.*

---

## 1. Tóm tắt

1. **Tập con được chọn:** nDCG mức C (`nd10_C_all`), gồm 8.661 câu (59,7% bộ test). Ở cả 3 model, QT τ0,07 thắng nhiều hơn thua
   và nDCG@10 tăng +0,17 / +0,17 / +0,29 điểm. Tập này được **chọn ra sau khi phân tích**. Trên toàn bộ bộ test, QT vẫn không hơn
   MaxSim (−0,04 / −0,23 / −0,18).
2. **LT1 và LT2 trong tài liệu cơ sở lý thuyết rộng hơn cách các notebook trước đã đo.**
   - Các notebook trước chỉ kiểm vài trường hợp hẹp: khoảng cách hạng 1–2, trang anh em, header/footer.
   - Bản viết lại (phần 3) giữ nguyên nội dung gốc, nhưng tách mỗi lý thuyết thành **3 mức đo được**:
     - **(a) nơi xảy ra:** loại câu hỏi và loại trang;
     - **(b) triệu chứng ở M0:** M0 sai hoặc khớp nhầm theo kiểu lý thuyết mô tả;
     - **(c) cơ chế của kính:** kính sửa đúng kiểu lỗi đó.
3. **Kết quả cho tập nDCG mức C** (phần 4):
   - Khớp LT1 và LT2 ở **mức (a)**: tập con nghiêng về câu hỏi con số, trang có bảng / nhiều chữ số / biểu đồ, đúng các ví dụ mà
     hai lý thuyết nêu tên.
   - **Chưa** có bằng chứng ở mức (b) và (c).
4. **Chấm điểm** (phần 6, thang 10):

   | Lý thuyết | Loại | Điểm |
   |---|---|---|
   | Kính chung là đủ | lý thuyết đối chứng | 9 |
   | LT3: kính giúp khi encoder yếu | QuARI / kính > MaxSim | 8 |
   | LT1 (bản chung) | QuARI / kính riêng > MaxSim | 5 |
   | LT2 (bản chung) | QuARI / kính riêng > MaxSim | 4 |
   | Nội dung trực quan | — | 3 |
   | Mục tiêu hẹp; một kính nhiều khía cạnh | — | 2 mỗi lý thuyết |

---

## 2. Tập con nDCG mức C trông như thế nào

**Số liệu chính** (mỗi ô: ColQwen2.5 · ColPali v1.3 · ColSmol-256M; CI bootstrap theo cụm câu hỏi):

| | Tập nDCG mức C (8.661 câu, 1.824 cụm) | Toàn bộ bộ test (14.514 câu) |
|---|---|---|
| Thắng / thua / hoà (nDCG@10) | 1.799/1.641/5.221 · 1.597/1.537/5.527 · 1.662/1.588/5.411 | 2.882/2.960/8.672 · 2.493/2.869/9.152 · 2.511/2.892/9.111 |
| ΔnDCG@10 | +0,17 [−0,00; +0,35] · +0,17 [+0,01; +0,34] · +0,29 [+0,06; +0,50] | −0,04 · −0,23 · −0,18 |
| ΔHit@1 | +0,02 · +0,33 · +0,55 | −0,21 · −0,23 · +0,11 |

- **Đối chứng "tung đồng xu":** chỉ 1/20 lần dữ liệu ngẫu nhiên tạo được tập lớn bằng hoặc hơn tập này, nên p ≈ 0,095, chưa đạt
  0,05.
- **Phần còn lại** của bộ test (5.853 câu) có ΔnDCG khoảng −0,35 / −0,82 / −0,88 (tính tay).

**Tập con gồm những gì.** Tập được ghép từ 30 luật. Mỗi luật chỉ đóng góp phần câu *mới* nó thêm vào, nên có thể chia theo chủ đề
mà không đếm trùng:

| Chủ đề | Các luật (ví dụ) | Số câu | Tỉ lệ |
|---|---|---|---|
| **Con số / bảng** | trang nhiều chữ số & câu trích xuất (1.920); trang dài & nhiều bảng (1.260); tiếng Pháp & trang có bảng (999); câu hỏi số & trang ở đầu tài liệu (460); … 8 luật | 4.876 | **56%** |
| **Nội dung không phải chữ** | biểu đồ & các trang đúng cùng mức liên quan (809); infographic & câu không mở (748); … 8 luật | 1.767 | **20%** |
| Vùng bằng chứng sát mép trên / dưới | 4 luật | 384 | 4% |
| Khác | vật lý & so sánh (323); vùng bằng chứng lớn & đáp án ngắn (426); multi-hop & trang ít bảng (356); … 10 luật | 1.634 | 19% |

**So với toàn bộ bộ test** (đặc trưng không phụ thuộc model, đo trên trang đúng):

| | Tập nDCG mức C | Toàn bộ | Chênh |
|---|---|---|---|
| Mật độ ký tự bảng `\|` trong trang (trên 1.000 ký tự) | 17,8 | 12,6 | +41% |
| Tỉ lệ chữ số trong trang | 0,057 | 0,044 | +30% |
| Câu hỏi có chữ số | 45,2% | 38,7% | +6,5 điểm % |
| Trang đúng có biểu đồ / ảnh / infographic / hỗn hợp | 42,1% | 33,9% | +8,2 điểm % |

Tập con **nghiêng rõ** về trang số / bảng / biểu đồ, nhưng không chỉ gồm những trang đó.

**Luật lớn nhất:** *trang đúng có tỉ lệ chữ số trên trung vị* **và** *câu hỏi trích xuất*, 1.920 câu.
- Thắng / thua: 396/318 · 327/282 · 383/276.
- ΔnDCG: +0,46 · +0,39 · +0,50; cận dưới CI (giải tích) đều > 0.

### 2.1 Điểm của từng nhóm chủ đề (notebook 23, chạy 09/12/2026)

Mỗi câu thuộc nhóm của luật đầu tiên chứa nó. Mỗi ô ghi ColQwen · ColPali · ColSmol. CI là bootstrap theo cụm, 2.000 lần. Đây là
**chia nhỏ một tập đã chọn sau khi phân tích**, nên chỉ để mô tả.

| Nhóm | Số câu | Hit@1 thắng / thua | ΔHit@1 | nDCG thắng / thua | ΔnDCG@10 [CI] | Mức đạt ở cả 3 model (Hit@1 / nDCG) |
|---|---|---|---|---|---|---|
| **Con số / bảng** | 4.876 | 104/101 · 107/87 · 123/93 | +0,06 · +0,41 · +0,62 | 1055/888 · 847/833 · 960/836 | **+0,30 [+0,07; +0,54] · +0,24 [+0,03; +0,48] · +0,44 [+0,16; +0,73]** | A / **C** |
| Nội dung không phải chữ | 1.767 | 32/33 · 27/31 · 50/34 | −0,06 · −0,23 · +0,91 | 359/336 · 344/315 · 332/321 | +0,07 · −0,05 · +0,56 (chỉ ColSmol CI > 0) | không đạt / A |
| Vùng bằng chứng sát mép | 384 | 3/3 · 5/3 · 7/11 | 0,00 · +0,52 · −1,04 | 65/90 · 72/83 · 67/86 | −0,05 · +0,09 · −0,63 | không đạt / không đạt |
| Khác | 1.634 | 37/37 · 46/35 · 44/38 | 0,00 · +0,67 · +0,37 | 320/327 · 334/306 · 303/345 | −0,04 · +0,22 · −0,22 | không đạt / không đạt |
| **Mép + khác (gộp)** | 2.018 | 40/40 · 51/38 · 51/49 | 0,00 · +0,64 · +0,10 | 385/417 · 406/389 · 370/431 | −0,04 · +0,20 · −0,30 | không đạt / không đạt |
| Cả tập nDCG mức C | 8.661 | 176/174 · 185/156 · 224/176 | +0,02 · +0,33 · +0,55 | 1799/1641 · 1597/1537 · 1662/1588 | +0,17 [−0,01; +0,34] · +0,17 [−0,00; +0,35] · +0,29 [+0,07; +0,53] | A / A* |
| Toàn bộ bộ test | 14.514 | 266/296 · 259/292 · 333/317 | −0,21 · −0,23 · +0,11 | 2882/2960 · 2493/2869 · 2511/2892 | −0,04 · −0,23 · −0,18 | không đạt / không đạt |

\* Lúc chọn, notebook 22 dùng cận dưới CI giải tích nên tập này đạt mức C. Với bootstrap 2.000 lần, cận dưới của ColQwen và ColPali
là −0,01 và −0,00, tức **sát 0**, nên chỉ còn mức A.

**Đọc bảng:**
- **Nhóm con số / bảng gánh gần như toàn bộ phần thắng.** Đứng riêng, nhóm này đạt **mức C** theo nDCG@10: CI > 0 ở cả 3 model, ΔnDCG
  còn lớn hơn cả tập. Theo Hit@1 thì chỉ đạt mức A, CI đều chứa 0.
- **Nội dung không phải chữ** chỉ đạt mức A theo nDCG; theo Hit@1 thì thua ở ColQwen và ColPali. Phần dương chủ yếu đến từ ColSmol.
- **Hai nhóm cuối, riêng hay gộp, đều không đạt** "thắng > thua" ở cả 3 model. Chúng chỉ "đi nhờ" trong tập lớn.
- Hệ quả cho phần liên hệ lý thuyết: phần thắng của QT tập trung ở **câu con số / trang bảng**. Đây đúng là mức (a) của LT1 / LT2
  (phần 4). Phần câu "trực quan" yếu hơn nhiều.

---

## 3. LT1 và LT2, viết lại: chung như tài liệu gốc nhưng đo được

### 3.1 Tài liệu gốc nói gì

Trích [CO_SO_LY_THUYET_QT.html](CO_SO_LY_THUYET_QT.html), mục 7:

- **Vấn đề 1 (LT1):** *"vector từng ô được tính trước khi biết câu hỏi. Cùng một trang luôn có cùng một biểu diễn, dù người dùng
  hỏi về **con số trong bảng** hay về **nội dung biểu đồ**. Với mỗi câu hỏi chỉ vài khía cạnh là quan trọng; khía cạnh chung chung
  có thể lấn át chi tiết thật sự phân biệt trang đúng với trang na ná nó, ví dụ báo cáo năm 2022 và năm 2023 của cùng công ty."*
- **Vấn đề 2 (LT2):** *"MaxSim chỉ cần mỗi mảnh từ tìm được một ô giống nó. Trang càng nhiều ô thì càng dễ có một ô tình cờ 'trông
  giống' (**một khung bảng, một con số bất kỳ, dòng tiêu đề lặp lại ở mọi trang**), khiến trang sai vẫn đạt điểm cao."*
- **Mục 8:** kính nhắm đúng Vấn đề 1, và *"có thể giảm Vấn đề 2: nếu kính làm mờ khía cạnh hình thức chung chung, những ô 'trông
  giống' kiểu khung bảng sẽ khó khớp giả hơn"*.

**Các notebook trước đã kiểm gì.**
- LT1: khoảng cách hạng 1–2 của M0, lỗi do trang anh em, mảnh từ nội dung (nb16, nb17).
- LT2: dòng tiêu đề / chân trang (dải 10% trên – dưới trang, nb17).

Đó là **một vài trường hợp cụ thể** của hai phát biểu trên, chưa phải toàn bộ. "Khung bảng" và "con số bất kỳ" trong LT2 chưa từng
được đo. Ý "con số trong bảng / nội dung biểu đồ" trong LT1 cũng chưa được dùng làm phép kiểm.

### 3.2 Bản viết lại

Mỗi lý thuyết gồm **một câu phát biểu chung** (giữ đúng nội dung gốc) và **ba mức kiểm được**. Nhờ vậy khi bị hỏi "cụ thể là gì,
đo bằng gì", mỗi mức đều có câu trả lời và đều **có thể sai**.

#### LT1: biểu diễn cố định làm chìm chi tiết phân biệt

> **Phát biểu.** Vì mỗi ô được mã hoá trước khi biết câu hỏi, điểm MaxSim bị chi phối bởi các khía cạnh mà trang đúng và các trang
> cạnh tranh **cùng có** (bố cục, kiểu bảng, kiểu biểu đồ, kiểu văn bản). Còn khía cạnh câu hỏi thật sự cần (một giá trị số, một ô
> bảng, một chi tiết biểu đồ) chỉ là phần nhỏ của vector. Một kính riêng theo câu có thể **tăng trọng số khía cạnh phân biệt**, nên
> trang đúng tách khỏi trang na ná nó.

| Mức | Nội dung | Đo bằng gì | Điều gì sẽ bác bỏ mức này |
|---|---|---|---|
| **1a. Nơi xảy ra** | Câu hỏi nhắm vào **một chi tiết cụ thể** (trích xuất, con số) trên **trang có cấu trúc lặp** (bảng, nhiều chữ số, biểu đồ) | Đặc trưng không phụ thuộc model: loại câu hỏi, loại nội dung trang, mật độ bảng / chữ số | Nhóm kính thắng **không** nghiêng về các loại câu / trang này, hoặc nghiêng về văn bản thuần |
| **1b. Triệu chứng ở M0** | Trang đúng bị một trang **na ná** vượt mặt hoặc bám sát | Theo từng model: M0 sai vì trang anh em; khoảng cách hạng 1–2 nhỏ | Ở nhóm 1a, M0 không sai kiểu "na ná" nhiều hơn chỗ khác |
| **1c. Cơ chế của kính** | Kính sửa **đúng** các lỗi kiểu na ná | Trong các lỗi M0, tỉ lệ kính sửa được: lỗi do trang na ná so với lỗi khác | Kính sửa lỗi na ná không nhiều hơn lỗi khác |

#### LT2: khớp giả về hình thức do lấy max

> **Phát biểu.** Vì MaxSim chỉ cần mỗi mảnh từ tìm được **một** ô giống nó, những ô chỉ giống **về hình thức** (khung bảng, chữ số
> bất kỳ, dòng lặp lại ở mọi trang, nền, lề) có thể nâng điểm cho trang sai. Trang càng nhiều ô kiểu đó thì càng dễ bị. Một kính
> riêng theo câu có thể **làm mờ khía cạnh hình thức chung**, nên các khớp này giảm.
>
> **Rủi ro ngược chiều** (đã nêu từ đề cương, mục 4.3): chuẩn hoá sau kính có thể phóng to một ô nghèo thông tin.

| Mức | Nội dung | Đo bằng gì | Điều gì sẽ bác bỏ mức này |
|---|---|---|---|
| **2a. Nơi xảy ra** | Trang có **nhiều ô hình thức lặp lại** (bảng, chữ số, dòng lặp) và câu hỏi có **mảnh từ dễ khớp hình thức** (chữ số) | Mật độ bảng / chữ số của trang, câu hỏi có chữ số, vị trí vùng bằng chứng | Nhóm kính thắng không nghiêng về các trang / câu này |
| **2b. Triệu chứng ở M0** | Mảnh từ của câu hỏi khớp vào ô **ngoài vùng bằng chứng** hoặc ô lặp lại, nhiều hơn trên trang sai | Tỉ lệ token M0 khớp vào vùng bằng chứng; khớp vào dải đầu / cuối; (chưa có) khớp của **token chữ số** | Khớp ngoài vùng bằng chứng không cao hơn ở nhóm 2a / trên trang sai |
| **2c. Cơ chế của kính** | Qua kính, khớp ngoài vùng bằng chứng **giảm**, nhất là trên trang sai | So tỉ lệ đó giữa M0 và kính | Tỉ lệ không giảm, hoặc tăng |

Phép kiểm header/footer ở nb17 là **một trường hợp của 2b** (dòng lặp lại). Trên dữ liệu này nó sai: trang sai không khớp dải
đầu / cuối nhiều hơn trang đúng. Các trường hợp "khung bảng" và "chữ số" của 2b chưa đo.

---

## 4. Tập nDCG mức C khớp LT1 / LT2 tới mức nào

| Mức | Kết quả | Số liệu |
|---|---|---|
| **1a** | **Khớp** (mô tả, tập chọn sau) | 56% số câu đến từ luật con số / bảng, 20% từ nội dung không phải chữ. Trang có ký tự bảng nhiều hơn 41%, chữ số nhiều hơn 30% so với toàn bộ. Luật lớn nhất (trang nhiều số & câu trích xuất) dương ở cả 3 model |
| **1b** | **Không thấy** | Trong số câu M0 sai, tỉ lệ sai vì trang anh em: 57,4 / 57,1 / 44,1% ở tập con so với 56,8 / 55,9 / 42,8% ở toàn bộ (tính tay), chỉ hơn 0,6–1,3 điểm %. Khoảng cách hạng 1–2: 0,020 / 0,016 / 0,010 so với 0,020 / 0,017 / 0,010 |
| **1c** | **Chưa đo** cho QT | Ở QMVU cũ (τ0,02), nb16 / nb17 không ủng hộ. Nhưng model đó gây hại chủ yếu qua việc sửa câu hỏi q′, không qua kính |
| **2a** | **Khớp** (mô tả) | Cùng số liệu như 1a. Thêm: câu hỏi có chữ số 45,2% so với 38,7%; vùng bằng chứng sát mép trên / dưới 15,2% so với 11,2% |
| **2b** | **Không thấy** ở dạng đã đo; dạng chữ số / khung bảng **chưa đo** | Tỉ lệ token M0 khớp vào vùng bằng chứng: 0,345 / 0,372 / 0,381 so với 0,340 / 0,364 / 0,370, hơi **cao hơn**, ngược dự đoán. Dạng header/footer: tiền đề sai (nb17) |
| **2c** | **Chưa đo** | — |

**Kết luận viết được trong báo cáo** (cụ thể, không mơ hồ):

> *"Tập câu hỏi mà kính riêng (QT) thắng M0 ở cả 3 model nghiêng rõ về câu hỏi con số và trang có bảng / nhiều chữ số / biểu đồ.
> Đây đúng là nơi LT1 và LT2 dự đoán kính có ích (mức a). Tuy nhiên, ở tập này M0 không mắc lỗi 'trang na ná' hay 'khớp ngoài vùng
> bằng chứng' nhiều hơn bình thường (mức b), và chúng tôi chưa đo được kính có sửa đúng các lỗi đó không (mức c). Vì vậy kết quả
> phù hợp với LT1 / LT2 về **phạm vi**, chưa chứng minh **cơ chế**. Tập con được chọn sau khi xem kết quả (p ≈ 0,095 so với đối
> chứng ngẫu nhiên), và trên toàn bộ bộ test QT không hơn M0."*

---

## 5. Câu hỏi thầy cô có thể hỏi, và câu trả lời

| Câu hỏi | Trả lời ngắn |
|---|---|
| "LT1 cụ thể là gì?" | Biểu diễn cố định làm khía cạnh chung lấn át chi tiết phân biệt. Ba mức: nơi xảy ra / triệu chứng ở M0 / cơ chế của kính (bảng 3.2). |
| "Viết chung như vậy thì cái gì cũng khớp được?" | Không. Mỗi mức có điều kiện bác bỏ. Ví dụ, nếu tập thắng nghiêng về văn bản thuần, không số, không bảng thì 1a và 2a đều sai. Thực tế mức 1b đã **không** khớp, và dạng header/footer của 2b đã **sai**; chúng tôi báo cả hai. |
| "Có chứng minh kính gây ra phần thắng không?" | Chưa. Mới khớp ở mức "nơi xảy ra". Mức cơ chế (1c, 2c) chưa đo cho QT. |
| "Trước đây nói LT1 không được ủng hộ, sao giờ lại khớp?" | Các phép kiểm trước đo mức 1b / 1c trên QMVU τ0,02, một model gây hại chủ yếu qua việc sửa câu hỏi (q′), không qua kính. Ở đây là QT (chỉ kính), và khớp ở mức 1a. Mức 1b vẫn không khớp. Hai kết quả không mâu thuẫn. |
| "Tập con có phải chọn cho đẹp không?" | Có, chọn sau khi xem kết quả: 30 luật trong 12.505 luật đã thử. Đối chứng ngẫu nhiên cho p ≈ 0,095. Luôn báo kèm toàn bộ bộ test. |
| "Nếu kính có ích thì sao tổng thể không hơn?" | Phần còn lại của bộ test có ΔnDCG khoảng −0,35 / −0,82 / −0,88: kính sửa được ở chỗ này nhưng làm hỏng ở chỗ khác. Thêm nữa, một kính chung (TA) đã ngang hoặc hơn kính riêng (phần 6, lý thuyết Đ). |

---

## 6. Chấm điểm các lý thuyết

### 6.1 Thang chấm (mỗi tiêu chí 0 / 1 / 2 điểm, tổng 10)

| Tiêu chí | 0 | 1 | 2 |
|---|---|---|---|
| **A. Cơ chế** | không rõ | hợp lý nhưng có phản lý lẽ rõ, hoặc chưa nối với QuARI / đề cương | nối rõ với QuARI hoặc tài liệu cơ sở, có dự đoán kiểm được |
| **B. Khớp nb22 (QT τ0,07)** | không khớp / ngược | khớp một phần | khớp, cùng hướng ở cả 3 model |
| **C. Lặp lại ở biến thể khác** (QMVU τ0,02, TA) | không / ngược | có nhưng yếu hoặc chọn sau | rõ, nhiều model |
| **D. Triệu chứng / cơ chế đo được** (mức b, c) | chưa đo / ngược | gián tiếp | đo trực tiếp, đúng hướng |
| **E. Không phải may rủi** | chỉ có kết quả chọn sau | có một phép so trên toàn bộ bộ test | phép thử đặt trước tiêu chí, đạt |

### 6.2 Bảng điểm

| # | Lý thuyết | A | B | C | D | E | **Tổng** | Nói gì về "QuARI > MaxSim" |
|---|---|---|---|---|---|---|---|---|
| Đ | **Kính chung là đủ:** phần "riêng từng câu" không thêm gì so với một kính học chung (TA) | 2 | 2 | 2 | 1 | 2 | **9** | Chống: lợi ích, nếu có, không đến từ phần riêng theo câu |
| 3 | **LT3: kính giúp khi encoder yếu** (vector trộn nhiều khía cạnh) | 2 | 2 | 2 | 1 | 1 | **8** | Ủng hộ "kính học được > MaxSim" ở model yếu; chưa ủng hộ phần riêng theo câu |
| 1 | **LT1, bản chung** (3.2) | 2 | 2 | 1 | 0 | 0 | **5** | Khớp mức 1a; 1b không khớp; 1c chưa đo |
| 2 | **LT2, bản chung** (3.2) | 1 | 2 | 1 | 0 | 0 | **4** | Khớp mức 2a; 2b dạng đã đo không khớp; 2c chưa đo |
| 6 | **Nội dung trực quan** (biểu đồ, ảnh) như một nhóm riêng | 2 | 0 | 1 | 0 | 0 | **3** | Tính trên mọi câu trực quan thì QT không thắng |
| 4 | **Mục tiêu hẹp:** kính giúp khi chỉ có 1 trang đúng | 1 | 1 | 0 | 0 | 0 | **2** | Yếu, dễ là hiệu ứng của cách tính nDCG |
| 5 | **Một kính, nhiều khía cạnh:** kính giúp câu một ý, hại câu nhiều ý (tài liệu cơ sở, mục 13) | 2 | 0 | 0 | 0 | 0 | **2** | Dữ liệu lẫn lộn |

So với bản 1 của báo cáo này: "LT1-số" và "LT2-số" nay là **mức (a) của LT1 / LT2 bản chung**, nên được gộp vào LT1 và LT2. Bản hẹp
cũ của LT1 / LT2 (khoảng cách hạng 1–2, header/footer) nay là các phép kiểm ở mức (b) bên trong bản chung, không còn là dòng riêng.

### 6.3 Giải thích điểm

**Đ. Kính chung là đủ (9/10, lý thuyết đối chứng).**
- B: QT − TA (cùng τ0,07) = −0,06 / −0,21 / −0,43; 2/3 model có CI < 0 (nb18).
- C: QMVU cũ − TA = −3,19 / −1,24 / −1,71 (nb15).
- D: trên val, chỉ TA vượt M0 ở ColQwen (0,9036 so với 0,9010).
- E: đây là phép so **đặt trước tiêu chí** ở nb18, kết quả "lõi QuARI ĐẠT 0/3".
- Không thuộc loại "QuARI > MaxSim", nhưng là mốc trung thực. Tài liệu cơ sở (mục 10) cũng nói kính riêng chỉ có ích nếu thắng cả
  M0 lẫn TA.

**3. LT3: kính giúp khi encoder yếu (8/10).**
- A: tài liệu cơ sở mục 13 nói *"MaxSim vốn đã tập trung theo câu hỏi… kính có thể dư thừa, nhất là với mô hình nền mạnh"*. Dự
  đoán: ColSmol > ColPali > ColQwen.
- B, nb22: ColSmol là model duy nhất có ΔHit@1 toàn bộ dương (+0,11). Ở tập nDCG mức C nó hơn nhiều nhất (+0,29 so với +0,17 /
  +0,17).
- C: QMVU cũ có số luật thắng 351 / 163 / 24 và mức dùng kính riêng 0,22–0,24 / 0,14–0,19 / 0,10–0,14 (ColSmol / ColPali /
  ColQwen).
- E: TA τ0,07 ở ColSmol dương trên **toàn bộ** bộ test: Hit@1 +0,45, nDCG +0,19, mọi CI > 0 (nb19).
- **Giới hạn:**
  - Lẫn với "dư địa": ColSmol có điểm gốc thấp nhất.
  - Phần riêng theo câu lại kém TA nhiều nhất ở chính ColSmol (−0,43).

**1. LT1, bản chung (5/10).**
- A: đúng phát biểu Vấn đề 1 của tài liệu cơ sở.
- B: khớp mức 1a ở cả 3 model.
- C: QMVU cũ cũng thắng ở nhóm con số / biểu đồ:
  - ColPali "câu hỏi về con số & đáp án dài" +1,8 (3/3 seed, CI > 0);
  - ColQwen "câu hỏi về con số & trang ít chữ" +1,4;
  - ColSmol "dược & trang dày chữ số" +2,1.

  Đều là nhóm chọn sau.
- D = 0: mức 1b không khớp, mức 1c chưa đo cho QT.
- E = 0: chỉ có kết quả chọn sau.

**2. LT2, bản chung (4/10).** Giống LT1. Riêng A chỉ được 1 điểm vì có phản lý lẽ rõ: chuẩn hoá sau kính có thể phóng to ô nghèo
thông tin. Mức 2b: dạng header/footer sai; dạng khớp vào vùng bằng chứng ngược nhẹ; dạng chữ số / khung bảng chưa đo.

**6. Nội dung trực quan (3/10).** Tính trên mọi câu biểu đồ / ảnh / infographic / hỗn hợp, ΔnDCG của QT là −0,11 / −0,09 / +0,21;
mức C cho chủ đề này rỗng. Nội dung trực quan chỉ góp vào tập thắng **khi đi kèm điều kiện khác**, nên được tính vào LT1 mức 1a
chứ không đứng riêng.

**4. Mục tiêu hẹp (2/10).** Tập nDCG mức B có trung bình 2,2 trang đúng (toàn bộ 5,1), nhưng tập mức C thì không khác (5,0). Khi chỉ
có 1 trang đúng, nDCG thay đổi mạnh mỗi lần đảo thứ hạng, nên dễ được chọn chỉ do cách tính.

**5. Một kính, nhiều khía cạnh (2/10).** Tập con có nhiều luật trích xuất, nhưng cũng có "vật lý & so sánh" (323 câu) và luật
multi-hop. QMVU cũ thì thắng ở "trang hỗn hợp & so sánh" (ColPali). Dữ liệu lẫn lộn.

---

## 7. Gợi ý trình bày

1. **Trình bày LT1 / LT2 theo bản chung ở phần 3.2**, kèm bảng ba mức. Đây là phần trả lời khi thầy hỏi "cụ thể là gì".
2. **Nói rõ khớp ở mức nào:** tập nDCG mức C khớp **mức (a)**; mức (b) không khớp; mức (c) chưa đo. Dùng đoạn trích ở cuối phần 4.
3. **Trình bày tập con trung thực:** *"chọn sau khi phân tích, 30 luật ghép từ 12.505 luật đã thử; đối chứng ngẫu nhiên p ≈ 0,095;
   trên toàn bộ bộ test QT không hơn MaxSim"*.
4. **Kết luận chính dựa vào hai lý thuyết điểm cao** (Đ và LT3). Chúng khớp với rủi ro "kính có thể dư thừa" mà tài liệu cơ sở đã
   nêu trước, nên trình bày được như một phát hiện.

---

## 8. Muốn nâng mức (b) / (c) thì cần gì (chưa làm, cần bạn đồng ý)

| Việc | Nâng mức | Chạy trên |
|---|---|---|
| Chia đôi theo cụm: tìm luật trên một nửa, đo trên nửa kia | E của LT1 / LT2 | CPU, dùng lại output nb22 |
| Trong nhóm 1a: QT sửa lỗi "trang na ná" của M0 nhiều hơn lỗi khác không | 1c | CPU, cần điểm từng trang của nb18 + metadata |
| Token **chữ số**: tỉ lệ khớp ra ngoài vùng bằng chứng, M0 so với QT, trên trang đúng và trang sai | 2b, 2c | cần embedding + kính T của QT, có thể phải dùng GPU |
| Chạy thêm seed cho QT | C, E | GPU (như nb18) |

Tiêu chí cho các phép kiểm này phải **chốt trước** khi chạy, rồi mới chấm.
