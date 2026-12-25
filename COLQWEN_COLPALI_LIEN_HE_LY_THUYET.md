# ColQwen2.5 và ColPali v1.3: QMVU thắng ở đâu, và liên hệ thế nào với các vấn đề ban đầu của đề tài

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

*Tài liệu giải thích, viết cho người chưa quen đề tài. Số liệu lấy từ các lần chạy thật trên Kaggle (notebook 15, 16, 18, 20).
Tài liệu cùng loại cho model ColSmol: [COLSMOL_LIEN_HE_LY_THUYET.md](COLSMOL_LIEN_HE_LY_THUYET.md).*

---

## 1. Nhắc lại ngắn gọn đề tài

**Bài toán.** Cho một câu hỏi bằng chữ, tìm trong kho rất nhiều trang tài liệu (ảnh chụp trang PDF) **trang chứa câu trả lời**.

**MaxSim (cách làm hiện nay).**
- Mỗi trang được cắt thành hàng trăm ô nhỏ. Mỗi ô đổi thành một dãy số (vector) mô tả nội dung của nó.
- Mỗi từ của câu hỏi đi tìm **ô giống nó nhất** trên trang, rồi cộng các điểm lại. Giống như dò từng từ khoá trên trang.

**QMVU (ý tưởng của đề tài, dựa trên QuARI).**
- Trước khi chấm điểm, một mạng nhỏ **đọc câu hỏi rồi "chỉnh kính"**: tạo một phép biến đổi riêng cho câu hỏi đó, áp lên các
  vector của trang.
- Chiếc kính giữ lại khía cạnh quan trọng với câu hỏi và làm mờ phần còn lại.

**Ba model được thử:**

| Model | Độ mạnh | Điểm gốc (nDCG@10, thang 0–100) | QMVU so với MaxSim trên toàn bộ bộ test |
|---|---|---|---|
| **ColQwen2.5** | mạnh nhất | 55,2 | **kém 3,3 điểm** |
| **ColPali v1.3** | trung bình | 43,9 | **kém 1,3 điểm** |
| ColSmol-256M | yếu nhất | 27,7 | kém 1,5 điểm |

Tài liệu này tìm hiểu **những nhóm câu hỏi nhỏ mà QMVU làm tốt hơn** ở ColQwen và ColPali, và liên hệ chúng với các vấn đề mà
đề tài đặt ra từ đầu.

**Cách đọc số trong tài liệu:**
- **"+1,4 về xếp hạng"**: QMVU xếp trang đúng tốt hơn MaxSim 1,4 điểm trên thang 0–100 (thước đo nDCG@10).
- **"+2,4 về trang đầu"**: tỉ lệ câu có trang đứng đầu là trang đúng cao hơn 2,4 điểm phần trăm (thước đo Hit@1).
- **"3/3"**: QMVU được train 3 lần độc lập, và cả 3 lần đều tốt hơn ở nhóm đó.
- **"✔"**: chắc chắn về mặt thống kê (khoảng tin cậy 95% nằm hẳn trên 0).
- **"sửa được"**: trong các câu MaxSim đặt **sai** trang lên đầu, bao nhiêu % QMVU đặt **đúng** (ở cả 3 lần train).
- **"làm hỏng"**: trong các câu MaxSim đặt **đúng**, bao nhiêu % QMVU lại đặt **sai**.
- **"gấp 1,5 lần mức chung"**: tỉ lệ này ở nhóm đó cao gấp 1,5 lần so với tỉ lệ tính trên toàn bộ câu hỏi của model.

---

## 2. Các vấn đề trong đề cương mà tài liệu này dùng

**Hai vấn đề đề tài muốn giải quyết** (trích nguyên văn):

- **2.3. Biểu diễn trang cố định, không phụ thuộc câu hỏi.** *"Cùng một trang luôn có cùng một biểu diễn, **dù người dùng hỏi
  về con số trong bảng hay về nội dung biểu đồ**."* Nói đơn giản: trang được "chụp" một lần theo một cách nhìn duy nhất, hỏi
  gì thì trang vẫn được nhìn y như nhau.
- **2.5. Khớp giả do lấy giá trị lớn nhất.** *"**Càng nhiều ô**, cơ hội để một ô không liên quan đạt điểm cao một cách ngẫu
  nhiên càng lớn."* Nói đơn giản: mỗi từ chỉ cần tìm được một ô "trông giống" là trang được điểm cao, dù ô đó không liên quan.

**Các rủi ro mà chính đề cương đã dự đoán trước** (mục 4, trích nguyên văn). Ba mục này giúp giải thích kết quả của ColQwen và
ColPali:

- **4.1. Có thể dư thừa.** *"MaxSim có thể đã xử lý phần lớn việc 'tập trung theo câu hỏi'. Khi đó bộ lọc không đem thêm lợi ích,
  thậm chí làm giảm chất lượng. Đây là rủi ro lớn nhất về mặt khoa học."*
- **4.3. Phóng đại ô nhiễu khi chuẩn hoá.** *"Một ô gần như không có thông tin … cũng bị kéo lên độ dài 1, và MaxSim có thể chọn
  đúng ô đó."*
- **4.4. Một phép biến đổi cho nhiều token.** *"Các token của cùng một câu hỏi có thể cần các khía cạnh khác nhau: 'ACME' cần tên
  riêng, '2023' cần con số. Một T chung có thể không phục vụ tốt cho mọi token."*

---

## 3. ColPali v1.3: QMVU thắng ở những nhóm nào?

**Các luật nổi bật** (1–2 điều kiện, tìm trên toàn bộ bộ test):

| # | Nhóm câu hỏi | Số câu | Về xếp hạng | Về trang đầu | Ổn định | Chắc chắn |
|---|---|---|---|---|---|---|
| 1 | Câu hỏi **về con số**, và đáp án **dài** (dài hơn nửa số đáp án) | 225 | +1,8 | +2,1 | 3/3 | ✔ |
| 2 | Trang có **nội dung hỗn hợp** (chữ + hình + bảng), câu hỏi dạng **so sánh** | 234 | +1,4 | +3,1 | 3/3 | |
| 3 | Tài liệu ngành dược, câu hỏi viết dạng **từ khoá** | 342 | +1,1 | +2,7 | 3/3 | |
| 4 | Trang đúng **rất nhiều chữ** (25% dài nhất), điểm MaxSim giữa các trang chênh nhau nhiều | 300 | +1,0 | +2,4 | 3/3 | |
| 5 | Trang đúng rất nhiều chữ, MaxSim **rất tự tin** vào trang đứng đầu | 549 | +0,7 | +1,3 | 3/3 | |
| 6 | Câu hỏi dạng từ khoá, đáp án **không chứa con số** | 934 | +0,4 | +2,4 | 3/3 | |
| 7 | Câu hỏi **tiếng Pháp** và **rất ngắn** | 480 | +0,3 | +1,0 | 3/3 | |

**Xét từng đặc trưng một** (toàn bộ ColPali):

| Đặc trưng | Sửa được | Làm hỏng | Về xếp hạng |
|---|---|---|---|
| Trang có **nội dung hỗn hợp** | gấp **1,50** lần mức chung | gấp 0,98 lần | −1,1 |
| Đáp án trong **biểu đồ** | gấp **1,38** lần | gấp 1,32 lần | −0,6 |
| MaxSim **khó tách** (điểm hạng 1 và 2 rất sát nhau) | gấp **1,66** lần | gấp **2,91** lần | −1,8 |

**Tóm lại:** QMVU của ColPali có vài nhóm thắng, đều xoay quanh **câu hỏi về con số, câu hỏi so sánh trên trang nội dung hỗn hợp,
và trang nhiều chữ**. Mức hơn nhỏ hơn ColSmol, và chỉ nhóm 1 chắc chắn về thống kê.

---

## 4. ColQwen2.5: QMVU thắng ở những nhóm nào?

| # | Nhóm câu hỏi | Số câu | Về xếp hạng | Về trang đầu | Ổn định | Chắc chắn |
|---|---|---|---|---|---|---|
| 1 | Câu hỏi **về con số**, trang đúng **ít chữ** | 216 | +1,4 | +4,3 | 3/3 | |
| 2 | Câu hỏi **cần ghép thông tin từ nhiều chỗ** (multi-hop), câu không dài | 278 | +0,7 | +2,4 | 3/3 | |
| 3 | Tài liệu **vật lý**, câu hỏi **trích đoạn** (extractive) | 462 | +0,6 | +2,1 | 3/3 | |
| 4 | Vùng chứa đáp án **lớn**, trang nằm **sâu** trong tài liệu | 558 | +0,6 | +0,5 | 3/3 | |
| 5 | Tài liệu **khoa học máy tính**, vùng đáp án ở **phần trên** của trang | 204 | +0,2 | +2,5 | 2/3 | |

**Xét từng đặc trưng một** (toàn bộ ColQwen):
- **Không có** đặc trưng đơn lẻ nào mà QMVU hơn về xếp hạng. Đỡ nhất là −0,8.
- Hai hiện tượng đáng chú ý:

  | Đặc trưng | Sửa được | Làm hỏng | Về xếp hạng |
  |---|---|---|---|
  | Tài liệu **khoa học máy tính** | **15,1%** câu sai được sửa, gấp **2,26** lần mức chung | gấp **0,54** lần (ít hơn) | −2,0 |
  | MaxSim **khó tách** | gấp 1,37 lần | gấp **2,41** lần | −3,8 |

**Tóm lại:** ở ColQwen, QMVU chỉ nhỉnh hơn một chút ở câu hỏi **về con số / ghép nhiều chỗ**. **Không nhóm nào chắc chắn về thống
kê.**

---

## 5. Liên hệ với vấn đề 2.3: cùng một "chủ đề" ở cả 3 model

Đặt các nhóm thắng của 3 model cạnh nhau, có một chủ đề lặp lại: **câu hỏi về con số, bảng, biểu đồ, nội dung hỗn hợp, so sánh
hoặc ghép nhiều chỗ**.

| Model | Nhóm thắng thuộc chủ đề "con số / bảng / biểu đồ / hỗn hợp" |
|---|---|
| ColSmol | dược + biểu đồ (+2,4), dược + nhiều bảng (+2,5), biểu đồ + nhiều số (+1,2)… nhiều nhóm có ✔ |
| ColPali | câu hỏi về con số + đáp án dài (+1,8 ✔); trang **hỗn hợp** + câu **so sánh** (+1,4) |
| ColQwen | câu hỏi về con số + trang ít chữ (+1,4); câu ghép nhiều chỗ (+0,7) |

**Liên hệ với 2.3.** Đề cương lấy đúng ví dụ *"hỏi về con số trong bảng hay về nội dung biểu đồ"*. Đây là những câu hỏi cần
**nhìn trang theo một cách khác** với câu hỏi thông thường.

Ví dụ tiêu biểu nhất ở ColPali là **trang nội dung hỗn hợp + câu hỏi so sánh**:
- Một trang có cả chữ, bảng và hình. Một vector cố định phải "phục vụ" mọi loại câu hỏi về trang đó.
- Câu hỏi so sánh cần chú ý đến **hai thứ cụ thể** trên trang (ví dụ hai cột của bảng).
- "Chiếc kính" chỉnh theo câu hỏi giúp tập trung vào đúng phần đó. Đây chính là lời giải đề cương đề ra cho vấn đề 2.3.
- Số liệu đỡ: với trang nội dung hỗn hợp, QMVU của ColPali sửa được câu sai **nhiều hơn mức chung 1,5 lần**, trong khi tỉ lệ
  làm hỏng gần như bằng mức chung.
- Nhưng tính trung bình trên **mọi** câu có trang hỗn hợp, QMVU vẫn kém 1,1 điểm. Chỉ khi ghép thêm điều kiện "câu hỏi so sánh"
  thì mới hơn (+1,4). Lý do "sửa được / làm hỏng" khác với trung bình được giải thích ở phần 8.

**Cần nói rõ:** ở ColQwen và ColPali, các nhóm này nhỏ và (trừ một nhóm của ColPali) chưa chắc chắn về thống kê. Nên trình bày là
*"cùng một xu hướng xuất hiện ở cả 3 model, rõ nhất ở ColSmol"*.

---

## 6. Liên hệ với vấn đề 2.5: giả thuyết, chưa đo trực tiếp

Đề cương: *"càng nhiều ô, cơ hội để một ô không liên quan đạt điểm cao càng lớn"*.

**ColPali: trang nhiều chữ.** Hai luật thắng của ColPali (dòng 4 và 5 ở phần 3) là **trang đúng rất nhiều chữ**.
- Trang càng nhiều chữ thì càng nhiều ô "trông có nội dung", nên càng nhiều cơ hội để một ô nào đó tình cờ giống một từ của câu
  hỏi.
- "Chiếc kính" theo câu hỏi có thể làm mờ bớt các ô "chung chung" này, nên QMVU hơn ở đây.
- Lưu ý: ColPali luôn cắt mỗi trang thành **cùng một số ô** (1.024 ô). Vì vậy "nhiều ô" ở đây nên hiểu là **nhiều ô có chữ**,
  không phải nhiều ô hơn.

**Cả 3 model: câu hỏi về con số.** Máy tách số "2023" thành từng chữ số "2", "0", "2", "3". Mỗi chữ số có thể khớp với **bất kỳ ô
số nào** trên **bất kỳ trang nhiều số nào**. Đây là một dạng khớp giả do nhiều ô na ná nhau. Các nhóm thắng về con số ở cả 3 model
hợp với cách hiểu này.

**Cần nói rõ:** phép đo cũ về khớp nhầm vào lề / header / footer **không** ủng hộ phiên bản "lề, nền" của vấn đề 2.5. Phiên bản
"nhiều ô có chữ / nhiều ô số" **chưa được đo**.

---

## 7. Vì sao ColQwen và ColPali hưởng lợi ít hơn ColSmol: đúng như đề cương đã cảnh báo ở mục 4.1

Đây là phần **có số liệu mạnh nhất** cho hai model này. Đề cương đã dự đoán: *"MaxSim có thể đã xử lý phần lớn việc tập trung
theo câu hỏi. Khi đó bộ lọc không đem thêm lợi ích."* Kết quả cho thấy model càng mạnh thì QMVU càng ít có đất dụng võ:

| | ColSmol (yếu) | ColPali (trung bình) | ColQwen (mạnh) |
|---|---|---|---|
| Điểm gốc của MaxSim | 27,7 | 43,9 | 55,2 |
| Số nhóm (luật) QMVU hơn về xếp hạng | 351 | 163 | 24 |
| … trong đó chắc chắn về thống kê | 10 | 1 | 0 |
| Phần "kính riêng cho từng câu hỏi" mà QMVU thật sự dùng | **0,22 – 0,24** | 0,14 – 0,19 | 0,10 – 0,14 |
| Mức QMVU đi "đường vòng" (sửa câu hỏi thay vì dùng kính) | 0,20 | 0,42 | **0,54** |

Đọc bảng: với model mạnh, vector của từng ô đã đủ tốt và MaxSim đã tự "tập trung" được. QMVU vì thế:
- ít dùng chiếc kính riêng theo câu hỏi;
- chủ yếu đi đường vòng là sửa câu hỏi, mà đường vòng này gây hại.

**Thêm một bằng chứng trực tiếp cho ColQwen** (notebook 18). Khi bỏ hẳn đường vòng, chỉ cho QMVU dùng chiếc kính riêng theo câu
hỏi, và chỉnh lại "độ gắt" khi train cho đúng như QuARI (τ = 0,07):
- QMVU **không còn kém** MaxSim (−0,04 điểm, tức là ngang nhau);
- nhưng cũng **không hơn**.

Đúng như mục 4.1 dự đoán: ở model mạnh, chiếc kính riêng cho từng câu hỏi **không đem thêm lợi ích**.

Điều này cũng khớp với lý do QuARI được đề xuất (đề cương mục 3.2): QuARI hiệu quả khi vector **trộn lẫn nhiều khía cạnh**. Encoder
càng yếu thì vector càng trộn lẫn (ColSmol), encoder càng mạnh thì càng ít cần (ColQwen).

---

## 8. Hiện tượng "sửa nhiều nhưng phá còn nhiều hơn"

Ở cả hai model, khi **MaxSim phân vân** (điểm của trang hạng 1 và hạng 2 rất sát nhau):

| | Sửa được câu MaxSim sai | Làm hỏng câu MaxSim đúng | Kết quả chung |
|---|---|---|---|
| ColPali | gấp 1,66 lần mức chung | gấp **2,91** lần | kém 1,8 điểm |
| ColQwen | gấp 1,37 lần mức chung | gấp **2,41** lần | kém 3,8 điểm |

**Cách hiểu:**
- Ở câu khó tách (đúng vùng mà vấn đề 2.3 nhắm tới), QMVU **có hoạt động mạnh**: nó đảo thứ tự các trang nhiều hơn hẳn bình
  thường, và một phần lần đảo đó sửa được lỗi của MaxSim.
- Nhưng nó đảo **sai hướng còn nhiều hơn**. Nên trình bày là: *"QMVU tác động đúng chỗ, nhưng chưa định hướng được"*.

**Liên hệ với các rủi ro đề cương đã dự đoán:**
- 4.3 (phóng đại ô nhiễu khi chuẩn hoá) và 4.4 (một phép biến đổi cho nhiều token) là hai lời giải thích **có thể** cho việc đảo
  sai hướng. Chưa đo trực tiếp.
- Ví dụ ở ColQwen: với tài liệu khoa học máy tính, QMVU **sửa được 15% câu MaxSim sai** (gấp 2,3 lần mức chung) và **làm hỏng ít
  hơn** mức chung. Vậy mà tính trung bình vẫn kém: −2,0 về xếp hạng, −1,8 về trang đầu.
- Lý do: "sửa được / làm hỏng" chỉ đếm những câu mà **cả 3 lần train cho cùng một kết quả**. Còn nhiều câu mà các lần train không
  thống nhất (lần này đúng, lần kia sai), và tính trung bình trên các câu đó QMVU vẫn kém.
- Nói cách khác, QMVU có "điểm sáng", nhưng **chưa ổn định**: kết quả phụ thuộc nhiều vào từng lần train.

---

## 9. Gợi ý trình bày trong báo cáo

1. **Vấn đề 2.3: một xu hướng chung ở cả 3 model.** QMVU hơn MaxSim ở các câu hỏi về **con số, bảng, biểu đồ, nội dung hỗn hợp,
   so sánh**, đúng loại câu hỏi đề cương nêu làm ví dụ. Xu hướng rõ nhất ở ColSmol, mờ dần ở ColPali và ColQwen.
2. **Vấn đề 2.5: giả thuyết.** Khớp giả từ "nhiều ô có chữ" (ColPali) và "nhiều ô số" (cả 3 model). Nói rõ là chưa đo trực tiếp.
3. **Mục 4.1 của đề cương: kết luận có số liệu mạnh nhất cho ColQwen và ColPali.** Model càng mạnh, QMVU càng ít có đất dụng võ
   (bảng ở phần 7). Với ColQwen, khi chỉ dùng chiếc kính và chỉnh lại theo đúng QuARI thì QMVU ngang MaxSim. Đây là kết quả
   **đúng như đề cương đã cảnh báo**, nên có thể trình bày như một phát hiện chứ không phải một thất bại.
4. **"Tác động đúng chỗ nhưng chưa định hướng được"** (phần 8): ở câu khó tách, QMVU sửa được nhiều lỗi hơn nhưng phá còn nhiều
   hơn. Đây là hướng cải tiến cho bước tiếp theo.
5. **Ghi rõ cách tìm ra các nhóm:** *"tìm trên toàn bộ bộ test, khoảng 14.600 luật được thử cho mỗi model, chưa kiểm chứng trên dữ
   liệu khác; trên toàn bộ dữ liệu, QMVU vẫn kém MaxSim"*.

---

## 10. Nếu muốn có thêm bằng chứng (chưa làm)

| Phép đo (chỉ cần máy tính thường, dùng lại kết quả đã có) | Để làm gì |
|---|---|
| Trong các nhóm thắng, trang sai mà MaxSim xếp đầu có **cùng loại** với trang đúng không (cùng là bảng / biểu đồ / trang nhiều số)? | Bằng chứng trực tiếp cho phần 5 (vấn đề 2.3) |
| Với **token chữ số** và với **trang nhiều chữ**, QMVU có giảm tỉ lệ khớp ra **ngoài** vùng chứa đáp án không? | Biến giả thuyết ở phần 6 (vấn đề 2.5) thành quan sát có số liệu |
| Ở các câu khó tách, những lần QMVU đảo **sai hướng** có liên quan đến các ô gần như trống (rủi ro 4.3) không? | Giải thích phần 8 |
| Chạy notebook 18 cho ColPali (đã viết sẵn) | Kiểm tra kết luận ở phần 7 có đúng cho cả ColPali không |
