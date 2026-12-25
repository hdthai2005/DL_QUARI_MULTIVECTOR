# ColSmol: QMVU thắng ở đâu, và điều đó liên quan gì đến hai vấn đề ban đầu của đề tài

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

*Tài liệu giải thích, viết cho người chưa quen đề tài. Số liệu lấy từ các lần chạy thật trên Kaggle (notebook 15, 16, 20).*

---

## 1. Đề tài làm gì? (đọc phần này trước)

**Bài toán.** Có một kho rất nhiều trang tài liệu (ảnh chụp trang PDF: báo cáo tài chính, tài liệu dược, sách vật lý…).
Người dùng gõ một câu hỏi, máy phải tìm ra **trang chứa câu trả lời**.

**Cách các hệ thống hiện nay làm (gọi là MaxSim).**
- Mỗi trang được cắt thành hàng trăm ô nhỏ. Mỗi ô được đổi thành một dãy số, gọi là vector, mô tả nội dung của ô đó.
- Câu hỏi cũng được cắt thành từng từ (token), mỗi token cũng thành một vector.
- Khi chấm điểm một trang, **mỗi từ của câu hỏi đi tìm ô giống nó nhất** trên trang, rồi cộng các điểm lại.
- Có thể hình dung như dò từng từ khoá của câu hỏi trên trang: trang nào có nhiều chỗ giống thì điểm cao.

**Ý tưởng của đề tài (gọi là QMVU, dựa trên phương pháp QuARI).**
- Trước khi chấm điểm, một mạng nhỏ **đọc câu hỏi rồi "chỉnh kính"**: tạo ra một phép biến đổi riêng cho câu hỏi đó, áp lên
  các vector của trang.
- Ví dụ dễ hiểu: mỗi vector có 128 con số, đo nhiều khía cạnh cùng lúc (chữ, màu, bố cục, con số…). Với một câu hỏi cụ thể,
  chỉ vài khía cạnh là quan trọng. "Chiếc kính" giữ lại khía cạnh cần thiết và làm mờ phần còn lại. Câu hỏi khác dùng kính khác.

**Ba model được thử:**

| Model | Độ mạnh | Điểm gốc (nDCG@10, thang 0–100) |
|---|---|---|
| ColQwen2.5 | mạnh nhất | 55,2 |
| ColPali v1.3 | trung bình | 43,9 |
| **ColSmol-256M** | nhỏ và yếu nhất | **27,7** |

**Kết quả tổng thể.** Tính trên toàn bộ bộ test, QMVU **kém** MaxSim gốc ở cả 3 model. Tài liệu này không thay đổi kết luận
đó. Nó chỉ tìm hiểu **những nhóm câu hỏi nhỏ mà QMVU làm tốt hơn**, tập trung vào ColSmol vì đó là model có nhiều nhóm như vậy
nhất.

---

## 2. Hai vấn đề ban đầu mà đề tài muốn giải quyết

Trích nguyên văn từ đề cương của đề tài:

**Vấn đề 2.3: Biểu diễn trang cố định, không phụ thuộc câu hỏi.**
> "Vector của trang được tính một lần, trước khi biết câu hỏi. Việc này tiết kiệm chi phí, nhưng cùng một trang luôn có cùng một
> biểu diễn, **dù người dùng hỏi về con số trong bảng hay về nội dung biểu đồ**."

Nói đơn giản: trang được "chụp" một lần, theo một cách nhìn duy nhất. Hỏi về chữ, về bảng hay về biểu đồ thì trang vẫn được
nhìn y như nhau.

**Vấn đề 2.5: Khớp giả do lấy giá trị lớn nhất.**
> "MaxSim lấy max trên hàng trăm ô. **Càng nhiều ô, cơ hội để một ô không liên quan đạt điểm cao một cách ngẫu nhiên càng
> lớn.**"

Nói đơn giản: mỗi từ chỉ cần tìm được **một** ô giống nó là được điểm cao. Trang càng nhiều ô thì càng dễ có một ô "trông
giống" nhưng thực ra không liên quan, và trang sai vẫn được điểm cao.

**QMVU được kỳ vọng giúp cả hai:** chiếc kính riêng cho từng câu hỏi giúp nhìn trang "đúng kiểu" cho câu hỏi đó (2.3), và làm mờ
những khía cạnh không liên quan nên ít bị khớp nhầm (2.5).

---

## 3. Với ColSmol, QMVU thắng ở những nhóm câu hỏi nào?

Kết quả lấy từ phân tích trên toàn bộ bộ test (notebook 20). "+2,6" nghĩa là QMVU xếp trang đúng tốt hơn MaxSim 2,6 điểm trên
thang 0–100. "3/3" nghĩa là QMVU được train 3 lần độc lập và cả 3 lần đều tốt hơn ở nhóm đó.

| Nhóm câu hỏi | Số câu | QMVU hơn MaxSim | Ổn định |
|---|---|---|---|
| Tài liệu ngành dược, câu hỏi **ít trùng chữ** với trang đúng | 400 | +2,6 | 3/3 |
| Tài liệu ngành dược, trang đúng **có nhiều bảng** | 234 | +2,5 | 3/3 |
| Tài liệu ngành dược, đáp án nằm trong **biểu đồ** | 426 | +2,4 | 3/3 |
| Tài liệu ngành dược, trang đúng **dày đặc chữ số** | 474 | +2,1 | 3/3 |
| Đáp án trong **biểu đồ** chiếm diện tích lớn trên trang | 816 | +1,7 | 3/3 |
| Câu hỏi **về con số**, do máy sinh | 342 | +1,6 | 3/3 |
| Đáp án trong **biểu đồ**, trang dày đặc chữ số | 954 | +1,2 | 3/3 |

Xét **từng đặc trưng một** trên toàn bộ ColSmol (không ghép điều kiện):

| Đặc trưng | Kết quả |
|---|---|
| Trang đúng dày đặc chữ số | QMVU hơn +0,2 (đặc trưng đơn lẻ **duy nhất** của ColSmol mà QMVU hơn về xếp hạng) |
| Đáp án nằm trong biểu đồ | QMVU đưa trang đúng lên **đầu** thường hơn: +0,8 điểm |
| Đáp án nằm trong bảng | QMVU **sửa được** câu MaxSim làm sai nhiều hơn mức chung 1,2 lần |
| Tài liệu ngành dược | Trang đầu đúng thường hơn: +1,5 điểm; sửa được câu sai nhiều hơn 1,7 lần mức chung |

**Điểm chung:** QMVU của ColSmol tốt hơn khi câu hỏi nhắm vào **biểu đồ, bảng và con số**, nhất là trong tài liệu ngành dược.

---

## 4. Vì sao thoạt nhìn kết quả "không khớp" hai vấn đề ban đầu?

Trước đây hai vấn đề được kiểm theo cách hiểu **hẹp**:
- 2.3 hiểu hẹp: MaxSim nhầm trang đúng với **trang anh em** (trang khác của cùng tài liệu, gần như giống hệt).
- 2.5 hiểu hẹp: MaxSim khớp nhầm vào **lề, nền, header/footer** của trang.

Ở nhóm thắng tốt nhất (dược + biểu đồ; hồ sơ nhóm tính chung 3 model), số liệu không giống hai kịch bản này:
- Chỉ 8% câu trong nhóm bị MaxSim chọn nhầm **trang anh em**, so với 31% ở toàn bộ dữ liệu.
- Trên trang đúng, MaxSim **đã khớp đúng vào vùng chứa đáp án** khá tốt: 74% từ của câu hỏi khớp vào vùng đó, so với 36% ở toàn
  bộ dữ liệu.

Nhưng đề cương viết hai vấn đề **rộng hơn** cách hiểu hẹp ở trên. Đọc lại đúng câu chữ thì vẫn liên hệ được, như phần 5 và 6.

---

## 5. Liên hệ với vấn đề 2.3: phần thuyết phục nhất

**Đề cương nói gì:** trang có một cách biểu diễn cố định, *"dù người dùng hỏi về con số trong bảng hay về nội dung biểu đồ"*.

**Kết quả cho thấy gì:** nhóm QMVU thắng ở ColSmol đúng là các câu hỏi về **con số, bảng, biểu đồ**, tức đúng loại câu hỏi mà
đề cương lấy làm ví dụ.

**Câu chuyện có thể kể:**
1. Tài liệu ngành dược có rất nhiều trang **trông giống nhau**: biểu đồ kết quả thử nghiệm, bảng liều dùng, bảng số liệu.
2. Vì trang chỉ được "chụp" theo một cách nhìn, vector của các trang này mang nhiều đặc điểm chung kiểu *"đây là một biểu đồ /
   một bảng số"*. Những đặc điểm chung đó lấn át các chi tiết thật sự phân biệt trang này với trang kia.
3. Số liệu phù hợp với câu chuyện này: với tài liệu ngành dược, MaxSim đặt sai trang ở vị trí đầu trong khoảng một nửa số câu
   (tính chung 3 model), nhưng trong nhóm dược + biểu đồ chỉ 8% câu bị nhầm sang trang anh em. Vậy **phần lớn lỗi là nhầm sang trang của tài liệu khác**. Điều này hợp với ý "nhầm sang một trang cùng loại (cũng là
   biểu đồ / bảng) ở chỗ khác". Riêng ý "cùng loại" thì chưa đo trực tiếp (xem phần 9).
4. "Chiếc kính" của QMVU, được chỉnh theo từng câu hỏi, làm giảm phần "giống nhau chung chung" đó. Đây đúng là lời giải mà đề
   cương đề ra cho vấn đề 2.3: *biến đổi theo câu hỏi*.

**Vì sao chỉ thấy ở ColSmol? Có số đo thật để đỡ:**
- Đề cương (mục 3.2) viết rằng QuARI hiệu quả khi **vector trộn lẫn nhiều khía cạnh**. ColSmol là model yếu nhất (điểm gốc
  27,7 so với 55,2 của ColQwen). Biểu diễn của nó "thô" và trộn lẫn hơn, nên giống tình huống QuARI được thiết kế cho.
- Khi đo bên trong QMVU (notebook 16), phần "chiếc kính" **thay đổi theo từng câu hỏi** (phần riêng của mỗi câu) lớn nhất ở
  ColSmol:

  | Model | Phần riêng theo từng câu hỏi của "chiếc kính" |
  |---|---|
  | ColQwen2.5 | 0,10 – 0,14 |
  | ColPali v1.3 | 0,14 – 0,19 |
  | **ColSmol-256M** | **0,22 – 0,24** |

- Ở hai model kia, QMVU chủ yếu đi "đường vòng" là sửa câu hỏi thay vì dùng chiếc kính. Mức sửa câu hỏi ở ColQwen là 0,54, ở
  ColSmol chỉ 0,20.

Nói cách khác: **ColSmol là model mà QMVU thật sự dùng cơ chế "kính riêng cho từng câu hỏi" nhiều nhất, và cũng là model có
nhiều nhóm câu hỏi QMVU thắng nhất.** Hai điều này đi cùng nhau.

---

## 6. Liên hệ với vấn đề 2.5: nên trình bày là giả thuyết

**Đề cương nói gì:** *"càng nhiều ô, cơ hội để một ô không liên quan đạt điểm cao càng lớn"*.

**Cách hiểu mới:** khớp giả không nhất thiết đến từ lề hay nền trang. Nó có thể đến từ **rất nhiều ô na ná nhau**: ô chứa chữ
số, đường kẻ của biểu đồ, ô trong bảng.

**Ví dụ:**
- Câu hỏi: *"Liều dùng năm 2023 là bao nhiêu?"*. Máy tách "2023" thành các token "2", "0", "2", "3".
- Mỗi token này có thể khớp với **bất kỳ ô số nào** trên **bất kỳ trang nhiều số nào**.
- Một trang bảng số sai vẫn có thể đạt điểm cao chỉ vì có nhiều chữ số.

**Liên hệ với kết quả:** nhóm QMVU thắng ở ColSmol tập trung đúng ở **trang nhiều số, câu hỏi về con số và biểu đồ**. Đây là
nơi kiểu khớp giả này dễ xảy ra nhất. Nếu "chiếc kính" làm mờ bớt các khía cạnh "chung chung của chữ số", trang sai sẽ khó đạt
điểm cao hơn.

**Cần nói rõ:**
- Phép đo cũ về khớp nhầm vào **lề / header / footer** không ủng hộ phiên bản "lề, nền" của vấn đề 2.5.
- Phiên bản "nhiều ô số lặp lại" **chưa được đo trực tiếp**. Vì vậy chỉ nên trình bày nó như một giả thuyết hợp lý.

---

## 7. Một quan sát phụ: câu hỏi ít trùng chữ với trang

Luật mạnh nhất của ColSmol là *"tài liệu dược + câu hỏi ít trùng chữ với trang"* (+2,6). Cách hiểu tự nhiên: khi các từ trong
câu hỏi không xuất hiện nguyên văn trên trang, việc "dò từ khoá" của MaxSim kém hiệu quả, và chiếc kính của QMVU giúp so sánh
theo ý nghĩa nhiều hơn.

**Nhưng cần cẩn thận:** xét trên **toàn bộ** ColSmol, nhóm câu ít trùng chữ **không** tốt hơn. QMVU vẫn kém MaxSim 0,9 điểm,
và sửa được câu sai **ít hơn** mức chung. Vì vậy chỉ nên nêu điểm này như một chi tiết **bên trong nhóm tài liệu dược**, không
nêu thành một vấn đề chung.

---

## 8. Gợi ý trình bày trong báo cáo

1. **Giữ đúng hai vấn đề gốc** (2.3 và 2.5) và trích nguyên câu trong đề cương, để người đọc thấy kết quả bám đúng mục tiêu
   ban đầu.
2. **Vấn đề 2.3 làm trục chính:**
   - QMVU của ColSmol tốt hơn ở câu hỏi về biểu đồ / bảng / con số, đúng loại câu hỏi mà đề cương nêu.
   - ColSmol là model "trộn lẫn" nhất, và là nơi chiếc kính riêng theo câu hỏi được dùng nhiều nhất.
   - Có số liệu đi kèm (phần 3 và 5).
3. **Vấn đề 2.5 làm giả thuyết mở rộng:** "khớp giả từ nhiều ô số lặp lại", nói rõ là chưa đo trực tiếp.
4. **Gọi các kết quả là "quan sát gợi ý"**, kèm một câu về cách tìm ra chúng: *"tìm trên toàn bộ bộ test, khoảng 14.600 luật
   được thử, chưa kiểm chứng trên dữ liệu khác"*. Thêm câu: *"trên toàn bộ dữ liệu, QMVU vẫn kém MaxSim"*.

---

## 9. Nếu muốn có thêm bằng chứng (chưa làm)

Có thể làm thêm 3 phép đo, chỉ cần máy tính thường (không cần GPU), dùng lại kết quả đã có:

| Phép đo | Để làm gì |
|---|---|
| Trong các nhóm QMVU thắng, trang sai mà MaxSim xếp đầu có **cùng loại** với trang đúng không (mật độ số, mật độ bảng tương tự, nhưng thuộc tài liệu khác)? | Nếu có, câu chuyện ở phần 5 (nhầm sang trang cùng loại) có **bằng chứng trực tiếp** |
| Với các **token chữ số** trong câu hỏi, QMVU có giảm tỉ lệ khớp ra **ngoài** vùng chứa đáp án so với MaxSim không, riêng trong các nhóm này? | Nếu có, giả thuyết ở phần 6 (khớp giả từ ô số) trở thành **quan sát có số liệu** |
| Chạy notebook 17 (đã viết sẵn): xem loại token nào (chữ số, từ nội dung, hư từ…) gánh phần thắng của QMVU | Bổ sung cho cả phần 5 và 6 |
