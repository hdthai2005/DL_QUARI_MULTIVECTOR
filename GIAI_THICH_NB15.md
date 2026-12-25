# Notebook 15 làm gì? Giải thích cho người mới bắt đầu

Bài này không cần biết trước về AI. Số trong bài có ba loại, luôn được ghi rõ:

- **[số đo thật, bản 2]**: lấy từ lần chạy notebook 15 **bản 2** trên Kaggle (01/12/2026), file `result2-notebook-15-qmv-update.ipynb`.
- **[số đo thật, bản 1]**: chỉ dùng ở mục 14, để kể bản 1 sai gì.
- **[số tự đặt]**: số bịa ra cho dễ hình dung, không phải kết quả nghiên cứu.

---

## 0. Đọc trong một phút

Ta có một máy tìm trang tài liệu (**máy gốc**) và một bản cải tiến của nó (**máy mới**). Tính trung bình thì máy mới **kém hơn**. Câu
hỏi: *có loại câu hỏi nào mà máy mới giỏi hơn không?*

Notebook 15 trả lời theo ba bước:

1. **Chấm bài** cả hai máy bằng đáp án có sẵn, rồi lập danh sách câu máy mới sửa được và câu máy mới làm hỏng.
2. **Đi tìm quy luật**: loại câu nào hay được sửa? Tìm trên một nửa số câu, rồi kiểm tra lại trên nửa kia.
3. **Nhìn vào bên trong**: khi máy mới thắng, có phải vì nó "nhìn" đúng chỗ hơn không?

**Kết quả bản 2: không tìm thấy loại câu nào như vậy.** Máy mới còn làm hỏng nhiều câu hơn sửa được ở cả ba "đôi mắt". Đây là kết quả âm.
Chi tiết ở mục 13.

---

## 1. Bài toán: cuộc thi tìm trang

Hãy tưởng tượng một thư viện có hàng nghìn trang tài liệu ở dạng **ảnh**: báo cáo tài chính, slide, bảng biểu. Có người hỏi:

> "Những bước cần làm khi phải dừng khẩn cấp lúc tiếp nhiên liệu cho máy bay?"

Máy phải chọn ra **trang chứa câu trả lời**. Bộ đề thi là **ViDoRe v3**: 14.514 câu hỏi (2.419 câu gốc, mỗi câu có bản ở 6 ngôn ngữ), chia
thành 8 kho tài liệu. Đề thi có kèm **đáp án**: mỗi câu ghi sẵn những trang nào trả lời được. Nhiều câu có **nhiều trang đúng**.

Có ba thí sinh:

| Thí sinh | Tên thật | Cách làm bài |
|---|---|---|
| **An** | M0 (máy gốc) | Nhìn trang bằng mắt thường |
| **Bình** | QMVU (máy mới) | Nhìn qua một **cặp kính**, mỗi câu hỏi đổi một cặp kính khác |
| **Chi** | TA (đối chứng) | Cũng đeo kính, nhưng **một cặp duy nhất** cho mọi câu hỏi |

Vì sao cần Chi? Để biết nếu Bình khác An thì do "có đeo kính" hay do "kính **đổi theo câu hỏi**".

Cuộc thi được tổ chức ba lần với ba "đôi mắt" khác nhau: ColQwen2.5, ColPali và ColSmol. Đôi mắt không được học thêm, chỉ có cặp kính là được
học.

---

## 2. An chấm điểm một trang như thế nào?

Máy cắt câu hỏi thành các **mảnh từ**, cắt trang thành nhiều **ô nhỏ**. Mỗi mảnh từ và mỗi ô được đổi thành một dãy 128 con số, giống một "dấu vân
tay". Hai dấu vân tay càng giống nhau thì điểm càng gần 1.

Cách tính điểm, tên là **MaxSim**:

1. Mỗi mảnh từ đi tìm **ô giống nó nhất** trên trang và lấy điểm đó.
2. Điểm của trang = **trung bình** các điểm vừa lấy.

Ví dụ **[số tự đặt]** với câu hỏi gồm hai mảnh "doanh thu" và "2023", mỗi trang có ba ô:

| | Ô 1 | Ô 2 | Ô 3 | Lấy lớn nhất |
|---|---|---|---|---|
| Trang X – "doanh thu" | **0,9** | 0,2 | 0,1 | 0,9 |
| Trang X – "2023" | 0,1 | **0,8** | 0,3 | 0,8 |
| **Điểm trang X** | | | | (0,9 + 0,8) / 2 = **0,85** |
| Trang Y – "doanh thu" | **0,7** | 0,6 | 0,1 | 0,7 |
| Trang Y – "2023" | 0,2 | 0,1 | **0,9** | 0,9 |
| **Điểm trang Y** | | | | (0,7 + 0,9) / 2 = **0,80** |

Trang X điểm cao hơn, nên An chọn trang X.

### Hai điểm yếu của An (lý do nghĩ ra Bình)

- **Nhìn kiểu cố định** (đề cương mục 2.3). Dấu vân tay của trang được làm một lần. Hỏi về con số hay hỏi về biểu đồ thì trang vẫn chỉ có một dấu
  vân tay đó.
- **Trúng nhầm do may mắn** (đề cương mục 2.5). Giống như hỏi 750 người đoán một con số: kiểu gì cũng có người đoán gần đúng. Trang có nhiều ô thì
  dễ có một ô chẳng liên quan mà điểm vẫn cao.

---

## 3. Bình khác An ở chỗ nào?

Trước khi chấm, Bình đọc câu hỏi rồi **chế ra một cặp kính riêng cho câu đó**. Nhìn qua kính, các dấu vân tay bị biến đổi: có đặc điểm được làm nổi
lên, có đặc điểm bị mờ đi. Sau đó Bình vẫn chấm theo MaxSim như An.

Về toán, cặp kính là một bảng số (ma trận) tên là **T**. Nếu T là "kính không độ" thì Bình giống hệt An. Bình được học cách chế kính từ khoảng
30.000 câu hỏi luyện tập (giữ lại một phần nhỏ làm "đề thi thử", gọi là tập val), **tất cả bằng tiếng Anh**. Xem mục 16, câu 1.

**Hy vọng:** kính giúp Bình nhìn đúng chỗ hơn. **Notebook 15 kiểm tra xem hy vọng đó có đúng không.**

---

## 4. Làm sao biết câu nào đúng, câu nào sai?

**Không ai phải ngồi xem từng ảnh.** Máy so bài làm với đáp án, giống máy chấm trắc nghiệm:

```
câu hỏi ──> lấy 100 trang ứng viên ──> An chấm điểm 100 trang ──> trang hạng 1 của An
                                  └──> Bình chấm điểm 100 trang ──> trang hạng 1 của Bình

trang hạng 1 có trong đáp án không?     có = ĐÚNG     không = SAI
```

Cách chấm này tên là **Hit@1**: chỉ cần trang đứng đầu nằm trong đáp án là đúng. Notebook 15 còn in **nDCG@10** (xét 10 trang đầu, trang đúng càng
cao càng được nhiều điểm). Hai thước đo này **chưa** cho biết máy có lấy **đủ** mọi trang đúng không: xem mục 16, câu 2.

Ảnh chỉ được mở ra để lấy kích thước trang và để vẽ vài ví dụ minh hoạ.

---

## 5. Xây danh sách "đúng – sai"

### 5.1. Bốn ô

Với mỗi câu hỏi, so kết quả của hai bạn. Chỉ có bốn khả năng:

| | Bình **đúng** | Bình **sai** |
|---|---|---|
| An **đúng** | cả hai đúng | **New_Lose**: Bình làm hỏng |
| An **sai** | **New_Win**: Bình sửa được | cả hai sai |

### 5.2. Thi ba lần để bớt may rủi

Bình được luyện từ đầu **ba lần**, mỗi lần với một cách xáo trộn ngẫu nhiên khác nhau (ba *seed*). Một câu Bình chỉ đúng một trong ba lần thì có thể
do may. Vì vậy ta lập hai danh sách chặt hơn:

- **W3** (Win × 3): An sai, và Bình đúng **cả ba lần**.
- **L3** (Lose × 3): An đúng, và Bình sai **cả ba lần**.

**Đừng nhầm "ba lần luyện" với "chia đôi" ở mục 7.** Đây là hai việc khác nhau:

| | Ba lần luyện (3 seed) | Chia đôi (mục 7) |
|---|---|---|
| Làm trên | bộ **luyện tập** (không đổi giữa ba lần) | bộ **đề thi** ViDoRe v3 |
| Làm gì | luyện Bình lại từ đầu ba lần, mỗi lần khác điểm xuất phát ngẫu nhiên, thứ tự câu luyện và nhiễu | chia câu hỏi **một lần duy nhất**, cố định cho mọi đôi mắt và mọi lần luyện |
| Để lọc | may rủi của **việc luyện** | may rủi của **việc tìm luật** |

### 5.3. Kết quả **[số đo thật, bản 2]**

| Đôi mắt | Hit@1 của An | Hit@1 của Bình (3 lần) | W3: sửa được | L3: làm hỏng |
|---|---|---|---|---|
| ColQwen2.5 | 53,3% | 49,6 / 50,0 / 49,5% | 452 câu | **871 câu** |
| ColPali | 41,8% | 40,3 / 40,2 / 40,7% | 309 câu | **486 câu** |
| ColSmol | 24,0% | 23,3 / 22,6 / 22,7% | 300 câu | **483 câu** |

Cách đọc: với ColQwen, trong 100 câu An **sai** thì Bình sửa được khoảng **7**; trong 100 câu An **đúng** thì Bình làm hỏng khoảng **11**. Tỉ lệ làm hỏng cao hơn tỉ lệ
sửa được, nên điểm trung bình bị kéo xuống. (ColSmol: 3 so với 14; ColPali: 4 so với 8.)

Các danh sách này nằm trong thư mục `qmvu_analysis/lists/` ở output của notebook trên Kaggle.

---

## 6. Cái bẫy: vì sao không lấy luôn danh sách thắng làm bộ đề?

Nghe hợp lý: "lấy các câu Bình thắng làm bộ đề riêng, rồi khoe Bình giỏi hơn trên bộ đề đó". Nhưng như vậy là **gian lận mà không biết**.

Thử hình dung **[số tự đặt]**: hai người **tung đồng xu** để trả lời 100 câu đúng/sai. Cả hai đều đoán mò. Tính trung bình sẽ có khoảng 25 câu mà người
A sai, người B đúng. Nếu chỉ giữ 25 câu đó làm đề:

| | Người A | Người B |
|---|---|---|
| Điểm trên 25 câu được chọn | **0%** | **100%** |
| Điểm thật | 50% | 50% |

Người B trông như thiên tài, dù chỉ đoán mò. Chọn câu hỏi **dựa vào kết quả** thì kết quả luôn đẹp, và chẳng chứng minh được gì.

> **Quy tắc:** phải chọn câu hỏi bằng những đặc điểm **không dựa vào việc An hay Bình làm đúng hay sai**.

---

## 7. Cách làm đúng: xây bộ đề riêng bằng "luật"

Ý tưởng: thay vì chọn từng câu, ta tìm một **luật** kiểu "Bình giỏi hơn ở những câu *hỏi về bảng* trong *kho dược phẩm*". Luật phải mô tả được **loại
câu hỏi**. Gặp câu mới, ta biết ngay nó có thuộc luật hay không mà chưa cần xem ai đúng ai sai.

### Bước 1. Chọn đặc điểm được phép dùng

| Được dùng | Không được dùng |
|---|---|
| Ngôn ngữ, kho tài liệu | An xếp trang đúng ở hạng mấy |
| Loại câu hỏi (hỏi số, so sánh, liệt kê…) | An có chọn nhầm trang không |
| Loại nội dung (bảng, biểu đồ, chữ…) | Bình đúng hay sai |
| Độ dài câu hỏi, số trang đúng, cỡ vùng trả lời (tính trên **mọi** trang đúng) | Trang đúng do An chọn |
| Độ trải của điểm 100 trang, An có chắc không | |

Cột bên phải bị cấm vì nó nói trước kết quả. Đó là lỗi "đề bị lộ" mà bản 1 mắc (mục 14).

### Bước 2. Chia câu hỏi làm hai nửa

```
            ┌── nửa KHÁM PHÁ   : được nhìn kết quả, dùng để TÌM luật   (giống đề luyện)
14.514 câu ─┤
            └── nửa KIỂM CHỨNG : cất đi, chỉ dùng để KIỂM TRA luật     (giống đề thi thật)
```

Mỗi câu hỏi có **bản dịch sang 6 ngôn ngữ**. Nếu bản tiếng Anh ở đề luyện mà bản tiếng Pháp ở đề thi thì đề thi **bị lộ**. Vì vậy mọi bản dịch của một câu
luôn ở cùng một nửa, và mọi đôi mắt dùng chung một cách chia. Bản 2 kiểm được điều này: **100%** câu hỏi nhận ra đủ 6 bản dịch, và "một cụm chỉ ở một
nửa: đúng" **[số đo thật, bản 2]**.

### Bước 3. Cho máy tìm luật trên nửa khám phá

Máy thử lần lượt các luật có một hoặc hai điều kiện, ví dụ "kho dược phẩm **và** có infographic". Với mỗi luật, nó tính xem Bình hơn An bao nhiêu điểm
và **chắc chắn tới đâu** (tính cả sai số). Máy thử khoảng **4.700 luật** cho mỗi đôi mắt **[số đo thật, bản 2]** và giữ luật **chắc chắn nhất** (chứ không phải cao
nhất).

### Bước 4. Khoá sổ

Luật được ghi vào file `rules_frozen.json` **trước khi** mở nửa kiểm chứng, giống như niêm phong phong bì dự đoán. Sau đó không được sửa nữa.

### Bước 5. Mở nửa kiểm chứng

Vì sao không tin luôn kết quả ở nửa khám phá? Hãy cho **1.000 người** tung đồng xu, mỗi người 10 lần. Trung bình sẽ có **khoảng một người** ra ngửa cả 10
lần. Người đó không có tài gì, chỉ là trong 1.000 người thì dễ có một người gặp may. Bảo người đó tung lại 10 lần nữa là biết ngay.

Máy thử hàng nghìn luật, nên luật đứng đầu cũng có thể chỉ là "người gặp may". Nửa kiểm chứng chính là **lần tung lại**.

### Bước 6. Tiêu chí đạt, ghi ra từ trước

Luật chính (tìm trên cả ba đôi mắt gộp lại) chỉ được gọi là **ĐẠT** nếu trên nửa kiểm chứng có đủ **cả ba**:

1. Bình hơn An một cách chắc chắn: tính cả sai số vẫn lớn hơn 0 (xem mục 8).
2. nDCG@10 không giảm.
3. Bình hơn An ở ít nhất hai trong ba đôi mắt.

### Ví dụ chạy tay: luật chính của bản 2 được tìm ra thế nào

1. **Điểm của từng câu.** Với mỗi câu hỏi, lấy d = (Hit@1 trung bình ba lần luyện của Bình) − (Hit@1 của An). Ví dụ An sai, Bình đúng 2/3 lần thì d = +2/3.
   d chỉ có thể là −1, −2/3, −1/3, 0, +1/3, +2/3 hoặc +1.
2. **Lập danh sách điều kiện.**
   - Với đặc điểm dạng số, cắt ở ba mốc P25, P50, P75. Ví dụ "`m0_std` > P75": `m0_std` là **độ trải** điểm An chấm cho 100 trang (trải rộng = An phân biệt trang rõ); P75 là
     mức mà 75% câu ở nửa khám phá nằm dưới. Mốc tính riêng cho từng đôi mắt.
   - Với đặc điểm dạng nhãn, xét từng giá trị: "ngôn ngữ = Pháp", "câu hỏi có dạng *extractive*" (hỏi một thông tin cụ thể)…
3. **Ghép thành luật**: một điều kiện, hoặc hai điều kiện nối bằng "và". Tổng cộng khoảng 4.700 luật.
4. **Chấm từng luật trên nửa khám phá.** Chỉ xét luật có ít nhất 450 câu (150 mỗi đôi mắt) và 30 cụm. Tính trung bình d và **cận dưới** = trung bình − 1,96 × sai số (theo cụm).
5. **Giữ luật có cận dưới cao nhất**, không phải trung bình cao nhất. Ví dụ **[số tự đặt]**: luật A có trung bình +5 nhưng chỉ 20 câu, nên cận dưới là −3; luật B có +2 với 2.000 câu,
   cận dưới +1. Máy chọn B, vì B chắc chắn hơn.
6. Lần này luật đứng đầu là "`m0_std` > P75 **và** câu *extractive*": 1.844 câu, 317 cụm, trung bình **+1,68**, nhưng cận dưới đã là **−0,20**: ngay ở đề luyện cũng chưa chắc
   **[số đo thật, bản 2]**. Luật được ghi vào file.
7. **Mở nửa kiểm chứng**: 2.005 câu, 329 cụm, trung bình **−0,73**, khoảng dao động [−2,24; +0,71].

### Kết quả **[số đo thật, bản 2]**

Mỗi số là mức hơn/kém của Bình so với An, tính bằng điểm phần trăm Hit@1. Đề luyện = nửa khám phá, đề thi = nửa kiểm chứng:

| Luật tìm trên | Luật (nói dễ hiểu) | Đề luyện | Đề thi (khoảng dao động) |
|---|---|---|---|
| **Gộp ba đôi mắt (luật chính)** | An phân biệt trang rõ **và** câu hỏi dạng trích xuất | +1,68 | **−0,73** [−2,24; +0,71] |
| ColQwen | khung trả lời to **và** câu hỏi dạng từ khoá | +4,94 | **−0,49** |
| ColPali | An phân biệt trang rõ **và** câu ngắn | +3,32 | **−0,74** |
| ColSmol | kho hr **và** An phân biệt trang kém | +2,56 | **−0,87** |

Cả bốn luật đều "gặp may" ở đề luyện rồi lộ ra ở đề thi. Riêng luật chính: nDCG@10 còn giảm **1,57** điểm. Ngay ở đề luyện, không luật gộp nào có cận dưới lớn hơn
0, tức là chưa có gì chắc chắn để khoá. Kết luận theo tiêu chí đã ghi trước: **KHÔNG ĐẠT**.

Nếu bỏ qua bước kiểm chứng, ta đã báo một kết quả đẹp nhưng sai.

---

## 8. Chắc chắn tới mức nào? Khoảng tin cậy và chuyện "anh em sinh sáu"

### Khoảng tin cậy là gì?

Bạn hỏi 100 người trong trường và thấy 60 người thích bóng đá. Hỏi 100 người khác, có thể ra 55 hoặc 64. **Khoảng tin cậy 95%** cho biết kết quả dao động trong
khoảng nào, ví dụ [50; 70]. Khi so Bình với An:

- khoảng [+1; +5] nằm hẳn trên 0: khá chắc là Bình hơn;
- khoảng [−2; +3] chứa số 0: **chưa kết luận được**;
- khoảng [−5; −1] nằm hẳn dưới 0: khá chắc là Bình kém.

Máy tính khoảng này bằng cách **bốc thăm lại** (bootstrap): bỏ mọi câu hỏi vào thùng, bốc ngẫu nhiên hàng nghìn lượt, rồi xem kết quả dao động ra sao.

### Anh em sinh sáu

Muốn biết học sinh thích món gì, bạn hỏi 600 người. Nhưng hoá ra đó là 100 **bộ sinh sáu**, và anh em trong một bộ thường trả lời giống nhau. Thực chất bạn chỉ
có khoảng 100 ý kiến. Nếu cứ tính như 600 người độc lập, bạn sẽ **tự tin quá mức**.

Sáu bản dịch của một câu hỏi chính là "sinh sáu". Vì vậy bản 2 **bốc thăm theo cả bộ** (gọi là *cụm*). Bộ đề có **2.341 cụm [số đo thật, bản 2]**.

Khác biệt thật: với ColQwen (nDCG, Bảng 1, 6 ngôn ngữ), khoảng tin cậy kiểu cũ là [−3,49; −3,03], còn kiểu đúng là **[−3,65; −2,84]**, rộng hơn khoảng **1,8 lần**.
Cả hai đều nằm dưới 0, nên kết luận "Bình kém hơn An" không đổi, chỉ là bớt tự tin.

---

## 9. Nhìn vào bên trong: có phải Bình nhìn đúng chỗ hơn?

Trong đề thi, mỗi trang đáp án có **khung** đánh dấu vùng chứa câu trả lời. Máy ghi lại từng mảnh từ của câu hỏi **khớp vào ô nào** trên trang đáp án, rồi đếm xem
bao nhiêu mảnh rơi vào trong khung.

Trước hết, cách đo này có tin được không? Với những trang có khung **nhỏ** (chiếm dưới 25% trang), ColQwen **[số đo thật, bản 2]**, tính trên 100 mảnh từ:

| | Số mảnh rơi vào khung |
|---|---|
| Ném bừa (theo diện tích khung) | khoảng 9 |
| An | khoảng 22 |
| Bình | khoảng 21 |

An trúng khung nhiều hơn ném bừa khoảng **2,4 lần**, nên phép đo có tín hiệu thật (với mọi trang, kể cả khung to, An trúng khoảng 34/100 so với ném bừa 27/100,
trông "kém" hơn vì khung to thì ném bừa cũng trúng nhiều).

Giờ so Bình với An (chênh lệch, tính trên 100 mảnh từ; khoảng tin cậy ở trong ngoặc) **[số đo thật, bản 2]**:

| | Mọi câu | Câu Bình **thắng** (W3) | Câu Bình **thua** (L3) |
|---|---|---|---|
| ColQwen | −1,4 [−1,6; −1,2] | −1,5 | −1,4 |
| ColPali | **+0,2** [+0,1; +0,4] | −0,7 | −0,3 |
| ColSmol | −0,8 [−0,9; −0,7] | −1,1 | −0,9 |

- ColQwen và ColSmol: Bình khớp vào vùng trả lời **ít hơn** An một chút, và khoảng tin cậy nằm hẳn dưới 0.
- ColPali: gần bằng 0.
- Quan trọng: ở những câu Bình **thắng**, nó cũng **không** nhìn đúng chỗ hơn (số âm như nhau).

Vậy hy vọng "kính giúp nhìn đúng chỗ hơn" **không được số liệu ủng hộ**. Bình thắng vì lý do khác: xem mục 16, câu 3.

---

## 10. Nghi vấn: hay là đáp án bị thiếu?

Đôi khi hai trang gần như giống hệt nhau, nhưng đáp án chỉ ghi một trang. Chọn trang còn lại thì bị chấm sai oan.

![Hai slide gần giống hệt nhau](GIAI_THICH_NB15_hinh/trang_gan_trung.png)

*Hình thật. Trái: trang có trong đáp án. Phải: trang An chọn, bị chấm sai. Hai slide cùng tiêu đề và gần như cùng nội dung; độ giống chữ đo được là 0,39.*

Bản 2 đo mức giống nhau bằng cách so **các cụm ba từ liền nhau**. Ví dụ **[số tự đặt]**:

- Trang 1: "mèo đen ngồi trên ghế" → {mèo đen ngồi, đen ngồi trên, ngồi trên **ghế**}
- Trang 2: "mèo đen ngồi trên bàn" → {mèo đen ngồi, đen ngồi trên, ngồi trên **bàn**}

Hai trang có **2** cụm chung trên tổng **4** cụm khác nhau, nên độ giống = 2/4 = **0,5**.

Kết quả **[số đo thật, bản 2]**:

- Mức nền: hai trang ngẫu nhiên cùng kho chỉ đạt 0,3 trở lên trong **0,03%** cặp; hai trang cùng tài liệu: 0,4%.
- Trong các câu An sai, có **7,7% / 5,9% / 2,8%** (ColQwen / ColPali / ColSmol) trang sai của An gần trùng (≥ 0,3) với một trang đúng.
- Nếu **coi các trang gần trùng đó là đúng**, Bình vẫn kém An: −3,72 / −1,56 / −1,27 điểm Hit@1. Vậy **đáp án thiếu không giải thích được vì sao Bình kém**.

Giới hạn: cách này chỉ so **chữ**. Hai trang khác chữ nhưng cùng trả lời được câu hỏi thì không bị phát hiện (mục 11, ví dụ 3).

---

## 11. Ba ví dụ thật **[số đo thật, bản 2]**

Trong hình: **khung xanh lá** = vùng chứa câu trả lời; **x đỏ** = chỗ An khớp vào; **o xanh** = chỗ Bình khớp vào. Ví dụ chỉ để **minh hoạ**, không phải bằng chứng.

### Ví dụ 1. Bình thắng (ColPali, câu hỏi tiếng Tây Ban Nha)

> "Giải thích chuỗi hành động cần làm để dừng khẩn cấp khi tiếp nhiên liệu cho máy bay" (đã dịch)

![Ví dụ thắng](GIAI_THICH_NB15_hinh/vi_du_thang_ban2.png)

- Trang đúng (trái) liệt kê từng bước: nhả cần an toàn, tắt công tắc khẩn cấp, đóng van…
- Trang An chọn (phải) có tiêu đề "Quy trình dừng khẩn cấp", nhưng chỉ có phần giới thiệu và **tín hiệu tay**, không có các bước.
- Với An, trang sai hơn trang đúng ở mảnh "secuencia" (chênh −0,288). Với Bình, chênh lệch này co còn −0,128. Các mảnh có lợi cho trang đúng cũng bị co lại, nhưng ít
  hơn. Tổng lại, trang đúng lên hạng 1.

### Ví dụ 2. Bình thua (ColSmol, câu hỏi tiếng Bồ Đào Nha)

> "Liệt kê các chiến lược EDF dùng để tăng cường an ninh cung ứng" (đã dịch)

![Ví dụ thua](GIAI_THICH_NB15_hinh/vi_du_thua_ban2.png)

- Trang đúng (trái) có đoạn nói rõ chiến lược của EDF (khung xanh). An xếp nó hạng 1.
- Bình đẩy nó xuống hạng 10–15 và chọn một trang thống kê của người hoà giải năng lượng, **không liên quan**.
- Ở đây các mảnh có lợi cho trang đúng (ví dụ "para", "iza") bị Bình co lại mạnh, nên lợi thế mất.

### Ví dụ 3. Một ca thắng đáng ngờ (ColQwen, câu hỏi tiếng Bồ Đào Nha)

> "Sự khác nhau giữa biểu diễn toán học của sóng dừng cổ điển và trạng thái dừng lượng tử theo thời gian" (đã dịch)

![Ca thắng nghi nhãn thiếu](GIAI_THICH_NB15_hinh/vi_du_nghi_nhan_thieu_ban2.png)

- Trang đúng theo đáp án (trái) là slide số 5. Trang An chọn (phải) là slide số 6, có luôn công thức sóng dừng và sóng lượng tử, so sánh hai bên.
- Nhìn bằng mắt, trang An chọn **cũng trả lời được câu hỏi**, thậm chí trực tiếp hơn. Có thể đáp án **bị thiếu** một trang.

**Bài học:** trong 12 ví dụ mình xem bằng mắt ở bản 2 (8 thắng, 4 thua), khoảng **3 thắng là thật**, **3 nghi nhãn thiếu**, **2 không rõ**. Cả 4 ví dụ thua: 3 thua rõ, 1
là trang liền kề trang đúng. Đây là nhận định chủ quan trên 12 ví dụ được chọn sẵn, **không phải số liệu thống kê**.

---

## 12. Những điều khác bản 2 thấy **[số đo thật, bản 2]**

**Bình hại câu hỏi không phải tiếng Anh nhiều hơn.** Với mỗi câu gốc, so bản tiếng Anh với trung bình 5 bản dịch (số dương = tiếng Anh bị hại ít hơn):

| Đôi mắt | Hit@1 | nDCG@10 |
|---|---|---|
| ColQwen | **+3,66** [+2,45; +4,93] | **+2,60** [+2,13; +3,07] |
| ColPali | +1,07 [−0,06; +2,13] | +0,80 [+0,39; +1,17] |
| ColSmol | −0,61 [−1,88; +0,60] | +0,51 [+0,02; +1,01] |

Nhưng **ngay ở tiếng Anh, Bình vẫn kém An** (nDCG: −1,14 / −0,61 / −1,09, khoảng tin cậy đều dưới 0). Lệch ngôn ngữ là một phần câu chuyện, không phải tất cả.

**Bình hại nhiều nhất ở câu An "không chắc".** Ở ColQwen, nhóm 25% câu có điểm cao nhất của An **thấp nhất**: Bình kém 9,2 điểm; nhóm 25% **cao nhất**: chênh −0,02 (gần như không
đổi). Nhưng nDCG ở nhóm cao nhất vẫn âm (−1,06). Vậy nhóm "dễ" chỉ là **không hại**, chưa phải **giỏi hơn**.

**Kho tài liệu:** 23 trong 24 ô (3 đôi mắt × 8 kho) có Hit@1 giảm. Ô dương duy nhất là ColSmol ở kho dược phẩm (+1,48), nhưng nDCG ở đó lại −0,10.

---

## 13. Kết luận được gì, chưa kết luận được gì

| Nói được | Chưa nói được |
|---|---|
| Ở cả ba đôi mắt, Bình làm hỏng nhiều câu hơn sửa được (452/871, 309/486, 300/483) | "Không tồn tại loại câu nào Bình giỏi hơn". Ta mới chỉ **chưa tìm thấy** |
| Hit@1 và nDCG@10 của Bình thấp hơn An, khoảng tin cậy nằm dưới 0 ở cả 9 lần luyện | Vì sao Bình thua ở từng câu (đang điều tra, mục 16) |
| Bình không nhìn đúng vùng trả lời hơn An | Đáp án thiếu ảnh hưởng tới An và Bình có như nhau không |
| Ảnh hưởng ngôn ngữ rõ ở ColQwen, yếu ở ColPali, không rõ ở ColSmol | Dạy thêm ngôn ngữ khác có sửa được không (chỉ thử khi ba đôi mắt cũng được dạy thêm, mục 16 câu 1) |
| Không có luật nào ĐẠT | Một nhóm nhỏ, hiệu ứng nhỏ có thể có mà cách đo này chưa đủ nhạy |

---

## 14. Bản 1 sai ở đâu, bản 2 sửa gì **[số đo thật, bản 1 và 2]**

Bản 1 chấm điểm đúng, nhưng phần **phân tích** có lỗi:

| Lỗi của bản 1 | Nói cho dễ hiểu | Bản 2 |
|---|---|---|
| Bản dịch của một câu rơi vào cả hai nửa | Đề thi bị lộ một phần. Thật: 33,9% câu có "trang đúng" đổi theo đôi mắt | Xếp mọi bản dịch vào cùng nửa, chia từ đáp án |
| Coi sáu bản dịch là sáu câu độc lập | Hỏi bộ sinh sáu mà tính là sáu người lạ | Bốc thăm theo cụm |
| So nhóm thắng với nhóm thua | Nhóm thắng toàn câu An sai, nhóm thua toàn câu An đúng: khác nhau sẵn rồi | So mỗi nhóm với đúng nhóm nền của nó |
| Đặc điểm lấy từ trang do An chọn | "Đặc điểm cấm" lọt vào bước tìm luật | Tính trên mọi trang đúng |
| Ví dụ trùng cặp trang | Kể một chuyện nhiều lần | Mỗi cặp trang một lần, tối đa 2 ví dụ mỗi kho |
| Chưa đo đáp án thiếu | Có thể đổ lỗi nhầm cho Bình | Đo trang gần trùng, tính lại Hit@1 |
| Không nói đề thi thử (tập val) đã được dùng để chọn bản Bình tốt nhất | Điểm trên đề thi thử đẹp hơn thật | Ghi rõ trong notebook |

Vẫn còn **một điểm chưa sửa** ở bản 2: bảng "SMD W − SMD L" trong notebook có thể bị hiểu sai, vì ngay cả thay đổi ngẫu nhiên cũng làm hiệu số đó dương với các đặc điểm gắn với độ
khó. Đừng trích bảng đó; dùng bảng tứ phân vị (mục 12).

---

## 15. Hỏi nhanh, đáp gọn

**Có người hay AI nào đọc từng ảnh để chấm đúng sai không?** Không. Máy so trang hạng 1 với đáp án có sẵn. Chỉ 12 hình ví dụ là được xem bằng mắt.

**Vậy "bộ dữ liệu đúng – sai" là cái gì?** Có hai thứ khác nhau. *Danh sách thắng/thua* (mục 5) lập từ kết quả, chỉ để **mô tả**. *Bộ đề riêng* (mục 7) lập bằng **luật**, mới
được dùng để **chứng minh**.

**Sao không tìm tiếp cho tới khi ra luật đẹp?** Tìm đủ lâu thì kiểu gì cũng gặp luật "may mắn". Đây là lần phân tích thứ hai trên cùng dữ liệu, nên nếu có luật ĐẠT thì vẫn phải
kiểm tra lại trên dữ liệu khác.

---

## 16. Ba câu hỏi đang mở (notebook 16 đã viết xong, chưa chạy)

### Câu 1. Chỉ luyện bằng tiếng Anh thì các tiếng khác kém đi là đương nhiên?

**An cũng chỉ được dạy bằng tiếng Anh.** Cả ba model gốc ghi rõ trên trang giới thiệu: *"Our training set is fully English by design"*. Tập dạy là ColPali train set, 127.460 cặp câu
hỏi–trang. An làm được tiếng khác là nhờ "não ngôn ngữ" ban đầu (Qwen2.5-VL, Gemma, SmolLM2) đã đọc nhiều thứ tiếng trước đó.

Vì vậy, nếu chỉ dạy **Bình** thêm tiếng Pháp, Đức… thì Bình có **dữ liệu mà An chưa từng được dạy**. Điểm có tăng cũng không chứng minh được cặp kính tốt hơn, nên phép so **không
công bằng**. **Quyết định:** chỉ dạy đa ngữ khi ba model gốc cũng được dạy đa ngữ.

Hai điều cần biết thêm:

- Bình hiện **đã** có lợi thế nhỏ về dữ liệu: ngoài bộ ColPali (An đã học), Bình còn được luyện thêm 15.000 câu VDR tiếng Anh, vậy mà vẫn thua An.
- Phép so **công bằng nhất về dữ liệu** là Bình với Chi (TA), vì Chi luyện trên **đúng** bộ đó. Ở Bảng 1 (nDCG@10), Bình vẫn kém Chi 3,19 / 1,24 / 1,71 điểm, khoảng tin cậy
  đều dưới 0 **[số đo thật, bản 2]**.

Ngay ở tiếng Anh (đúng ngôn ngữ đã luyện), Bình vẫn kém An. Vậy lệch ngôn ngữ chỉ làm **nặng thêm**, không phải nguyên nhân duy nhất.

### Câu 2. Hit@1 đã đủ chưa?

Chưa. Hit@1 chỉ hỏi "trang đứng đầu có đúng không". Nó không biết máy có lấy được **đủ** mọi trang đúng không. Đây là thiếu sót lớn, vì **73%** câu hỏi có từ 2 trang đúng trở
lên. nDCG@10 xét 10 trang đầu, nhưng vẫn không đo trực tiếp "thiếu trang nào".

Notebook 16 (đã viết, chưa chạy) thêm:

- **Recall@k**: trong các trang đúng của một câu, máy đưa được bao nhiêu vào k trang đầu (k = 1, 3, 5, 10, 20, 50).
- **Lấy đủ hết**: mọi trang đúng có nằm trong 10 (hoặc k) trang đầu không.
- MRR và Recall@100, kèm **giới hạn trên**: 100 trang ứng viên được chọn từ An, nên trang đúng nằm ngoài 100 trang thì cả An lẫn Bình đều không thể lấy được. Muốn biết Bình tự tìm trên
  **toàn kho** có lấy thêm được trang nào không thì phải chạy thêm GPU.

### Câu 3. Vì sao câu đúng lại đúng, câu sai lại sai?

Mục tiêu bây giờ đổi từ "làm Bình giỏi hơn" sang "**hiểu câu nào Bình sẽ đúng/sai, và vì sao**".

Điều đã thấy: Bình **không nhìn chỗ khác** (dấu x và o phần lớn trùng nhau); điểm khớp của mọi mảnh đều bị kính **thu nhỏ lại**. Bản trước của bài này viết "thắng khi phần
có lợi bị thu nhỏ ít hơn". Câu đó **luôn đúng theo định nghĩa** (đã thắng thì phía có lợi chắc chắn còn lại nhiều hơn), nên **không giải thích được gì**. Câu hỏi đáng đo là: **loại
mảnh từ nào** bị kính thay đổi, và chính loại đó gây thắng hay gây thua.

Notebook 16 (đã viết, chưa chạy) trả lời bằng bốn cách:

- **Tách theo loại mảnh từ** (tiền tố "Query:", 10 mảnh đệm, số, hư từ, từ nội dung): mỗi loại đóng góp bao nhiêu vào thắng ở W3 và vào thua ở L3.
- **Bật/tắt từng phần của Bình**: chỉ sửa câu hỏi (q′), chỉ đeo kính (T), hoặc đeo **kính trung bình** (bỏ phần "riêng cho từng câu"). Đây là **can thiệp trực tiếp**, nên nói được
  nguyên nhân chắc hơn so sánh thống kê.
- **Hồi quy trong cùng một câu hỏi**: so 6 bản dịch của **cùng một** câu với nhau, nên nội dung câu và trang đúng được giữ nguyên, chỉ còn ngôn ngữ, độ dài và độ chắc của An thay đổi.
- **Luật hai phía**: nhóm câu Bình **ít hại hơn** mức chung, và nhóm Bình **hại nặng hơn** mức chung, kèm kiểm chứng như mục 7. Thước đo chính là nDCG@10, đối chiếu thêm Recall@10,
  Hit@1 và "lấy đủ".

---

## 17. Từ điển nhỏ

| Từ | Nghĩa |
|---|---|
| **M0** | Máy gốc (An) |
| **QMVU** | Máy mới, kính đổi theo từng câu hỏi (Bình) |
| **TA** | Máy đối chứng, một cặp kính chung (Chi) |
| **ColQwen / ColPali / ColSmol** | Ba "đôi mắt" đọc ảnh, không được học thêm |
| **Token** | Mảnh từ của câu hỏi |
| **Vector** | Dãy 128 con số, "dấu vân tay" của một mảnh từ hoặc một ô ảnh |
| **MaxSim** | Cách chấm: mỗi mảnh từ lấy ô giống nhất, rồi tính trung bình |
| **qrels** | Đáp án: câu hỏi nào, trang nào trả lời được |
| **Hit@1** | Đúng nếu trang hạng 1 có trong đáp án |
| **nDCG@10** | Thước đo xét 10 trang đầu, trang đúng càng cao điểm càng lớn |
| **Recall@k** | Tỉ lệ trang đúng lọt vào k trang đầu (chưa đo trong nb15) |
| **seed** | Một lần luyện với cách xáo trộn ngẫu nhiên riêng |
| **W3 / L3** | Câu Bình sửa được / làm hỏng ở cả ba lần luyện |
| **bbox** | Khung đánh dấu vùng chứa câu trả lời trên trang |
| **Cụm** | Một bộ câu hỏi "anh em": các bản dịch và các câu có cùng trang đáp án |
| **Khoảng tin cậy 95%** | Khoảng dao động của kết quả |

---

## 18. Bản đồ notebook 15 (bản 2)

| Mục trong notebook | Làm gì | Đọc ở phần nào của bài này |
|---|---|---|
| 4–5 | Tìm dữ liệu, gom bản dịch, chia hai nửa | 7 (bước 2), 8 |
| 6–7 | Lấy điểm của các máy, kiểm tra điểm khớp lần trước | 2, 4 |
| 8 | Bảng thắng/thua, khoảng tin cậy, theo ngôn ngữ | 5, 8, 12 |
| 8b–8c | Bảng 1/9/10 với CI theo cụm, cặp bản dịch | 8, 12 |
| 9 | Đặc điểm câu thắng/thua, khung trả lời | 9, 12 |
| 10 | Trang gần trùng | 10 |
| 11 | Tìm luật và khoá sổ | 7 (bước 3–4) |
| 12 | Kiểm chứng, in ĐẠT hoặc KHÔNG ĐẠT | 7 (bước 5–6), 13 |
| 13 | Tập val (cùng kiểu dữ liệu với lúc luyện) | 13 |
| 14 | Ví dụ có hình | 11 |
| 15 | Lưu kết quả | — |

Các file kết quả trong `qmvu_analysis/`: `lists/` (danh sách thắng/thua), `rules_frozen.json` (luật đã khoá), `subset/` (câu hỏi thuộc luật chính ở nửa kiểm chứng, **chỉ để tra cứu** vì
luật KHÔNG ĐẠT), `figs/` (hình ví dụ), `per_query.pkl` (bảng theo câu hỏi), `summary.json` và `report_auto.md` (tóm tắt).
