# Có nhóm câu hỏi nào mà "kính riêng cho từng câu" giúp tìm trang tốt hơn không?

*Đánh giá kết quả notebook 22 (chạy ngày 07/12/2026). Đây là phân tích khám phá. Mọi con số là số đo thật.*

---

## 1. Bối cảnh trong 1 phút

**Bài toán.** Người dùng gõ một câu hỏi, hệ thống phải tìm đúng *trang tài liệu* (ảnh chụp trang PDF: báo cáo tài chính, tài
liệu dược, sách vật lý…) có chứa câu trả lời.

**Cách làm chuẩn (gọi là M0).** Các model ColQwen2.5, ColPali, ColSmol chấm điểm theo kiểu "MaxSim":
- mỗi từ trong câu hỏi đi tìm mảnh trang giống nó nhất;
- cộng điểm của mọi từ lại;
- trang nào điểm cao nhất thì xếp đầu.

**Ý tưởng của nhóm (dựa trên bài báo QuARI).** Trước khi chấm điểm, một mạng nhỏ đọc câu hỏi rồi đeo cho hệ thống một **"cặp
kính" riêng cho câu hỏi đó**: một phép biến đổi làm nổi những chi tiết trên trang mà câu hỏi cần.
- Ví dụ đời thường: hỏi về "doanh thu quý 3" thì kính nên làm nổi các con số trong bảng, thay vì tiêu đề hay hình minh hoạ.
- Biến thể được xét ở đây gọi là **QT** ("chỉ kính"): chỉ đổi cách nhìn trang, giữ nguyên câu hỏi.

**Kết quả tổng thể đã biết trước.** Trên toàn bộ bộ test (14.514 câu hỏi), QT **không tốt hơn** M0 ở model nào; ở 2/3 model còn
kém hơn một chút.

| | ColQwen2.5 | ColPali v1.3 | ColSmol-256M |
|---|---|---|---|
| Thay đổi điểm xếp hạng (nDCG@10, thang 0–100) | −0,04 | −0,23 | −0,18 |
| Số câu QT xếp tốt hơn / tệ hơn M0 | 2.882 / 2.960 | 2.493 / 2.869 | 2.511 / 2.892 |

## 2. Câu hỏi của notebook 22

> Dù tổng thể không hơn, liệu có **một nhóm câu hỏi** mà ở **cả 3 model**, số câu QT làm tốt hơn **nhiều hơn** số câu làm tệ
> hơn không? Nếu có, nhóm đó trông như thế nào, và có tách ra thành một bộ test riêng được không?

## 3. Cách tìm, nói đơn giản

1. **Mô tả câu hỏi bằng các đặc điểm khách quan**, giống nhau với mọi model. Ví dụ:
   - ngôn ngữ, lĩnh vực tài liệu;
   - loại câu hỏi (trích xuất, so sánh, liệt kê…);
   - trang đúng là biểu đồ, bảng hay chữ;
   - trang có nhiều chữ số không, có mấy trang đúng…
2. **Tạo "luật"** từ 1–2 đặc điểm, ví dụ "tài liệu năng lượng *và* trang đúng không phải toàn chữ". Mỗi luật phải có ít nhất 100
   câu, và ở cả 3 model số câu QT thắng phải nhiều hơn số câu thua. Đã thử **12.505 luật** cho mỗi thước đo.
3. **Ghép các luật đạt lại thành một tập lớn**, mỗi lần thêm một luật, và chỉ thêm nếu tập ghép vẫn đạt yêu cầu. Có 3 mức yêu cầu:
   - **Mức A:** số thắng > số thua;
   - **Mức B:** số thắng ≥ 1,5 lần số thua;
   - **Mức C:** số thắng > số thua, và mức tăng điểm "chắc chắn dương" về thống kê.

   Mức nào cũng phải đúng ở **cả 3 model**.
4. **Phép thử "tung đồng xu"** để kiểm tra đây có phải may rủi không:
   - Giả sử QT và M0 thực ra ngang nhau. Khi đó việc một câu thắng hay thua chỉ là ngẫu nhiên.
   - Mô phỏng điều đó bằng cách tung đồng xu cho từng nhóm câu hỏi để đổi thắng thành thua và ngược lại, rồi **chạy lại y hệt
     quy trình tìm kiếm**. Làm 20 lần.
   - Nếu dữ liệu "tung đồng xu" cũng tìm ra tập lớn như vậy thì tập tìm được với dữ liệu thật **không có gì đặc biệt**.

**Thuật ngữ:**
- *Thắng / thua / hoà:* QT xếp trang đúng cao hơn / thấp hơn / bằng M0 ở câu đó.
- **Số câu của một tập con gồm cả câu hoà** thoả luật. Câu hoà thường chiếm đa số.
- *Nhóm câu hỏi (cụm):* 6 bản dịch của cùng một câu được tính chung, vì chúng không độc lập với nhau.

## 4. Kết quả

### 4.1 Tổng quan các tập tìm được

| Tập (chọn theo thước đo, mức) | Số câu (gồm hoà) | Có hơn "tung đồng xu" không? |
|---|---|---|
| Hit@1, mức A | 13.999 (96% bộ test) | **Không.** 19/20 lần tung đồng xu ra tập lớn bằng hoặc hơn |
| Hit@1, mức B | 8.730 | **Không** (17/20) |
| Hit@1, mức C | không tìm được | — |
| nDCG@10, mức A | 11.565 | **Không** (20/20) |
| **nDCG@10, mức B** | **1.990 (13,7%)** | Hơn 19/20 lần (p ≈ 0,095), **chưa đạt** ngưỡng thông thường 0,05 |
| **nDCG@10, mức C** | **8.661 (59,7%)** | Hơn 19/20 lần (p ≈ 0,095), **chưa đạt** ngưỡng 0,05 |

*Hit@1 = trang xếp đầu có đúng không. nDCG@10 = điểm chất lượng của 10 trang xếp đầu.*

### 4.2 Hai tập "đáng xem nhất"

Mỗi ô ghi ColQwen2.5 · ColPali · ColSmol.

| | nDCG mức B (1.990 câu) | nDCG mức C (8.661 câu) | Toàn bộ bộ test |
|---|---|---|---|
| Thắng / thua (nDCG) | 269/179 · 248/162 · 280/186 | 1.799/1.641 · 1.597/1.537 · 1.662/1.588 | 2.882/2.960 · 2.493/2.869 · 2.511/2.892 |
| Tỉ lệ thắng : thua | **1,5 · 1,5 · 1,5** | 1,10 · 1,04 · 1,05 | 0,97 · 0,87 · 0,87 |
| Thay đổi điểm nDCG@10 | +0,40 · +0,34 · +1,16 | +0,17 · +0,17 · +0,29 | −0,04 · −0,23 · −0,18 |
| Chắc chắn dương về thống kê? | có · chưa · có | sát 0 · có · có | — |

- **nDCG mức B là tập "đẹp" nhất:** ở cả 3 model, số câu thắng gấp khoảng 1,5 lần số câu thua.
  - Tập này chủ yếu gồm câu hỏi **chỉ có 1 hoặc rất ít trang đúng** (trung bình 2,2 trang, so với 5,1 của toàn bộ) và trang đúng
    **không phải toàn chữ** (biểu đồ, infographic, nội dung hỗn hợp).
  - Nhưng nếu tính theo "trang đầu có đúng không" (Hit@1) thì ColQwen lại thua nhiều hơn thắng (34 / 38).
- **nDCG mức C lớn hơn nhiều, nhưng chỉ thắng nhỉnh hơn thua** (4–10%).
  - Lý do là tập này được chọn để gom các câu QT làm tốt. Phần còn lại của bộ test (5.853 câu) vì thế kém rõ, khoảng −0,35 /
    −0,82 / −0,88 điểm (tính tay từ số đã làm tròn).
  - Nói cách khác, tập này giống "nửa may mắn" của một kết quả tổng thể gần bằng 0.

### 4.3 Nội dung trực quan (biểu đồ, ảnh, infographic)

Phân tích trước đó cho phương pháp cũ (QMVU) gợi ý nó hay thắng ở câu hỏi về **nội dung trực quan**. Với QT thì **không lặp
lại**. Tính trên mọi câu có trang đúng là biểu đồ / ảnh / infographic / hỗn hợp (4.926 câu):

| | ColQwen2.5 | ColPali v1.3 | ColSmol-256M |
|---|---|---|---|
| Thay đổi nDCG@10 | −0,11 | −0,09 | +0,21 |
| Thắng / thua (nDCG) | 1.100 / 1.210 | 1.067 / 1.093 | 1.022 / 1.052 |

Chỉ model nhỏ nhất (ColSmol) có dấu hiệu tốt hơn, và chỉ ở thước đo Hit@1.

### 4.4 Một gợi ý mới (chưa kiểm chứng)

Luật đầu tiên được chọn ở tập nDCG mức C là:
- **Luật:** "trang đúng có nhiều chữ số" *và* "câu hỏi yêu cầu trích xuất thông tin".
- **Cỡ:** 1.920 câu.
- **Kết quả:** +0,46 · +0,39 · +0,50 điểm, cả 3 model đều dương.

Từ đó có **giả thuyết tạm "H_SỐ"**: *kính riêng cho từng câu có ích khi câu hỏi cần trích một con số và trang đúng dày đặc số
hoặc bảng.* Đây mới là gợi ý từ dữ liệu đã nhìn trước, **chưa được kiểm chứng**.

## 5. Kết luận

1. **Có thể tách ra một tập con "đẹp".** Tập nDCG mức B gồm 1.990 câu, ở cả 3 model số câu QT tốt hơn gấp 1,5 lần số câu QT tệ
   hơn. Tập đã được xuất thành bộ test (danh sách câu hỏi + đáp án trang đúng).
2. **Nhưng chưa thể nói đây là phát hiện thật.** Phép thử "tung đồng xu" cho p ≈ 0,095. Cứ khoảng 1 trong 10 lần, dữ liệu thuần
   ngẫu nhiên cũng có thể cho kết quả cỡ này.
3. **Các tập chọn theo Hit@1 và các tập mức A không có giá trị:** dữ liệu ngẫu nhiên cũng tạo được tập như vậy hoặc lớn hơn.
4. **Trên toàn bộ bộ test, QT vẫn không tốt hơn M0.** Mọi tập con phải được trình bày cạnh con số tổng thể này.

## 6. Giới hạn cần biết

- **Chọn sau khi đã xem kết quả.** Tập con được tạo ra bằng cách nhìn chính kết quả của QT, nên con số trên tập con luôn đẹp hơn
  thực tế. Giống như chọn ra "những trận đội nhà thắng" rồi nói đội nhà mạnh.
- **Không dùng được làm quy tắc lúc chạy thật.** Nhiều đặc điểm trong luật (số trang đúng, trang đúng có nhiều số không…) chỉ biết
  khi đã có đáp án. Tập con là cách *mô tả bộ test*, không phải cách quyết định khi nào nên bật QT.
- **QT chỉ được train 1 lần** (1 seed). Chưa biết kết quả có ổn định qua các lần train không.
- **Phép thử "tung đồng xu" mới làm 20 lần**, nên p nhỏ nhất có thể đạt là khoảng 0,05; cần làm nhiều lần hơn.
- **Chưa chia đôi dữ liệu** (tìm luật trên một nửa, kiểm tra trên nửa kia). Trong một phân tích trước của dự án, luật tốt nhất ở
  nửa tìm kiếm (+1,68 điểm) đã thành âm (−0,73) ở nửa kiểm tra.

## 7. Bước tiếp theo đề xuất (chưa làm)

1. **Kiểm chứng H_SỐ** bằng cách chia đôi theo nhóm câu hỏi: tìm luật trên một nửa, đo trên nửa còn lại.
2. **Tăng phép thử "tung đồng xu"** lên khoảng 200 lần để biết p có dưới 0,05 không.
3. Nếu H_SỐ đứng vững, đối chiếu nó với lý do vì sao "kính riêng" về lý thuyết nên tốt hơn MaxSim.
