# MMDocIR NB28 · Trang sai thường xuyên được MaxSim xếp cao

**405/1,658 câu (24.43%)**, 72 tài liệu và 10 lĩnh vực. Có 523 cặp câu hỏi – trang sai, tương ứng 155 trang phân biệt theo tài liệu. Một câu có thể gặp nhiều trang sai lặp. Mỗi câu chỉ tính một lần trong bảng điểm.

**Cách nhận diện**

1. Với mỗi backbone và từng câu, lấy các trang nằm trong top 3 MaxSim (M0) nhưng không thuộc tập trang đúng của câu đó. Chỉ dùng xếp hạng của các trang trong tài liệu chứa câu hỏi.
2. Một trang được đánh dấu nếu nó cũng nằm trong top 3 và không có nhãn đúng cho ít nhất hai câu khác trong cùng tài liệu trên backbone đó. Loại câu hiện tại và gộp các câu có chữ giống nhau sau khi chuyển về chữ thường, chuẩn hóa khoảng trắng. Hai câu khác có thể khác nhau giữa các backbone.
3. Chọn câu nếu có **cùng một trang** được đánh dấu bởi ít nhất 2/3 backbone. Không dùng điểm QT để xác định luật. Đây là phân tích sau khi xem kết quả, cần nhãn và các câu khác trong tài liệu.
4. Xác định luật từ toàn bộ 1,658 câu. Cột V2 chỉ lấy giao với danh sách 1,538 câu đã chọn trước đây theo chênh lệch điểm. Không lọc thêm và không tính lại tần suất trên V2.

Dùng checkpoint best theo validation của từng seed, sau đó chọn seed theo nDCG@10 micro toàn tập như bản bàn giao. ColQwen2.5 seed 2, ColPali seed 1, ColSmol seed 3. Đã đối chiếu 9,948 lượt xếp hạng M0 và QT với điểm từng câu từ so-lieu-nb28. CSV đi kèm có 405 dòng, mã qidx từ 0 và số trang hiển thị từ 1. Cột supporting_models ghi từng trang và các backbone xác nhận.

## 1. Điểm trên các câu thỏa luật

Micro là trung bình theo câu. Macro là trung bình đều các điểm trung bình theo lĩnh vực. Thang 0–100. Δ = QT − M0 trước làm tròn. Thắng/hòa/thua xét Δ từng câu với ngưỡng ±10⁻⁷ điểm. Hòa có thể là cả hai cùng sai hoặc cùng đúng. CI 95% của Δ micro bootstrap theo tài liệu 2,000 lần, seed 0, giữ cố định luật và seed. Khoảng chỉ mang tính mô tả.

### nDCG@10

| Tập | Backbone | M0 micro | QT micro | Δ | Thắng/hòa/thua | CI 95% | M0 macro | QT macro | Δ macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full · 405 | ColQwen2.5 | 76.45 | 77.12 | +0.67 | 44/331/30 | [-0.15, +1.51] | 81.23 | 82.01 | +0.77 |
| Full · 405 | ColPali | 70.29 | 70.45 | +0.16 | 33/343/29 | [-0.68, +1.36] | 76.71 | 77.24 | +0.53 |
| Full · 405 | ColSmol | 74.33 | 74.87 | +0.54 | 60/294/51 | [-0.52, +1.92] | 78.77 | 79.00 | +0.22 |
| V2 · 376 | ColQwen2.5 | 76.65 | 78.04 | +1.39 | 44/313/19 | [+0.67, +2.20] | 81.22 | 82.55 | +1.34 |
| V2 · 376 | ColPali | 70.95 | 72.01 | +1.06 | 32/327/17 | [+0.41, +1.96] | 76.80 | 78.50 | +1.70 |
| V2 · 376 | ColSmol | 73.98 | 75.85 | +1.88 | 60/280/36 | [+0.97, +2.88] | 78.11 | 79.87 | +1.76 |

### Recall@1

| Tập | Backbone | M0 micro | QT micro | Δ | Thắng/hòa/thua | CI 95% | M0 macro | QT macro | Δ macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full · 405 | ColQwen2.5 | 58.91 | 59.28 | +0.37 | 8/391/6 | [-0.98, +1.81] | 61.14 | 61.77 | +0.63 |
| Full · 405 | ColPali | 49.38 | 49.34 | -0.04 | 8/390/7 | [-1.73, +2.47] | 56.43 | 55.13 | -1.30 |
| Full · 405 | ColSmol | 55.39 | 55.82 | +0.43 | 13/379/13 | [-1.39, +2.98] | 58.26 | 59.27 | +1.01 |
| V2 · 376 | ColQwen2.5 | 59.20 | 60.93 | +1.73 | 8/367/1 | [+0.71, +3.06] | 61.07 | 62.34 | +1.26 |
| V2 · 376 | ColPali | 49.73 | 51.55 | +1.82 | 8/368/0 | [+0.62, +3.53] | 56.15 | 57.36 | +1.21 |
| V2 · 376 | ColSmol | 55.14 | 57.60 | +2.46 | 13/358/5 | [+0.87, +4.56] | 57.45 | 60.31 | +2.87 |

### Recall@3

| Tập | Backbone | M0 micro | QT micro | Δ | Thắng/hòa/thua | CI 95% | M0 macro | QT macro | Δ macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full · 405 | ColQwen2.5 | 76.72 | 77.71 | +0.99 | 10/389/6 | [-0.92, +2.52] | 80.64 | 81.71 | +1.08 |
| Full · 405 | ColPali | 72.84 | 72.96 | +0.12 | 7/391/7 | [-1.31, +2.05] | 74.65 | 77.16 | +2.50 |
| Full · 405 | ColSmol | 74.81 | 74.65 | -0.16 | 13/379/13 | [-2.57, +3.15] | 77.53 | 76.67 | -0.86 |
| V2 · 376 | ColQwen2.5 | 76.79 | 78.25 | +1.46 | 10/362/4 | [-0.18, +3.00] | 80.88 | 82.61 | +1.73 |
| V2 · 376 | ColPali | 73.27 | 74.20 | +0.93 | 7/365/4 | [-0.44, +2.66] | 74.96 | 77.77 | +2.81 |
| V2 · 376 | ColSmol | 73.93 | 75.62 | +1.68 | 13/358/5 | [-0.09, +4.26] | 76.73 | 78.02 | +1.30 |

### Recall@5

| Tập | Backbone | M0 micro | QT micro | Δ | Thắng/hòa/thua | CI 95% | M0 macro | QT macro | Δ macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full · 405 | ColQwen2.5 | 83.84 | 83.45 | -0.39 | 5/395/5 | [-1.60, +0.51] | 87.78 | 88.23 | +0.44 |
| Full · 405 | ColPali | 78.88 | 80.30 | +1.42 | 9/395/1 | [+0.46, +2.95] | 81.35 | 84.11 | +2.76 |
| Full · 405 | ColSmol | 83.16 | 82.42 | -0.74 | 9/383/13 | [-2.53, +1.91] | 85.89 | 85.73 | -0.15 |
| V2 · 376 | ColQwen2.5 | 84.06 | 84.17 | +0.11 | 5/368/3 | [-1.21, +0.95] | 88.44 | 89.05 | +0.62 |
| V2 · 376 | ColPali | 79.64 | 81.44 | +1.80 | 9/367/0 | [+0.80, +3.20] | 82.12 | 85.06 | +2.94 |
| V2 · 376 | ColSmol | 82.26 | 82.53 | +0.27 | 9/359/8 | [-1.39, +2.66] | 85.30 | 86.77 | +1.46 |

### Hit@1

| Tập | Backbone | M0 micro | QT micro | Δ | Thắng/hòa/thua | CI 95% | M0 macro | QT macro | Δ macro |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full · 405 | ColQwen2.5 | 63.21 | 63.70 | +0.49 | 8/391/6 | [-0.94, +2.08] | 69.49 | 70.58 | +1.08 |
| Full · 405 | ColPali | 52.59 | 52.84 | +0.25 | 8/390/7 | [-1.62, +3.00] | 63.82 | 62.70 | -1.12 |
| Full · 405 | ColSmol | 59.51 | 59.51 | +0.00 | 13/379/13 | [-1.90, +2.46] | 66.85 | 67.22 | +0.37 |
| V2 · 376 | ColQwen2.5 | 63.56 | 65.43 | +1.86 | 8/367/1 | [+0.70, +3.38] | 68.72 | 70.54 | +1.82 |
| V2 · 376 | ColPali | 52.93 | 55.05 | +2.13 | 8/368/0 | [+0.75, +4.17] | 62.88 | 64.29 | +1.41 |
| V2 · 376 | ColSmol | 59.31 | 61.44 | +2.13 | 13/358/5 | [+0.51, +4.19] | 65.77 | 68.10 | +2.34 |

V2 giữ 376/1,538 câu thỏa luật (24.45%). 29 câu thuộc nhóm đã bị loại khi tạo V2 cũ. Kết quả V2 chịu tác động của việc chọn câu có lợi cho QT.

## 2. QT có đẩy trang sai lặp xuống không?

Theo dõi toàn bộ 523 cặp câu – trang đã cố định cho cả ba backbone, gồm cả những cặp chỉ được hai backbone còn lại xác nhận. Mỗi hàng đếm theo cặp. Cột cuối đo số cặp mà trang sai rơi xuống dưới nhiều trang đúng hơn, không đổi hoặc vượt thêm trang đúng.

| Backbone | Tụt hạng | Giữ hạng | Lên hạng | Rời top 3 | Mới vào top 3 | So với trang đúng, tốt/hòa/xấu |
| --- | --- | --- | --- | --- | --- | --- |
| ColQwen2.5 | 73 | 398 | 52 | 23 | 10 | 19/496/8 |
| ColPali | 66 | 395 | 62 | 25 | 8 | 12/507/4 |
| ColSmol | 117 | 326 | 80 | 54 | 16 | 27/478/18 |

**So sánh với trang sai khác ở cùng hạng ban đầu.** Trên toàn bộ 1,658 câu, xét từng backbone riêng, so tỷ lệ trang sai bị QT đẩy xuống thấp hơn hạng M0. Lặp nghĩa là cũng sai trong top 3 ở ít nhất hai câu khác trên chính backbone đó. Bảng này dùng mọi trang sai của từng backbone, không áp điều kiện đồng thuận.

| Backbone | Hạng M0 | Trang sai lặp bị đẩy xuống | Trang sai còn lại bị đẩy xuống |
| --- | --- | --- | --- |
| ColQwen2.5 | 1 | 43/166 (25.9%) | 86/388 (22.2%) |
| ColQwen2.5 | 2 | 72/333 (21.6%) | 168/1002 (16.8%) |
| ColQwen2.5 | 3 | 70/348 (20.1%) | 263/1170 (22.5%) |
| ColPali | 1 | 40/197 (20.3%) | 97/459 (21.1%) |
| ColPali | 2 | 56/331 (16.9%) | 196/1010 (19.4%) |
| ColPali | 3 | 72/327 (22.0%) | 291/1163 (25.0%) |
| ColSmol | 1 | 48/159 (30.2%) | 139/463 (30.0%) |
| ColSmol | 2 | 99/342 (28.9%) | 277/1012 (27.4%) |
| ColSmol | 3 | 100/328 (30.5%) | 396/1174 (33.7%) |

Các trang đã ở top 3 có nhiều khả năng tụt hơn tăng hạng. So với các trang sai cùng hạng, nhóm lặp bị đẩy xuống thường xuyên hơn ở 4/9 tổ hợp backbone × hạng. Chưa thấy QT ưu tiên loại trang sai lặp một cách nhất quán. Đây là dấu hiệu ở mức trang, chưa xác định được patch gây nhiễu hay nguyên nhân thay đổi điểm.

## 3. Giao với nhóm bảng và độ nhạy

Các ô bên dưới có dạng M0 → QT (Δ) và số thắng/hòa/thua về nDCG@10 micro. Nhóm bảng ở đây gồm tất cả câu có ev_table, trước khi phân bổ giao cho bất kỳ nhóm nào.

| Nhóm Full | Câu | Tài liệu | ColQwen2.5 | ColPali | ColSmol |
| --- | --- | --- | --- | --- | --- |
| Trang sai lặp | 405 | 72 | 76.45→77.12 (+0.67) 44/331/30 | 70.29→70.45 (+0.16) 33/343/29 | 74.33→74.87 (+0.54) 60/294/51 |
| Ngoài luật | 1253 | 300 | 79.70→80.25 (+0.55) 103/1039/111 | 75.71→75.58 (-0.13) 121/1016/116 | 76.64→77.21 (+0.57) 164/944/145 |
| Lặp và có bảng | 137 | 45 | 77.93→78.42 (+0.49) 15/113/9 | 74.24→75.57 (+1.33) 14/120/3 | 77.56→79.51 (+1.96) 22/103/12 |
| Lặp và không bảng | 268 | 64 | 75.70→76.46 (+0.76) 29/218/21 | 68.27→67.84 (-0.43) 19/223/26 | 72.67→72.49 (-0.18) 38/191/39 |
| Bảng ngoài luật lặp | 314 | 143 | 74.28→75.95 (+1.66) 35/263/16 | 70.96→71.25 (+0.30) 35/256/23 | 73.17→74.59 (+1.42) 50/234/30 |
| Khác, ngoài cả hai | 939 | 294 | 81.51→81.68 (+0.18) 68/776/95 | 77.30→77.03 (-0.27) 86/760/93 | 77.80→78.09 (+0.29) 114/710/115 |
| Lặp, bỏ riêng news_combined.pdf để kiểm tra | 308 | 71 | 79.03→79.72 (+0.69) 35/247/26 | 74.52→75.15 (+0.62) 32/253/23 | 77.19→77.93 (+0.74) 49/220/39 |

Một tài liệu news_combined.pdf đóng góp 97/405 câu. Nếu ưu tiên luật lặp khi thay nhóm What cũ, phần bảng còn 314 câu, nhóm lặp 405, Khác 939. Nếu ưu tiên bảng, nhóm lặp còn 268 câu. Hai Δ âm trên 268 câu cho thấy ảnh hưởng của phần giao. Chưa thay đổi cách chia trong báo cáo.

**Thay đổi ngưỡng**, giữ điều kiện đồng thuận cùng trang trên ít nhất hai backbone. Đơn vị là Δ nDCG@10 micro trên Full.

| Top k M0 | Số câu khác tối thiểu | Câu | Tỷ lệ | ColQwen2.5 | ColPali | ColSmol |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 49 | 2.96% | +2.27 | +2.06 | +7.01 |
| 1 | 2 | 11 | 0.66% | +0.09 | +5.39 | +4.32 |
| 1 | 3 | 3 | 0.18% | +0.00 | +0.00 | +5.27 |
| 2 | 1 | 423 | 25.51% | +0.70 | -0.08 | +1.31 |
| 2 | 2 | 167 | 10.07% | +0.68 | +0.25 | +1.88 |
| 2 | 3 | 73 | 4.40% | +0.18 | +0.43 | +1.86 |
| 3 | 1 | 832 | 50.18% | +0.72 | -0.18 | +0.08 |
| 3 | 2 | 405 | 24.43% | +0.67 | +0.16 | +0.54 |
| 3 | 3 | 220 | 13.27% | +1.09 | -0.32 | +0.29 |
| 5 | 1 | 1266 | 76.36% | +0.42 | -0.09 | +0.44 |
| 5 | 2 | 810 | 48.85% | +0.59 | -0.10 | +0.61 |
| 5 | 3 | 507 | 30.58% | +0.64 | +0.01 | +0.42 |
| 10 | 1 | 1533 | 92.46% | +0.35 | -0.16 | +0.49 |
| 10 | 2 | 1280 | 77.20% | +0.49 | -0.23 | +0.93 |
| 10 | 3 | 999 | 60.25% | +0.64 | -0.01 | +0.70 |

**Kiểm tra từng backbone**. Khi dùng riêng M0 của một backbone, nhóm thỏa luật thay đổi theo backbone. Ở phép kiểm tra thứ hai, chọn câu hoàn toàn theo hai backbone còn lại để giảm ảnh hưởng của việc chọn lỗi M0 trên chính model được chấm.

| Backbone được chấm | Cách chọn | Câu | M0 → QT (Δ) và thắng/hòa/thua |
| --- | --- | --- | --- |
| ColQwen2.5 | M0 cùng backbone | 565 | 74.63→75.68 (+1.05) 64/452/49 |
| ColQwen2.5 | Đồng thuận hai backbone còn lại | 260 | 75.60→76.32 (+0.72) 32/211/17 |
| ColPali | M0 cùng backbone | 537 | 66.88→66.69 (-0.19) 45/457/35 |
| ColPali | Đồng thuận hai backbone còn lại | 252 | 71.54→72.00 (+0.46) 19/217/16 |
| ColSmol | M0 cùng backbone | 541 | 72.55→73.03 (+0.49) 82/389/70 |
| ColSmol | Đồng thuận hai backbone còn lại | 243 | 76.32→76.94 (+0.63) 29/184/30 |

## 4. Ví dụ thật, qidx 424

Câu hỏi yêu cầu ngày ở đầu trang 1. Trang 3 là trang sai, cũng lọt top 3 M0 ở các câu 425, 426 và 427 trên ColQwen2.5, ở 425 và 426 trên ColSmol. Trên ColQwen2.5, trang sai từ hạng 1 xuống 4 và trang đúng từ 4 lên 2. Trên ColSmol, trang sai từ 1 xuống 3 và trang đúng từ 14 lên 1. Trên ColPali, trang sai giữ hạng 10, còn trang đúng từ 5 lên 1. Ví dụ này cho thấy điểm truy vấn có thể tăng ngay cả khi trang sai đang theo dõi giữ nguyên hạng.

**Khuyến nghị**. Giữ luật này như một phân tích bổ sung cho H2. Cả ba Δ nDCG dương ở mức nhóm, nhưng các CI Full đều chứa 0, Recall không tăng đồng đều và tác động phụ thuộc vào nhóm có bảng. Chưa có cơ sở để khẳng định QT khử nhiễu patch hoặc thay hẳn nhóm What.
