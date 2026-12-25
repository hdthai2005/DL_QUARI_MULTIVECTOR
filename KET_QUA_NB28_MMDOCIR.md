# Notebook 28 · QT trên MMDocIR

Ngày kiểm tra 14/12/2026. Chỉ xét tìm trang trong tài liệu chứa câu hỏi. Cả ba notebook chạy xong. **QT train trên MMDocIR chưa vượt M0 theo tiêu chí đặt trước ở cả ba backbone.** Nhóm bảng biểu có tín hiệu tích cực nhất quán về chiều thay đổi.

## 1. Kết quả chính

M0 là MaxSim gốc. QT-MMD giữ nguyên câu hỏi, học phép biến đổi trang với τ = 0,07. Mỗi seed dùng `best.pt` theo validation. Notebook lấy trung bình **điểm từng câu** của 4 seed, rồi tính trung bình 1.658 câu. Đây là kết quả trung bình của bốn lần train, không phải xếp hạng tạo bởi một tổ hợp bốn model.

| Backbone | M0 nDCG@10 | QT-MMD | Δ (điểm) | CI95 của Δ | Seed tăng | Câu tốt hơn / kém hơn / hòa |
|---|---:|---:|---:|---|---:|---:|
| ColQwen2.5 | 78,90 | 79,17 | +0,27 | [−0,16 đến +0,72] | 3/4 | 187 / 203 / 1.268 |
| ColPali v1.3 | 74,39 | 74,19 | −0,20 | [−0,66 đến +0,28] | 0/4 | 211 / 237 / 1.210 |
| ColSmol-256M | 76,07 | 76,34 | +0,27 | [−0,21 đến +0,75] | 4/4 | 276 / 279 / 1.103 |

Ngưỡng đặt trước là Δ ≥ +0,50 điểm và cận dưới CI95 > 0 trên ít nhất 2/3 backbone. Kết quả **0/3 đạt**. Cả ba khoảng đều chứa 0, nên cũng **0/3 thuộc mức HẠI** (cận trên âm). CI95 lấy mẫu lại theo cụm tài liệu 2.000 lần, không đo riêng độ bất định giữa các seed.

Ở cả ba model, số câu cải thiện ít hơn số câu giảm điểm. Với ColQwen và ColSmol, tổng số điểm tăng vẫn lớn hơn tổng số điểm mất. Vì vậy hai model có Δ trung bình dương.

## 2. Độ ổn định và chọn checkpoint

| Backbone | Δ seed 0 | Δ seed 1 | Δ seed 2 | Δ seed 3 | Bước chọn best theo thứ tự seed | Δ trung bình nếu dùng last |
|---|---:|---:|---:|---:|---|---:|
| ColQwen | −0,01 | +0,32 | +0,58 | +0,18 | 1499 / 2999 / 2499 / 2499 | +0,45 |
| ColPali | −0,37 | −0,06 | −0,11 | −0,25 | 499 / 499 / 499 / 499 | −0,20 |
| ColSmol | +0,07 | +0,23 | +0,19 | +0,57 | 999 / 999 / 999 / 2999 | +0,27 |

ColQwen seed 2 đạt +0,58 với CI95 [+0,09 đến +1,10] khi xét riêng. ColSmol seed 3 đạt +0,57 với CI95 [−0,01 đến +1,16]. Kết luận chính dùng cả bốn seed như đã định trước.

ColPali có điểm validation cao nhất trong các checkpoint đã train ngay ở lần đo đầu tiên cho cả 4 seed. Hai seed (1 và 3) chưa vượt điểm validation khởi tạo ngay cả tại best. Từ sau bước 499, không lần đo nào tốt hơn bước này. Trên test, cả best và last đều cho Δ trung bình −0,20 sau làm tròn. Nếu chạy thêm, nên đo validation dày hơn trong 500 bước đầu để biết có bỏ lỡ đỉnh sớm hay không.

## 3. Recall tìm trang

Mỗi ô ghi M0 → QT-MMD, thang 0–100. Macro lấy trung bình đều 10 lĩnh vực. Micro lấy trung bình mọi câu. Recall@1 cho điểm một phần nếu câu có nhiều trang đúng, còn Hit@1 chỉ xét trang đầu có đúng hay không.

| Backbone | Recall@1 macro | Recall@3 macro | Recall@5 macro | Recall@1 micro | Recall@3 micro | Recall@5 micro |
|---|---:|---:|---:|---:|---:|---:|
| ColQwen | 60,9 → 62,0 | 80,3 → 80,8 | 86,0 → 85,4 | 59,8 → 60,2 | 80,0 → 80,3 | 85,9 → 85,3 |
| ColPali | 56,2 → 55,4 | 76,0 → 76,5 | 82,5 → 82,6 | 54,3 → 53,9 | 75,8 → 75,9 | 81,8 → 81,9 |
| ColSmol | 56,9 → 57,7 | 76,9 → 76,3 | 83,3 → 83,4 | 56,3 → 56,6 | 76,9 → 76,7 | 83,4 → 83,7 |

CI95 của cả 9 chênh lệch Recall micro đều chứa 0. ΔHit@1 micro lần lượt là +0,56 / −0,50 / +0,29 điểm. Các bảng Recall làm tròn một chữ số nên phép trừ có thể lệch so với Δ tính trước khi làm tròn.

## 4. QT mới so với các kính cũ cùng chấm trên MMDocIR

| Backbone | QT-MMD − QT cũ (1 seed) | CI95 | QT-MMD − QMVU cũ (TB 3 seed) | CI95 |
|---|---:|---|---:|---|
| ColQwen | +0,42 | [−0,04 đến +0,92] | +0,78 | [+0,27 đến +1,36] |
| ColPali | +0,14 | [−0,23 đến +0,55] | +0,41 | [−0,13 đến +0,91] |
| ColSmol | +0,61 | [+0,14 đến +1,14] | +0,64 | [−0,18 đến +1,37] |

Điểm nDCG@10 trung bình tăng ở cả ba backbone so với QT cũ. Chỉ ColSmol có CI95 hoàn toàn dương trong phép so này. Các lần train khác nhau về số seed và quy trình chọn checkpoint, nên chưa thể quy toàn bộ mức tăng cho dữ liệu.

## 5. QT giúp ở đâu?

ΔnDCG@10 so với M0. Các nhóm dưới đây dùng để tìm hướng kiểm tra tiếp. Có nhiều phép so và chưa hiệu chỉnh cho việc thử nhiều nhóm.

| Bằng chứng | Câu | ColQwen | ColPali | ColSmol |
|---|---:|---:|---:|---:|
| Bảng | 451 | +0,73 | +0,34 | +1,39 |
| Biểu đồ / hình | 492 | −0,25 | −0,83 | −0,12 |
| Chữ | 544 | +0,26 | −0,68 | −0,51 |
| Thông tin tài liệu | 153 | +0,46 | +2,02 | +0,62 |
| Không ghi | 18 | +1,34 | −0,44 | +3,27 |

**Bảng** có 451 câu từ 167 tài liệu. Số câu thắng/thua là 68/41, 65/44 và 89/58. CI95 lần lượt là [−0,26 đến +1,89], [−0,42 đến +1,08] và [+0,57 đến +2,23]. Chỉ ColSmol có cận dưới dương. Với **biểu đồ / hình**, cả ba đều giảm và chỉ ColPali có CI95 hoàn toàn âm [−1,46 đến −0,20]. Nên phân tích riêng hai nhóm này.

| Lĩnh vực | Câu | Tài liệu | ColQwen | ColPali | ColSmol |
|---|---:|---:|---:|---:|---:|
| Bài báo học thuật | 389 | 75 | −0,82 | −0,13 | +0,05 |
| Hành chính / công nghiệp | 56 | 10 | +3,40 | −1,12 | +1,89 |
| Tờ giới thiệu | 76 | 15 | −0,44 | −2,01 | −0,60 |
| Báo cáo tài chính | 344 | 51 | +1,28 | +0,05 | +0,30 |
| Chính phủ | 111 | 44 | −0,22 | −1,65 | +0,18 |
| Sách hướng dẫn | 115 | 22 | +0,22 | −0,66 | −0,38 |
| Luật | 132 | 44 | +1,72 | +3,13 | +0,24 |
| Tin tức | 137 | 1 | +0,23 | −0,85 | −0,05 |
| Báo cáo nghiên cứu / giới thiệu | 194 | 34 | −0,15 | −0,25 | +0,25 |
| Hướng dẫn / hội thảo | 104 | 17 | −0,62 | −0,62 | +2,01 |

Luật và báo cáo tài chính đều tăng trên cả ba backbone. Trong hai lĩnh vực này, CI95 dương ở ColPali với luật và ColQwen với báo cáo tài chính. Tin tức chỉ có một tài liệu nên không ước lượng CI theo tài liệu được.

## 6. Kiểm tra lần chạy

- Đã đọc [ColQwen](result-notebook-28-mmdocir-colqwen-train.ipynb), [ColPali](result-notebook-28-mmdocir-colpali-train.ipynb) và [ColSmol](result-notebook-28-mmdocir-colsmol-train.ipynb), đặc biệt các mục 7, 8 và 10. Mã train và chấm khớp notebook nguồn. ColQwen chỉ khác phần thông báo khi thiếu model.
- Cùng fingerprint dữ liệu `190c3b8c…8df21a97`. Sau khi chặn 46 tài liệu, đầu vào có 29.929 câu. Manifest dùng 36.000 trang, 28.407 câu train và 1.522 câu validation. Mỗi lần đo validation dùng 1.024 câu theo cấu hình.
- 21 ô code chạy đủ theo thứ tự ở mỗi notebook. Cả 12 seed chạy 5.000 bước, mã thoát 0. Các giá trị loss được in và điểm validation tổng đều hữu hạn. `val_ct = NaN` vì nhánh dữ liệu này có 0 câu. Điểm dùng chọn checkpoint là `val_ndcg10`.
- Kiểm tra 10 mốc validation của mỗi seed, tất cả best đều đúng mốc có điểm cao nhất đã ghi. M0 khớp notebook 26 ở cả ba backbone, độ lệch lớn nhất 0.
- Đã đối chiếu trung bình seed, số câu thắng/thua/hòa và trung bình có trọng số theo nhóm với kết quả tổng trong sai số làm tròn. Chưa có file điểm từng câu `mmdocir_per_query_mmd.pkl` và `questions.pkl` của ba lần chạy trong thư mục này. Các CI là số đã in trong notebook, chưa tính lại độc lập từ từng câu.
