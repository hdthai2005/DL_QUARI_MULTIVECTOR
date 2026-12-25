# Vì sao QMVU giảm điểm trên ViDoRe v3?

**Kết luận.** Nhiệt độ lúc train giải thích phần lớn chênh lệch quan sát được giữa hai cấu hình của dự án theo phép so ở seed 0. Với cùng τ = 0,07, lợi ích khi bỏ cập nhật query khá nhỏ. Ở τ = 0,02, bỏ cập nhật query rồi train lại còn làm kết quả giảm sâu hơn. Không đủ cơ sở kết luận cập nhật query luôn gây hại.

Các bảng đo Δ nDCG@10 so với MaxSim (M0) trên cùng top 100, thang 0–100. ColQwen2.5 dùng checkpoint cuối. ColPali và ColSmol dùng checkpoint tốt nhất theo validation. Mọi so sánh ở đây dành cho QMVU và QT của dự án. QuARI gốc không được chạy trực tiếp. Không có dữ liệu MMDocIR trong phân tích.

## 1. Đối chiếu bốn cấu hình đã chạy

NB18, ô kết quả 22, Bảng 1. Dùng seed 0 cho cả bốn cấu hình, trên đủ 14.514 truy vấn, trung bình đều 8 corpus. QMVU τ = 0,02 là lần train cũ được ghép theo truy vấn. QT giữ nguyên query, QMVU cập nhật query. Mỗi cặp mô hình được train riêng.


| Backbone | QMVU 0,02 | QT 0,02 | QMVU 0,07 | QT 0,07 |
| --- | --- | --- | --- | --- |
| ColQwen2.5 | -3.33 | -6.96 | -0.37 | -0.04 |
| ColPali | -1.44 | -4.48 | -0.34 | -0.23 |
| ColSmol | -1.39 | -1.90 | -0.30 | -0.26 |

| Backbone | Tăng τ trong QMVU | Tăng τ trong QT | Bỏ cập nhật query ở τ 0,07 | Bỏ cập nhật query ở τ 0,02 (xấp xỉ) |
| --- | --- | --- | --- | --- |
| ColQwen2.5 | +2.96 [+2.57, +3.36] | +6.92 [+6.27, +7.57] | +0.33 [+0.17, +0.48] | -3.63 |
| ColPali | +1.11 [+0.78, +1.45] | +4.25 [+3.73, +4.80] | +0.10 [-0.02, +0.22] | -3.04 |
| ColSmol | +1.09 [+0.76, +1.41] | +1.64 [+1.27, +2.02] | +0.04 [-0.10, +0.17] | -0.51 |

Khoảng trong ngoặc là CI 95% của chênh lệch ghép cặp theo cụm truy vấn từ NB18. Đảo dấu và đổi thứ tự hai cận khi chuyển từ QMVU − QT sang QT − QMVU. Cột cuối trừ các số đã làm tròn. Khoảng tin cậy này không tính biến động qua seed. Với τ = 0,07, chỉ ColQwen2.5 có khoảng của QT − QMVU nằm hoàn toàn trên 0. Lợi ích của thay đổi kiến trúc phụ thuộc nhiệt độ. Không quy một tỷ lệ phần trăm cố định cho mỗi nguyên nhân.

## 2. Thay đổi query và tác động lên biểu diễn

Ở τ nhỏ, cùng một chênh lệch điểm tạo ra chênh lệch logit lớn hơn. Với khoảng cách điểm 0,04, tỉ số xác suất softmax của hai ứng viên là exp(0,04/τ), khoảng 7,39 khi τ = 0,02 và 1,77 khi τ = 0,07. Nhiệt độ đi vào loss khi train. Chia toàn bộ điểm inference cho cùng một số dương sẽ giữ nguyên thứ hạng.

Với từng câu và 100 trang, khớp y = a + c x + ε bằng bình phương tối thiểu. x là điểm MaxSim, y là điểm QMVU. c là hệ số của thành phần tuyến tính theo M0. qshift là trung bình 1 − cosine giữa token trước và sau cập nhật. Giá trị c bên dưới là trung vị theo câu ở seed 0. qshift cũ đối chiếu trực tiếp NB16 ô 29, số mới theo NB18 ô 24.


| Backbone | c tại 0,02 | c tại 0,07 | qshift tại 0,02 | qshift tại 0,07 |
| --- | --- | --- | --- | --- |
| ColQwen2.5 | 0.411 | 1.022 | 0.544 | 0.020 |
| ColPali | 0.481 | 1.005 | 0.426 | 0.005 |
| ColSmol | 0.646 | 1.013 | 0.207 | 0.009 |

Khi c dương, phần a + c x giữ nguyên thứ tự của M0. Hai trang có thể đảo hạng nếu phần dư chênh đủ lớn để vượt c lần khoảng cách gốc. Hệ số c nhỏ làm ngưỡng đảo hạng thấp hơn khi giữ nguyên phần dư. Dữ liệu phù hợp với khả năng mô hình đã thay đổi thang điểm để thích nghi với loss. Chưa xác định được yếu tố trung gian gây ra toàn bộ mức giảm.

## 3. Tắt từng nhánh sau khi train

NB16, ô 27. QMVU τ = 0,02, trung bình chỉ số ba seed, mỗi truy vấn có cùng trọng số, toàn bộ 14.514 truy vấn. Dùng trọng số đã học chung rồi tắt riêng một nhánh ở inference.


| Backbone | Cả hai nhánh | Chỉ sửa query, T = I | Giữ T, dùng query gốc | Query đã sửa và T trung bình |
| --- | --- | --- | --- | --- |
| ColQwen2.5 | -3.31 | -34.62 | -0.14 | -2.85 |
| ColPali | -1.28 | -25.64 | -0.21 | -1.14 |
| ColSmol | -1.52 | -2.19 | -0.44 | -1.45 |

Hai nhánh đã học cùng nhau. Giữ query đã sửa nhưng bỏ T gây sụt mạnh ở ColQwen2.5 và ColPali. Giữ T và đưa query về ban đầu đưa điểm gần M0. Điều này gợi ý hai nhánh phụ thuộc nhau, nhưng tắt một nhánh có thể tạo đầu vào khác hẳn lúc train. Không được gọi cột “Giữ T” là QT được train từ đầu. Đây là lý do bảng 1 và bảng 3 có thể cho hướng kết quả khác nhau.

## 4. Phép thử mới trên điểm từng trang

Từ 100 ứng viên mỗi truy vấn, thay y bằng x + ε, tức giữ phần dư và đưa hệ số của M0 về 1. Vì a là hằng số trong một câu, cách này tương đương cộng (1 − c) x vào điểm QMVU khi xếp hạng. Đây là phép trộn điểm với M0 để chẩn đoán. Làm thêm đối chứng trộn 50% M0 và 50% QMVU. Tính riêng từng seed rồi lấy trung bình chỉ số, trên toàn bộ 14.514 truy vấn. Đã kiểm tra thứ hạng tính ra cho M0 và ba seed khớp nDCG gốc ở từng câu.


| Backbone | QMVU 0,02 | Đưa c về 1 | Thay đổi so với QMVU [CI 95%] | Trộn 50/50 | Đổi trang đầu so M0, gốc → đưa c về 1 |
| --- | --- | --- | --- | --- | --- |
| ColQwen2.5 | -3.31 | -0.53 | +2.77 [+2.50, +3.03] | -0.24 | 33.8% → 15.5% |
| ColPali | -1.28 | -0.09 | +1.19 [+1.01, +1.37] | +0.01 | 32.1% → 16.6% |
| ColSmol | -1.52 | -0.35 | +1.16 [+1.04, +1.30] | +0.06 | 48.1% → 34.2% |

Trộn 50/50 cũng phục hồi phần lớn điểm, nên không thể dùng phép thử này để khẳng định riêng hiện tượng nén điểm là nguyên nhân. Kết quả cho thấy giảm mức can thiệp lên thứ hạng M0 có ích. Bootstrap 2.000 lần theo cluster, seed 0. Tỷ lệ đổi trang đầu kể cả trường hợp cả hai trang đều đúng hoặc cùng sai.

## 5. Kiểm tra cùng một câu qua sáu ngôn ngữ

Ghép theo 2.419 nhóm câu gốc, mỗi nhóm gồm đủ sáu bản ngôn ngữ. So Δ của năm bản ngoài tiếng Anh lấy trung bình với Δ của bản tiếng Anh trong cùng nhóm. Bootstrap 2.000 lần theo cụm, kể cả khi nhiều nhóm chia sẻ trang đúng. Các số bên dưới đều tính từ toàn bộ 14.514 truy vấn.


| Backbone | QMVU 0,02 tiếng Anh | QMVU 0,02 ngoài tiếng Anh | Ngoài Anh trừ Anh [CI 95%] | QT 0,07 ngoài Anh trừ Anh [CI 95%] |
| --- | --- | --- | --- | --- |
| ColQwen2.5 | -1.14 | -3.74 | -2.60 [-3.07, -2.10] | -0.32 [-0.59, -0.06] |
| ColPali | -0.61 | -1.42 | -0.80 [-1.17, -0.43] | -0.08 [-0.35, +0.19] |
| ColSmol | -1.09 | -1.60 | -0.51 [-1.00, -0.02] | -0.01 [-0.33, +0.32] |

Mẫu này phù hợp với khả năng QMVU train trên dữ liệu tiếng Anh chuyển sang ngôn ngữ khác kém hơn. Cần kiểm soát chất lượng bản dịch, tokenization, ngôn ngữ tài liệu và nhiệt độ trước khi kết luận về nguyên nhân.

## 6. Đối chiếu với bảng chính của báo cáo

Dùng cùng cách trung bình theo từng câu ở cả hai tập. QMVU 0,02 lấy trung bình ba seed. QT 0,07 dùng seed 0. Danh sách 12.498 câu lấy đúng cột “loại B” đã có trong dự án. Không chọn hay loại thêm câu.


| Backbone | QMVU 14.514 | QT 14.514 | QMVU 12.498 | QT 12.498 | QMVU 2.016 câu còn lại | QT 2.016 câu còn lại |
| --- | --- | --- | --- | --- | --- | --- |
| ColQwen2.5 | -3.31 | -0.04 | -2.71 | +0.85 | -6.98 | -5.52 |
| ColPali | -1.28 | -0.23 | -0.83 | +0.66 | -4.10 | -5.79 |
| ColSmol | -1.52 | -0.18 | -0.77 | +1.28 | -6.17 | -9.26 |

Tập 12.498 được chọn theo điểm QT. QT tăng trên tập này nhưng có Δ âm trên cả ba backbone khi tính đủ 14.514 câu. Bảng 1 dùng trung bình đều theo corpus nên không thay số trực tiếp vào bảng 6. Nếu bổ sung ablation vào báo cáo, ghi rõ tập, đơn vị lấy trung bình, seed và checkpoint. Các file cục bộ có đầy đủ điểm từng câu cho QMVU 0,02 và QT 0,07. Hai cấu hình còn lại ở đây dùng kết quả tổng hợp từ NB18.

## Đoạn thảo luận gợi ý cho báo cáo

On the full set of 14,514 queries, we compared four configurations using seed 0 and equal weights across eight corpora. Raising the training temperature from 0.02 to 0.07 improved QMVU by 2.96, 1.11 and 1.09 nDCG@10 points on ColQwen2.5, ColPali and ColSmol, respectively. Removing the query update at 0.07 yielded smaller gains of 0.33, 0.10 and 0.04 points. At 0.02, removing the update reduced performance on all three backbones. These observations suggest that the effect of the query update depends on the training temperature. Both architectures remained below MaxSim on average on the full set. The positive QT gains in the main table apply to the subset selected using QT scores.

Tái tạo bằng cách chạy python -X utf8 local_tools/chan_doan_qmvu.py từ thư mục gốc. Dữ liệu dùng results_nb15/qmvu_analysis, du_lieu_nb22/qmvu_subset22/per_query22.pkl, ket_qua_local/vidore_v4_balance/phan_bo_cau_hoi.csv và output NB16, NB18. Mã chỉ ghi tệp Markdown chẩn đoán này.

