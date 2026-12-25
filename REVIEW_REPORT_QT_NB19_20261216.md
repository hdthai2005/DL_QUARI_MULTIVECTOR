# Kiểm tra bản báo cáo QT ngày 16/12/2026

Bản kiểm tra là [PDF 44 trang](report-qt/main.pdf) biên dịch lúc 20:17 theo giờ máy. Tiêu chí lấy từ [prompt bàn giao](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). Số trang bên dưới theo số in trên trang. Đây là ghi chú kiểm tra riêng, giữ nguyên báo cáo.

## Hai điểm đề nghị bổ sung

### 1. Nêu cách chọn 16 luật trước khi mô tả tập B

Ở mục 5.2.3, trang 13, [phần thiết lập](report-qt/sections/setup.tex#L55) đã nêu cách loại 947 và 1.069 lượt dựa trên điểm QT. Cần phân biệt thêm bước tìm luật trước đó. Các điều kiện trong Bảng B.2 chỉ cần metadata khi áp dụng, nhưng việc chọn luật có dùng kết quả QT trên test. [Quy trình NB22, mục 6](PHUONG_PHAP_NB22.md) và [danh sách 30 luật](du_lieu_nb22/qmvu_subset22/subsets/nd10_C_all/rules.json) cho thấy thuật toán thêm dần luật vào tập hợp dựa trên mức cải thiện so với M0 ở cả ba backbone. Hai nhóm nội dung dùng 8 luật mỗi nhóm trong số đó. Tiêu chí áp cho tập hợp tích lũy, không đảm bảo từng luật tự đạt. [Mã chia nhóm](local_tools/nb22_local.py) và [mã tạo B](local_tools/vidore_v4_balance.py) cũng cho thấy B được tạo sau NB22 từ danh sách Full, không phải đầu ra trực tiếp của notebook.

Đề nghị thay câu “For the exploratory analysis we use the existing NB22 subset B” bằng đoạn sau, giữ tiếp phần mô tả hai ngưỡng loại.

> We drew the 16 rules in Table B.2 from a set of 30 rules found by a greedy search on the full ViDoRe v3 evaluation data. At each step, the search used QT gains over MaxSim on all three backbones to decide which rule to add. We grouped eight rules under numeric and tabular content and eight under non-textual content. We then constructed subset B from the full evaluation set in a separate selection step.

### 2. Cho thấy so sánh trong từng nhóm thay đổi khi chọn B

[Bảng 6.7](report-qt/sections/results.tex#L202) trang 19 ghi đúng số trên B. Bảng 6.5 đã đối chiếu B với phần bị loại ở mức tổng thể. Nếu muốn đánh giá độ nhạy ở cấp nhóm, có thể thêm bảng dưới vào phụ lục hoặc thêm một câu ngay sau Bảng 6.7. Giữ nguyên số B.

| Nhóm | Full → B | Backbone | QT − QMVU trên Full, nDCG@10 [95%] | Thắng / hòa / thua trên Full | QT − QMVU trên B |
|---|---:|---|---:|---:|---:|
| Số và bảng | 5.036 → 4.327 | ColPali | −0,155 [−0,338, +0,029] | 719 / 3.514 / 803 | +0,058 |
| Phi văn bản | 3.198 → 2.775 | ColPali | −0,295 [−0,546, −0,052] | 488 / 2.157 / 553 | +0,057 |
| Khác | 7.699 → 6.630 | ColPali | +0,281 [+0,119, +0,435] | 1.491 / 5.011 / 1.197 | +0,512 |
| Số và bảng | 5.036 → 4.327 | ColSmol | +0,068 [−0,164, +0,306] | 872 / 3.310 / 854 | +0,579 |
| Phi văn bản | 3.198 → 2.775 | ColSmol | +0,104 [−0,227, +0,412] | 545 / 2.171 / 482 | +0,600 |
| Khác | 7.699 → 6.630 | ColSmol | +0,018 [−0,154, +0,209] | 1.338 / 5.039 / 1.322 | +0,650 |

> On ColPali, the QT minus QMVU differences in the numeric and tabular and the non-textual groups were −0.155 and −0.295 nDCG@10 points before filtering. On B, the corresponding differences were +0.058 and +0.057. Both methods scored above MaxSim on average in both groups even before filtering. These comparisons remain exploratory because the rule search used the evaluation scores.

Trên Full, ở hai nhóm theo thứ tự trên, QT − M0 đạt +0,281 / +0,171 trên ColQwen2.5, +0,227 / +0,278 trên ColPali và +0,449 / +0,793 trên ColSmol. QMVU − M0 đạt +0,382 / +0,572 trên ColPali và +0,381 / +0,688 trên ColSmol. Đây là các trung bình dương. Một số khoảng tin cậy vẫn chứa 0.

Các nhóm đầu chồng nhau 1.419 lượt trên Full và 1.234 trên B. Dùng [điểm từng lượt NB19](results-nb19/qmvu_eval19/per_query19.pkl), [NB22](du_lieu_nb22/qmvu_subset22/per_query22.pkl) cùng [cờ nhóm và loại B](ket_qua_local/vidore_v4_balance/phan_bo_cau_hoi.csv) ghép theo corpus và qid. Dùng các hàm load và compare của [mã kiểm tra](local_tools/nb19_tau07_report.py) với từng điều kiện H1 = 1, H2 = 1, hoặc H1 + H2 = 0. Giữ cả hai giá trị cờ loại cho Full. Với B chỉ lấy cờ 0. CI ghép cặp theo cụm, 2.000 lần, seed 0. CI không điều chỉnh việc đã tìm luật trên test.

## Các phần khớp với yêu cầu

- Mục 4.3 trang 8 chứng minh đúng tính bất biến khi cùng biến đổi trực giao hai đầu ra. QT giới hạn các phép đó vào những phép giữ nguyên từng token truy vấn. Bản thân bất biến tạo chênh lệch bằng 0. Phần thảo luận đã tách cách lý giải về regularization khỏi kết quả toán học.
- Mục 6.1 và 6.2 trang 17–19 khớp số liệu NB19 và NB22 ở τ = 0,07, seed 0. Hai CI của hiệu nDCG@10 ở best trên Full chứa 0. Chênh lệch tăng từ best tới last lần lượt +0,4601 và +1,3284. Bản thảo nêu rõ hai bước best khác nhau trên ColSmol.
- Đối chiếu các bảng so M0, so trực tiếp, nhóm nội dung, ngôn ngữ, nhãn và corpus với [bảng chính](SO_LIEU_V4_2000.md), [phụ lục](SO_LIEU_V4_2000_THEM.md) và các CSV tương ứng. ColQwen2.5 để trống QMVU đúng phạm vi dữ liệu.
- MMDocIR giữ riêng 1.658 câu và M0/QT. Điểm micro nDCG@10, số thắng/hòa/thua và macro Recall@1/3/5 ở mục 6.3.1 khớp [dữ liệu NB28](so-lieu-nb28/) với seed 2/1/3. Không đánh giá lại toàn bộ các phân tích phụ của NB28.
- Đã kiểm tra log biên dịch và xem bản render các trang công thức, kết quả chính, cấu hình và bảng phụ ViDoRe. Không thấy tham chiếu chưa giải quyết hay bảng bị cắt ở các trang đã kiểm tra.
