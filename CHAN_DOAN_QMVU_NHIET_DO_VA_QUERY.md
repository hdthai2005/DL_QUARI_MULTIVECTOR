# Giữ nguyên truy vấn thay đổi điều gì trong phép chấm điểm?

**ViDoRe v3 · NB19 · 16/12/2026.** So sánh cùng τ = 0,07, seed 0. ColPali và ColSmol có đủ cặp điểm từng lượt. Dùng [bảng đầy đủ](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [prompt kèm LaTeX](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). Phân tích thí nghiệm khác nhiệt độ đã lưu riêng trong `ket_qua_local/luu_tru_tau02`.

## Hiệu QT − QMVU theo tập và checkpoint

| Tập | ColPali nDCG@10 [95%] | ColSmol nDCG@10 [95%] |
|---|---|---|
| Full 14.514, best | +0,077 [−0,035, +0,192] | +0,055 [−0,081, +0,194] |
| Full 14.514, last | +0,537 [+0,319, +0,756] | +1,383 [+1,131, +1,663] |
| Full, hiệu last trừ hiệu best | +0,460 [+0,247, +0,682] | +1,328 [+1,070, +1,612] |
| B 12.498, best | +0,310 [+0,195, +0,425] | +0,632 [+0,513, +0,752] |
| 2.016 lượt ngoài B, best | −1,362 [−1,719, −1,014] | −3,525 [−4,015, −3,051] |

Ở best trên Full, Hit@1 chênh −0,103 [−0,415, +0,199] và +0,482 [+0,129, +0,822]. Các CI lấy lại mẫu theo cụm 2.000 lần. B được chọn theo mức tăng của QT. Hiệu Full bằng trung bình có trọng số theo số lượt của hiệu B và hiệu trên phần còn lại. Dùng [CSV](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.csv) để tính từ số chưa làm tròn.

## Điều chứng minh được

Với đầu ra QMVU, \(q'_i=\mathrm{normalize}(q_i+\delta_i)\), \(T_q=U_qV_q^\top\). Với mọi \(R^\top R=I\), ta có \(RT_q=(RU_q)V_q^\top\) và

\[
\cos(Rq'_i,RT_qd_j)=
\frac{(q'_i)^\top R^\top RT_qd_j}{\|Rq'_i\|_2\,\|RT_qd_j\|_2}
=\cos(q'_i,T_qd_j).
\]

Do mọi cosine giữ nguyên, lấy cực đại theo patch rồi trung bình theo token vẫn cho cùng điểm trang. Thứ hạng và loss tương phản ở cùng τ cũng giữ nguyên. QT cố định các token dùng để chấm, nên phép biến đổi đồng thời trên phải thỏa \(Rq_i=q_i\) với mọi token. Không gian trực giao với các token vẫn có thể có những biến đổi tương đương.

## Điều dữ liệu gợi ý

Từ best tới last trên Full, nDCG@10 của QT giảm ít hơn trong hai cặp chạy. Best tương ứng với bước 499 ở cả hai phương pháp trên ColPali. Trên ColSmol, QMVU dùng bước 499 và QT dùng 1499. Last ở bước 4999. Chỉ có một seed. Cần so nhiều seed và cùng bước để đánh giá độ ổn định.

Dịch chuyển token trung bình của QMVU tăng từ 0,005463 lên 0,029237 trên ColPali và từ 0,009014 lên 0,052833 trên ColSmol. Tuy vậy, ở best các nhóm dịch chuyển lớn hơn không cho thấy xu hướng giảm điểm theo độ dịch chuyển. Trung vị hệ số góc QMVU/QT khi hồi quy điểm theo M0 là 1,005/0,995 và 1,013/1,027. Chưa có cơ sở quy hiệu quan sát được cho thay đổi nhiệt độ, độ dịch chuyển hay phép quay chung. Phép quay nói trên tự nó tạo hiệu đúng bằng 0.

Có thể diễn giải việc cố định truy vấn như một ràng buộc kiến trúc có khả năng giúp ổn định việc học. Đó là cách lý giải cần kiểm tra thêm. [Tái tính số liệu](local_tools/nb19_tau07_report.py).
