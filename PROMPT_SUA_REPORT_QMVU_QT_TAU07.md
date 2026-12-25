# Prompt sửa báo cáo QT trên ViDoRe v3

Bạn đang làm việc tại `C:\hyperencoder\hypernetwork`. Hãy trực tiếp sửa bản tiếng Anh trong `report-qt`, đọc `main.tex` và mọi mục được include trước khi sửa. Giữ giọng văn, macro và nhãn tham chiếu hiện có. Bản bàn giao ngày 16/12/2026 này có ưu tiên cao hơn các hướng dẫn cũ khi nói về đối chiếu QMVU với QT trên ViDoRe v3.

## Yêu cầu biên tập

Xóa toàn bộ cách kể coi QMVU là một thất bại, kể cả tiêu đề cũ, giải thích nguyên nhân, nhận xét lặp lại trong abstract, bảng, chú thích, phần thảo luận, kết luận và phụ lục. Giữ QMVU làm đối chứng kiến trúc với các số đo đúng, gồm cả hiệu âm. Viết lại phần giải thích dưới tiêu đề **What changes when the query is fixed?** Câu hỏi trọng tâm là việc giữ nguyên biểu diễn truy vấn ràng buộc phép chấm điểm ra sao và chênh lệch thực nghiệm phụ thuộc checkpoint đến mức nào.

- QMVU là bản thích nghi đa vector của nhóm từ ý tưởng QuARI. Phân biệt với QuARI gốc dùng một vector. Không gán lập luận hình học dưới đây cho tác giả QuARI. Giữ TM1 và TM2 là các động lực lý thuyết về MaxSim. Không gán hai nhóm dữ liệu cho hai cơ chế theo quan hệ một-một.
- Dùng cùng dữ liệu huấn luyện, cùng backbone đóng băng, cùng khởi tạo đồng nhất, cùng quy trình, cùng nhiệt độ loss \(\tau=0.07\), seed 0 và ngân sách 5.000 bước. QMVU cập nhật token và phép biến đổi trang. QT cố định token dùng để chấm điểm, còn hypernetwork vẫn đọc câu hỏi để sinh phép biến đổi riêng cho từng truy vấn. Mỗi cấu hình dùng trọng số đã học của chính nó. Xóa lập luận dựa trên khác biệt nhiệt độ, thay đổi thang điểm hay con đường duy nhất để giảm loss. Một mức nhiệt độ chung chưa đo được độ nhạy nhiệt độ.
- So sánh chính dùng `QMVU_tau07_s0@best` và `QT_tau07_s0@best` do validation chọn, trên ColPali v1.3 và ColSmol-256M. Chỉ dùng `last` của cặp này để phân tích độ nhạy theo checkpoint. Với ColQwen2.5-v0.2 giữ M0 và QT seed 0 ở last theo NB22. Đặt dấu gạch ngang cho QMVU và chú thích thiếu điểm từng lượt ở cấu hình phù hợp. Không suy ra từ bảng trung bình đều theo corpus. Khi trình bày theo bộ ba, ghi thứ tự ColQwen2.5, ColPali, ColSmol.
- Dùng Full 14.514 lượt để nói về hiệu năng chung. Trình bày B 12.498 lượt là phân tích khám phá đã dùng điểm QT để chọn. Không lọc thêm, không thay luật, không đổi seed, không chọn checkpoint theo test. Khi đưa điểm B vào abstract hoặc kết luận phải nêu điều kiện chọn mẫu và kết quả Full ngay cạnh. Tách bạch hiệu so với M0 và hiệu trực tiếp giữa hai phương pháp.
- MMDocIR là thí nghiệm độc lập. Giữ nguyên kết quả NB28 trên 1.658 câu, quy tắc chọn seed, mô hình, luật và cách đánh giá của bộ ấy. Không thêm cột QMVU vào MMDocIR. Không mang cách lọc B, top-100 của ViDoRe hay kết luận về nhánh cập nhật query sang MMDocIR.

### Thiết lập cần ghi rõ

Có 2.419 câu gốc × 6 ngôn ngữ trên 8 corpus. M0 truy hồi top 100, sau đó các phương pháp chấm lại cùng danh sách của mỗi backbone. Để dựng B, xếp hiệu nDCG@10 của QT so với M0 trung bình ba backbone theo thứ tự tăng trong hợp hai luật và trong nhóm Khác. Lần lượt bỏ 947/6.815 và 1.069/7.699 lượt có hiệu thấp nhất. Nếu hòa thì dùng thứ tự ban đầu của NB22. Khi sửa báo cáo hãy dùng đúng danh sách `loại B = 0` có sẵn. Ghi rõ thao tác này có thể ưu tiên QT ngay cả khi so với QMVU.

## Chứng minh để đưa vào phần Method

Dùng công thức `eq:qupdate`, `eq:qmvu` và `eq:qt` sẵn có. Thêm lập luận sau, có thể rút gọn phần chữ. Xét một truy vấn cố định với vector cột, token và patch hợp lệ, mẫu số khác 0. Đặt \(Q'=(q'_i)_{i=1}^m\), \(D=(d_j)_{j=1}^n\), \(E=r=128\).

```latex
\paragraph{What changes when the query is fixed?}
For QMVU, the hypernetwork produces both the updated query tokens
$\vq'_i$ and the transformation $\mT_q=\mU_q\mV_q^\top$.
The score depends on their relative orientation. To see this,
let $R\in\mathbb{R}^{E\times E}$ satisfy $R^\top R=\mI$.
Apply the same $R$ to every updated token and to the output of the
page transformation for this query. Since
$R\mT_q=(R\mU_q)\mV_q^\top$, the factorization is preserved.
For each token and patch,
\begin{align}
\cos(R\vq'_i,R\mT_q\vd_j)
&=\frac{(\vq'_i)^\top R^\top R\mT_q\vd_j}
{\lVert R\vq'_i\rVert_2\,\lVert R\mT_q\vd_j\rVert_2} \\
&=\frac{(\vq'_i)^\top\mT_q\vd_j}
{\lVert\vq'_i\rVert_2\,\lVert\mT_q\vd_j\rVert_2}
=\cos(\vq'_i,\mT_q\vd_j).
\end{align}
Taking the maximum over patches and averaging over tokens gives
\begin{equation}
S(RQ',R\mT_q,D)
=\frac{1}{m}\sum_{i=1}^m\max_{1\le j\le n}
\cos(R\vq'_i,R\mT_q\vd_j)
=S(Q',\mT_q,D).
\end{equation}
Every candidate receives the same score as before. The ranking,
the logits at fixed temperature and the contrastive loss are unchanged.

QT anchors the scoring tokens to the backbone. A joint orthogonal
transformation of this form respects that constraint only if
$R\vq_i=\vq_i$ for every valid token. Such transformations can still
act on the orthogonal complement of the query span. Fixing the tokens
therefore restricts a family of equivalent outputs. This constraint
may act as a form of architectural regularization.
```

**Giới hạn bắt buộc.** Đây là bất biến ở không gian đầu ra. Một phép biến đổi đồng thời đúng như trên gây chênh lệch điểm bằng 0. Vì vậy bản thân bất biến không sinh ra khoảng cách nDCG. Nó giúp mô tả một ràng buộc của QT. Kiến trúc có thể tác động tới nghiệm mà quá trình học tìm được, nhưng chưa đo trực tiếp cơ chế này. Không khẳng định mọi \(R\) đều đạt được bằng tham số, quá trình học thực sự quay hai phía, QT có nghiệm duy nhất, hoặc suy ra bất đẳng thức hiệu năng. Độ dịch chuyển token không đo trực tiếp phép quay chung.

## Đưa bằng chứng thực nghiệm vào Results và Discussion

Đề xuất dùng đoạn tiếng Anh sau, tách phần số liệu khỏi nhận định về cơ chế.

> At a common training temperature of 0.07, the validation-selected checkpoints yielded small differences on the full ViDoRe v3 evaluation set. QT scored 0.077 nDCG@10 points above QMVU on ColPali and 0.055 points above it on ColSmol. Both paired 95% intervals included zero. On the 12,498 queries selected using QT gains, the corresponding differences were 0.31 and 0.63 points. The selection procedure limits how far these larger differences can be generalized.
>
> Checkpoint choice had a larger effect on the comparison. From the validation-selected checkpoint to the final checkpoint, QT retained more of its nDCG@10 score in both runs. The gap widened by 0.46 points on ColPali and 1.33 points on ColSmol. This observation is consistent with a possible regularizing effect of fixing the query tokens. The comparison covers one training seed, and the validation-selected steps differed between methods on ColSmol. Further runs at matched steps would help distinguish optimization effects from checkpoint selection.

Nêu rõ Hit@1 Full có hai chiều khác nhau. Trên B, ở cả hai luật cả hai phương pháp đều có điểm trung bình cao hơn M0 cho cả hai metric và cả hai backbone có đủ cặp. Trên ColPali, hiệu QT − QMVU ở từng luật chỉ +0,06 nDCG@10 với cả hai khoảng chứa 0. Trên ColSmol, các hiệu là +0,58 và +0,60. Tránh kết luận tương đương từ CI chứa 0. Khi so độ lớn trung bình với số thắng, nhớ mỗi lần đổi thứ hạng đóng góp mức tăng hoặc giảm khác nhau.

### Công thức kiểm tra bảng

Mỗi lượt hỏi, kể cả bản dịch, có trọng số như nhau. Cho \(a_{i,A}\) là `nd10` hoặc `hit1` trên thang 0–1 của cấu hình \(A\). Với tập \(F\),

\[
M_A(F)=\frac{100}{|F|}\sum_{i\in F}a_{i,A},\qquad
\Delta_{A,B}(F)=\frac{100}{|F|}\sum_{i\in F}(a_{i,A}-a_{i,B}).
\]

Dùng gain tuyến tính theo `baselines/qmvu_why.py`. Với \(r_{i,k}\) là mức liên quan của trang ở hạng \(k\) và \(r^\star_{i,k}\) là mức lý tưởng theo toàn bộ qrels, ta có

\[
\mathrm{Hit@1}_i=\mathbf{1}[r_{i,1}>0],\qquad
\mathrm{nDCG@10}_i=\frac{\sum_{k=1}^{10}r_{i,k}/\log_2(k+1)}
{\sum_{k=1}^{10}r^\star_{i,k}/\log_2(k+1)}.
\]

Đặt nDCG bằng 0 nếu IDCG bằng 0. Dùng điểm chưa làm tròn để tính hiệu. Trong các bảng đếm, thắng khi hiệu thô lớn hơn \(10^{-9}\), thua khi nhỏ hơn \(-10^{-9}\), còn lại là hòa. Các ký hiệu U và T trong bảng lần lượt là QMVU và QT.

\[
G_c=M_{\mathrm{QT},c}-M_{\mathrm{QMVU},c},\qquad
D=G_{\mathrm{last}}-G_{\mathrm{best}},\qquad
G_{\mathrm{Full}}=\frac{12498\,G_B+2016\,G_{\mathrm{removed}}}{14514}.
\]

Đẳng thức trọng số giải thích chính xác vì sao hiệu trên B khác Full. Trên 2.016 lượt còn lại, hiệu nDCG lần lượt là −1,362 và −3,525. Với D, tính hiệu của hai hiệu trên từng lượt rồi bootstrap cùng cụm. Không trừ hai biên CI. Với \(C\) cụm và \(C\) lần rút có hoàn lại \(b_1,\ldots,b_C\), mỗi lần bootstrap cho hiệu thô \(z_i\) dùng

\[
\widehat{\Delta}^{*}=100\,\frac{\sum_{k=1}^C\sum_{i\in b_k}z_i}{\sum_{k=1}^C|b_k|}.
\]

Full có 2.341 cụm, B có 2.339 cụm. CI percentile 95% từ 2.000 lần, RNG seed 0. Đây là biến thiên lấy mẫu có điều kiện, không gồm biến thiên giữa seed hoặc hiệu chỉnh cho việc đã chọn B theo QT. Độ dịch chuyển của một truy vấn dùng riêng token văn bản \(I_q\),

\[
s_q=\frac{1}{|I_q|}\sum_{i\in I_q}\left(1-\cos(q'_i,q_i)\right).
\]

Báo cáo trung bình \(s_q\) theo lượt. QT giữ \(s_q=0\) theo định nghĩa. Xem bảng ở cuối về tứ phân vị để tránh suy diễn quan hệ đơn điệu. Không cần đưa hết chẩn đoán vào thân bài.

## Phạm vi sửa và nghiệm thu

1. Kiểm tra `main.tex`, `sections/introduction.tex` và các đoạn trả lời RQ1/RQ2. Rà cả phần tóm tắt, đóng góp và so sánh với QuARI gốc.
2. Sửa `sections/method.tex`, `tab:deviations`, phần setup, cấu hình train, seed và quy tắc checkpoint. Giữ nhiệt độ khác dành cho lấy mẫu semi-positive nếu có. Trong `baselines/qmv_update.py`, `sim_matrix` chặn bình phương chuẩn ở \(\epsilon^2\) với \(\epsilon=10^{-6}\), tức chặn chuẩn ở \(10^{-6}\).
3. Thay mọi dòng QMVU trong `sections/results.tex`, `tab:main`, `tab:hit`, W/L, CI, nhận xét theo nhóm. Gắn nhãn tập rõ ràng. Dùng CI của đúng hiệu. Nếu bảng đang dùng W/L thì trích cột thắng và thua, đừng lấy số hòa làm số thua.
4. Rà `sections/discussion.tex`, hạn chế, hướng phát triển và kết luận. Hướng tiếp theo là nhiều seed ở cùng nhiệt độ, checkpoint cùng bước và bổ sung điểm ColQwen2.5. Rà `sections/appendix.tex`, đặc biệt `tab:hparams`, `tab:groups-qmvu`, `tab:lang`, `tab:labels`, `tab:corpus`. Dùng bảng chi tiết bên dưới hoặc CSV tương ứng. Sửa cả chú thích và mọi phát biểu dựa vào số cũ.
5. Tìm lại toàn bộ nguồn .tex, kiểm tra nhãn tham chiếu, công thức, cột, khoảng tin cậy, biên dịch theo cấu hình dự án và xem PDF nếu môi trường hỗ trợ. Báo file đã sửa, kiểm tra đã chạy và việc chưa xác minh. Không chỉnh notebook, dữ liệu gốc hay các dự án báo cáo khác.

## Nguồn ưu tiên trong workspace

- `results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md` và CSV cùng tên cho hiệu trực tiếp, Full, B, lượt bị loại và so checkpoint.
- `SO_LIEU_V4_2000.md` và `SO_LIEU_V4_2000_THEM.md` cho nhóm, corpus, ngôn ngữ, ctype, qtype. Các file `ket_qua_local/V4_2000_*` gồm hai bảng QT ba backbone và hai bảng QMVU hai backbone. CSV cũ theo định dạng thắng/thua/hòa, các bảng dưới đây ghi thứ tự tại tiêu đề.
- `local_tools/nb19_tau07_report.py` tái tạo bảng ghép cặp từ `results-nb19/qmvu_eval19/per_query19.pkl` và danh sách B cố định. Không dùng báo cáo lịch sử để điền ô trống.

<!-- DATA-NB19 -->

## 1. Dữ liệu và cách chia nhóm

Dùng phương án B có sẵn, giữ các dòng có `loại B = 0` và loại 2.016 câu. Không lọc thêm theo mô hình hay chỉ số.

| Nhóm | Điều kiện trên tập giữ lại | Số câu | Tỷ lệ trên 12.498 câu |
|---|---|---:|---:|
| Luật 1 · Nội dung số và bảng biểu (Numeric & Tabular) | `H1 = 1` | 4.327 | 34.62% |
| Luật 2 · Bằng chứng phi văn bản (Non-textual Evidence) | `H2 = 1` | 2.775 | 22.20% |
| Khác | `H1 = 0` và `H2 = 0` | 6.630 | 53.05% |

Có **1.234 câu** thỏa cả hai luật. Mỗi câu này xuất hiện trong cả hai hàng khi phân tích theo luật và chỉ tính một lần khi tính điểm chung. Số câu duy nhất là 4.327 + 2.775 − 1.234 + 6.630 = 12.498.

## 2. Điểm chung trên 12.498 câu

M0 là MaxSim. Điểm nằm trên thang 0–100. Mỗi câu có trọng số bằng nhau. Các cột chênh lệch dùng điểm chưa làm tròn, nên có thể lệch 0.01 so với phép trừ trực tiếp hai số hiển thị.

| Backbone | Chỉ số | M0 | QMVU | QT | QMVU − M0 | QT − M0 | QT − QMVU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ColPali | nDCG@10 | 42.34 | 42.69 | 43.00 | +0.35 | +0.66 | +0.31 |
| ColPali | Hit@1 | 40.66 | 41.73 | 42.16 | +1.06 | +1.50 | +0.43 |
| ColSmol | nDCG@10 | 26.40 | 27.05 | 27.68 | +0.65 | +1.28 | +0.63 |
| ColSmol | Hit@1 | 23.13 | 23.89 | 25.28 | +0.76 | +2.14 | +1.38 |

## 3. nDCG@10 theo từng nhóm

### ColPali · nDCG@10

| Nhóm | Số câu | M0 | QMVU | QT | QMVU − M0 | QT − M0 | QT − QMVU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luật 1 | 4.327 | 39.10 | 40.04 | 40.10 | +0.94 | +1.00 | +0.06 |
| Luật 2 | 2.775 | 43.44 | 44.59 | 44.65 | +1.15 | +1.21 | +0.06 |
| Khác | 6.630 | 43.64 | 43.53 | 44.04 | -0.12 | +0.40 | +0.51 |

### ColSmol · nDCG@10

| Nhóm | Số câu | M0 | QMVU | QT | QMVU − M0 | QT − M0 | QT − QMVU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luật 1 | 4.327 | 26.78 | 27.94 | 28.51 | +1.16 | +1.74 | +0.58 |
| Luật 2 | 2.775 | 26.17 | 27.65 | 28.25 | +1.49 | +2.09 | +0.60 |
| Khác | 6.630 | 26.27 | 26.46 | 27.11 | +0.19 | +0.84 | +0.65 |

## 4. Hit@1 theo từng nhóm

### ColPali · Hit@1

| Nhóm | Số câu | M0 | QMVU | QT | QMVU − M0 | QT − M0 | QT − QMVU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luật 1 | 4.327 | 36.72 | 38.53 | 38.78 | +1.80 | +2.06 | +0.25 |
| Luật 2 | 2.775 | 40.14 | 42.09 | 42.20 | +1.95 | +2.05 | +0.11 |
| Khác | 6.630 | 42.97 | 43.54 | 44.13 | +0.57 | +1.16 | +0.59 |

### ColSmol · Hit@1

| Nhóm | Số câu | M0 | QMVU | QT | QMVU − M0 | QT − M0 | QT − QMVU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Luật 1 | 4.327 | 23.55 | 24.91 | 26.16 | +1.36 | +2.61 | +1.25 |
| Luật 2 | 2.775 | 21.19 | 23.06 | 23.78 | +1.87 | +2.59 | +0.72 |
| Khác | 6.630 | 23.27 | 23.41 | 25.01 | +0.14 | +1.73 | +1.60 |

## 5. QT thắng, hòa hay thua QMVU trên từng câu?

So sánh điểm của QT với QMVU trên cùng một câu. Chênh lệch tuyệt đối từ 10⁻⁹ trở xuống trên thang 0–1 được tính là hòa. Cột cuối là khoảng tin cậy bootstrap 95% của **chênh lệch điểm trung bình QT − QMVU**, tính theo cụm câu hỏi.

### nDCG@10 · So sánh trực tiếp

| Backbone | Nhóm | QT thắng | Hòa | QT thua | QT − QMVU | Khoảng 95% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ColPali | Luật 1 | 620 | 3.064 | 643 | +0.06 | [-0.14, +0.25] |
| ColPali | Luật 2 | 421 | 1.917 | 437 | +0.06 | [-0.18, +0.29] |
| ColPali | Khác | 1.299 | 4.374 | 957 | +0.51 | [+0.36, +0.67] |
| ColPali | Tập giữ lại | 2.190 | 8.459 | 1.849 | +0.31 | [+0.20, +0.43] |
| ColSmol | Luật 1 | 767 | 2.945 | 615 | +0.58 | [+0.37, +0.78] |
| ColSmol | Luật 2 | 491 | 1.928 | 356 | +0.60 | [+0.32, +0.89] |
| ColSmol | Khác | 1.214 | 4.470 | 946 | +0.65 | [+0.48, +0.82] |
| ColSmol | Tập giữ lại | 2.263 | 8.484 | 1.751 | +0.63 | [+0.51, +0.75] |

### Hit@1 · So sánh trực tiếp

| Backbone | Nhóm | QT thắng | Hòa | QT thua | QT − QMVU | Khoảng 95% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ColPali | Luật 1 | 60 | 4.218 | 49 | +0.25 | [-0.28, +0.78] |
| ColPali | Luật 2 | 41 | 2.696 | 38 | +0.11 | [-0.58, +0.82] |
| ColPali | Khác | 110 | 6.449 | 71 | +0.59 | [+0.16, +1.00] |
| ColPali | Tập giữ lại | 196 | 12.160 | 142 | +0.43 | [+0.11, +0.74] |
| ColSmol | Luật 1 | 98 | 4.185 | 44 | +1.25 | [+0.65, +1.82] |
| ColSmol | Luật 2 | 50 | 2.695 | 30 | +0.72 | [+0.11, +1.36] |
| ColSmol | Khác | 155 | 6.426 | 49 | +1.60 | [+1.13, +2.08] |
| ColSmol | Tập giữ lại | 281 | 12.109 | 108 | +1.38 | [+1.05, +1.71] |

## 6. Ảnh hưởng của bộ lọc

Tính lại cả ba tập với cùng cấu hình và cùng cách lấy trung bình theo câu. Hàng “Bị loại” giúp kiểm tra mức thay đổi khi bỏ 2.016 câu.

### nDCG@10 · Đối chiếu trước và sau lọc

| Backbone | Tập | Số câu | M0 | QMVU | QT | QMVU − M0 | QT − M0 | QT − QMVU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ColPali | Giữ lại | 12.498 | 42.34 | 42.69 | 43.00 | +0.35 | +0.66 | +0.31 |
| ColPali | Bị loại | 2.016 | 49.42 | 44.99 | 43.63 | -4.42 | -5.79 | -1.36 |
| ColPali | Toàn bộ | 14.514 | 43.32 | 43.01 | 43.09 | -0.31 | -0.23 | +0.08 |
| ColSmol | Giữ lại | 12.498 | 26.40 | 27.05 | 27.68 | +0.65 | +1.28 | +0.63 |
| ColSmol | Bị loại | 2.016 | 33.67 | 27.93 | 24.41 | -5.73 | -9.26 | -3.52 |
| ColSmol | Toàn bộ | 14.514 | 27.41 | 27.17 | 27.22 | -0.24 | -0.18 | +0.05 |

### Hit@1 · Đối chiếu trước và sau lọc

| Backbone | Tập | Số câu | M0 | QMVU | QT | QMVU − M0 | QT − M0 | QT − QMVU |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ColPali | Giữ lại | 12.498 | 40.66 | 41.73 | 42.16 | +1.06 | +1.50 | +0.43 |
| ColPali | Bị loại | 2.016 | 48.96 | 41.47 | 38.05 | -7.49 | -10.91 | -3.42 |
| ColPali | Toàn bộ | 14.514 | 41.81 | 41.69 | 41.59 | -0.12 | -0.23 | -0.10 |
| ColSmol | Giữ lại | 12.498 | 23.13 | 23.89 | 25.28 | +0.76 | +2.14 | +1.38 |
| ColSmol | Bị loại | 2.016 | 29.17 | 21.78 | 16.67 | -7.39 | -12.50 | -5.11 |
| ColSmol | Toàn bộ | 14.514 | 23.97 | 23.60 | 24.08 | -0.37 | +0.11 | +0.48 |

## 7. So sánh ghép cặp trên toàn bộ dữ liệu và hai checkpoint

Các hiệu tính bằng điểm trên thang 0–100. W/H/L theo chiều QT so với QMVU ở best. Khoảng 95% dùng cùng quy trình đã nêu trên. G = QT − QMVU. D = G(last) − G(best), tính từng lượt trước khi bootstrap.

| Tập | Model | Metric | W/H/L | G(best) | CI 95% |
| --- | --- | --- | --- | --- | --- |
| Full | ColPali v1.3 | nDCG@10 | 2528/9670/2316 | +0.077 | [-0.035, +0.192] |
| Full | ColPali v1.3 | Hit@1 | 211/14077/226 | -0.103 | [-0.415, +0.199] |
| Full | ColSmol-256M | nDCG@10 | 2521/9555/2438 | +0.055 | [-0.081, +0.194] |
| Full | ColSmol-256M | Hit@1 | 300/13984/230 | +0.482 | [+0.129, +0.822] |
| B | ColPali v1.3 | nDCG@10 | 2190/8459/1849 | +0.310 | [+0.195, +0.425] |
| B | ColPali v1.3 | Hit@1 | 196/12160/142 | +0.432 | [+0.113, +0.740] |
| B | ColSmol-256M | nDCG@10 | 2263/8484/1751 | +0.632 | [+0.513, +0.752] |
| B | ColSmol-256M | Hit@1 | 281/12109/108 | +1.384 | [+1.046, +1.713] |
| Loại | ColPali v1.3 | nDCG@10 | 338/1211/467 | -1.362 | [-1.719, -1.014] |
| Loại | ColPali v1.3 | Hit@1 | 15/1917/84 | -3.423 | [-4.426, -2.563] |
| Loại | ColSmol-256M | nDCG@10 | 258/1071/687 | -3.525 | [-4.015, -3.051] |
| Loại | ColSmol-256M | Hit@1 | 19/1875/122 | -5.109 | [-6.352, -3.935] |


| Full | Checkpoint | U − M0 | T − M0 | G nDCG@10 | CI 95% |
| --- | --- | --- | --- | --- | --- |
| ColPali v1.3 | best | -0.3111 | -0.2338 | +0.0774 | [-0.035, +0.192] |
| ColPali v1.3 | last | -0.9018 | -0.3644 | +0.5374 | [+0.319, +0.756] |
| ColSmol-256M | best | -0.2381 | -0.1832 | +0.0548 | [-0.081, +0.194] |
| ColSmol-256M | last | -1.9081 | -0.5248 | +1.3832 | [+1.131, +1.663] |


| Full | D nDCG@10 | CI 95% | qshift U best | qshift U last | Tỷ số | c trung vị U/T best | U − M0 theo tứ phân vị qshift tăng dần ở best |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ColPali v1.3 | +0.4601 | [+0.247, +0.682] | 0.005463 | 0.029237 | 5.35× | 1.005/0.995 | -0.67 / -0.41 / -0.16 / -0.01 |
| ColSmol-256M | +1.3284 | [+1.070, +1.612] | 0.009014 | 0.052833 | 5.86× | 1.013/1.027 | -0.57 / -0.51 / -0.02 / +0.14 |


Trong bảng này, c là hệ số góc khi hồi quy điểm của phương pháp theo điểm M0 với hệ số chặn trên 100 ứng viên của mỗi lượt. Bảng ghi trung vị theo lượt. Hệ số gần 1 không đủ để kết luận hai phương pháp có cùng thứ hạng.

Theo log NB18, best của U/T lần lượt ở bước 499/499 trên ColPali và 499/1499 trên ColSmol. Last ở bước 4999. QT giữ nguyên truy vấn. qshift của U là trung bình 1 − cosine giữa token gốc và token cập nhật, lấy trung bình theo lượt. Điểm nDCG@10 của QT thay đổi ít hơn từ best đến last trong hai lần chạy ghép cặp. Không suy ra quan hệ nhân quả từ hai checkpoint, đặc biệt khi bước best khác nhau. Các tứ phân vị không ủng hộ kết luận rằng dịch chuyển nhiều hơn luôn làm điểm thấp hơn.

## 8. Các dòng kết quả so với MaxSim cho bảng chính và phụ lục

B là tập 12.498 lượt. Các nhóm, corpus và nhãn đều tính trên B, trừ dòng Full. Các hàng đếm dùng thứ tự thắng/hòa/thua so với M0. Các nhãn có thể trùng nhau.

### nDCG@10 so với M0

| Tập | Backbone | Phương pháp | M0 | Điểm | Δ | CI 95% | W/H/L |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B | ColQwen2.5 | QT | 53.66 | 54.50 | +0.85 | [+0.74, +0.95] | 2688/7767/2043 |
| B | ColPali v1.3 | QT | 42.34 | 43.00 | +0.66 | [+0.55, +0.77] | 2319/8256/1923 |
| B | ColSmol-256M | QT | 26.40 | 27.68 | +1.28 | [+1.14, +1.42] | 2421/8374/1703 |
| Full | ColQwen2.5 | QT | 54.73 | 54.69 | -0.04 | [-0.18, +0.09] | 2882/8672/2960 |
| Full | ColPali v1.3 | QT | 43.32 | 43.09 | -0.23 | [-0.37, -0.10] | 2493/9152/2869 |
| Full | ColSmol-256M | QT | 27.41 | 27.22 | -0.18 | [-0.35, -0.02] | 2511/9111/2892 |
| B | ColPali v1.3 | QMVU | 42.34 | 42.69 | +0.35 | [+0.21, +0.51] | 2443/7753/2302 |
| B | ColSmol-256M | QMVU | 26.40 | 27.05 | +0.65 | [+0.50, +0.81] | 2227/8293/1978 |
| Full | ColPali v1.3 | QMVU | 43.32 | 43.01 | -0.31 | [-0.48, -0.16] | 2699/8668/3147 |
| Full | ColSmol-256M | QMVU | 27.41 | 27.17 | -0.24 | [-0.42, -0.08] | 2448/9145/2921 |

### Hit@1 so với M0

| Tập | Backbone | Phương pháp | M0 | Điểm | Δ | CI 95% | W/H/L |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B | ColQwen2.5 | QT | 52.30 | 53.90 | +1.61 | [+1.31, +1.90] | 263/12173/62 |
| B | ColPali v1.3 | QT | 40.66 | 42.16 | +1.50 | [+1.19, +1.81] | 255/12175/68 |
| B | ColSmol-256M | QT | 23.13 | 25.28 | +2.14 | [+1.81, +2.50] | 328/12110/60 |
| Full | ColQwen2.5 | QT | 53.35 | 53.14 | -0.21 | [-0.57, +0.17] | 266/13952/296 |
| Full | ColPali v1.3 | QT | 41.81 | 41.59 | -0.23 | [-0.60, +0.14] | 259/13963/292 |
| Full | ColSmol-256M | QT | 23.97 | 24.08 | +0.11 | [-0.28, +0.48] | 333/13864/317 |
| B | ColPali v1.3 | QMVU | 40.66 | 41.73 | +1.06 | [+0.70, +1.45] | 298/12035/165 |
| B | ColSmol-256M | QMVU | 23.13 | 23.89 | +0.76 | [+0.40, +1.11] | 268/12057/173 |
| Full | ColPali v1.3 | QMVU | 41.81 | 41.69 | -0.12 | [-0.54, +0.25] | 314/13868/332 |
| Full | ColSmol-256M | QMVU | 23.97 | 23.60 | -0.37 | [-0.74, -0.02] | 292/13876/346 |

### ΔnDCG@10 so với M0 theo nhóm trên B

Thứ tự ColQwen2.5 / ColPali / ColSmol. Hàng 1 + 2 là hợp.

| Nhóm | N | QMVU | QT |
| --- | --- | --- | --- |
| Hàng 1: con số / bảng | 4327 | — / +0.94 / +1.16 | +1.30 / +1.00 / +1.74 |
| Hàng 2: nội dung không phải chữ | 2775 | — / +1.15 / +1.49 | +1.01 / +1.21 / +2.09 |
| Hàng 1 + 2 | 5868 | — / +0.88 / +1.17 | +1.16 / +0.96 / +1.78 |
| Khác | 6630 | — / -0.12 / +0.19 | +0.57 / +0.40 / +0.84 |
| computer_science | 1070 | — / -0.22 / -0.13 | +0.62 / +0.41 / +0.66 |
| energy | 1596 | — / +0.53 / +1.59 | +0.92 / +1.03 / +1.72 |
| finance_en | 1551 | — / +0.31 / +0.36 | +1.14 / +0.42 / +1.20 |
| finance_fr | 1620 | — / +0.32 / +1.12 | +0.89 / +0.48 / +1.42 |
| hr | 1664 | — / +0.80 / +0.28 | +0.96 / +1.13 / +1.43 |
| industrial | 1495 | — / +0.06 / +0.20 | +1.05 / +0.67 / +0.53 |
| pharmaceuticals | 1930 | — / +0.39 / +1.04 | +0.39 / +0.49 / +1.85 |
| physics | 1572 | — / +0.40 / +0.35 | +0.84 / +0.59 / +1.05 |
| english | 2125 | — / +0.49 / +0.51 | +0.90 / +0.71 / +1.08 |
| french | 2080 | — / +0.22 / +0.44 | +0.95 / +0.76 / +1.31 |
| spanish | 2100 | — / +0.24 / +0.95 | +0.82 / +0.54 / +1.72 |
| german | 2079 | — / +0.36 / +0.40 | +0.86 / +0.59 / +0.91 |
| italian | 2018 | — / +0.22 / +0.58 | +0.85 / +0.54 / +1.34 |
| portuguese | 2096 | — / +0.58 / +1.01 | +0.70 / +0.83 / +1.32 |
| 5 ngôn ngữ khác tiếng Anh | 10373 | — / +0.32 / +0.68 | +0.83 / +0.65 / +1.32 |
| cùng ngôn ngữ tài liệu | 2139 | — / +0.38 / +0.56 | +0.81 / +0.69 / +1.20 |
| khác ngôn ngữ tài liệu | 10359 | — / +0.35 / +0.67 | +0.85 / +0.66 / +1.30 |
| Text | 11479 | — / +0.27 / +0.50 | +0.82 / +0.60 / +1.15 |
| Table | 4634 | — / +0.57 / +0.93 | +0.96 / +0.65 / +1.51 |
| Chart | 1778 | — / +1.01 / +1.16 | +0.72 / +0.93 / +1.84 |
| Infographic | 2041 | — / +0.53 / +0.39 | +0.62 / +0.64 / +1.15 |
| Image | 963 | — / +0.25 / +0.39 | +0.42 / +0.23 / +0.94 |
| Mixed | 1025 | — / +0.61 / +0.62 | +0.50 / +0.64 / +0.94 |
| Other | 320 | — / +0.08 / +0.04 | +0.26 / +0.02 / +0.92 |
| extractive | 4406 | — / +0.50 / +1.04 | +1.01 / +0.97 / +1.60 |
| numerical | 2613 | — / +0.75 / +1.18 | +1.32 / +1.04 / +1.93 |
| boolean | 1405 | — / +0.21 / +0.16 | +0.79 / +0.63 / +1.19 |
| enumerative | 1920 | — / +0.35 / +0.73 | +0.74 / +0.60 / +1.13 |
| open-ended | 3858 | — / +0.16 / +0.20 | +0.62 / +0.29 / +0.76 |
| compare-contrast | 2220 | — / +0.47 / +0.89 | +0.95 / +0.81 / +1.59 |
| multi-hop | 1037 | — / +0.20 / +0.36 | +0.79 / +0.45 / +1.09 |
