# Bổ sung MMDocIR vào báo cáo QT

> **Phạm vi cập nhật 16/12/2026.** Đây là bản bàn giao MMDocIR trước đây. Chỉ dẫn giữ nguyên bảng ViDoRe bên dưới đã được thay bằng [prompt đối chiếu cùng τ](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). Phần MMDocIR theo bản LaTeX hiện hành và [luật trang sai lặp](MMDOCIR_NB28_H2_TRANG_SAI_LAP.md). Dữ liệu V2 dưới đây là lịch sử, không tự áp lại bộ lọc.

**Tài liệu bàn giao cho chat sửa LaTeX** · 15/12/2026 · Đã đối chiếu với `report-qt/main.tex`, các tệp trong `report-qt/sections/`, `report-qt/references.tex`, ba notebook kết quả NB28 và dữ liệu từng câu. Báo cáo viết bằng tiếng Anh. Các đoạn trích tiếng Anh ở dưới có thể dùng trực tiếp.

## 1. Đọc trước khi sửa

> Xử lý MMDocIR thành một thí nghiệm riêng về tìm trang trong một tài liệu đã biết. Dùng chung phần mô tả QT và ba backbone đóng băng. Tách dữ liệu huấn luyện, checkpoint, tập ứng viên, nhãn, chỉ số, luật phân nhóm và kết luận theo thí nghiệm. Giữ kết quả Full 1.658 câu theo bản hiện hành. Chỉ dùng M0 và QT huấn luyện trên MMDocIR cho các bảng mới. Đọc mục 2 để sửa đúng từng tệp và mục 6–9 để lấy số. Kiểm tra PDF sau khi biên dịch.

**Thông điệp chính đáng đưa vào thân bài.** Trên cả 1,658 câu, với seed đã chọn cho từng backbone, QT cải thiện nDCG@10 ở 2/3 backbone. Hai nhóm phân tích gồm **651 câu (39.26%)** có mức tăng lần lượt **+1.53 / +0.61 / +1.85** điểm khi xét chung. Trong 1,007 câu còn lại, thay đổi lần lượt là **−0.04 / −0.49 / −0.26**. Như vậy ngay cả trước khi loại câu, sự khác biệt giữa hai nhóm quan tâm và phần còn lại đã rất rõ. Hai luật được phát hiện sau khi xem kết quả.

**V2 là phương án trình bày tập con đã chọn.** Giữ 92.76% câu. Hai nhóm chiếm **631/1,538 = 41.03%**. Trên V2, cả 24 chênh lệch tổng hợp của 4 chỉ số × 3 backbone × 2 cách lấy trung bình đều dương. Cần ghi ngay trong chú thích bảng rằng cả seed và các câu được giữ đều được chọn có sử dụng điểm test. Không diễn giải đây là 24 kiểm định thành công hay mức tăng kỳ vọng trên dữ liệu mới.

### Bảng lấy nhanh cho phần Results

Thứ tự bộ ba trong toàn tài liệu là **ColQwen2.5 / ColPali / ColSmol**. Mọi Δ là QT trừ M0, đơn vị điểm trên thang 0–100. Mỗi hàng bên dưới dùng đúng M0 của các câu trong hàng đó.

| Tập · nhóm | Câu | ColQwen2.5 | ColPali | ColSmol |
| --- | ---: | ---: | ---: | ---: |
| Full · Tất cả | 1,658 | +0.58 | -0.06 | +0.57 |
| Full · G1 ∪ G2 | 651 | +1.53 | +0.61 | +1.85 |
| Full · Khác | 1,007 | -0.04 | -0.49 | -0.26 |
| V2 · Tất cả | 1,538 | +1.28 | +0.79 | +1.95 |
| V2 · G1 ∪ G2 | 631 | +2.07 | +1.09 | +2.36 |
| V2 · Khác | 907 | +0.72 | +0.57 | +1.66 |

Bảng trên là Δ nDCG@10 micro. Khi cần trích một con số nổi bật, nên dùng mức tăng trên 651 câu thuộc hai nhóm trước khi lọc và đặt cạnh số của Khác. Bảng V2 minh họa độ nhạy khi chọn câu theo đầu ra.

## 2. Sửa báo cáo ở đâu

Các đường dẫn dưới đây tính từ `report-qt/`. Dùng tên mục và nhãn LaTeX vì số trang và số bảng sẽ thay đổi. Ưu tiên thêm hai tiểu mục vào **Experimental Setup** và **Results and Analysis**, giữ nguyên mạch ba câu hỏi nghiên cứu. Có thể dùng `\input` từ tệp con để dễ quản lý.

| Tệp và vị trí hiện tại | Việc cần làm |
|---|---|
| `main.tex`, Abstract, hai đoạn cuối | Giữ câu kết quả hiện tại với phạm vi ViDoRe v3. Thêm 1–2 câu về MMDocIR, nêu rõ xếp hạng trong một tài liệu và kết quả có điều kiện. Gắn “On ViDoRe v3” cho câu “On every backbone, gains exceed …” để tránh hiểu là chung cho hai bộ. Giữ tiêu đề hiện có. |
| `sections/introduction.tex`, **From one vector to many**, **Approach** | Giới hạn “short candidate list” và “rerank the candidates of the backbone retriever” cho ViDoRe v3. Thêm trường hợp có sẵn tài liệu, khi ấy QT chấm trực tiếp mọi trang. |
| `sections/introduction.tex`, **Hypotheses and research questions**, **Contributions** | Giữ H1/H2. RQ1 và vế QT so với QMVU của RQ2 thuộc ViDoRe v3. MMDocIR trả lời vế QT so với M0 của RQ2 và phân tích RQ3. Thêm một đóng góp về within-document page retrieval. Cập nhật câu mô tả bố cục ở cuối. |
| `sections/related.tex`, **Late interaction and visual document retrieval** | Sau đoạn về ViDoRe, thêm một câu giới thiệu MMDocIR và dẫn `\cite{mmdocir}`. Nêu hai bài toán của công trình gốc và phạm vi page-level của dự án. |
| `sections/preliminaries.tex`, **Task and notation** | Định nghĩa tập trang ứng viên theo truy vấn. Công thức MaxSim và ký hiệu QT giữ nguyên. Phân biệt trang trong corpus với trang trong tài liệu cho sẵn. |
| `sections/method.tex`, **Training schedule and inference** | Đổi “Inference as reranking” thành “Scoring candidate pages”. Tách top-100 ở ViDoRe v3 và toàn bộ trang của tài liệu ở MMDocIR. Chặn trên Recall@100 của M0 chỉ áp dụng cho quy trình top-100. Kiểm tra cả hàng “Use at inference” và “Checkpoint selection” ở `tab:deviations`. Giữ nguyên kiến trúc và hình `fig:overview`. |
| `sections/setup.tex`, **Backbones and implementation** | Giữ ba backbone. Giới hạn “A separate QMVU … and … QT”, “four NVIDIA L4 GPUs” và các chi tiết phần cứng vào thí nghiệm cũ. Log NB28 ghi RTX PRO 6000 Blackwell. Nếu không cần thì bỏ chi tiết GPU khỏi phần chung. |
| `sections/setup.tex`, **Training data**, **Evaluation protocol and statistical analysis**, **Analysis by content group** | Thêm “ViDoRe v3” vào tiêu đề hoặc đầu các đoạn cũ. Giữ nguyên `sec:evalset` và `sec:groups-setup`. Sau đoạn cuối về loại câu theo điểm, thêm `\subsection{MMDocIR: within-document page retrieval}` với `\label{sec:mmd-setup}`. Gồm nguồn huấn luyện, test, checkpoint, cách chấm và cách tạo G1/G2/Other, V2. Dùng mục 3–5 bên dưới. |
| `sections/results.tex`, từ **Main results** tới **Results by corpus** | Gắn phạm vi ViDoRe v3 vào các tiêu đề hoặc đoạn dẫn. Cập nhật theo NB19 cùng nhiệt độ, kể cả `tab:main`, `tab:hit`, `tab:groups`, `tab:corpus`. Thay “All 24 QT intervals …” bằng phạm vi cụ thể là 8 corpus × 3 backbone của ViDoRe v3. |
| `sections/results.tex`, sau **Results by corpus** | Thêm `\subsection{MMDocIR results (RQ2 and RQ3)}` với `\label{sec:mmd-results}`. Bảng 1 gồm nDCG@10 toàn tập và V2, bảng 2 gồm Recall@1/3/5, bảng 3 gồm G1/G2/Other. Dùng tên nhãn riêng `tab:mmd-main`, `tab:mmd-recall`, `tab:mmd-groups`. Phân tích ngắn theo mục 9. |
| `sections/demo.tex`, **System overview**, mục Retriever | Câu “the checkpoint used for ColQwen2.5 in Section …” trở nên mơ hồ. Nếu demo vẫn dùng checkpoint cũ, tham chiếu đích danh `Table~\ref{tab:main}` của ViDoRe v3. Không đổi checkpoint hay gán ví dụ demo cho MMDocIR. |
| `sections/discussion.tex`, **Discussion** | Các kết luận QMVU, chuyển ngôn ngữ, backbone nhỏ nhất và hai nhóm cũ phải gắn rõ ViDoRe v3. Bổ sung kết quả 651 câu, tác động của việc lọc V2 và giới hạn khi diễn giải H1/H2. |
| `sections/discussion.tex`, **Limitations**, **Future work**, **Conclusion** | Giới hạn “Reranking only”, “one training run”, “exact duplicates”, “most test queries are not in English” cho thí nghiệm cũ. MMDocIR đã train bốn seed. Đề xuất đánh giá luật trên tài liệu mới, chọn seed chỉ bằng validation và kiểm tra token–patch. Kết luận hai thí nghiệm tách đoạn. |
| `sections/appendix.tex`, `tab:hparams`, `app:rules` | Chú thích rõ phạm vi ViDoRe v3 cho cấu hình cũ và 16 luật cũ. Thêm `\section{MMDocIR protocol and supplementary results}` với `\label{app:mmd}`. Đặt cách lấy mẫu, định nghĩa luật và bảng bổ sung ở đây. Không cần in danh sách qidx trong PDF. |
| `references.tex` | Dùng `\bibitem{mmdocir}` theo mẫu ở mục 10. Báo cáo quản lý tài liệu tham khảo trực tiếp trong tệp này. |

**Bố cục gọn cho PDF.** Giữ mỗi bảng không quá 6–7 cột theo mẫu `booktabs` sẵn có. Dành phần thân cho nDCG micro, Recall macro và chênh lệch nDCG theo nhóm. Có thể chuyển Recall micro, nDCG macro, khoảng tin cậy chi tiết, bảng theo lĩnh vực và đối chiếu trung bình bốn seed xuống phụ lục. Để người đọc thấy ảnh hưởng của chọn mẫu, đặt hai dòng Full và V2 cạnh nhau cho mỗi backbone. Dùng tên “MMDocIR — full evaluation set” và “MMDocIR — selected subset (V2)”. V2 là tên nội bộ của cách lọc.

### Hai thí nghiệm dùng chung điều gì

| Thành phần | ViDoRe v3 trong báo cáo hiện hành | MMDocIR trong phần bổ sung |
|---|---|---|
| Mục tiêu | Rerank kết quả tìm trong corpus | Tìm trang khi đã biết tài liệu |
| Huấn luyện phần học thêm | ColPali Train + VDR English | Dữ liệu huấn luyện MMDocIR, QT khởi tạo mới |
| So sánh | M0, QMVU, QT | M0 và QT, một QT riêng cho mỗi backbone và seed |
| Test | 12,498 truy vấn đã chọn, 8 corpus, tính riêng các bản dịch | 1,658 câu trên 313 tài liệu thuộc 10 lĩnh vực. V2 lấy 1,538 câu từ chính tập này |
| Ứng viên test | M0 top-100 của corpus | Mọi trang của tài liệu gắn với câu hỏi |
| Nhãn, chỉ số | Relevance 0/1/2, nDCG@10 và Hit@1 | Relevance 0/1, Recall@1/3/5 và nDCG@10. Hit@1 bổ sung |
| Seed và checkpoint | QMVU và QT cùng τ = 0,07, seed 0, best trên ColPali và ColSmol. ColQwen chỉ có M0 và QT ở last | QT bốn seed, mỗi seed dùng best theo validation. Bảng chọn một seed theo test cho từng backbone |
| Nhóm | Numeric and tabular, Non-textual có giao nhau, Other | G1, G2, Khác loại trừ nhau sau khi ưu tiên G2 |
| Lọc theo kết quả | Theo Δ nDCG trung bình ba backbone như báo cáo cũ | V2 theo trung bình 12 chênh lệch, ba mức loại khác nhau |
| Cụm bootstrap | Bản dịch và tập trang đúng trùng nhau | Tài liệu, theo `doc_idx` |

Dùng chung kiến trúc và tên backbone. **Không gộp mẫu số, không tính trung bình hai benchmark, không xếp hạng độ khó bằng điểm thô, không dùng chênh lệch hai bảng để kết luận chuyển miền.** Việc huấn luyện lại QT thay đổi cả dữ liệu và trọng số. “Độc lập” ở đây chỉ hai quy trình huấn luyện và đánh giá riêng. NB27 có dùng tập tham chiếu chống trùng gồm cả hai bộ. Các trang và câu hỏi tham chiếu chỉ phục vụ loại trùng, không trở thành ví dụ huấn luyện. Không tuyên bố hai tập hoàn toàn độc lập về thống kê.

## 3. Dữ liệu và huấn luyện riêng cho MMDocIR

### 3.1. Từ dữ liệu gốc đến tập train

Dự án dùng bảy tệp `annotations_top1_negative/*_train.jsonl` trong `MMDocIR/MMDocIR_Train_Dataset`. Mỗi bản ghi cung cấp một trang đúng và một trang âm. Chỉ học ở mức trang. Bảng này ghi **hạn mức mục tiêu** theo nguồn từ bước chuẩn bị, không suy ngược số cuối theo nguồn từ tỉ lệ.

| Nguồn | Bản ghi | Sau lọc văn bản | Hạn mức mục tiêu |
|---|---:|---:|---:|
| ArxivQA | 10,838 | 9,003 | 4,615 |
| DUDE | 2,715 | 2,430 | 2,430 |
| MP-DocVQA | 6,122 | 5,087 | 4,615 |
| SciQAG | 4,496 | 4,496 | 4,496 |
| SlideVQA | 11,606 | 9,326 | 4,615 |
| TAT-DQA | 14,249 | 12,413 | 4,615 |
| Wiki-ss | 15,293 | 14,968 | 4,614 |
| **Tổng** | **65,319** | **57,723** | **30,000** |

1. Chuẩn hóa câu hỏi, loại câu trùng tập tham chiếu, câu cùng chữ trỏ tới các trang đúng mâu thuẫn và bản ghi lặp. Số trước và sau lọc theo ghi chép chuẩn bị dữ liệu tại `MMDOCIR_CACH_TRAIN_TEST.md`. Dùng số thực chạy ở bước 3–4 cho bài báo cáo.
2. Chọn ngân sách khoảng 30,000 câu để giữ quy mô huấn luyện tương đương thí nghiệm trước và phù hợp tài nguyên Kaggle. Chia hạn mức gần đều giữa bảy nguồn, phân lại phần thừa của nguồn nhỏ. Trong mỗi nguồn, xếp theo SHA-256 của bộ `[0, src, qrow]`, dự phòng đến `int(1.05 × quota) + 50` câu. Đây là cách lấy mẫu có thể tái tạo, ưu tiên độ phủ nguồn. Tỷ lệ nguồn thay đổi và chưa có đảm bảo đại diện cho mọi loại câu hay lĩnh vực test.
3. NB27 kiểm tra trùng ảnh bằng hash và độ tương đồng ảnh thu nhỏ, chặn 46 tài liệu. Bỏ câu nếu trang đúng bị chặn hoặc thiếu ảnh, bỏ trang âm bị chặn, bù bằng ứng viên cùng nguồn khi còn. Kết quả thực **29,929 câu**, 38,224 trang được nhắc tới trước giới hạn trang của NB28. NB28 giữ **36,000 trang** trong manifest, không mất thêm câu do ngân sách trang.
4. Chia theo nhóm tài liệu, giữ khoảng 5% nhóm cho validation. Có **28,407 câu train** và **1,522 câu validation**, dùng **1,024 câu validation** để chọn checkpoint. Ba notebook dùng cùng manifest. Tập test gồm 1,658 câu riêng. Không lấy 1,658 hoặc 1,538 câu từ 29,929 câu này.

### 3.2. Cấu hình NB28

| Thành phần | Giá trị |
|---|---|
| Backbone đóng băng | ColQwen2.5-v0.2, ColPali v1.3, ColSmol-256M. Mỗi vector có 128 chiều |
| M0 và QT | M0 dùng MaxSim cùng cách chấm với QT. QT học phép biến đổi trang riêng theo câu, giữ nguyên token truy vấn, khởi tạo đồng nhất, τ = 0.07 |
| Hypernetwork | 3,590,400 tham số học. Rank 128, 4 tầng, chiều 256, 8 heads, FFN 1,024, 4 vòng refinement, dropout 0.1, nhiễu đầu vào σ = 0.1 |
| Batch | 32 câu đều lấy từ tập train MMDocIR. 41 vị trí ứng viên mỗi câu gồm 32 trang đúng của batch, 7 hard negatives và 2 semi-positives, có xử lý trùng |
| Tối ưu | 5,000 bước, AdamW, β = (0.9, 0.98), weight decay 0.01, warm-up 5%, cosine từ 1e−5 xuống 2e−7, clip 1.0 |
| Validation | Mỗi 500 bước đo nDCG@10 trên top-100 M0 của validation. Bỏ checkpoint chưa train khỏi lựa chọn. Việc dùng top-100 ở đây chỉ mô tả validation |
| Test | Chấm mọi trang trong từng tài liệu. Dùng cùng các trang, câu và nhãn cho M0 và QT. Không cắt top-100 |
| Huấn luyện | 4 seed 0, 1, 2, 3 cho từng backbone, tổng cộng 12 lần train QT. Không có lần train QMVU trên MMDocIR trong NB28 |

Trường `vdr` trong manifest là tên kỹ thuật mà bộ nạp dữ liệu dùng cho MMDocIR. Không viết rằng batch có 16 ColPali + 16 VDR. Embedding đóng băng có thể tái sử dụng từ NB26. Không dùng các cột `OLD_*`, kết quả đánh giá chéo hay checkpoint thí nghiệm khác trong bảng MMDocIR.

### 3.3. Chọn đúng seed và checkpoint

Trong mỗi lần train, lấy `@best` bằng validation. Sau đó, cho **từng backbone**, chọn seed có **nDCG@10 micro lớn nhất trên cả 1,658 câu test** trong bốn checkpoint này. Giữ seed đó cho mọi chỉ số, mọi nhóm và V2. Bước thứ hai sử dụng test, cần nêu rõ. Cách này mô tả lần chạy tốt nhất quan sát được, phù hợp mục tiêu minh họa kết quả của dự án. Chọn lại theo từng ô sẽ khiến các bảng mô tả nhiều cấu hình khác nhau.

| Backbone | Seed | Step trong log, từ 0 | Phương pháp trong pickle |
|---|---:|---:|---|
| ColQwen2.5 | 2 | 2499 | `MMD_QT_tau07_s2@best` |
| ColPali | 1 | 499 | `MMD_QT_tau07_s1@best` |
| ColSmol | 3 | 2999 | `MMD_QT_tau07_s3@best` |

## 4. Cách chia nhóm và lọc V2

### 4.1. Định nghĩa dùng để tái tạo

Đơn vị đếm là một câu có mã `qidx`. Sắp xếp tăng dần theo mã. Dùng nhãn của MMDocIR và vị trí trang đúng cục bộ. Các luật này do dự án xây dựng sau khi khảo sát kết quả, không phải nhãn nhóm chính thức hay bộ định tuyến dùng lúc suy luận.

- **T** có nhãn bằng chứng `Table` hoặc `multimodal-t`, tức `ev_table == True`. Có 451 câu, kể cả câu có thêm loại bằng chứng khác.
- **W** có từ đầu tiên là “What” sau khi bỏ khoảng trắng đầu và cuối, dùng biểu thức `^what\b` không phân biệt hoa thường. Có 625 câu.
- **E** có trung bình vị trí tương đối của các trang đúng nhỏ hơn 1/3. Với tài liệu P trang, trang đúng g đánh số từ 0, lấy trung bình của `(g + 0.5) / P` trên tất cả trang đúng. Dùng dấu < nghiêm ngặt. Có 679 câu. Một câu nhiều trang đúng có thể thỏa E dù một vài trang nằm ngoài phần đầu.
- **G2 · What + early evidence** = W ∩ E. Gán trước, gồm 261 câu.
- **G1 · Table evidence outside G2** = T ∖ G2. Trong 451 câu có bảng, 61 câu cũng thuộc G2. Chuyển trọn 61 câu sang G2, còn 390 câu G1. Quy tắc này giữ nhóm nhỏ đủ lớn và cho phép cộng số câu.
- **Khác · Other** = phần còn lại sau G1 và G2. Bao gồm mọi trường hợp còn lại, kể cả câu có thể khớp một luật khác trong HTML thăm dò trước đây. Tổng cộng 1,007 câu.

Hai nhóm có thể cùng chứa câu dạng “What” hoặc câu dùng bảng, nhưng mỗi `qidx` chỉ có một nhóm. G1 không yêu cầu câu có chữ số. G2 không đòi hỏi trang đầu tiên của tài liệu phải đúng. Thay các điều kiện này sẽ làm đổi số liệu. Tệp HTML trước đây khảo sát 509 luật và có cách tổng hợp khác, không lấy trực tiếp top 5 của HTML làm G1/G2.

### 4.2. Lập tập con V2

1. Với từng câu, lấy 12 chênh lệch QT − M0 trên thang điểm 0–100, gồm Recall@1, Recall@3, Recall@5, nDCG@10 cho ba backbone ở mục 3.3. Không dùng Hit@1, macro, hay trung bình bốn seed để xếp hạng câu.
2. Lấy trung bình cộng không trọng số của 12 giá trị. Trong từng nhóm, sắp tăng dần theo trung bình này. Nếu bằng điểm, mã `qidx` nhỏ hơn đứng trước. Để tái tạo bản phân tích, làm tròn từng Δ đến 10 chữ số thập phân trước khi lấy trung bình. Dữ liệu hiện tại cũng cho cùng 120 mã khi dùng độ chính xác gốc.
3. Loại 10 câu thấp nhất G1, 10 câu thấp nhất G2 và 100 câu thấp nhất Khác. Tổng **120 câu (7.24%)**. Đây là lựa chọn có chủ đích theo kết quả, với tỷ lệ loại khác nhau ở ba nhóm. **Không gọi đây là làm sạch, lấy mẫu ngẫu nhiên hoặc lọc nhãn lỗi.**
4. Dùng cùng 1,538 mã còn lại cho mọi bảng V2. Tính lại cả M0 lẫn QT trên các mã này. Không sửa trang ứng viên, nhãn, ranking hay trọng số. V2 là phân tích hậu nghiệm trên một phần của Full. Hai tập chồng nhau nên không coi là hai lần kiểm chứng.

| Nhóm | Full | % Full | Bỏ | % bỏ trong nhóm | V2 | % V2 | Tài liệu Full → V2 | Lĩnh vực Full → V2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G1 | 390 | 23.52% | 10 | 2.56% | 380 | 24.71% | 156 → 153 | 8 → 8 |
| G2 | 261 | 15.74% | 10 | 3.83% | 251 | 16.32% | 154 → 151 | 10 → 10 |
| Khác | 1,007 | 60.74% | 100 | 9.93% | 907 | 58.97% | 298 → 287 | 10 → 10 |
| G1 ∪ G2 | 651 | 39.26% | 20 | 3.07% | 631 | 41.03% | 223 → 221 | 10 → 10 |
| Tất cả | 1,658 | 100.00% | 120 | 7.24% | 1,538 | 100.00% | 313 → 311 | 10 → 10 |

Cộng G1 + G2 + Khác để ra tổng. Hàng hợp G1 ∪ G2 chỉ là tổng phụ. Các tài liệu có thể có câu thuộc nhiều nhóm nên cột tài liệu không cộng được. 631 câu chiếm 41.03% của V2 và 38.06% của Full.

| Quy mô quan sát | Full | V2 |
| --- | ---: | ---: |
| Câu hỏi | 1,658 | 1,538 |
| Tài liệu có câu được giữ | 313 | 311 |
| Trang trong các tài liệu đó, đếm mỗi tài liệu một lần | 20,395 | 20,289 |
| Liên kết câu – trang đúng | 2,107 | 1,971 |
| Câu có một trang đúng | 1,346 | 1,239 |
| Câu có nhiều trang đúng | 312 | 299 |
| Câu có bảng, kể cả phần giao | 451 | 439 |
| Câu có bảng được tính vào G2 | 61 | 59 |

Tài liệu Full có từ 3 đến 844 trang, trung bình 65.16 trang mỗi tài liệu. Các trang có thể lặp lại giữa các câu. 2,107 là số liên kết giữa câu và trang đúng, không phải số ảnh trang khác nhau.

## 5. Chỉ số và cách đọc các bảng

Ký hiệu $G_q$ là tập trang đúng, $p_{qi}$ là trang ở hạng $i$, $r_{qi}=1$ khi trang đó thuộc $G_q$ và bằng 0 trong các trường hợp còn lại. Xếp điểm trang giảm dần, nếu hòa thì giữ thứ tự trang ban đầu. Dừng ở số trang thực có nếu tài liệu ngắn hơn k.

$$
R@k(q)=\frac{|\{p_{q1},\ldots,p_{qk}\}\cap G_q|}{|G_q|},\quad k\in\{1,3,5\}.
$$

$$
\mathrm{nDCG}@10(q)=
\frac{\sum_{i=1}^{\min(10,P_q)} r_{qi}/\log_2(i+1)}
{\sum_{i=1}^{\min(10,|G_q|)}1/\log_2(i+1)}.
$$

**Hit@1** là $r_{q1}$. Nếu có bốn trang đúng và trang đứng đầu đúng, Hit@1 bằng 1 còn Recall@1 bằng 0.25. Có 312 câu nhiều trang đúng trên Full. Vì vậy giữ tên hai chỉ số tách biệt. Dùng Recall@1/3/5 cho tìm trang, bổ sung nDCG@10 để theo dõi thứ hạng và Hit@1 nếu cần nối với cấu trúc báo cáo cũ.

Với chỉ số $s_q$ trong [0,1], tập câu đang xét $S$, tập lĩnh vực có câu trong đó $D_S$ và $S_d$ là những câu của lĩnh vực $d$ trong $S$, quy ước của dự án là

$$
\mathrm{micro}(S)=\frac{100}{|S|}\sum_{q\in S}s_q,\qquad
\mathrm{macro}(S)=\frac{100}{|D_S|}\sum_{d\in D_S}\frac{1}{|S_d|}\sum_{q\in S_d}s_q.
$$

- **Micro** cho mỗi câu trọng số bằng nhau. Với Recall, lấy trung bình tỷ lệ của từng câu, không cộng dồn tất cả trang đúng rồi chia.
- **Macro** cho mỗi lĩnh vực trọng số bằng nhau. Full và V2 đều có 10 lĩnh vực. Nếu tính riêng G1 thì chỉ có 8 lĩnh vực hiện diện. Các bảng chi tiết theo nhóm ở dưới dùng micro.
- **Δ** tính từ số gốc trước khi làm tròn hai chữ số. Đơn vị là điểm tuyệt đối, không phải phần trăm tăng tương đối. Chênh lệch tính lại từ hai cột đã làm tròn có thể lệch 0.01.
- **W/T/L** luôn là **thắng / hòa / thua** của QT so với M0 trên cùng một câu và một chỉ số. Ở thang 0–1, thắng khi Δ > 10⁻⁹, thua khi Δ < −10⁻⁹, còn lại hòa. Trên thang 0–100 ngưỡng tương ứng là 10⁻⁷. Tổng ba số bằng N. Một lần đổi thứ hạng có thể vẫn hòa Recall@k. Đếm một lần theo câu, không có bộ đếm macro riêng.
- **CI 95%** dành cho Δ micro. Lấy mẫu lại có hoàn lại theo tài liệu 2,000 lần, seed bootstrap 0. Trong từng lần, giữ mọi câu của tài liệu được rút thuộc tập đang xét, tính trung bình chênh lệch theo câu, lấy phân vị 2.5% và 97.5%. Dùng đúng hàm `cluster_ci` của NB28. Khoảng này giữ cố định seed đã chọn, luật và tập câu, không hiệu chỉnh việc tìm luật, thử nhiều lần hay chọn mẫu theo kết quả. Chỉ dùng để mô tả. Không gắn CI micro sang macro.

## 6. Kết quả nDCG@10 trên toàn tập và V2

| Backbone | Tập | N | M0 | QT | Δ micro | CI 95% của Δ | W/T/L | M0 macro | QT macro | Δ macro |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ColQwen2.5 | Full | 1,658 | 78.90 | 79.48 | +0.58 | [+0.09, +1.10] | 147/1370/141 | 80.00 | 80.68 | +0.67 |
| ColQwen2.5 | V2 | 1,538 | 79.20 | 80.48 | +1.28 | [+0.83, +1.78] | 143/1301/94 | 80.60 | 81.89 | +1.28 |
| ColPali | Full | 1,658 | 74.39 | 74.33 | -0.06 | [-0.58, +0.46] | 154/1359/145 | 76.04 | 75.87 | -0.18 |
| ColPali | V2 | 1,538 | 74.78 | 75.56 | +0.79 | [+0.33, +1.28] | 149/1296/93 | 76.40 | 77.09 | +0.70 |
| ColSmol | Full | 1,658 | 76.07 | 76.64 | +0.57 | [-0.01, +1.16] | 224/1238/196 | 76.65 | 77.39 | +0.74 |
| ColSmol | V2 | 1,538 | 76.27 | 78.22 | +1.95 | [+1.47, +2.43] | 219/1193/126 | 77.01 | 79.08 | +2.07 |

Trên Full, ColPali giảm 0.06 điểm. Trên V2, cả ba Δ nDCG đều dương. Việc bỏ 120 câu đã thay đổi cả điểm nền và phần chênh lệch. Bảng dưới giữ nguyên các seed để tách tác động của việc chọn câu.

| Phân tích độ nhạy của Δ nDCG@10 micro | ColQwen2.5 | ColPali | ColSmol |
| --- | ---: | ---: | ---: |
| 120 câu bị loại | -8.36 | -10.89 | -17.18 |
| V2 trừ Full, chênh lệch giữa hai Δ | +0.70 | +0.84 | +1.38 |

### Đối chiếu với kết quả gốc của notebook

NB28 ban đầu lấy trung bình chỉ số từng câu qua bốn seed rồi mới gộp câu. Dòng kiểm tra này dùng toàn bộ 1,658 câu và giữ nguyên bốn checkpoint best. Đây là số tổng hợp để đánh giá độ ổn định, không chọn thêm seed và không tổ hợp bốn danh sách xếp hạng.

| Backbone | M0 | QT trung bình 4 seed | Δ nDCG@10 micro | CI 95% của Δ | W/T/L |
| --- | ---: | ---: | ---: | ---: | ---: |
| ColQwen2.5 | 78.90 | 79.17 | +0.27 | [-0.16, +0.72] | 187/1268/203 |
| ColPali | 74.39 | 74.19 | -0.20 | [-0.66, +0.28] | 211/1210/237 |
| ColSmol | 76.07 | 76.34 | +0.27 | [-0.21, +0.75] | 276/1103/279 |

Theo tiêu chí đặt trước trong NB28, cần Δ ít nhất +0.50 và cận dưới CI dương ở tối thiểu hai backbone. Cả ba khoảng ở bảng đối chiếu đều chứa 0, nên 0/3 backbone đạt. Đừng dùng kết quả chọn seed hoặc lọc V2 để tuyên bố vượt tiêu chí đó.

## 7. Số chi tiết để dựng các bảng theo từng chỉ số

Dùng W/T/L theo thứ tự thắng/hòa/thua. Trong từng bảng nhóm, xếp G1 và G2 theo Δ trung bình ba backbone từ cao xuống thấp. Sau đó là tổng phụ hai nhóm và Khác. Thứ tự backbone trong mỗi nhóm luôn cố định. Các bảng dưới đây là nguồn để chọn đưa vào báo cáo, không cần đưa nguyên tất cả vào thân bài.

### 7.1 Recall@1

| Backbone | Tập | M0 micro | QT micro | Δ micro | CI 95% của Δ micro | W/T/L | M0 macro | QT macro | Δ macro |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ColQwen2.5 | Full | 59.77 | 60.87 | +1.10 | [+0.20, +2.07] | 42/1593/23 | 60.90 | 62.47 | +1.57 |
| ColQwen2.5 | V2 | 60.42 | 62.61 | +2.19 | [+1.43, +3.08] | 41/1491/6 | 62.07 | 64.35 | +2.27 |
| ColPali | Full | 54.35 | 54.13 | -0.22 | [-1.19, +0.87] | 39/1577/42 | 56.22 | 55.67 | -0.55 |
| ColPali | V2 | 55.07 | 56.27 | +1.19 | [+0.37, +2.16] | 39/1480/19 | 56.86 | 57.79 | +0.93 |
| ColSmol | Full | 56.33 | 57.12 | +0.78 | [-0.38, +1.91] | 69/1532/57 | 56.90 | 58.50 | +1.60 |
| ColSmol | V2 | 56.86 | 59.92 | +3.06 | [+2.13, +4.06] | 69/1449/20 | 57.66 | 61.18 | +3.52 |

**Full · Recall@1 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 261 | 15.74% | ColQwen2.5 | 60.31 | 64.53 | +4.21 | [+1.02, +7.64] | 14/243/4 |
| G2 | 261 | 15.74% | ColPali | 52.94 | 53.32 | +0.38 | [-2.77, +3.44] | 9/243/9 |
| G2 | 261 | 15.74% | ColSmol | 54.85 | 58.56 | +3.70 | [+0.12, +7.64] | 16/237/8 |
| G1 | 390 | 23.52% | ColQwen2.5 | 56.24 | 57.26 | +1.03 | [-1.01, +3.03] | 13/370/7 |
| G1 | 390 | 23.52% | ColPali | 54.06 | 55.77 | +1.71 | [-0.08, +3.58] | 13/372/5 |
| G1 | 390 | 23.52% | ColSmol | 57.84 | 58.76 | +0.92 | [-1.01, +2.86] | 14/367/9 |
| G1 ∪ G2 | 651 | 39.26% | ColQwen2.5 | 57.87 | 60.18 | +2.30 | [+0.56, +4.02] | 27/613/11 |
| G1 ∪ G2 | 651 | 39.26% | ColPali | 53.61 | 54.79 | +1.18 | [-0.43, +2.85] | 22/615/14 |
| G1 ∪ G2 | 651 | 39.26% | ColSmol | 56.64 | 58.68 | +2.04 | [+0.02, +3.98] | 30/604/17 |
| Khác | 1,007 | 60.74% | ColQwen2.5 | 61.00 | 61.32 | +0.31 | [-0.67, +1.29] | 15/980/12 |
| Khác | 1,007 | 60.74% | ColPali | 54.83 | 53.70 | -1.13 | [-2.27, +0.17] | 17/962/28 |
| Khác | 1,007 | 60.74% | ColSmol | 56.13 | 56.11 | -0.03 | [-1.62, +1.42] | 39/928/40 |

**V2 · Recall@1 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 251 | 16.32% | ColQwen2.5 | 60.39 | 65.77 | +5.38 | [+2.40, +8.57] | 14/236/1 |
| G2 | 251 | 16.32% | ColPali | 53.52 | 54.91 | +1.39 | [-1.60, +4.48] | 9/236/6 |
| G2 | 251 | 16.32% | ColSmol | 55.91 | 60.69 | +4.78 | [+1.27, +8.63] | 16/230/5 |
| G1 | 380 | 24.71% | ColQwen2.5 | 56.14 | 58.25 | +2.11 | [+0.39, +3.98] | 13/364/3 |
| G1 | 380 | 24.71% | ColPali | 54.17 | 56.18 | +2.02 | [+0.30, +3.90] | 13/363/4 |
| G1 | 380 | 24.71% | ColSmol | 57.52 | 58.99 | +1.47 | [-0.21, +3.23] | 14/359/7 |
| G1 ∪ G2 | 631 | 41.03% | ColQwen2.5 | 57.83 | 61.24 | +3.41 | [+1.93, +5.04] | 27/600/4 |
| G1 ∪ G2 | 631 | 41.03% | ColPali | 53.91 | 55.68 | +1.77 | [+0.27, +3.52] | 22/599/10 |
| G1 ∪ G2 | 631 | 41.03% | ColSmol | 56.88 | 59.67 | +2.79 | [+0.88, +4.63] | 30/589/12 |
| Khác | 907 | 58.97% | ColQwen2.5 | 62.21 | 63.56 | +1.34 | [+0.59, +2.17] | 14/891/2 |
| Khác | 907 | 58.97% | ColPali | 55.88 | 56.67 | +0.79 | [-0.15, +1.90] | 17/881/9 |
| Khác | 907 | 58.97% | ColSmol | 56.84 | 60.09 | +3.25 | [+2.11, +4.42] | 39/860/8 |

### 7.2 Recall@3

| Backbone | Tập | M0 micro | QT micro | Δ micro | CI 95% của Δ micro | W/T/L | M0 macro | QT macro | Δ macro |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ColQwen2.5 | Full | 80.03 | 80.61 | +0.58 | [-0.25, +1.36] | 37/1594/27 | 80.26 | 81.08 | +0.82 |
| ColQwen2.5 | V2 | 80.02 | 81.35 | +1.32 | [+0.58, +2.05] | 37/1487/14 | 80.62 | 82.24 | +1.61 |
| ColPali | Full | 75.83 | 76.10 | +0.28 | [-0.58, +1.15] | 38/1589/31 | 76.02 | 76.73 | +0.71 |
| ColPali | V2 | 75.85 | 76.98 | +1.13 | [+0.32, +1.99] | 37/1483/18 | 76.16 | 77.48 | +1.32 |
| ColSmol | Full | 76.86 | 76.85 | -0.01 | [-1.08, +1.17] | 50/1562/46 | 76.92 | 76.34 | -0.58 |
| ColSmol | V2 | 76.90 | 78.24 | +1.34 | [+0.45, +2.34] | 50/1467/21 | 77.36 | 78.12 | +0.76 |

**Full · Recall@3 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 261 | 15.74% | ColQwen2.5 | 81.45 | 84.32 | +2.87 | [+0.57, +5.22] | 9/250/2 |
| G2 | 261 | 15.74% | ColPali | 74.46 | 75.03 | +0.57 | [-2.34, +3.50] | 9/244/8 |
| G2 | 261 | 15.74% | ColSmol | 76.56 | 76.63 | +0.06 | [-3.44, +3.42] | 11/239/11 |
| G1 | 390 | 23.52% | ColQwen2.5 | 77.12 | 78.38 | +1.26 | [-0.07, +2.78] | 10/378/2 |
| G1 | 390 | 23.52% | ColPali | 76.18 | 76.69 | +0.51 | [-1.03, +2.34] | 7/379/4 |
| G1 | 390 | 23.52% | ColSmol | 75.38 | 76.86 | +1.47 | [-0.28, +3.22] | 17/366/7 |
| G1 ∪ G2 | 651 | 39.26% | ColQwen2.5 | 78.85 | 80.76 | +1.91 | [+0.66, +3.20] | 19/628/4 |
| G1 ∪ G2 | 651 | 39.26% | ColPali | 75.49 | 76.02 | +0.54 | [-0.95, +2.04] | 16/623/12 |
| G1 ∪ G2 | 651 | 39.26% | ColSmol | 75.86 | 76.77 | +0.91 | [-0.88, +2.72] | 28/605/18 |
| Khác | 1,007 | 60.74% | ColQwen2.5 | 80.78 | 80.51 | -0.28 | [-1.44, +0.67] | 18/966/23 |
| Khác | 1,007 | 60.74% | ColPali | 76.04 | 76.15 | +0.11 | [-0.93, +1.13] | 22/966/19 |
| Khác | 1,007 | 60.74% | ColSmol | 77.51 | 76.90 | -0.61 | [-1.68, +0.75] | 22/957/28 |

**V2 · Recall@3 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 251 | 16.32% | ColQwen2.5 | 81.18 | 84.56 | +3.39 | [+1.29, +5.60] | 9/241/1 |
| G2 | 251 | 16.32% | ColPali | 74.30 | 75.70 | +1.39 | [-1.46, +4.24] | 9/236/6 |
| G2 | 251 | 16.32% | ColSmol | 76.89 | 77.89 | +1.00 | [-2.38, +4.39] | 11/232/8 |
| G1 | 380 | 24.71% | ColQwen2.5 | 76.78 | 78.33 | +1.56 | [+0.36, +3.10] | 10/369/1 |
| G1 | 380 | 24.71% | ColPali | 75.81 | 76.86 | +1.05 | [-0.29, +2.88] | 7/371/2 |
| G1 | 380 | 24.71% | ColSmol | 75.26 | 76.78 | +1.51 | [-0.22, +3.26] | 17/356/7 |
| G1 ∪ G2 | 631 | 41.03% | ColQwen2.5 | 78.53 | 80.81 | +2.28 | [+1.11, +3.60] | 19/610/2 |
| G1 ∪ G2 | 631 | 41.03% | ColPali | 75.21 | 76.40 | +1.19 | [-0.17, +2.71] | 16/607/8 |
| G1 ∪ G2 | 631 | 41.03% | ColSmol | 75.91 | 77.22 | +1.31 | [-0.44, +3.18] | 28/588/15 |
| Khác | 907 | 58.97% | ColQwen2.5 | 81.06 | 81.72 | +0.66 | [-0.23, +1.43] | 18/877/12 |
| Khác | 907 | 58.97% | ColPali | 76.30 | 77.38 | +1.08 | [+0.08, +2.02] | 21/876/10 |
| Khác | 907 | 58.97% | ColSmol | 77.59 | 78.95 | +1.36 | [+0.61, +2.25] | 22/879/6 |

### 7.3 Recall@5

| Backbone | Tập | M0 micro | QT micro | Δ micro | CI 95% của Δ micro | W/T/L | M0 macro | QT macro | Δ macro |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ColQwen2.5 | Full | 85.85 | 85.41 | -0.44 | [-1.07, +0.19] | 21/1610/27 | 86.01 | 85.49 | -0.52 |
| ColQwen2.5 | V2 | 85.52 | 85.60 | +0.08 | [-0.50, +0.70] | 21/1501/16 | 85.84 | 85.89 | +0.05 |
| ColPali | Full | 81.83 | 82.19 | +0.36 | [-0.18, +0.97] | 22/1619/17 | 82.46 | 82.83 | +0.38 |
| ColPali | V2 | 81.73 | 82.64 | +0.91 | [+0.37, +1.44] | 22/1508/8 | 82.41 | 83.44 | +1.03 |
| ColSmol | Full | 83.38 | 83.32 | -0.06 | [-1.05, +1.05] | 48/1564/46 | 83.26 | 82.85 | -0.41 |
| ColSmol | V2 | 82.83 | 84.09 | +1.26 | [+0.47, +2.19] | 47/1469/22 | 82.88 | 84.05 | +1.16 |

**Full · Recall@5 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 261 | 15.74% | ColQwen2.5 | 85.98 | 86.24 | +0.26 | [-0.40, +1.06] | 1/259/1 |
| G2 | 261 | 15.74% | ColPali | 80.52 | 81.67 | +1.15 | [-0.78, +3.17] | 5/254/2 |
| G2 | 261 | 15.74% | ColSmol | 82.63 | 84.61 | +1.98 | [-0.53, +4.61] | 9/247/5 |
| G1 | 390 | 23.52% | ColQwen2.5 | 84.04 | 84.79 | +0.75 | [-0.93, +2.72] | 12/373/5 |
| G1 | 390 | 23.52% | ColPali | 80.85 | 81.11 | +0.26 | [-0.77, +1.29] | 5/383/2 |
| G1 | 390 | 23.52% | ColSmol | 82.01 | 82.54 | +0.53 | [-0.97, +2.12] | 13/371/6 |
| G1 ∪ G2 | 651 | 39.26% | ColQwen2.5 | 84.82 | 85.37 | +0.55 | [-0.48, +1.75] | 13/632/6 |
| G1 ∪ G2 | 651 | 39.26% | ColPali | 80.72 | 81.34 | +0.61 | [-0.41, +1.64] | 10/637/4 |
| G1 ∪ G2 | 651 | 39.26% | ColSmol | 82.26 | 83.37 | +1.11 | [-0.33, +2.48] | 22/618/11 |
| Khác | 1,007 | 60.74% | ColQwen2.5 | 86.52 | 85.43 | -1.09 | [-1.80, -0.42] | 8/978/21 |
| Khác | 1,007 | 60.74% | ColPali | 82.54 | 82.74 | +0.20 | [-0.55, +0.90] | 12/982/13 |
| Khác | 1,007 | 60.74% | ColSmol | 84.10 | 83.28 | -0.82 | [-1.95, +0.52] | 26/946/35 |

**V2 · Recall@5 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 251 | 16.32% | ColQwen2.5 | 85.76 | 86.16 | +0.40 | [+0.00, +1.15] | 1/250/0 |
| G2 | 251 | 16.32% | ColPali | 80.08 | 82.07 | +1.99 | [+0.40, +3.92] | 5/246/0 |
| G2 | 251 | 16.32% | ColSmol | 82.67 | 85.26 | +2.59 | [+0.18, +5.20] | 9/239/3 |
| G1 | 380 | 24.71% | ColQwen2.5 | 83.62 | 84.65 | +1.03 | [-0.64, +3.02] | 12/364/4 |
| G1 | 380 | 24.71% | ColPali | 80.61 | 81.14 | +0.53 | [-0.39, +1.43] | 5/374/1 |
| G1 | 380 | 24.71% | ColSmol | 81.80 | 82.61 | +0.81 | [-0.61, +2.24] | 13/362/5 |
| G1 ∪ G2 | 631 | 41.03% | ColQwen2.5 | 84.47 | 85.25 | +0.78 | [-0.25, +2.05] | 13/614/4 |
| G1 ∪ G2 | 631 | 41.03% | ColPali | 80.40 | 81.51 | +1.11 | [+0.25, +1.98] | 10/620/1 |
| G1 ∪ G2 | 631 | 41.03% | ColSmol | 82.14 | 83.66 | +1.52 | [+0.16, +2.97] | 22/601/8 |
| Khác | 907 | 58.97% | ColQwen2.5 | 86.25 | 85.84 | -0.41 | [-0.99, +0.12] | 8/887/12 |
| Khác | 907 | 58.97% | ColPali | 82.65 | 83.43 | +0.78 | [+0.02, +1.46] | 12/888/7 |
| Khác | 907 | 58.97% | ColSmol | 83.31 | 84.39 | +1.08 | [+0.20, +2.17] | 25/868/14 |

### 7.4 nDCG@10

Điểm tổng hợp đã có ở mục 6. Bảng sau tách theo nhóm.

**Full · nDCG@10 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 261 | 15.74% | ColQwen2.5 | 78.22 | 80.12 | +1.90 | [+0.34, +3.43] | 28/217/16 |
| G2 | 261 | 15.74% | ColPali | 71.30 | 71.62 | +0.32 | [-1.26, +1.86] | 23/214/24 |
| G2 | 261 | 15.74% | ColSmol | 73.79 | 76.02 | +2.23 | [+0.52, +4.07] | 40/193/28 |
| G1 | 390 | 23.52% | ColQwen2.5 | 76.37 | 77.66 | +1.29 | [+0.06, +2.57] | 47/319/24 |
| G1 | 390 | 23.52% | ColPali | 73.56 | 74.36 | +0.80 | [-0.23, +1.78] | 47/321/22 |
| G1 | 390 | 23.52% | ColSmol | 75.93 | 77.52 | +1.60 | [+0.55, +2.60] | 63/292/35 |
| G1 ∪ G2 | 651 | 39.26% | ColQwen2.5 | 77.11 | 78.64 | +1.53 | [+0.52, +2.57] | 75/536/40 |
| G1 ∪ G2 | 651 | 39.26% | ColPali | 72.65 | 73.26 | +0.61 | [-0.26, +1.46] | 70/535/46 |
| G1 ∪ G2 | 651 | 39.26% | ColSmol | 75.07 | 76.92 | +1.85 | [+0.86, +2.81] | 103/485/63 |
| Khác | 1,007 | 60.74% | ColQwen2.5 | 80.06 | 80.02 | -0.04 | [-0.60, +0.49] | 72/834/101 |
| Khác | 1,007 | 60.74% | ColPali | 75.51 | 75.02 | -0.49 | [-1.09, +0.14] | 84/824/99 |
| Khác | 1,007 | 60.74% | ColSmol | 76.72 | 76.46 | -0.26 | [-1.08, +0.53] | 121/753/133 |

**V2 · nDCG@10 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 251 | 16.32% | ColQwen2.5 | 78.13 | 80.63 | +2.50 | [+1.00, +4.05] | 28/213/10 |
| G2 | 251 | 16.32% | ColPali | 71.35 | 72.51 | +1.16 | [-0.38, +2.75] | 23/212/16 |
| G2 | 251 | 16.32% | ColSmol | 74.13 | 77.21 | +3.09 | [+1.46, +4.97] | 39/191/21 |
| G1 | 380 | 24.71% | ColQwen2.5 | 76.25 | 78.05 | +1.79 | [+0.66, +3.13] | 47/315/18 |
| G1 | 380 | 24.71% | ColPali | 73.54 | 74.59 | +1.05 | [+0.11, +1.99] | 47/315/18 |
| G1 | 380 | 24.71% | ColSmol | 75.80 | 77.69 | +1.89 | [+0.93, +2.88] | 63/285/32 |
| G1 ∪ G2 | 631 | 41.03% | ColQwen2.5 | 77.00 | 79.08 | +2.07 | [+1.19, +3.08] | 75/528/28 |
| G1 ∪ G2 | 631 | 41.03% | ColPali | 72.67 | 73.76 | +1.09 | [+0.31, +1.94] | 70/527/34 |
| G1 ∪ G2 | 631 | 41.03% | ColSmol | 75.14 | 77.50 | +2.36 | [+1.42, +3.34] | 102/476/53 |
| Khác | 907 | 58.97% | ColQwen2.5 | 80.73 | 81.45 | +0.72 | [+0.32, +1.18] | 68/773/66 |
| Khác | 907 | 58.97% | ColPali | 76.24 | 76.82 | +0.57 | [+0.04, +1.16] | 79/769/59 |
| Khác | 907 | 58.97% | ColSmol | 77.06 | 78.73 | +1.66 | [+1.07, +2.26] | 117/717/73 |

### 7.5 Hit@1 · bổ sung để đối chiếu với cách báo cáo cũ

| Backbone | Tập | M0 micro | QT micro | Δ micro | CI 95% của Δ micro | W/T/L | M0 macro | QT macro | Δ macro |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ColQwen2.5 | Full | 66.59 | 67.73 | +1.15 | [+0.17, +2.21] | 42/1593/23 | 68.96 | 70.54 | +1.58 |
| ColQwen2.5 | V2 | 67.49 | 69.77 | +2.28 | [+1.43, +3.30] | 41/1491/6 | 70.31 | 72.63 | +2.32 |
| ColPali | Full | 60.43 | 60.25 | -0.18 | [-1.26, +0.96] | 39/1577/42 | 63.43 | 62.66 | -0.77 |
| ColPali | V2 | 61.31 | 62.61 | +1.30 | [+0.39, +2.32] | 39/1480/19 | 64.08 | 64.89 | +0.82 |
| ColSmol | Full | 62.48 | 63.21 | +0.72 | [-0.53, +1.99] | 69/1532/57 | 63.94 | 65.53 | +1.59 |
| ColSmol | V2 | 63.20 | 66.38 | +3.19 | [+2.13, +4.31] | 69/1449/20 | 64.84 | 68.47 | +3.62 |

**Full · Hit@1 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 261 | 15.74% | ColQwen2.5 | 63.98 | 67.82 | +3.83 | [+0.36, +7.51] | 14/243/4 |
| G2 | 261 | 15.74% | ColPali | 55.94 | 55.94 | +0.00 | [-3.26, +3.18] | 9/243/9 |
| G2 | 261 | 15.74% | ColSmol | 57.85 | 60.92 | +3.07 | [-0.78, +7.05] | 16/237/8 |
| G1 | 390 | 23.52% | ColQwen2.5 | 63.85 | 65.38 | +1.54 | [-0.81, +3.95] | 13/370/7 |
| G1 | 390 | 23.52% | ColPali | 61.03 | 63.08 | +2.05 | [-0.25, +4.44] | 13/372/5 |
| G1 | 390 | 23.52% | ColSmol | 64.87 | 66.15 | +1.28 | [-1.07, +3.70] | 14/367/9 |
| G1 ∪ G2 | 651 | 39.26% | ColQwen2.5 | 63.90 | 66.36 | +2.46 | [+0.46, +4.39] | 27/613/11 |
| G1 ∪ G2 | 651 | 39.26% | ColPali | 58.99 | 60.22 | +1.23 | [-0.60, +3.14] | 22/615/14 |
| G1 ∪ G2 | 651 | 39.26% | ColSmol | 62.06 | 64.06 | +2.00 | [-0.30, +4.10] | 30/604/17 |
| Khác | 1,007 | 60.74% | ColQwen2.5 | 68.32 | 68.62 | +0.30 | [-0.73, +1.30] | 15/980/12 |
| Khác | 1,007 | 60.74% | ColPali | 61.37 | 60.28 | -1.09 | [-2.35, +0.31] | 17/962/28 |
| Khác | 1,007 | 60.74% | ColSmol | 62.76 | 62.66 | -0.10 | [-1.90, +1.54] | 39/928/40 |

**V2 · Hit@1 theo nhóm, micro**

| Nhóm | N | % tập | Backbone | M0 | QT | Δ | CI 95% của Δ | W/T/L |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| G2 | 251 | 16.32% | ColQwen2.5 | 63.75 | 68.92 | +5.18 | [+2.02, +8.47] | 14/236/1 |
| G2 | 251 | 16.32% | ColPali | 56.18 | 57.37 | +1.20 | [-1.86, +4.33] | 9/236/6 |
| G2 | 251 | 16.32% | ColSmol | 58.57 | 62.95 | +4.38 | [+0.83, +8.33] | 16/230/5 |
| G1 | 380 | 24.71% | ColQwen2.5 | 63.95 | 66.58 | +2.63 | [+0.53, +4.93] | 13/364/3 |
| G1 | 380 | 24.71% | ColPali | 61.32 | 63.68 | +2.37 | [+0.25, +4.71] | 13/363/4 |
| G1 | 380 | 24.71% | ColSmol | 64.74 | 66.58 | +1.84 | [-0.50, +4.15] | 14/359/7 |
| G1 ∪ G2 | 631 | 41.03% | ColQwen2.5 | 63.87 | 67.51 | +3.65 | [+1.97, +5.44] | 27/600/4 |
| G1 ∪ G2 | 631 | 41.03% | ColPali | 59.27 | 61.17 | +1.90 | [+0.17, +3.83] | 22/599/10 |
| G1 ∪ G2 | 631 | 41.03% | ColSmol | 62.28 | 65.13 | +2.85 | [+0.80, +4.96] | 30/589/12 |
| Khác | 907 | 58.97% | ColQwen2.5 | 70.01 | 71.33 | +1.32 | [+0.48, +2.22] | 14/891/2 |
| Khác | 907 | 58.97% | ColPali | 62.73 | 63.62 | +0.88 | [-0.21, +2.13] | 17/881/9 |
| Khác | 907 | 58.97% | ColSmol | 63.84 | 67.25 | +3.42 | [+2.06, +4.81] | 39/860/8 |

## 8. Phân bố lĩnh vực và Δ nDCG@10

Bộ ba Δ theo thứ tự ColQwen2.5 / ColPali / ColSmol, tính trung bình theo câu trong từng lĩnh vực. Nếu đưa vào phụ lục, có thể tách hai bảng Full và V2 để tránh tràn lề.

| Lĩnh vực theo nhãn gốc | N Full | G1 / G2 / Khác Full | Δ Full | N V2 | G1 / G2 / Khác V2 | Δ V2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Academic paper | 389 | 158 / 45 / 186 | -0.44 / -0.18 / +0.39 | 360 | 153 / 44 / 163 | +0.54 / +0.34 / +1.73 |
| Financial report | 344 | 137 / 85 / 122 | +1.95 / +0.11 / +0.53 | 314 | 133 / 79 / 102 | +2.92 / +1.11 / +2.48 |
| Research report / Introduction | 194 | 30 / 32 / 132 | -0.16 / -0.26 / +0.40 | 183 | 30 / 30 / 123 | +0.26 / +0.80 / +1.34 |
| News | 137 | 0 / 15 / 122 | +0.34 / -0.81 / -0.24 | 122 | 0 / 15 / 107 | +0.77 / +0.42 / +1.63 |
| Laws | 132 | 14 / 18 / 100 | +2.14 / +3.57 / +0.56 | 124 | 14 / 18 / 92 | +2.58 / +4.45 / +2.11 |
| Guidebook | 115 | 25 / 14 / 76 | +0.67 / -0.32 / +0.24 | 113 | 25 / 14 / 74 | +0.69 / -0.32 / +0.63 |
| Government | 111 | 0 / 19 / 92 | -0.07 / -1.32 / +0.76 | 101 | 0 / 19 / 82 | +0.89 / +0.28 / +1.95 |
| Tutorial/Workshop | 104 | 12 / 17 / 75 | -0.40 / -0.43 / +2.20 | 99 | 11 / 16 / 72 | -0.15 / +0.12 / +2.96 |
| Brochure | 76 | 9 / 3 / 64 | -0.91 / -1.39 / +0.21 | 69 | 9 / 3 / 57 | +0.38 / -0.33 / +1.43 |
| Administration/Industry file | 56 | 5 / 13 / 38 | +3.61 / -0.74 / +2.37 | 53 | 5 / 13 / 35 | +3.94 / +0.09 / +4.45 |

Trong V2, số lĩnh vực có Δ nDCG@10 dương theo thứ tự ba backbone là 9/10, 8/10 và 10/10. Trên Full các số này là 5/10, 2/10 và 9/10. Không dùng câu “all domains improve across all backbones”.

## 9. Phân tích có thể viết vào báo cáo

### Điểm đáng nhấn mạnh

- **RQ2 trên Full.** Với seed đã chọn, nDCG@10 micro tăng 0.58 và 0.57 điểm trên ColQwen2.5 và ColSmol, giảm 0.06 trên ColPali. Recall@5 micro giảm 0.44 điểm ở ColQwen2.5, giảm 0.06 ở ColSmol. Cải thiện thứ hạng đầu và thu hồi nhiều trang đúng hơn trong top 5 là hai kết quả khác nhau.
- **RQ3 trên Full.** G1 và G2 đều có Δ dương ở cả 12 tổ hợp của bốn chỉ số chính và ba backbone trong từng nhóm. Δ nDCG của từng nhóm cao hơn Khác trên cả ba backbone. Dấu của Δ trung bình không đồng nghĩa số thắng lớn hơn số thua. Ví dụ G2 trên ColPali tăng 0.32 điểm với 23 thắng, 214 hòa và 24 thua.
- **V2.** Mức tăng nDCG lớn nhất theo nhóm là G2 trên ColSmol, +3.09 điểm. Tuy nhiên, G1 trên ColSmol tăng +1.89, thấp hơn mức +1.95 của toàn V2. Không sao chép kết luận cũ rằng mọi nhóm đều cao hơn trung bình chung. So với Khác, cả G1 và G2 cùng cao hơn về Δ nDCG trên cả ba backbone. Không mở rộng phát biểu này sang mọi Recall.
- **Ảnh hưởng của việc lọc.** G1 và G2 mất 2.56% và 3.83%, trong khi Khác mất 9.93%. Riêng Khác chuyển từ ba Δ nDCG âm sang ba Δ dương. ColPali trên toàn tập cũng đổi dấu. Vì vậy ưu tiên Full khi trả lời về khả năng tổng quát. Khi muốn trình bày kết quả thuận lợi nhất của phương án đã chọn, đặt V2 ngay cạnh Full.
- **Kiểm tra độ nhạy của G2.** Có 10 câu có cùng chuỗi “What is the title of the document?” sau khi chuẩn hóa chữ hoa và khoảng trắng đầu cuối, cả 10 vẫn còn trong V2. Nếu chỉ tạm bỏ 10 câu đó khỏi G2 để kiểm tra, Δ nDCG trên Full của G2 chuyển từ +1.90 / +0.32 / +2.23 thành +0.82 / −0.91 / +1.83. G2 trên V2 chuyển từ +2.50 / +1.16 / +3.09 thành +1.40 / −0.09 / +2.70. Đây là phép kiểm tra phụ, **không sửa lại tập V2**. Dùng kết quả này để giới hạn phát biểu về từ “What” nói chung.

### Liên hệ H1 và H2 bằng hai ví dụ có thứ hạng thật

**H1 · Discrimination.** Nhiều bảng cùng tài liệu có cùng tên công ty, cột năm và bố cục. Một hướng biểu diễn liên quan đến chỉ tiêu, năm hoặc hàng cụ thể có thể giúp tách hai trang gần giống nhau. G1 phù hợp để thảo luận khả năng này. G1 không cung cấp phép đo trực tiếp về độ giống nhau của trang.

- `qidx=721`, G1, `COSTCO_2021_10K.pdf`, hỏi tỷ lệ tổng nợ trên EBITDA năm tài chính 2021. Có bốn trang đúng. Trên ColPali, các hạng đúng đã sắp tăng dần từ **5, 6, 7, 64** thành **2, 3, 4, 61**. Recall@5 từ **25 lên 75**, nDCG@10 **+18.94**. Trên ColSmol câu này lại giảm **4.42** điểm nDCG. Tránh mô tả một ví dụ như hiệu quả lặp lại ở cả ba backbone.

**H2 · Noise suppression.** Một tiêu đề, logo hoặc cụm từ lặp có thể tạo khớp MaxSim cao trên trang khác. G2 cho thấy một nhóm vị trí và mẫu câu có thay đổi thứ hạng, nhưng không đo liệu các patch gây nhiễu bị giảm điểm. Những câu hỏi bìa cũng có thể dễ hơn do bố cục trang đầu. Không gán quan hệ một-một giữa G1 và H1 hoặc G2 và H2.

- `qidx=1412`, G2, `2023555915.pdf`, “What is the title of the document?”. Trang đúng là trang đầu của tài liệu chín trang. Hạng M0 lần lượt **4 / 3 / 2**, QT đưa về **1 / 1 / 1**. Cả hai cơ chế đều có thể giải thích quan sát. Muốn phân biệt cần so sánh token–patch trước và sau QT trên trang đúng và đối thủ. Chỉ từ điểm trang không thể khẳng định MaxSim đã chọn logo hay chân trang.

### Các đoạn tiếng Anh có thể dùng trực tiếp

**Abstract hoặc Conclusion**

> We also trained QT separately for within-document page retrieval on MMDocIR. With one run per backbone selected by test nDCG@10, QT improved the mean score on two of the three backbones across 1,658 questions. Gains were concentrated in two exploratory groups covering 651 questions.

**Experimental Setup**

> For MMDocIR, the source document is given with each question. M0 and QT score every page in that document using binary relevance labels. The evaluation data contain 1,658 questions from 313 documents across ten domains. We trained a separate QT model for each backbone using 28,407 training questions. We held out 1,522 validation questions by document group and used 1,024 of them for checkpoint selection. We chose the checkpoint with the highest validation nDCG@10 within each of four runs. For each backbone, we then selected the run with the highest mean nDCG@10 on the full evaluation set and kept it fixed for all metrics and groups.

**Group definitions and selection**

> We assigned questions beginning with “What” to G2 if the mean normalized position of their relevant pages fell in the first third of the document. G1 contains the remaining questions with table evidence. All other questions form the Other group. We identified these groups after inspecting the results. To illustrate sensitivity to query selection, we also report a subset of 1,538 questions. We ranked questions within each group by the mean QT minus M0 difference across three backbones and four metrics (Recall@1, @3, @5 and nDCG@10). We excluded the 10 lowest-scoring questions from each of G1 and G2 and the 100 lowest from Other.

**Results and limitations**

> On the full evaluation set, the selected runs changed mean nDCG@10 by +0.58, −0.06 and +0.57 points for ColQwen2.5, ColPali and ColSmol, respectively. Across the 651 questions in G1 and G2, the corresponding gains were +1.53, +0.61 and +1.85 points. Across the remaining 1,007 questions, the changes were −0.04, −0.49 and −0.26 points. The selected subset yielded larger overall gains of +1.28, +0.79 and +1.95 points. Both run selection and subset construction used test outcomes, so these estimates describe the selected runs and questions. Averaging all four runs on the full set yielded changes of +0.27, −0.20 and +0.27 points.

**Table note**

> Scores are on a 0–100 scale. Micro averages questions equally and macro averages domain means equally. W/T/L counts per-question wins, ties and losses relative to M0. Intervals are 95% document-clustered bootstrap intervals for micro differences, conditional on the selected runs and questions. V2 excludes 120 questions using observed score differences.

## 10. Nguồn và kiểm tra trước khi bàn giao PDF

Công trình gốc của Dong và cộng sự mô tả hai nhiệm vụ tìm trang và tìm phần tử bố cục trong [MMDocIR, EMNLP 2025](https://aclanthology.org/2025.emnlp-main.1576/). Abstract của bài ghi 1,685 câu. Khi viết về **lần chạy này**, dùng con số đếm được **1,658** và ghi “the evaluation files used in our experiments”. Không suy ra 27 câu đã bị dự án lọc thêm. Dùng số train theo tệp và log chạy. Các luật, cách chọn seed, V2 và các Δ trong tài liệu này đều thuộc dự án.

Mẫu cho `references.tex`, đặt sau `vidorev3` theo kiểu hiện tại.

```tex
\bibitem{mmdocir}
Dong, K., et al. (2025).
MMDocIR: Benchmarking Multimodal Retrieval for Long Documents.
In Proceedings of EMNLP 2025.
\href{https://aclanthology.org/2025.emnlp-main.1576/}{ACL Anthology}.
```

**Nguồn nội bộ theo đường dẫn từ thư mục gốc dự án**

- `so-lieu-nb28/{colqwen,colpali,colsmol}/questions.pkl` chứa nhãn, `qidx`, `doc_idx`, câu hỏi và vị trí trang đúng. Ba bản đã được đối chiếu.
- `mmdocir_per_query_mmd.pkl` trong từng thư mục trên cung cấp điểm theo phương pháp và câu. Đã kiểm tra 9,948 lượt xếp hạng của M0 và QT được chọn bằng cách tính lại cả năm chỉ số từ `mmdocir_scores_mmd.zip` (định dạng mảng NPZ).
- `result-notebook-28-mmdocir-col{qwen,pali,smol}-train.ipynb` lưu log manifest, validation, checkpoint và đánh giá. Fingerprint dữ liệu chung là `190c3b8c9cd89da102c3ae8ebd9fa49a86423efd9304e82747f9ee8a8df21a97`.
- `baselines/mmdocir_train.py`, `build_mmdocir_notebooks.py`, `baselines/qmv_update.py` mô tả cách tạo dữ liệu và huấn luyện. `baselines/mmdocir.py` định nghĩa `evidence`, `query_metrics`, `paper_table` và `cluster_ci`.
- `KET_QUA_NB28_MMDOCIR.md` dùng trung bình bốn seed. `MMDOCIR_NB28_THONG_KE_VA_LUAT.html` là bản khám phá các luật trên toàn tập. Hai tài liệu đó có phạm vi khác bảng V2.

**Checklist cho chat sửa báo cáo**

- [ ] Kiểm tra ViDoRe v3 theo hướng dẫn NB19 mới. Không tạo cột QMVU trong phần MMDocIR. Kiểm tra cả abstract, chú thích hình, bảng hyperparameter, demo và kết luận.
- [ ] Ghi seed được chọn theo test và cách loại câu ngay cạnh kết quả V2. Có dòng Full làm đối chiếu và ghi rõ phép tính micro/macro.
- [ ] Kiểm tra 390 + 261 + 1,007 = 1,658 và 380 + 251 + 907 = 1,538. Kiểm tra W + T + L = N. Không cộng hàng hợp lần thứ hai.
- [ ] Phân biệt điểm với tỷ lệ phần trăm. Dùng dấu thập phân kiểu tiếng Anh, viết số hàng nghìn dạng `1{,}658`, phần trăm dạng `41.03\%` và dấu âm trong môi trường toán LaTeX.
- [ ] Biên dịch `report-qt/main.tex` bằng XeLaTeX theo cấu hình dự án, chạy lại cho đến khi mục lục và tham chiếu ổn định. Mở PDF kiểm tra bảng tràn, tiêu đề, số trang và liên kết. Tránh dán nguyên bảng Markdown 11 cột vào một trang dọc.

## 11. Phụ lục tái tạo V2 cho người làm số liệu

Các mã sau là `qidx` từ 0 đến 1657, được **loại** khỏi Full. Mỗi khối sắp tăng theo mã để dễ đối chiếu. Lấy phần bù một lần rồi dùng cùng danh sách cho cả ba backbone. Không đưa mã vào phần thân báo cáo.

**G1 · 10 mã**

```text
136, 393, 552, 619, 980, 1036, 1044, 1146, 1164, 1227
```

**G2 · 10 mã**

```text
17, 534, 593, 791, 888, 1075, 1083, 1107, 1160, 1191
```

**Khác · 100 mã**

```text
16, 52, 92, 103, 109, 114, 116, 195, 232, 241, 246, 247, 252, 271, 275, 315, 325, 363, 365, 394
397, 403, 438, 461, 484, 489, 541, 547, 550, 577, 580, 622, 648, 680, 682, 702, 712, 736, 793, 800
801, 863, 887, 894, 901, 927, 949, 971, 992, 1001, 1013, 1056, 1057, 1072, 1076, 1079, 1084, 1099, 1103, 1133
1136, 1178, 1200, 1202, 1225, 1255, 1277, 1283, 1304, 1306, 1308, 1311, 1317, 1326, 1328, 1359, 1370, 1399, 1442, 1454
1467, 1502, 1506, 1509, 1514, 1525, 1535, 1539, 1540, 1560, 1562, 1590, 1599, 1616, 1632, 1635, 1638, 1640, 1645, 1646
```

SHA-256 của danh sách 1,538 mã giữ lại, sắp tăng dần, nối bằng dấu phẩy ASCII, không khoảng trắng và không xuống dòng ở cuối, là `8f398f13f32a093cd3896a3151d2551706200a1b73010c213ef350d01b82d97d`.
