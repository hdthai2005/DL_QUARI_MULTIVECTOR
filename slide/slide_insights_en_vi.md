# Slide insights (EN / VI)

Mỗi slide: các dòng giải thích **đúng những gì có trên slide**, theo thứ tự từ trên xuống. Cột trái tiếng Anh, cột phải tiếng Việt cùng nội dung.

Thuật ngữ dùng chung:
- **MaxSim (M0)** là model gốc, chưa có hypernetwork.
- **QMVU** đổi cả token câu hỏi lẫn patch trang.
- **QT** chỉ đổi patch trang.
- **T_q** là ma trận "kính" sinh riêng cho từng câu hỏi.

---

## 1. Query-Specific Lenses for Late-Interaction Retrieval

| English | Tiếng Việt |
|---|---|
| We take **QuARI**, a method that builds a different "lens" for every query, and apply it to **multi-vector** retrievers that search document pages as images. | Nhóm lấy **QuARI** (mỗi câu hỏi có một "kính" riêng) và áp dụng cho các model **multi-vector** tìm trang tài liệu dưới dạng ảnh. |
| The "lens" is the matrix **T_q**. It changes the page patch vectors before they are scored. | "Kính" chính là ma trận **T_q**. Nó biến đổi các vector patch của trang trước khi chấm điểm. |

## 2. Motivation

| English | Tiếng Việt |
|---|---|
| The query asks for **ACME's revenue in 2023**. Three pages look almost the same: the right page, a page with the **wrong year** (2022), and a page with the **wrong metric** (expenses). | Câu hỏi là **doanh thu 2023 của ACME**. Ba trang gần giống nhau: trang đúng, trang **sai năm** (2022), trang **sai chỉ số** (chi phí). |
| **A detail gets lost.** If a page is squeezed into one fixed vector, the shared layout dominates and the small difference (the year) is hard to see. | **Mất chi tiết.** Nếu nén cả trang thành một vector cố định, phần bố cục giống nhau lấn át, chi tiết nhỏ (năm) khó nhận ra. |
| **A false match scores highly.** The expenses page still matches "ACME" and "2023", so it can get a high score. | **Khớp nhầm điểm cao.** Trang chi phí vẫn khớp "ACME" và "2023", nên có thể được điểm cao. |
| Takeaway: the retriever should focus on what matters **for this query**. That is why we try a query-specific transformation. | Ý chính: model cần chú ý đúng chi tiết **mà câu hỏi này cần**. Đó là lý do thử phép biến đổi riêng theo câu hỏi. |

## 3. Late Interaction with MaxSim

| English | Tiếng Việt |
|---|---|
| The query is a set of **token vectors** (Revenue, ACME, 2023) and the page is a set of **patch vectors** (d1…d4). | Câu hỏi là tập **vector token** (Revenue, ACME, 2023), trang là tập **vector patch** (d1…d4). |
| The table gives the cosine similarity of each token with each patch. Teal marks the **best patch for each token**. The numbers are only an example. | Bảng là cosine giữa từng token và từng patch. Ô xanh là **patch khớp nhất của mỗi token**. Số chỉ để minh hoạ. |
| Formula: take the **maximum in each row**, then **average over tokens**: (0.9 + 0.8 + 0.7)/3 = 0.8. This is the MaxSim score s_M0. | Công thức: lấy **max mỗi hàng**, rồi **lấy trung bình theo token**: (0,9 + 0,8 + 0,7)/3 = 0,8. Đây là điểm MaxSim s_M0. |
| Weakness: each token keeps only one patch. A single misleading patch can raise the score of a wrong page. | Điểm yếu: mỗi token chỉ giữ một patch. Chỉ một patch gây nhiễu cũng có thể đẩy điểm của trang sai lên. |

## 4. Research Questions and Theoretical Motivations

| English | Tiếng Việt |
|---|---|
| **RQ1:** Does QuARI beat MaxSim when it changes both the query tokens and the page patches (QMVU)? | **RQ1:** QuARI có hơn MaxSim không khi đổi cả token câu hỏi lẫn patch trang (QMVU)? |
| **RQ2:** On which kinds of questions does it gain the most? | **RQ2:** Nó tăng nhiều nhất ở loại câu hỏi nào? |
| **TM1, discrimination:** a per-query transform can make the separating detail (e.g. the year) count more. | **TM1, phân biệt:** phép biến đổi riêng theo câu hỏi có thể làm chi tiết phân biệt (ví dụ năm) có trọng lượng lớn hơn. |
| **TM2, noise suppression:** it can weaken misleading features (e.g. a logo), so MaxSim is less likely to pick a wrong patch. | **TM2, giảm nhiễu:** nó có thể làm yếu đặc trưng gây nhầm (ví dụ logo), nên MaxSim ít chọn nhầm patch hơn. |
| TM1 and TM2 are **motivations (hypotheses)**, not proofs. The results are later checked against them. | TM1 và TM2 là **động cơ lý thuyết (giả thuyết)**, chưa phải chứng minh. Kết quả phía sau được đối chiếu với chúng. |

## 5. QMVU and QT Architectures

| English | Tiếng Việt |
|---|---|
| Common path: the **hypernetwork** reads the query tokens and outputs **T_q**. Every candidate page patch is multiplied by T_q and **re-normalized**, then MaxSim gives the new ranking. | Đường chung: **hypernetwork** đọc token câu hỏi và sinh **T_q**. Mọi patch của trang ứng viên được nhân với T_q rồi **chuẩn hoá lại**, sau đó MaxSim cho thứ hạng mới. |
| **QMVU** (arrow through the hypernetwork) also outputs **updated query tokens**, which are used for scoring. It is the closest multi-vector version of QuARI. | **QMVU** (mũi tên đi qua hypernetwork) còn sinh **token câu hỏi đã cập nhật**, dùng để chấm điểm. Đây là bản multi-vector sát QuARI nhất. |
| **QT** (top arrow) skips the update: scoring uses the **original tokens**, and only the page side changes through T_q. | **QT** (mũi tên trên cùng) bỏ qua bước cập nhật: chấm bằng **token gốc**, chỉ phía trang thay đổi qua T_q. |
| Comparing the two isolates the effect of the page lens T_q. | So hai biến thể cho biết tác dụng riêng của kính T_q lên trang. |

## 6. Training the Hypernetwork

| English | Tiếng Việt |
|---|---|
| The **backbone** (ColQwen2.5 / ColPali / ColSmol) is **frozen**. Only the hypernetwork (≈3.7M parameters) is trained. | **Backbone** (ColQwen2.5 / ColPali / ColSmol) **đóng băng**. Chỉ train hypernetwork (≈3,7 triệu tham số). |
| **Starts at MaxSim:** at initialization T_q = I and the tokens are unchanged, so step 0 gives exactly the baseline score. | **Bắt đầu từ MaxSim:** lúc khởi tạo T_q = I và token không đổi, nên bước 0 cho đúng điểm của model gốc. |
| A **4-layer transformer** refines the page transformation over **4 iterations**. | **Transformer 4 lớp**, lặp **4 vòng** để tinh chỉnh phép biến đổi trang. |
| Each training query is compared with **41 pages**: **32** relevant pages in the batch (its own and those of the other queries), **7 hard negatives** (wrong pages that MaxSim ranks high), and **2 semi-positives** (pages similar to the right one, with a small soft target). | Mỗi câu hỏi train được so với **41 trang**: **32** trang đúng trong batch (của nó và của các câu khác), **7 hard negative** (trang sai mà MaxSim xếp cao), **2 semi-positive** (trang giống trang đúng, mục tiêu mềm nhỏ). |
| "Before masking duplicates": if two queries share the same right page, the repeated column is ignored. | "Trước khi che trùng": nếu hai câu hỏi có cùng trang đúng thì cột bị lặp được bỏ qua. |
| **Loss:** symmetric contrastive (query → pages and page → queries), temperature τ = 0.07. AdamW, 5,000 steps, seed 0. | **Loss:** contrastive đối xứng (câu hỏi → trang và trang → câu hỏi), nhiệt độ τ = 0,07. AdamW, 5.000 bước, seed 0. |

## 7. Evaluation on ViDoRe v3 and MMDocIR

| English | Tiếng Việt |
|---|---|
| **ViDoRe v3:** 8 corpora, 19,252 pages. MaxSim first retrieves the **top 100** pages for each query, and each method **re-ranks the same 100**. The comparison is fair because the candidate list is identical. | **ViDoRe v3:** 8 bộ, 19.252 trang. MaxSim lấy **top 100** trang cho mỗi câu, mọi phương pháp **xếp lại cùng 100 trang đó**. So sánh công bằng vì danh sách ứng viên giống hệt. |
| "Full" = all queries in our project evaluation set (12,498 queries). | "Full" = toàn bộ câu hỏi trong bộ đánh giá của nhóm (12.498 câu). |
| **MMDocIR:** 313 long documents, 20,395 pages. Each question is searched **only inside its own document**, and every page of that document is ranked (the protocol of the MMDocIR paper). | **MMDocIR:** 313 tài liệu dài, 20.395 trang. Mỗi câu hỏi chỉ tìm **trong tài liệu của chính nó**, mọi trang của tài liệu đó được xếp hạng (theo cách chấm của paper MMDocIR). |
| Metrics: **nDCG@10** (quality of the top-10 order), **Hit@1** (is the first page correct), **Recall@k** (share of right pages inside the top k). | Thước đo: **nDCG@10** (chất lượng thứ tự top 10), **Hit@1** (trang đầu có đúng không), **Recall@k** (tỉ lệ trang đúng nằm trong top k). |

## 8. ViDoRe v3 Results on Full Queries

| English | Tiếng Việt |
|---|---|
| The table shows nDCG@10 and Hit@1 (in %) of MaxSim, QMVU and QT on the 3 backbones. | Bảng cho nDCG@10 và Hit@1 (%) của MaxSim, QMVU, QT trên 3 backbone. |
| In **all 6 rows: QT > QMVU > MaxSim**. | Ở **cả 6 dòng: QT > QMVU > MaxSim**. |
| QT gain over MaxSim: nDCG@10 **+0.84 / +0.66 / +1.28**, Hit@1 **+1.60 / +1.50 / +2.15** (ColQwen2.5 / ColPali / ColSmol). | QT tăng so với MaxSim: nDCG@10 **+0,84 / +0,66 / +1,28**, Hit@1 **+1,60 / +1,50 / +2,15** (ColQwen2.5 / ColPali / ColSmol). |
| The smallest backbone (ColSmol) gains the most. | Backbone nhỏ nhất (ColSmol) tăng nhiều nhất. |
| Checkpoint = best validation nDCG@10 of each run, τ = 0.07. | Checkpoint = checkpoint có nDCG@10 validation cao nhất của mỗi lần chạy, τ = 0,07. |

## 9. ViDoRe v3 Gains over MaxSim by Query Group

| English | Tiếng Việt |
|---|---|
| Queries are split by rules on question and page metadata: **Numbers and tables** (number-heavy or table pages, questions asking for a value), **Non-textual evidence** (charts, images, infographics), and **Neither**. | Câu hỏi được chia theo luật trên metadata của câu hỏi và trang: **Số và bảng** (trang nhiều số / bảng, câu hỏi lấy giá trị), **Bằng chứng không phải chữ** (biểu đồ, ảnh, infographic), và **Còn lại**. |
| Each cell = **QMVU / QT** gain over MaxSim, in points. The first two groups overlap in 1,234 queries. | Mỗi ô = mức tăng **QMVU / QT** so với MaxSim, tính bằng điểm. Hai nhóm đầu trùng nhau 1.234 câu. |
| Gains are **largest in the first two groups** (about +0.9 to +2.6 points) and **small in "Neither"** (QMVU nDCG is about 0 there). | Mức tăng **lớn nhất ở hai nhóm đầu** (khoảng +0,9 đến +2,6 điểm) và **nhỏ ở nhóm "Còn lại"** (nDCG của QMVU ở đây xấp xỉ 0). |
| Link to the theory: **TM1**, the lens can stress the year or value that separates similar tables; **TM2**, it can reduce false matches on parts that all charts share (axes, legends). | Nối với lý thuyết: **TM1**, kính làm nổi năm hoặc giá trị phân biệt các bảng giống nhau; **TM2**, giảm khớp nhầm vào phần mọi biểu đồ đều có (trục, chú thích). |

## 10. MMDocIR Results on the Full Test Set

| English | Tiếng Việt |
|---|---|
| Only **QT vs MaxSim**. QT is trained on MMDocIR training data. | Chỉ so **QT với MaxSim**. QT được train trên dữ liệu train của MMDocIR. |
| **Micro nDCG@10** = average over all 1,658 questions. ColQwen2.5 **+0.58**, ColSmol **+0.57**, ColPali **−0.06** (practically no change). | **Micro nDCG@10** = trung bình trên cả 1.658 câu. ColQwen2.5 **+0,58**, ColSmol **+0,57**, ColPali **−0,06** (gần như không đổi). |
| **Macro recall change** = Recall@1/3/5 averaged over domains, QT minus MaxSim. At @1, ColQwen2.5 and ColSmol gain about +1.6, so the right page reaches rank 1 more often. At @3/@5 the changes are mixed. | **Macro recall change** = Recall@1/3/5 trung bình theo lĩnh vực, QT trừ MaxSim. Ở @1, ColQwen2.5 và ColSmol tăng khoảng +1,6, tức trang đúng lên hạng 1 nhiều hơn. Ở @3/@5 thay đổi lẫn lộn. |
| Selection: checkpoint chosen by validation nDCG@10; the **seed** for each backbone chosen by **test** nDCG@10 (stated on the slide). | Cách chọn: checkpoint theo nDCG@10 validation; **seed** của mỗi backbone chọn theo nDCG@10 trên **test** (đã ghi trên slide). |

## 11. MMDocIR Gains by Question Group

| English | Tiếng Việt |
|---|---|
| Four rows: **Table evidence** (314 questions whose evidence is a table), **Recurring noisy pages** (405, defined on slide 12), their **subtotal** (719), and **Other** (939). Total 1,658. | Bốn dòng: **Bằng chứng là bảng** (314 câu), **Trang nhiễu lặp lại** (405, định nghĩa ở slide 12), **tổng hai nhóm** (719), và **Còn lại** (939). Tổng 1.658. |
| Numbers = QT − MaxSim in micro nDCG@10 points. | Số = QT − MaxSim, điểm micro nDCG@10. |
| **Table questions gain the most** (+1.66 / +0.30 / +1.42). "Other" stays near 0. | **Câu hỏi về bảng tăng nhiều nhất** (+1,66 / +0,30 / +1,42). Nhóm "Còn lại" gần 0. |
| TM1: QT may separate the right table cell from similar entries. TM2: gains on noisy pages fit the idea that QT weakens false matches. | TM1: QT có thể phân biệt ô bảng đúng với các mục na ná. TM2: tăng ở trang nhiễu khớp ý QT làm yếu khớp nhầm. |

## 12. MMDocIR Results for Recurring Noisy Pages

| English | Tiếng Việt |
|---|---|
| **Noisy page:** a wrong page that at least two backbones put in the **top 3** for this question **and** for at least two other questions in the same document, i.e. a page that keeps showing up wrongly. | **Trang nhiễu:** trang sai mà ít nhất hai backbone xếp vào **top 3** cho câu này **và** cho ít nhất hai câu khác trong cùng tài liệu, tức trang hay "chen vào" sai. |
| 405 questions, 155 distinct noisy pages, **523 question–page pairs**. Each row tracks these pairs from MaxSim to QT. | 405 câu, 155 trang nhiễu khác nhau, **523 cặp câu–trang**. Mỗi dòng theo dõi các cặp này từ MaxSim sang QT. |
| **Fell / Unchanged / Rose** = the noisy page moved down / stayed / moved up. **Left / Entered top 3** = it dropped out of / came into the top 3. | **Fell / Unchanged / Rose** = trang nhiễu tụt hạng / giữ nguyên / lên hạng. **Left / Entered top 3** = rời khỏi / lọt vào top 3. |
| On all 3 backbones **Fell > Rose** (73 vs 52, 66 vs 62, 117 vs 80) and **Left > Entered** (23 vs 10, 25 vs 8, 54 vs 16). Most pairs are unchanged. | Ở cả 3 backbone **Fell > Rose** (73 so với 52, 66 so với 62, 117 so với 80) và **Left > Entered** (23 so với 10, 25 so với 8, 54 so với 16). Phần lớn cặp giữ nguyên. |
| Meaning: QT pushes recurring distractors down more often than up. This is consistent with TM2 (noise suppression). | Ý nghĩa: QT đẩy trang nhiễu xuống nhiều hơn đẩy lên, phù hợp với TM2 (giảm nhiễu). |

## 13. User Interface

| English | Tiếng Việt |
|---|---|
| **Document library:** users upload PDFs or images. The demo holds 24 pages from two sustainability reports. | **Thư viện tài liệu:** người dùng tải PDF hoặc ảnh lên. Bản demo có 24 trang từ hai báo cáo phát triển bền vững. |
| **Asking a question:** choose a collection and type a question. **ColQwen2.5 retrieves** pages, then **QT re-ranks** them. | **Đặt câu hỏi:** chọn bộ tài liệu, gõ câu hỏi. **ColQwen2.5 tìm** trang, sau đó **QT xếp lại**. |

## 14. Checking an Answer Against the Source

| English | Tiếng Việt |
|---|---|
| Question: how much McDonald's reduced virgin fossil-fuel plastic in Happy Meal toys by the end of 2023 compared with 2018. | Câu hỏi: McDonald's đã giảm bao nhiêu nhựa nguyên sinh từ nhiên liệu hoá thạch trong đồ chơi Happy Meal đến cuối 2023 so với 2018. |
| The result cards show the retrieved pages with their QT and MaxSim scores. QT moves page 17 of the RBI report from 4th to 3rd. | Các thẻ kết quả cho trang tìm được kèm điểm QT và MaxSim. QT đưa trang 17 của báo cáo RBI từ hạng 4 lên hạng 3. |
| **Generated answer:** Qwen2.5-VL generates the answer: a **63.7%** drop. | **Câu trả lời:** Qwen2.5-VL sinh câu trả lời: giảm **63,7%**. |
| **Check the evidence:** the first result is page 21 of McDonald's report, which contains the 63.7% sentence, so the user can verify the answer. | **Kiểm tra bằng chứng:** kết quả đầu là trang 21 báo cáo McDonald's, có đúng câu ghi 63,7%, nên người dùng kiểm chứng được câu trả lời. |

## 15. Conclusion

| English | Tiếng Việt |
|---|---|
| On **both datasets**, the gains concentrate on **questions about tables and numbers**. | Trên **cả hai bộ dữ liệu**, mức tăng tập trung ở **câu hỏi về bảng và con số**. |
| **ViDoRe v3:** both methods beat MaxSim on all 3 backbones. QT gains more on numeric, table and non-textual queries than on the rest. | **ViDoRe v3:** cả hai phương pháp hơn MaxSim trên 3 backbone. QT tăng ở câu số / bảng / không phải chữ nhiều hơn ở phần còn lại. |
| **MMDocIR:** recurring noisy pages leave the top 3 more often than they enter it. | **MMDocIR:** trang nhiễu lặp lại rời top 3 nhiều hơn lọt vào. |
| **Interpretation:** the gains on tables fit TM1 (better discrimination), and the drop of repeated distractors fits TM2 (noise suppression). This is supporting evidence, not proof. | **Diễn giải:** tăng ở câu bảng khớp TM1 (phân biệt tốt hơn), trang nhiễu tụt khớp TM2 (giảm nhiễu). Đây là bằng chứng ủng hộ, chưa phải chứng minh. |

## 16. Appendix A. Patch Normalization (1/2)

| English | Tiếng Việt |
|---|---|
| **Before normalization:** the dot product depends on length, so the long vector A wins even though B points closer to the query. | **Trước chuẩn hoá:** tích vô hướng phụ thuộc độ dài, nên vector dài A thắng dù B cùng hướng với câu hỏi hơn. |
| **After normalization:** all vectors have length 1, so only the angle matters and B wins. | **Sau chuẩn hoá:** mọi vector dài 1, chỉ còn góc quyết định, nên B thắng. |
| Why it matters: T_q changes the length of each patch, so we normalize again to keep the score a cosine. | Vì sao quan trọng: T_q làm đổi độ dài từng patch, nên phải chuẩn hoá lại để điểm vẫn là cosine. |

## 17. Appendix A. Patch Normalization (2/2)

| English | Tiếng Việt |
|---|---|
| **Without normalization:** q_iᵀ T_q d_j = (T_qᵀ q_i)ᵀ d_j. Applying T_q to every patch is the same as changing the query token once, so T_q adds nothing new. | **Không chuẩn hoá:** q_iᵀ T_q d_j = (T_qᵀ q_i)ᵀ d_j. Áp T_q lên mọi patch tương đương đổi token câu hỏi một lần, nên T_q không thêm gì mới. |
| **With normalization:** each patch is divided by its own length ‖T_q d_j‖. This can change **which patch wins the max**, which a query change alone cannot do. This is the core of QuARI. | **Có chuẩn hoá:** mỗi patch chia cho độ dài riêng ‖T_q d_j‖. Điều này có thể đổi **patch nào thắng max**, việc mà chỉ đổi câu hỏi không làm được. Đây là lõi của QuARI. |
| **Initialization:** T_q = I and unchanged tokens, so both methods start exactly at MaxSim. | **Khởi tạo:** T_q = I và token không đổi, nên cả hai phương pháp bắt đầu đúng bằng MaxSim. |

## 18. Appendix B. Temperature and Checkpoint Selection

| English | Tiếng Việt |
|---|---|
| **Left table:** the only design difference is the query update (QMVU yes, QT no). Both use τ = 0.07, seed 0, 5,000 steps and an identity start. | **Bảng trái:** khác biệt thiết kế duy nhất là cập nhật câu hỏi (QMVU có, QT không). Cả hai dùng τ = 0,07, seed 0, 5.000 bước, khởi tạo đơn vị. |
| 0.05 is a **different temperature**: it is only used to weight the 2 semi-positive pages, not in the loss. | 0,05 là **nhiệt độ khác**: chỉ dùng để tính trọng số 2 trang semi-positive, không dùng trong loss. |
| **Right table:** the step with the best validation nDCG@10 (checked every 500 steps; 499 = first check, 4,999 = last step). | **Bảng phải:** bước có nDCG@10 validation tốt nhất (đo mỗi 500 bước; 499 = lần đo đầu, 4.999 = bước cuối). |
| ColPali peaks at step 499 for both models, so its best validation score comes at the first check. ColQwen2.5 QT is best at the final step. | ColPali đạt đỉnh ở bước 499 cho cả hai model, tức điểm validation tốt nhất đến ngay lần đo đầu. ColQwen2.5 QT tốt nhất ở bước cuối. |

## 19. Appendix C. What Changes When the Query Is Fixed?

| English | Tiếng Việt |
|---|---|
| If the **same rotation R** (orthogonal, RᵀR = I) is applied to both the updated tokens and the transformed patches, every cosine stays the same. | Nếu áp **cùng một phép quay R** (trực giao, RᵀR = I) lên cả token đã cập nhật lẫn patch đã biến đổi, mọi cosine giữ nguyên. |
| **What stays the same:** scores, rankings and the loss. So QMVU has many equivalent solutions, and this symmetry **alone cannot explain** why QT and QMVU rank differently. | **Cái giữ nguyên:** điểm, thứ hạng và loss. Vậy QMVU có nhiều nghiệm tương đương, và tính đối xứng này **một mình không giải thích được** vì sao QT và QMVU xếp hạng khác nhau. |
| **What QT restricts:** QT keeps the original tokens, so it only allows rotations that leave every q_i unchanged. They can still act in directions orthogonal to the query tokens. | **QT giới hạn gì:** QT giữ token gốc, nên chỉ còn các phép quay giữ nguyên mọi q_i. Chúng vẫn tác động được lên các hướng vuông góc với token câu hỏi. |
| This is a property of the score function. The cause of the QT–QMVU gap is **not yet identified**. | Đây là tính chất của hàm điểm. Nguyên nhân chênh lệch QT–QMVU **chưa được xác định**. |

## 20. Selected References

| English | Tiếng Việt |
|---|---|
| **QuARI** (NeurIPS 2025): the method we adapt (per-query linear transform for single-vector retrieval). | **QuARI** (NeurIPS 2025): phương pháp gốc nhóm chuyển sang multi-vector (phép biến đổi tuyến tính riêng theo câu hỏi cho model single-vector). |
| **ColBERT** (SIGIR 2020): introduced late interaction / MaxSim. | **ColBERT** (SIGIR 2020): đề xuất late interaction / MaxSim. |
| **ColPali** (2024): applies late interaction to page images; the backbone family we use. | **ColPali** (2024): áp late interaction cho ảnh trang; họ backbone nhóm dùng. |
| **ViDoRe v3** (2026): the main benchmark. | **ViDoRe v3** (2026): benchmark chính. |
