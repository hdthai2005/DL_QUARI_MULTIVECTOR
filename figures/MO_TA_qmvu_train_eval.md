# Mô tả ảnh `qmvu_train_eval.png` (Training and evaluation)

Ảnh có hai cột:
- **Training** (trái): cách train hypernetwork $H_\theta$ và các siêu tham số.
- **Evaluation** (phải): cách đánh giá trên hai bộ dữ liệu ViDoRe v3 và MMDocIR.

Áp dụng cho cả QMVU và QT. Giá trị lấy từ `baselines/qmv_update.py` (`CFG`), cộng với τ = 0,07 cho các lần chạy dùng trong slide.

---

## 1. Cột Training, từng dòng

| Dòng trong ảnh | Giải thích |
|---|---|
| **Trainable:** only $H_\theta$ (≈3.7M params), backbone frozen | Encoder lớn (ColQwen2.5 / ColPali / ColSmol, hàng trăm triệu đến vài tỉ tham số) giữ nguyên. Chỉ train hypernetwork nhỏ, khoảng 3,7 triệu tham số. Vì encoder không đổi, vector của trang và câu hỏi được tính trước một lần rồi dùng lại. |
| **Data:** ViDoRe run: ColPali train + VDR (EN); MMDocIR run: MMDocIR train | Hai lần train riêng, mỗi lần một nguồn dữ liệu. Model chấm trên ViDoRe v3 được train bằng tập train của ColPali + phần tiếng Anh của bộ VDR (đã loại mọi trang / câu trùng với ViDoRe v3). Model chấm trên MMDocIR được train bằng tập train của MMDocIR. |
| **Per query:** in-batch gold pages + 7 hard negatives + 2 semi-positives | Mỗi câu hỏi train được so với một danh sách trang (chi tiết ở mục 3). |
| **Loss:** symmetric contrastive, τ = 0.07 | Hàm loss "tương phản đối xứng": kéo điểm của trang đúng lên cao hơn trang sai, theo cả hai chiều. Công thức đầy đủ ở `MO_TA_qmvu_loss_vs_quari.md`. τ là "nhiệt độ" chia điểm trước softmax (mục 4). |
| **Optimizer:** AdamW, weight decay 0.01 | AdamW là thuật toán cập nhật trọng số phổ biến. Weight decay 0,01 kéo nhẹ trọng số về 0 để tránh quá khớp. Tham số $\beta = (0{,}9;\ 0{,}98)$. |
| **LR:** $10^{-5} \to 2\cdot10^{-7}$, cosine, 5% warmup | Learning rate (bước nhảy khi cập nhật). 5% số bước đầu (250 bước) tăng dần từ gần 0 lên $10^{-5}$ (warmup). Sau đó giảm dần theo đường cong cosine xuống $2\cdot10^{-7}$ ở bước cuối. |
| **Steps:** batch 32 · 5,000 steps · grad clip 1.0 · bf16 | Mỗi bước dùng 32 câu hỏi; train 5.000 bước. Grad clip 1.0: nếu độ lớn gradient vượt 1 thì thu nhỏ về 1, tránh bước nhảy quá lớn. bf16: tính bằng số thực 16 bit cho nhanh (phần tính điểm vẫn dùng 32 bit). |
| **Noise:** σ = 0.1 on $H_\theta$ input, training only | Cộng nhiễu nhỏ vào câu hỏi *đưa vào* $H_\theta$, chỉ khi train: $\tilde q_i = q_i + 0{,}1\cdot u\cdot\varepsilon_i$ ($u$ ngẫu nhiên 0–1, $\varepsilon_i$ ngẫu nhiên chuẩn). Mục đích: mạng phải học quy luật chung, không học thuộc từng câu. Khi chấm điểm vẫn dùng câu hỏi sạch. |
| **Checkpoint:** best val nDCG@10 (every 500 steps) | Cứ 500 bước, đo nDCG@10 (mục 5) trên một tập validation riêng (câu hỏi không dùng để train, chia theo tài liệu). Bản lưu (checkpoint) có điểm validation cao nhất được dùng để test. |

---

## 2. Cột Evaluation, từng dòng

### ViDoRe v3

| Dòng | Giải thích |
|---|---|
| re-rank the top-100 pages of M0 with $s(q,p)$ | Bước 1: model gốc M0 (MaxSim, không có hypernetwork) tìm trong **toàn bộ kho trang** của bộ dữ liệu và lấy 100 trang điểm cao nhất. Bước 2: QMVU / QT chấm lại đúng 100 trang đó bằng điểm mới $s(q,p)$ và xếp lại. Mọi phương pháp xếp lại **cùng một danh sách**, nên so sánh công bằng. |
| nDCG@10, Hit@1 · Δ vs M0, same pipeline | Hai thước đo chính (mục 5). Δ = điểm phương pháp − điểm M0, với M0 cũng được chấm bằng đúng đoạn code đó. |
| 95% CI: bootstrap over question clusters | Khoảng tin cậy 95% của Δ (mục 6). "Cụm câu hỏi" là một câu hỏi cùng các bản dịch của nó: ViDoRe v3 có mỗi câu hỏi ở 6 ngôn ngữ, chúng không độc lập nên được bốc mẫu cùng nhau. |

### MMDocIR

| Dòng | Giải thích |
|---|---|
| rank every page of the query's own document | Mỗi câu hỏi đi kèm tài liệu chứa câu trả lời (tài liệu dài, có khi hàng trăm trang). Mô hình chấm **mọi trang của tài liệu đó** và xếp hạng, đúng như cách chấm của paper MMDocIR. Không tìm sang tài liệu khác. |
| Recall@1/3/5, nDCG@10, Hit@1 | Các thước đo ở mục 5. |
| 95% CI: bootstrap over documents | Khoảng tin cậy 95%, bốc mẫu lại theo **tài liệu** (các câu hỏi cùng tài liệu được bốc cùng nhau), 2.000 lần. |

---

## 3. Danh sách trang mỗi câu hỏi được so khi train ("Per query")

Trong một bước có 32 câu hỏi. Với câu hỏi $b$:

| Loại trang | Số lượng | Lấy từ đâu | Vai trò |
|---|---|---|---|
| Trang đúng trong batch | 32 | Trang đúng của chính câu $b$ và của 31 câu còn lại | Trang của câu $b$ là đáp án; 31 trang kia đóng vai trang sai "ngẫu nhiên". |
| Hard negative | 7 | Tối đa 3 trang khác cùng tài liệu, negative có sẵn của bộ VDR, và các trang M0 xếp hạng 4–100 cho câu này | Trang **sai nhưng dễ nhầm**, buộc mạng học chi tiết phân biệt. |
| Semi-positive | 2 | 2 trang giống trang đúng nhất (ở tài liệu khác), đo bằng cosine của vector trung bình trang | Không phải đáp án nhưng rất giống, được một **mục tiêu mềm nhỏ** $w_k$ thay vì bị coi là sai hoàn toàn. |

Tổng cộng 32 + 7 + 2 = **41 trang**. Nếu hai câu hỏi trong batch có cùng trang đúng thì cột bị lặp được **che** (bỏ qua).

---

## 4. Nhiệt độ τ là gì

Trước khi đưa điểm vào softmax, chia điểm cho τ: $\mathrm{softmax}(s/\tau)$. Điểm cosine chỉ nằm trong khoảng −1 đến 1, nên τ nhỏ (0,07) làm chênh lệch giữa các trang lớn lên. Ví dụ hai điểm 0,80 và 0,75:
- chia cho 0,07 được 11,4 và 10,7;
- sau softmax, trang thứ nhất chiếm khoảng 67%.
Nếu không chia (τ = 1), trang thứ nhất chỉ chiếm khoảng 51%.

---

## 5. Cách tính các thước đo (cho người chưa biết)

Với mỗi câu hỏi, mô hình trả về một **danh sách trang đã xếp hạng** (hạng 1 là trang điểm cao nhất). Mỗi trang có **nhãn liên quan** `rel` do bộ dữ liệu cho:
- **ViDoRe v3:** 0 = không liên quan, 1 = liên quan, 2 = rất liên quan.
- **MMDocIR:** chỉ có 0 / 1.

### Hit@1

$$\text{Hit@1} = \begin{cases}1 & \text{nếu trang hạng 1 là trang liên quan}\\ 0 & \text{nếu không}\end{cases}$$

Lấy trung bình trên mọi câu hỏi rồi nhân 100. Ví dụ Hit@1 = 53,9 nghĩa là 53,9% câu hỏi có trang đầu tiên đúng.

### nDCG@10 (Normalized Discounted Cumulative Gain ở top 10)

Đo **thứ tự** của 10 trang đầu: trang đúng càng ở trên càng được nhiều điểm.

1. **DCG@10:** cộng điểm của 10 trang đầu, trang ở hạng $k$ bị chia cho $\log_2(k+1)$:
   $$\text{DCG@10} = \sum_{k=1}^{10} \frac{rel_k}{\log_2(k+1)}$$
   Hệ số chia ở hạng 1, 2, 3, 4 lần lượt là 1; 1,58; 2; 2,32. Nghĩa là trang đúng ở hạng 3 chỉ được một nửa điểm so với ở hạng 1.
2. **IDCG@10:** DCG của thứ tự **lý tưởng**, tức xếp mọi trang liên quan (theo nhãn, kể cả trang mà mô hình không tìm thấy) lên đầu, mức cao trước.
3. $\text{nDCG@10} = \text{DCG@10} / \text{IDCG@10}$, nằm từ 0 đến 1, rồi nhân 100.

**Ví dụ:** câu hỏi có đúng một trang liên quan (rel = 1).
- Nếu trang đó ở hạng 1: nDCG = 1/1 = **1,0**.
- Nếu ở hạng 3: DCG = 1/log₂4 = 0,5 và IDCG = 1, nên nDCG = **0,5**.
- Nếu nằm ngoài top 10: nDCG = **0**.

### Recall@k (chỉ báo trên MMDocIR)

$$\text{Recall@}k = \frac{\text{số trang liên quan nằm trong top } k}{\text{tổng số trang liên quan của câu hỏi}}$$

Ví dụ câu hỏi có 2 trang đúng, top 3 chứa 1 trong 2 trang thì Recall@3 = 0,5. Báo ở k = 1, 3, 5.

### Micro và macro (MMDocIR)

- **Micro:** trung bình đều trên **mọi câu hỏi**.
- **Macro:** trước tiên lấy trung bình **trong từng lĩnh vực** (MMDocIR có 10 lĩnh vực: tài chính, luật, học thuật…), rồi trung bình đều 10 số đó. Lĩnh vực ít câu hỏi vẫn có trọng lượng ngang lĩnh vực nhiều câu.

### Δ (delta)

Δ = điểm phương pháp − điểm M0, tính theo **điểm** (thang 0–100). Δ = +0,84 nghĩa là tăng 0,84 điểm trên thang 100.

---

## 6. Khoảng tin cậy 95% (95% CI) bằng bootstrap theo cụm

Mục đích: biết mức tăng Δ có thể chỉ do may rủi của bộ câu hỏi hay không.

1. Chia câu hỏi thành **cụm**:
   - ViDoRe v3: một câu hỏi cùng các bản dịch của nó.
   - MMDocIR: mọi câu hỏi của cùng một tài liệu.
2. Bốc ngẫu nhiên **có hoàn lại** đúng bằng số cụm (cụm có thể bị bốc nhiều lần hoặc không lần nào), rồi tính Δ trung bình trên mẫu đó.
3. Lặp lại nhiều lần (MMDocIR: 2.000 lần), được một loạt giá trị Δ.
4. CI 95% = khoảng từ giá trị ở vị trí 2,5% đến giá trị ở vị trí 97,5% của loạt đó.

Cách đọc:
- Nếu CI **không chứa 0**, ví dụ [+0,1; +0,9], thì mức tăng khó là do may rủi.
- Nếu CI chứa 0, ví dụ [−0,2; +0,7], thì chưa đủ chắc.

Lý do bốc theo cụm: các câu trong một cụm rất giống nhau. Coi chúng là độc lập sẽ làm CI hẹp giả tạo.
