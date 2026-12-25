# Mô tả ảnh `qmvu_loss_vs_quari.png` (Loss and differences from QuARI)

Ảnh có hai cột:
- **Symmetric contrastive loss** (trái): hàm loss dùng để train hypernetwork, đúng như `loss_fn` trong `baselines/qmv_update.py`.
- **vs. original QuARI** (phải): những chỗ cách làm của nhóm khác paper QuARI gốc (arXiv 2505.21647), và những chỗ giữ nguyên.

Áp dụng cho cả QMVU và QT.

---

## 1. Cột trái: hàm loss

### 1.1 Ký hiệu

| Ký hiệu | Nghĩa |
|---|---|
| $b$ | chỉ số câu hỏi trong batch, $b = 1..32$ |
| $c$ | chỉ số trang (cột), $c = 1..41$: 32 trang đúng của batch, 7 hard negative, 2 semi-positive (xem `MO_TA_qmvu_train_eval.md`, mục 3) |
| $S_{bc} = s(q_b, p_c)$ | điểm của câu hỏi $b$ với trang $c$, tính bằng công thức chấm điểm của mô hình (MaxSim sau khi áp kính $T_q$), nằm từ −1 đến 1 |
| $S_{bb}$ | điểm của câu hỏi $b$ với **trang đúng của chính nó** |
| $\tau = 0{,}07$ | nhiệt độ: chia điểm cho τ trước softmax để chênh lệch nhỏ giữa các trang trở nên rõ |

### 1.2 Softmax và log-softmax (cho người chưa biết)

Softmax biến một dãy điểm thành một dãy **xác suất** cộng lại bằng 1. Điểm càng cao thì xác suất càng lớn:

$$\mathrm{softmax}_c(x_c) = \frac{e^{x_c}}{\sum_{c'} e^{x_{c'}}}$$

Loss dạng $-\log(\text{xác suất})$ gọi là **cross-entropy**:
- Nếu mô hình cho trang đúng xác suất 1 thì loss = 0.
- Xác suất càng nhỏ thì loss càng lớn (xác suất 0,5 → 0,69; xác suất 0,1 → 2,30).

Train là làm loss nhỏ đi, tức là đẩy xác suất của trang đúng lên.

### 1.3 Chiều "Query → pages" ($\mathcal L_{row}$)

$$\mathcal L_{row} = -\sum_c \alpha_{bc}\,\log \mathrm{softmax}_c\!\left(\frac{S_{bc}}{\tau}\right)$$

- Với mỗi câu hỏi (mỗi **hàng**), xét cả 41 trang. Mô hình phải đặt xác suất cao cho trang đúng.
- $\alpha_{bc}$ là "mục tiêu" của từng trang:
  - $\alpha = 1$ cho trang đúng;
  - $\alpha = w_k$ cho mỗi semi-positive (trang rất giống trang đúng). $w_k$ là một số nhỏ, tính bằng softmax của cosine/0,05 giữa trang đúng và 100 trang giống nó nhất ở tài liệu khác, giữ 2 trang đầu;
  - $\alpha = 0$ cho mọi trang khác.
- Nhờ $w_k$, mô hình không bị phạt nặng khi xếp một trang gần như tương đương lên cao.
- Lấy trung bình trên 32 câu hỏi.

### 1.4 Chiều "Gold page → queries" ($\mathcal L_{col}$)

$$\mathcal L_{col} = -\log \mathrm{softmax}_b\!\left(\frac{S_{bb}}{\tau}\right)$$

- Với mỗi trang đúng $b$ (mỗi **cột** trong 32 cột đầu), xét 32 câu hỏi của batch. Câu hỏi của chính trang đó phải có điểm cao nhất.
- Chiều này buộc mô hình không thể chỉ "làm mọi điểm của một câu hỏi tăng lên", vì trang đúng của câu đó phải thắng các câu hỏi khác.
- Lấy trung bình trên 32 cột.

### 1.5 Loss cuối

$$\mathcal L = \tfrac12\,(\mathcal L_{row} + \mathcal L_{col}),\qquad \tau = 0{,}07$$

- **"averaged over the batch":** cả hai thành phần lấy trung bình trên batch.
- **"duplicate gold pages are masked":** nếu hai câu hỏi trong batch có chung trang đúng, cột lặp được che (gán điểm −10⁴ để xác suất ≈ 0). Như vậy trang đúng không bị tính là trang sai của một câu khác.

### 1.6 Ví dụ bằng số

Câu hỏi $b$ chỉ xét 3 trang: trang đúng có điểm 0,80; semi-positive 0,78 với $w = 0{,}3$; một trang sai 0,70.

1. Chia cho τ = 0,07: được 11,43; 11,14; 10,00.
2. Softmax ra xác suất 0,502; 0,377; 0,120.
3. $\mathcal L_{row} = -(1\cdot\ln 0{,}502 + 0{,}3\cdot\ln 0{,}377) \approx 0{,}98$.

So sánh: nếu không chia cho τ (τ = 1), xác suất chỉ là 0,347; 0,340; 0,314, gần như bằng nhau. Mô hình gần như không phân biệt được các trang, nên τ nhỏ là cần thiết.

Chiều cột: trang đúng của $b$ có điểm 0,80 với câu $b$ và 0,74 với một câu khác. Sau khi chia τ và softmax, $\mathcal L_{col} = -\ln(\text{xác suất của câu } b) \approx 0{,}35$.

---

## 2. Cột phải: khác QuARI gốc ở đâu

| Dòng | QuARI | Nhóm (Ours) | Giải thích |
|---|---|---|---|
| **Embedding** | single vector | multi-vector, MaxSim | QuARI làm cho model một vector / ảnh (CLIP, SigLIP). Nhóm làm cho model nhiều vector: mỗi token câu hỏi và mỗi mảnh trang có vector riêng. Điểm là trung bình qua token câu hỏi của độ giống lớn nhất với các mảnh trang (MaxSim). |
| **Rank $r$** | 64 | 128 | $T = UV^\top$ với $U, V$ có $r$ cột. $r = 128$ bằng đúng số chiều vector, nên $T$ đủ hạng và có thể bằng ma trận đơn vị $I$. |
| **Init** | zero $U/V$ tokens | $T_q = I$ (start = M0) | QuARI khởi tạo token U/V bằng 0. Nhóm khởi tạo sao cho lúc bắt đầu $T_q = I$ (dùng cơ sở PCA trực giao $P$, lớp cuối decoder bằng 0). Khi đó điểm ban đầu **đúng bằng model gốc M0**, nên mọi thay đổi đều do train mà ra. |
| **Noise** | $\mathcal N(0,1)$ | $\sigma = 0{,}1$ | Cả hai cộng nhiễu vào câu hỏi đưa vào hypernetwork khi train. Nhiễu của nhóm nhỏ hơn 10 lần, vì nhiễu cỡ 1 sẽ lấn át vector đã chuẩn hoá. |
| **Batch** | 320, in-batch | 32 + 7 hard negatives | QuARI dùng batch lớn và chỉ lấy trang sai từ các câu khác trong batch. Nhóm dùng batch nhỏ hơn (giới hạn bộ nhớ, vì mỗi trang có hàng trăm vector), bù bằng 7 trang sai khó cho mỗi câu. |
| **Semi-pos.** | both directions | query → page only | Mục tiêu mềm $w_k$ của semi-positive: paper QuARI dùng cho cả hai chiều. Nhóm chỉ dùng ở chiều hàng ($\mathcal L_{row}$); chiều cột là cross-entropy thường. |
| **Query $q'$** | one control token | per token (QMVU) / unchanged (QT) | QuARI có một vector câu hỏi. QMVU sửa **từng token** câu hỏi: $q'_i = \mathrm{normalize}(q_i + \Delta_i)$. QT giữ nguyên câu hỏi ($q' = q$) và chỉ dùng kính $T_q$. |

**Kept** (giữ giống QuARI):
- τ = 0,07;
- AdamW với learning rate giảm theo cosine;
- kính dạng tích hai ma trận $T = UV^\top$;
- chuẩn hoá $\ell_2$ vector trang sau khi chiếu ($Td$ chia cho độ dài của nó), để điểm vẫn là cosine.

Chuẩn hoá $Td$ là điểm cốt lõi của QuARI. Nếu bỏ bước này thì $q'\cdot(Td) = (T^\top q')\cdot d$, tức kính chỉ còn là một cách sửa câu hỏi.

---

## 3. Những chỗ lệch khác không có trong ảnh

Ảnh chỉ ghi các khác biệt chính. Các chỗ lệch nhỏ hơn:
- token U/V ban đầu = type embedding + embedding chỉ số, không phải 0;
- positional embedding học được;
- q′ dạng residual;
- số vòng lặp L = 4 là giả định, vì paper không ghi;
- dữ liệu train nhỏ hơn paper nhiều.

Danh sách đầy đủ ở `CLAUDE.md` mục 3 và `METHOD_QMV_UPDATE.md`.
