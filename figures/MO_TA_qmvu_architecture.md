# Mô tả ảnh `qmvu_architecture.png`

Ảnh vẽ đường đi của **một câu hỏi** và **một trang ứng viên** qua mô hình, từ trái sang phải, gồm 3 khung lớn:
- (a) encoder đóng băng;
- (b) hypernetwork $H_\theta$;
- (c) phần chấm điểm.

Dưới khung (b) có chú thích ký hiệu và hai thẻ so sánh QMVU với QT.

Số chiều lấy từ code `baselines/qmv_update.py` (lớp `QMVU`).

---

## 0. Vài khái niệm cần biết trước

| Từ | Nghĩa |
|---|---|
| **Token** | Một mảnh của câu hỏi (một từ hoặc một phần của từ). Mỗi token được encoder biến thành một vector 128 số. |
| **Patch** | Một ô nhỏ của ảnh trang (ảnh trang được cắt thành lưới ô). Mỗi patch cũng thành một vector 128 số. |
| **Multi-vector** | Một câu hỏi là *nhiều* vector (mỗi token một vector), một trang cũng là *nhiều* vector (mỗi patch một vector). Model "single-vector" thì nén cả câu hỏi / cả trang thành một vector. |
| **Cosine** | Độ giống về hướng của hai vector, từ −1 đến 1. Với vector dài 1 thì cosine = tích vô hướng $a^\top b$. |
| **MaxSim** | Cách chấm điểm của họ ColPali: mỗi token câu hỏi tìm patch giống nó nhất, rồi lấy trung bình các điểm "giống nhất" đó. |
| **M0** | Model gốc đóng băng chấm bằng MaxSim, không có hypernetwork. Là mốc để so. |

Ký hiệu kích thước: $m$ là số token câu hỏi, $n$ là số patch của trang, $r = 128$ là số cột của ma trận $U$, $V$.

---

## 1. Khung (a): Frozen multi-vector encoder

Bông tuyết (❄) nghĩa là **đóng băng**: không train, trọng số giữ nguyên. Dòng "ColQwen2.5 · ColPali · ColSmol" là ba backbone đã dùng; mỗi lần chạy dùng một backbone.

| Phần trong ảnh | Ý nghĩa | Kích thước |
|---|---|---|
| Ô chữ "Query: What was ACME's revenue in 2023?" | Câu hỏi dạng chữ, có tiền tố "Query: " như cách chấm MTEB. | — |
| Ảnh trang có lưới nét đứt | Ảnh trang tài liệu. Lưới nét đứt là cách cắt ảnh thành các patch. | — |
| "Vision enc." (hình thang) | Phần đọc ảnh của encoder, biến mỗi patch thành vector. | — |
| "Language model" (khối dọc) | Mô hình ngôn ngữ dùng chung cho cả câu hỏi và trang. | — |
| "proj." | Lớp chiếu cuối, đưa mọi vector về 128 chiều. | → 128 |
| Cột tím $q_1 \dots q_m$ | Vector các token câu hỏi. Ô gạch chéo cuối cột là **token đệm (augmentation)**: 10 token đặc biệt encoder tự thêm vào cuối câu hỏi, vẫn được dùng khi chấm điểm. | $Q \in \mathbb{R}^{m\times128}$ |
| Cột xanh lá $d_1 \dots d_n$ | Vector các patch của trang. | $D \in \mathbb{R}^{n\times128}$ |

Mọi vector $q_i$, $d_j$ đều có độ dài 1. Phần này chạy một lần rồi lưu lại (cache), vì encoder không đổi.

---

## 2. Khung (b): Query adaptation network $H_\theta$ (phần được train)

Đây là **hypernetwork**: một mạng nhỏ đọc câu hỏi rồi **sinh ra tham số khác** (ma trận $T_q$) dùng riêng cho câu hỏi đó. Chỉ phần này được train, khoảng 3,7 triệu tham số (đếm từ code: QMVU 3.689.600; QT 3.590.400 vì nhánh $\mathrm{MLP}_q$ bị khoá).

Đi theo mũi tên, từ trái sang phải:

| Bước | Phần trong ảnh | Làm gì | Kích thước vào → ra |
|---|---|---|---|
| 1 | ⊕ với "noise $\sigma\,\mathcal U[0,1]\,\mathcal N(0,I)$ (training only)", mũi tên nét đứt | **Chỉ khi train**: cộng nhiễu ngẫu nhiên vào câu hỏi *trước khi đưa vào* $H_\theta$, để mạng không học thuộc. Công thức $\tilde q_i = q_i + \sigma u \varepsilon_i$, với $\sigma=0{,}1$, $u$ ngẫu nhiên trong $[0,1]$ và $\varepsilon_i$ ngẫu nhiên chuẩn. Khi test thì không có nhiễu. | $m\times128 \to m\times128$ |
| 2 | "MLP +LN", chữ "+ pos, type emb." và "128 → 256" | Mạng 2 lớp (Linear 128→256, GELU, Linear 256→256), chuẩn hoá LayerNorm, rồi cộng thêm vector vị trí (token thứ mấy) và vector loại (token chữ hay token đệm). | $m\times128 \to m\times256$ |
| 3 | Cột tím $x_1\dots x_m$ ("$m\times256$") | Token câu hỏi đã sẵn sàng cho Transformer. | $m\times256$ |
| 4 | Cột vàng $u_1\dots u_r$, $v_1\dots v_r$, ngoặc "factor tokens, $2r\times256$ ($r=128$)" | Thêm $2r = 256$ **token phụ**. Ban đầu mỗi token phụ = vector loại (U hoặc V) + vector số thứ tự. Sau khi qua Transformer, chúng sẽ thành các cột của ma trận $U$ và $V$. | $2r\times256$ |
| 5 | Khối cam "Transformer encoder, 4 layers, $d=256$, 8 heads, FFN 1024" | Cả $m + 2r$ token đi qua Transformer 4 lớp. Nhờ cơ chế attention, token phụ "đọc" được câu hỏi, nên $U$, $V$ phụ thuộc vào câu hỏi. | $(m{+}2r)\times256 \to (m{+}2r)\times256$ |
| 6 | Mũi tên vòng "repeat $L=4$ times (+ step embedding $t$)" | Lặp Transformer 4 vòng. Mỗi vòng, token phụ lấy kết quả vòng trước; token câu hỏi được cộng thêm vector "vòng thứ $t$". | như trên |
| 7 | Cột ra $h_1\dots h_m$, $u_1\dots u_r$, $v_1\dots v_r$ | Kết quả sau vòng cuối. | $m\times256$, $r\times256$, $r\times256$ |
| 8 | Ba hình thang $\mathrm{MLP}_q$, $\mathrm{MLP}_u$, $\mathrm{MLP}_v$; ghi chú "LN, Linear, GELU, Linear, 256→256→128, per token" | Ba bộ giải mã (decoder), áp riêng cho từng token: LayerNorm, Linear 256→256, GELU, Linear 256→128. | mỗi token $256 \to 128$ |
| 9 | Nhánh trên: $\Delta_i$ → ⊕ (cộng $q_i$ sạch đi từ đường "clean $q_i$ (residual)") → "$\ell_2$ norm" | $\mathrm{MLP}_q$ cho độ chỉnh $\Delta_i$. Cộng vào **câu hỏi gốc không nhiễu** rồi chuẩn hoá về độ dài 1: $q'_i = (q_i+\Delta_i)/\lVert q_i+\Delta_i\rVert$. | $q' \in \mathbb{R}^{m\times128}$ |
| 10 | Khung tím nét đứt "**QMVU only**" | Nhánh ở bước 9 **chỉ có ở QMVU**. QT không dùng nhánh này. | — |
| 11 | "$+P$", hai thanh dọc $U$, $V$, chữ "$U,V \in \mathbb{R}^{128\times r}$" | Đầu ra của $\mathrm{MLP}_u$ ($r$ vector 128 chiều) xếp thành ma trận rồi cộng với $P$. $P$ là ma trận cơ sở PCA cố định của các vector patch (tính một lần từ dữ liệu train, không học). | $U, V \in \mathbb{R}^{128\times128}$ |
| 12 | Ô vàng lưới $T_q$, chữ "$T_q = UV^\top \in \mathbb{R}^{128\times128}$ (init: $T_q = I$)" | **Kính riêng của câu hỏi**: $T_q = U V^\top$. Lúc khởi tạo, lớp cuối của các decoder bằng 0 nên $U = V = P$, và $PP^\top = I$ (vì $P$ trực giao). Do đó $T_q = I$ (không đổi gì) và mô hình **bắt đầu đúng bằng M0**. | $128\times128$ |

---

## 3. Khung (c): Query-specific late interaction (chấm điểm)

| Phần trong ảnh | Làm gì | Kích thước |
|---|---|---|
| Đường ngang dưới đáy "patch embeddings of candidate pages $D \in \mathbb{R}^{n\times128}$" | Các vector patch của trang ứng viên đi từ encoder sang. | $n\times128$ |
| ⊗ nhận mũi tên từ $T_q$, chữ "$T_q d_j \in \mathbb{R}^{128}$" | Nhân mỗi patch với kính: $T_q d_j$. | mỗi patch 128 |
| "$\ell_2$ norm" (dưới, viền vàng) | Chuẩn hoá lại mỗi patch về độ dài 1: $\tilde d_j = T_q d_j / \lVert T_q d_j\rVert$. Bước này là lõi của QuARI: mỗi patch bị chia cho một số khác nhau, nên có thể đổi patch nào thắng (xem `MO_TA_qmvu_loss_vs_quari.md` và slide 16–17). | $\tilde d \in \mathbb{R}^{n\times128}$ |
| Hàng ô xanh lá "$\tilde d$", chữ "$n\times128$" | Các patch đã biến đổi. | $n\times128$ |
| Cột tím "$q'$" (mũi tên "updated query tokens $q' \in \mathbb{R}^{m\times128}$") | Token câu hỏi dùng để chấm: QMVU dùng $q'$ đã cập nhật, QT dùng $q$ gốc. | $m\times128$ |
| Lưới màu "$\cos(q'_i, \tilde d_j)$, $m\times n$" | Bảng cosine giữa mọi token và mọi patch. Màu càng đậm càng giống. | $m\times n$ |
| Ô viền đỏ trong lưới | Ô lớn nhất của mỗi hàng: patch khớp nhất với token đó. | — |
| Cột "$\max_j$" | Giá trị lớn nhất của từng hàng. | $m$ số |
| Mũi tên "mean$_i$" → ô "$s(q,p)$" | Trung bình $m$ số đó = **điểm của trang** cho câu hỏi này. | 1 số |

Công thức gộp: $\displaystyle s(q,p) = \frac{1}{m}\sum_{i=1}^{m} \max_{j} \cos(q'_i, T_q d_j)$.

Các trang ứng viên được xếp hạng theo $s(q,p)$ từ cao xuống thấp.

**Ví dụ nhỏ:** câu hỏi có 3 token. Max của từng hàng là 0,9; 0,8; 0,7, nên $s = (0{,}9+0{,}8+0{,}7)/3 = 0{,}8$. Trang nào có $s$ cao hơn thì đứng trên.

---

## 4. Chú thích ký hiệu (hàng giữa)

| Ký hiệu | Nghĩa |
|---|---|
| ❄ frozen | Phần đóng băng, không train. |
| Ô xám "trainable: $H_\theta$ only (≈3.7M params)" | Chỉ hypernetwork được train. |
| Nét đứt "training only" | Chỉ có khi train (ở đây là nhiễu). |
| Ô gạch chéo "aug. tokens" | Token đệm của câu hỏi. |

---

## 5. Hai thẻ dưới cùng: QMVU và QT

| Thẻ | Đọc thế nào |
|---|---|
| **QMVU**, "query tokens + pages adapted" | $q \to H_\theta \to$ hai đầu ra: $q'$ (màu tím đậm hơn, tức token đã bị đổi) và $T_q$. Cả câu hỏi lẫn trang đều được điều chỉnh. |
| **QT**, "only pages adapted" | $H_\theta$ chỉ sinh $T_q$. Câu hỏi đi thẳng sang phải (mũi tên tím vượt trên $H_\theta$), giữ nguyên màu, ghi $q' = q$. Chỉ phía trang thay đổi. |

Hai biến thể dùng chung mọi thứ khác: encoder, Transformer, $T_q$, cách chấm, loss, τ = 0,07.
