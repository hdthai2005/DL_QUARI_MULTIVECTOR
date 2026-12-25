# Kiến trúc: ColPali (multi-vector) + hypernetwork kiểu QuARI

Viết theo code đang chạy: [baselines/qmv_update.py](baselines/qmv_update.py). Đọc theo thứ tự từ trên xuống.

**Bài toán:** cho một câu hỏi bằng chữ, tìm đúng **trang tài liệu** (ảnh) trả lời được câu hỏi đó.

**Ý chính trong một câu:** giữ nguyên model ColPali, chỉ thêm một mạng nhỏ đọc câu hỏi rồi "đeo cho tài liệu một cặp
kính" riêng cho câu hỏi đó, sau đó chấm điểm lại.

---

## 1. Single-vector và multi-vector khác nhau thế nào

| | Single-vector (CLIP, SigLIP) | Multi-vector (ColPali, ColQwen, ColSmol) |
|---|---|---|
| Một trang được biểu diễn bằng | **1** vector | **hàng trăm đến hơn nghìn** vector, mỗi vector ứng với một mảnh ảnh |
| Một câu hỏi | 1 vector | mỗi mảnh từ (token) một vector |
| Chấm điểm | 1 phép cosine | MaxSim (mục 3) |
| Ví dụ đời thường | Tóm tắt cả trang bằng một câu rồi so | Giữ nguyên chi tiết; mỗi từ trong câu hỏi tự đi tìm chỗ khớp nhất trên trang |

---

## 2. Pipeline ColPali (model gốc, gọi là M0)

```
        ẢNH TRANG TÀI LIỆU                              CÂU HỎI (chữ)
              |                                              |
     cắt thành các ô nhỏ (patch)                     tách thành token
              |                                              |
   +----------------------+                       +----------------------+
   | model đọc ảnh + chữ  |   <- cùng một model,  | model đọc ảnh + chữ  |
   |       (VLM)          |      ĐÓNG BĂNG        |       (VLM)          |
   +----------------------+                       +----------------------+
              |                                              |
      lớp chiếu xuống 128 số                        lớp chiếu xuống 128 số
              |                                              |
     d_1, d_2, ..., d_n                              q_1, q_2, ..., q_m
     (n vector, mỗi vector 128 số)                   (m vector, mỗi vector 128 số)
              \                                              /
               \------------------  MaxSim  ----------------/
                                      |
                               điểm của trang
```

- **VLM** (vision-language model) là model hiểu cả ảnh lẫn chữ. ColQwen2.5 dựng trên Qwen2.5-VL, ColPali trên PaliGemma,
  ColSmol trên SmolVLM.
- Vector trang được tính **một lần** rồi lưu lại. Khi có câu hỏi chỉ cần tính vector câu hỏi.
- Vector đều được chuẩn hoá về độ dài 1.
- Câu hỏi gồm cả phần mở đầu `"Query: "`, nội dung, và 10 token đệm ở cuối.

---

## 3. MaxSim: cách chấm điểm

Với **mỗi token câu hỏi**, tìm mảnh trang giống nhất, rồi lấy trung bình:

```
điểm(câu hỏi, trang) = (1/m) × Σ_i  max_j  cos(q_i , d_j)
```

**Ví dụ tự đặt để minh hoạ** (vector 2 số thay vì 128):

Câu hỏi có 2 token: q1 = (1, 0), q2 = (0, 1). Trang có 3 mảnh: d1 = (1, 0), d2 = (0,6; 0,8), d3 = (0, −1).

| | d1 | d2 | d3 | Lấy lớn nhất |
|---|---|---|---|---|
| q1 | **1,0** | 0,6 | 0,0 | 1,0 |
| q2 | 0,0 | **0,8** | −1,0 | 0,8 |

Điểm trang = (1,0 + 0,8) / 2 = **0,9**.

Chấm mọi trang như vậy, xếp từ cao xuống thấp là ra kết quả tìm kiếm.

---

## 4. Hypernetwork là gì

| Mạng thường | Hypernetwork |
|---|---|
| Đầu vào → **đầu ra là kết quả** (một vector, một nhãn) | Đầu vào → **đầu ra là trọng số** của một phép tính khác |
| Trọng số cố định sau khi train | Trọng số đổi theo từng đầu vào |

Ví dụ đời thường: mạng thường giống **một cặp kính dùng chung cho mọi người**. Hypernetwork giống **người thợ kính**: nhìn
từng khách rồi cắt một cặp kính riêng.

Ở đây:
- "khách" là **câu hỏi**;
- "cặp kính" là một ma trận **T cỡ 128 × 128**;
- đeo kính nghĩa là nhân T với **mọi vector của trang**: d → T·d.

Trở lại ví dụ mục 3, giả sử thợ kính cho ra T làm chiều thứ hai mạnh gấp đôi (nhân xong rồi chuẩn hoá lại):

| | Trước khi đeo | Sau khi đeo |
|---|---|---|
| d1 | (1, 0) | (1, 0) |
| d2 | (0,6; 0,8) | (0,35; 0,94) |
| d3 | (0, −1) | (0, −1) |
| Điểm trang | (1,0 + 0,8)/2 = 0,90 | (1,0 + 0,94)/2 = 0,97 |

Điểm một trang tăng chưa nói lên gì. Cái quan trọng là **thứ tự giữa các trang**: kính tốt phải nâng trang đúng lên cao
hơn các trang sai.

---

## 5. QuARI gốc và bản của project

**QuARI gốc** (arXiv 2505.21647) làm cho model single-vector:

```
câu hỏi q (1 vector) --> hypernetwork --> q' (câu hỏi đã chỉnh)  và  T (kính)
điểm = cos( q' , T·d )
```

**Project này** đưa sang multi-vector:

```
câu hỏi q_1..q_m --> hypernetwork --> q'_1..q'_m  và  MỘT T chung cho cả câu hỏi
điểm = (1/m) × Σ_i max_j cos( q'_i , T·d_j )
```

Có hai biến thể cần phân biệt:

| Tên | Hypernetwork sinh ra | Ý nghĩa |
|---|---|---|
| **QMVU** | q′ **và** T | Gần QuARI nhất: chỉnh cả câu hỏi lẫn tài liệu |
| **QT** | **chỉ T**, giữ q′ = q | Chỉ đeo kính cho tài liệu, không đụng câu hỏi |

(Các lần chạy cũ còn có **TA**: một T duy nhất dùng chung cho mọi câu, không có hypernetwork, dùng làm đối chứng.)

---

## 6. Bên trong hypernetwork

```
 vector câu hỏi q            128 token U (trống)      128 token V (trống)
 [m × 128]                   [128 × 256]              [128 × 256]
     |                              \                     /
 MLP: 128 -> 256                     \                   /
 + vị trí + loại token                \                 /
     |                                 \               /
     +---------------------->  ghép thành một dãy [m + 256 token, mỗi token 256 số]
                                           |
                              Transformer 4 lớp, 8 head        <--+
                              (các token "nhìn" lẫn nhau)         |  lặp L = 4 vòng:
                                           |                      |  U, V được tinh chỉnh dần,
                                           +----------------------+  câu hỏi giữ nguyên
                                           |
                 +-------------------------+-------------------------+
                 |                         |                         |
         đầu ra m token câu hỏi     đầu ra 128 token U        đầu ra 128 token V
                 |                         |                         |
               dec_q                     dec_u                     dec_v
                 |                         |                         |
      q'_i = chuẩn hoá(q_i + Δ_i)   mỗi token -> 1 cột của U   mỗi token -> 1 cột của V
      [m × 128]                     U [128 × 128]              V [128 × 128]
                                           \                         /
                                            \------  T = U·Vᵀ  -----/
                                                    [128 × 128]
```

Giải thích từng ý:

- **Token U, V** là 256 "ô trống" mà mạng điền dần. Mỗi ô cuối cùng trở thành một cột của U hoặc V.
- **Vì sao tách T thành U và V:** ma trận 128 × 128 có 16.384 số, khó sinh một lần. Sinh từng cột bằng từng token thì
  transformer làm tự nhiên. Đây là cách của QuARI.
- **Attention** cho phép mỗi ô U/V "đọc" câu hỏi để biết nên điền gì.
- **dec_q, dec_u, dec_v** là 3 MLP nhỏ đổi 256 số về 128 số.
- **QT** bỏ qua `dec_q`: q′ = q.
- Kích thước: khoảng **3,7 triệu tham số**, rất nhỏ so với VLM (vài trăm triệu đến vài tỉ).

**Khởi tạo đặc biệt:** lớp cuối của 3 decoder bằng 0, còn U và V được cộng sẵn một nền P (ma trận trực giao). Vì vậy
trước khi train: T = ma trận đơn vị (kính không độ) và q′ = q, nên **điểm đúng bằng M0**. Train chỉ có thể đi ra từ điểm
xuất phát đó.

---

## 7. Lúc train

```
1. Lấy 32 câu hỏi. Mỗi câu chấm với 41 trang:
     - 32 trang đúng của cả batch (trang đúng của câu khác là trang sai của câu này)
     - 7 trang sai khó (nhìn rất giống trang đúng)
     - 2 trang "gần đúng" (láng giềng của trang đúng, được cho một phần điểm)
2. Hypernetwork sinh T (và q') cho từng câu
3. Chấm MaxSim có kính
4. Loss: kéo điểm trang đúng lên, đẩy điểm trang sai xuống
5. Cập nhật CHỈ hypernetwork. VLM không đổi.
```

- **τ (nhiệt độ)** là con số chia điểm trước khi tính loss. τ nhỏ thì loss phạt gắt chênh lệch nhỏ. Bản đang dùng để báo
  cáo là **τ = 0,07** (như QuARI).
- **Nhiễu:** khi train, cộng nhiễu vào đầu vào của hypernetwork (không cộng vào câu hỏi dùng để chấm).
- 5.000 bước, AdamW, learning rate 1e-5 giảm về 2e-7.
- Dữ liệu cho ViDoRe v3: ColPali train set + VDR tiếng Anh (khoảng 30 nghìn câu). Bản MMDocIR train riêng trên dữ liệu
  MMDocIR.

---

## 8. Lúc dùng (test)

```
Câu hỏi
  |
  +--> VLM --> q_1..q_m
  |               |
  |               +--> M0 chấm toàn kho --> lấy top-100 trang      (bước 1: lọc thô)
  |               |
  |               +--> hypernetwork --> T (và q')
  |                                       |
  +------------------------------->  chấm lại 100 trang với T      (bước 2: xếp hạng lại)
                                          |
                                     thứ tự cuối cùng
```

- **ViDoRe v3:** xếp hạng lại top-100 của M0. Trang đúng nằm ngoài top-100 thì không cứu được.
- **MMDocIR:** mỗi câu chỉ tìm trong tài liệu của nó, nên chấm mọi trang của tài liệu đó.
- **Vì sao phải lọc thô trước:** T đổi theo câu hỏi, nên không thể nhân sẵn T vào kho trang rồi lập chỉ mục.

---

## 9. Cái nào đóng băng, cái nào học

| Thành phần | Trạng thái |
|---|---|
| VLM (ColQwen2.5 / ColPali / ColSmol) và lớp chiếu 128 | **đóng băng** |
| Vector trang | tính một lần, lưu lại |
| Hypernetwork (MLP đầu vào, token U/V, transformer, 3 decoder) | **học** |
| P (nền để kính bắt đầu từ "không độ") | cố định |

---

## 10. Khác QuARI gốc ở đâu

| Mục | QuARI gốc | Project |
|---|---|---|
| Backbone | single-vector | multi-vector + MaxSim |
| Hạng của T | 64 | 128 (đủ hạng) |
| Khởi tạo | ngẫu nhiên, token U/V bằng 0 | T = đơn vị; token U/V có embedding học được |
| q′ | sinh trực tiếp | q + phần chỉnh (QT: giữ nguyên q) |
| Mã vị trí | hình sin | học được |
| Batch; mức nhiễu σ | 320; 1 | 32; 0,1 |
| Trang sai khó | không thấy mô tả | 7 trang mỗi câu |
| Dữ liệu | hàng triệu ảnh | khoảng 30 nghìn câu |

---

## 11. Muốn đọc code thì xem đâu

| Phần | Chỗ trong code |
|---|---|
| Cấu hình | [qmv_update.py:46](baselines/qmv_update.py#L46) |
| Hypernetwork (khai báo các khối) | [qmv_update.py:574](baselines/qmv_update.py#L574) |
| Một lượt chạy xuôi (sinh q′, U, V) | [qmv_update.py:607](baselines/qmv_update.py#L607) |
| Chấm cos(q′, T·d) | [qmv_update.py:635](baselines/qmv_update.py#L635) |
| MaxSim | [qmv_update.py:646](baselines/qmv_update.py#L646) |
| Loss | [qmv_update.py:939](baselines/qmv_update.py#L939) |
| Xếp hạng lại | [qmv_update.py:950](baselines/qmv_update.py#L950) |
