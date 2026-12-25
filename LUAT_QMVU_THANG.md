# QMVU tốt hơn MaxSim gốc ở những nhóm câu hỏi nào?

> **Ghi chú lịch sử.** Giữ nguyên số đo theo cấu hình và cách lấy trung bình của tài liệu này. Để sửa báo cáo, dùng [NB19 cùng τ = 0,07](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) và [hướng dẫn cập nhật](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md). QT − QMVU trên ColPali / ColSmol là +0,077 / +0,055 điểm nDCG@10 trên 14.514 lượt và +0,31 / +0,63 trên 12.498 lượt B đã chọn theo QT. Thiếu điểm từng lượt QMVU cùng cấu hình của ColQwen2.5.

*Kết quả phân tích khám phá trên toàn bộ bộ test ViDoRe v3 (notebook 20, ngày 05/12/2026).*

## 1. Bối cảnh ngắn gọn

- **Bài toán:** cho một câu hỏi bằng chữ, tìm đúng trang tài liệu (ảnh chụp trang PDF) chứa câu trả lời.
- **MaxSim gốc** (gọi tắt là M0): cách chấm điểm chuẩn của các model ColPali / ColQwen / ColSmol. Mỗi từ trong câu hỏi đi tìm
  mảnh trang giống nó nhất, rồi cộng điểm lại.
- **QMVU:** phương pháp của nhóm. Một mạng nhỏ đọc câu hỏi rồi "chỉnh kính" (một phép biến đổi riêng cho câu hỏi đó) trước khi
  chấm điểm, theo ý tưởng của QuARI.
- **Bộ test:** ViDoRe v3 gồm 8 bộ tài liệu (tài chính, dược, vật lý, năng lượng, nhân sự, công nghiệp, khoa học máy tính) và
  14.514 câu hỏi (2.419 câu gốc × 6 ngôn ngữ).
- **Kết quả tổng thể:** trên toàn bộ bộ test, QMVU **kém** MaxSim gốc ở cả 3 model:
  - ColQwen2.5: −3,3 điểm nDCG@10;
  - ColPali v1.3: −1,3 điểm;
  - ColSmol-256M: −1,5 điểm.

  Tài liệu này **không** thay đổi kết luận đó. Nó chỉ chỉ ra **những nhóm câu hỏi nhỏ mà ở đó QMVU làm tốt hơn**.

## 2. Cách đọc các bảng

- **Luật** = mô tả một nhóm câu hỏi bằng 1–2 điều kiện. Ví dụ: "tài liệu ngành dược *và* đáp án nằm trong biểu đồ".
- **"25% … nhất"**: mỗi đặc trưng (độ dài câu, số chữ số trên trang…) được chia làm 4 phần bằng nhau, tính riêng trong từng
  model. Ví dụ "trang thuộc 25% trang có nhiều chữ số nhất".
- **Số câu**: số câu hỏi thoả luật. Mỗi bản dịch được tính là một câu, nên một câu gốc có thể đóng góp tới 6 lần. Ở bảng "cả 3
  model", mỗi câu còn được đếm thêm 3 lần, một lần cho mỗi model.
- **Hơn về xếp hạng (nDCG@10)**: QMVU xếp các trang đúng lên cao hơn trong 10 kết quả đầu bao nhiêu điểm, trên thang 0–100.
  Ví dụ +2,5 nghĩa là tốt hơn 2,5 điểm.
- **Hơn về trang đầu (Hit@1)**: tỉ lệ câu có trang đứng đầu là trang đúng, QMVU cao hơn bao nhiêu điểm phần trăm.
- **Ổn định qua 3 lần train**: QMVU được train 3 lần độc lập. "3/3" nghĩa là cả 3 lần đều cho kết quả tốt hơn ở nhóm này.
- **Chắc chắn về thống kê (✔)**: khoảng tin cậy 95% nằm hẳn trên 0. Khoảng này tính có xét việc 6 bản dịch của cùng một câu
  không độc lập với nhau.

## 3. ColSmol-256M (model nhỏ nhất)

Đây là model QMVU có nhiều nhóm thắng nhất. Gần như mọi nhóm nổi bật đều xoay quanh **tài liệu ngành dược** và **nội dung nhiều
con số** (biểu đồ, bảng).

| # | Nhóm câu hỏi (luật) | Số câu | Hơn về xếp hạng | Hơn về trang đầu | Ổn định | Chắc chắn |
|---|---|---|---|---|---|---|
| 1 | Tài liệu ngành dược, và câu hỏi **rất ít từ trùng** với chữ trên trang đúng (25% ít trùng nhất) | 400 | +2,6 | +5,2 | 3/3 | ✔ |
| 2 | Tài liệu ngành dược, và trang đúng **chứa rất nhiều bảng** (25% nhiều bảng nhất) | 234 | +2,5 | +4,7 | 3/3 | ✔ |
| 3 | Tài liệu ngành dược, và đáp án nằm trong **biểu đồ** | 426 | +2,4 | +3,8 | 3/3 | ✔ |
| 4 | Tài liệu ngành dược, và trang đúng **dày đặc chữ số** (25% nhiều số nhất) | 474 | +2,1 | +3,3 | 3/3 | ✔ |
| 5 | Tài liệu ngành dược, và câu hỏi **về con số** (numerical) | 300 | +1,9 | +5,1 | 3/3 | ✔ (trang đầu) |
| 6 | Tài liệu ngành dược, và trang đúng có bảng (từ mức vừa trở lên) | 570 | +1,8 | +4,6 | 3/3 | ✔ |
| 7 | Đáp án nằm trong **biểu đồ**, và vùng chứa đáp án **chiếm diện tích lớn** trên trang | 816 | +1,7 | +2,0 | 3/3 | ✔ |
| 8 | Câu hỏi về con số, được **máy sinh bằng công cụ Gretel** | 342 | +1,6 | +2,7 | 3/3 | ✔ |
| 9 | Vùng chứa đáp án lớn, và trang đúng dày đặc chữ số | 894 | +1,5 | +1,7 | 3/3 | ✔ |
| 10 | Tài liệu ngành dược, và câu hỏi được **sinh từ hình ảnh** của trang | 630 | +1,3 | +3,3 | 3/3 | ✔ |
| 11 | Đáp án nằm trong biểu đồ, và trang đúng dày đặc chữ số | 954 | +1,2 | +1,7 | 3/3 | ✔ |
| 12 | Đáp án trong biểu đồ, và câu hỏi viết dạng **từ khoá** (không phải câu hỏi đầy đủ) | 372 | +0,9 | +4,2 | 3/3 | ✔ (trang đầu) |
| 13 | Đáp án trong biểu đồ, và **MaxSim phân vân** giữa 2 trang đầu (điểm rất sát nhau) | 527 | +0,4 | +3,7 | 2/3 | ✔ (trang đầu) |

**Tóm lại cho ColSmol:** QMVU hơn MaxSim khi câu hỏi nhắm vào **biểu đồ / bảng / con số**, nhất là trong tài liệu dược, và khi
**chữ trong câu hỏi ít xuất hiện nguyên văn trên trang**.

## 4. ColPali v1.3

| # | Nhóm câu hỏi (luật) | Số câu | Hơn về xếp hạng | Hơn về trang đầu | Ổn định | Chắc chắn |
|---|---|---|---|---|---|---|
| 1 | Câu hỏi **về con số**, và đáp án **dài** (dài hơn nửa số đáp án) | 225 | +1,8 | +2,1 | 3/3 | ✔ |
| 2 | Trang có **nội dung hỗn hợp** (chữ + hình + bảng), và câu hỏi dạng **so sánh** | 234 | +1,4 | +3,1 | 3/3 | |
| 3 | Tài liệu ngành dược, và câu hỏi dạng từ khoá | 342 | +1,1 | +2,7 | 3/3 | |
| 4 | Trang đúng **rất nhiều chữ** (25% dài nhất), và điểm MaxSim giữa các trang chênh nhau nhiều | 300 | +1,0 | +2,4 | 3/3 | |
| 5 | Trang đúng rất nhiều chữ, và MaxSim **rất tự tin** vào trang đứng đầu | 549 | +0,7 | +1,3 | 3/3 | |
| 6 | Câu hỏi dạng từ khoá, và đáp án **không chứa con số** | 934 | +0,4 | +2,4 | 3/3 | |
| 7 | Tài liệu tài chính tiếng Anh, và đáp án không chứa con số | 492 | +0,4 | +3,1 | 3/3 | |
| 8 | Câu hỏi **tiếng Pháp** và **rất ngắn** (25% ngắn nhất) | 480 | +0,3 | +1,0 | 3/3 | |
| 9 | Câu hỏi rất ngắn, và loại câu hỏi mở (open-ended) | 1025 | +0,1 | +1,9 | 3/3 | |
| 10 | Câu hỏi **cần ghép thông tin từ nhiều chỗ** (multi-hop), và đáp án không chứa con số | 407 | −0,5 | +3,1 | 0/3 | ✔ (trang đầu) |

Dòng 10: QMVU đưa đúng trang lên đầu thường hơn, nhưng làm xấu phần còn lại của top-10, nên nDCG vẫn âm.

**Tóm lại cho ColPali:** QMVU hơn MaxSim ở câu hỏi **về con số có đáp án dài**, câu **so sánh** trên trang nội dung hỗn hợp, và
câu **ngắn / dạng từ khoá**. Chỉ dòng 1 đạt mức chắc chắn về thống kê cho xếp hạng.

## 5. ColQwen2.5 (model mạnh nhất)

Ở model này QMVU kém nhiều nhất. Chỉ có 24 nhóm mà QMVU hơn về xếp hạng, và **không nhóm nào chắc chắn về thống kê**.

| # | Nhóm câu hỏi (luật) | Số câu | Hơn về xếp hạng | Hơn về trang đầu | Ổn định | Chắc chắn |
|---|---|---|---|---|---|---|
| 1 | Câu hỏi **về con số**, và trang đúng **ít chữ** (25% ngắn nhất) | 216 | +1,4 | +4,3 | 3/3 | |
| 2 | Câu hỏi **cần ghép thông tin từ nhiều chỗ** (multi-hop), và câu không dài (nửa ngắn hơn) | 278 | +0,7 | +2,4 | 3/3 | |
| 3 | Tài liệu **vật lý**, và câu hỏi dạng trích đoạn (extractive) | 462 | +0,6 | +2,1 | 3/3 | |
| 4 | Vùng chứa đáp án lớn, và trang nằm **sâu trong tài liệu** (25% số trang lớn nhất) | 558 | +0,6 | +0,5 | 3/3 | |
| 5 | Câu hỏi multi-hop, và câu ít từ | 229 | +0,3 | +2,5 | 3/3 | |
| 6 | Tài liệu **khoa học máy tính**, và vùng đáp án nằm ở **phần trên** của trang | 204 | +0,2 | +2,5 | 2/3 | |
| 7 | Tài liệu ngành dược, và câu hỏi rất ngắn | 537 | +0,2 | +1,2 | 3/3 | |
| 8 | Vùng chứa đáp án lớn, và câu hỏi dạng từ khoá | 624 | +0,1 | +1,9 | 3/3 | |
| 9 | Câu hỏi **tiếng Anh**, và đáp án nằm ở **ít vùng** trên trang | 709 | −0,2 | +2,3 | 1/3 | ✔ (trang đầu) |

**Tóm lại cho ColQwen:** QMVU chỉ nhỉnh hơn một chút ở câu hỏi **về con số / ghép nhiều chỗ** và câu **ngắn**. Các mức chênh nhỏ
và không chắc chắn.

## 6. Xét chung cả 3 model

Khi gộp cả 3 model, chỉ có 6 nhóm mà QMVU hơn về xếp hạng, đều rất nhỏ và **không nhóm nào chắc chắn về thống kê**:

| # | Nhóm câu hỏi (luật) | Số câu (× 3 model) | Hơn về xếp hạng | Hơn về trang đầu | Ổn định |
|---|---|---|---|---|---|
| 1 | Vùng chứa đáp án lớn, và nội dung **không phải văn bản thuần** (bảng, biểu đồ, hình) | 990 | +0,4 | +0,7 | 3/3 |
| 2 | Tài liệu ngành dược, và câu hỏi dạng từ khoá | 1026 | +0,3 | +1,9 | 2/3 |
| 3 | Tài liệu tài chính tiếng Anh, và MaxSim rất tự tin vào trang đứng đầu | 916 | +0,2 | +0,3 | 3/3 |
| 4 | Đáp án nằm ở nhiều tài liệu, và trang đúng chứa nhiều bảng | 1044 | +0,2 | +0,5 | 1/3 |
| 5 | Đáp án nằm ở nhiều tài liệu, và trang đúng dày đặc chữ số | 972 | +0,1 | +0,1 | 1/3 |
| 6 | Tài liệu ngành dược, và đáp án nằm trong biểu đồ | 1278 | +0,1 | −0,1 | 2/3 |

**Điểm chung xuất hiện ở nhiều model:**
1. **Nội dung dạng số / trực quan:** biểu đồ, bảng, trang nhiều chữ số, câu hỏi về con số. Gặp ở cả 3 model, rõ nhất ở ColSmol.
2. **Tài liệu ngành dược:** nổi bật ở ColSmol, có xuất hiện ở ColPali và ColQwen.
3. **Câu hỏi ngắn hoặc dạng từ khoá:** gặp ở cả 3 model, nhưng mức hơn nhỏ.
4. **Câu hỏi ít trùng chữ với trang đúng** (ColSmol): khi MaxSim không thể "dò chữ" để khớp, phép chỉnh kính của QMVU giúp được
   nhiều hơn.

## 7. Lưu ý khi dùng các luật này

- Đây là **phân tích khám phá**. Mỗi bảng đã thử khoảng **14.600 luật** trên cùng bộ dữ liệu, nên một phần các nhóm "thắng" có
  thể chỉ do may rủi. Nhóm đáng tin hơn là nhóm vừa **ổn định 3/3 lần train** vừa **chắc chắn về thống kê (✔)**; hầu hết nằm
  ở ColSmol.
- Các nhóm này **không lặp lại đồng đều ở cả 3 model**. Không có luật nào vừa chắc chắn khi gộp cả 3 model, vừa đúng ở ít nhất
  2 trong 3 model.
- Vì vậy nên trình bày các luật trên như **quan sát gợi ý** về nơi phương pháp có tiềm năng, không phải kết luận đã được chứng
  minh.
