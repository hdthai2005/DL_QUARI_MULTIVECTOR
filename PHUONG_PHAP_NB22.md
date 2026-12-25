# Phương pháp notebook 22: tập con mà một biến thể thắng > thua M0 ở CẢ 3 model

*Viết ngày 2026-12-07 cho chat Claude khác trong cùng dự án (chat phân tích QMVU τ0,02 cũ, nb20/nb21). Mô tả đúng những gì
nb22 đã làm. Số liệu lấy từ `result-notebook-22-qmv-update-cpu.ipynb`. Code: [baselines/qmvu_subset.py](baselines/qmvu_subset.py)
(`VERSION = 1`); hàm sinh notebook là `subset_nb()` trong [build_qmvu_notebooks.py](build_qmvu_notebooks.py); notebook:
[notebooks/22_qt_subset_3models.ipynb](notebooks/22_qt_subset_3models.ipynb). Kết quả tóm tắt nằm ở CLAUDE.md mục 5.15.*

> **Lưu ý cho chat đọc file này:** nb22 chạy trên **QT τ0,07** (`QT_tau07_s0`: chỉ T riêng từng câu, q′ = q, 1 seed), **không
> phải** QMVU τ0,02. Muốn áp cho QMVU cũ thì có vài chỗ phải chọn lại (mục 9). Theo quy tắc của user, **phải hỏi user** trước khi
> chọn, không được tự quyết.

---

## 1. Câu hỏi nb22 trả lời

Tìm tập con **lớn nhất có thể** của bộ test ViDoRe v3 (14.514 câu = 8 corpus × 6 ngôn ngữ) sao cho ở **cả 3 model** (ColQwen2.5,
ColPali v1.3, ColSmol-256M) biến thể thắng M0 nhiều hơn thua. Tập con phải là **một tập chung** cho cả 3 model và xuất được thành
bộ test (queries + qrels theo định dạng ViDoRe v3).

Đây là phân tích **khám phá, chọn sau khi xem kết quả**. Mọi con số trên tập con thiên lệch lên. Luôn báo kèm toàn bộ bộ test.

## 2. Input và kiểm tra khớp

| Input | Dùng để |
|---|---|
| output nb18 của từng model (`qmvu_runs/<model>/runs/QT_tau07_s0/scores_<ck>_<corpus>.npy`, `ndcg10_<ck>_*.npy`, `scores_init_*.npy`) | điểm 100 ứng viên của QT; checkpoint như nb19: ColQwen `last`, ColPali / ColSmol `best` |
| output nb18 `qmvu_runs/<model>/eval_inputs/` (dự phòng: nb15 `qmvu_analysis/inputs/<model>/eval_inputs/`, rồi nb11) | `gains` (mức liên quan của 100 ứng viên) và `idcg` |
| output nb15 bản 2 (`qmvu_analysis/per_query.pkl` + điểm M0) | thứ tự câu, cụm câu hỏi, metadata, điểm M0 |
| `qb-offline-core` + `qb-offline-eval` | metadata ViDoRe v3 (cột sinh câu hỏi, đáp án, bbox, markdown trang) và để xuất parquet |

Thước đo theo câu: xếp điểm (argsort ổn định, NaN xuống cuối) → `qw.metrics_from_order` → Hit@1, nDCG@10, MRR, Recall@10.

**Notebook dừng (assert) nếu một trong các kiểm tra sau sai.** Lần chạy thật đều khớp:
- M0 tính lại so với nb15: nDCG@10 lệch 0, Hit@1 lệch 0 câu;
- nDCG@10 của QT so với file `ndcg10` của nb18: lệch 0;
- điểm khởi tạo của nb18 so với M0 nb15: lệch 1,2e-7;
- số thắng / thua Hit@1 trên toàn bộ bộ test bằng nb19: 266/296, 259/292, 333/317.

## 3. Thắng / thua / hoà

- Δ = biến thể − M0, **theo từng câu**, tính riêng cho từng thước đo (Hit@1 và nDCG@10 được chọn **riêng**).
- Thắng: Δ > 1e-9. Thua: Δ < −1e-9. Còn lại là **hoà**.
- **Câu hoà vẫn nằm trong tập con** nếu thoả luật. "Số câu" của tập con = thắng + thua + hoà. Ví dụ nd10_B_all có 1.990 câu; ở
  ColQwen chia thành 269 thắng / 179 thua / 1.542 hoà.
- Với Hit@1 khoảng 96% số câu là hoà, nên số câu thắng / thua rất ít (vài trăm).
- Cụm câu hỏi = 6 bản dịch + các câu cùng tập trang đúng (`make_groups` của nb15), tổng cộng 2.341 cụm. Mọi CI và đối chứng đều
  tính theo cụm.

## 4. Đặc trưng và điều kiện

**Chỉ dùng đặc trưng KHÔNG phụ thuộc model**, để một luật chọn đúng cùng một tập câu ở cả 3 model. Notebook kiểm tra các cột lấy
từ nb15 (`lang`, `qtype`, `ctype`, `n_rel`, `box_area`, `md_len`…) giống hệt nhau ở 3 model; lần chạy thật lệch 0 câu.

| Loại | Đặc trưng |
|---|---|
| số (ngưỡng P25 / P50 / P75, hai phía `<=` / `>`) | `n_rel`, `n_rel_docs`, `box_area`, `n_boxes`, `md_len`, `x_ans_len`, `x_ans_n`, `x_pno`, `x_relpos`, `x_docpages`, `x_md_pipe`, `x_md_digit`, `x_overlap`, `x_box_cy`, `x_qwords` |
| đúng / sai | `has_digit`, `multi_rel`, `x_ans_digit`, `x_first_page`, `x_box_edge`, `x_multi_grade` |
| phân loại (`==`; riêng `lang` thêm `!= english`) | `lang`, `corpus`, `fmt`, `x_gen`, `x_pipe`, `x_src`, `x_qtg` |
| nhiều nhãn (`has` / `not has`) | `qtype`, `ctype` |

- **Bỏ vì phụ thuộc model:** `n_tok`, `m0_gap12`, `m0_std`, `m0_s1`.
- **Bỏ vì vô dụng** (nb20 đã thấy luôn hoặc gần như luôn bằng 0): `x_md_img`, `x_md_head`.
- Ngưỡng phân vị tính **một lần trên toàn bộ 14.514 câu** (nb20/21 tính riêng từng model). Ngưỡng số được ghi lại (`thr`) để áp
  lại luật về sau.
- Bỏ điều kiện đúng với mọi câu hoặc không đúng câu nào. Lần chạy thật còn 164 điều kiện.
- **Lưu ý:** nhiều đặc trưng đo trên **trang đúng** (`n_rel`, `box_area`, `md_len`, `x_md_digit`, `x_overlap`…). Vì vậy tập con
  là *mô tả bộ test*, không phải quy tắc dùng được lúc chạy thật (lúc đó chưa biết trang nào đúng).

## 5. Nhóm luật (`rule_pool`)

- Luật = 1 điều kiện, hoặc 2 điều kiện trên **2 đặc trưng khác nhau** nối bằng "và".
- Luật vào nhóm nếu: ≥ `MIN_N = 100` câu, ≥ `MIN_CL = 20` cụm, và ở **mọi** model thắng > thua.
- Luật cho ra đúng cùng một tập câu thì chỉ giữ một (so md5 của mask).
- Tính vector hoá bằng nhân ma trận (A·Aᵀ), mỗi thước đo dưới 1 giây.
- Lần chạy thật thử 12.505 luật mỗi thước đo. Số luật đạt: Hit@1 431 (53 thuộc chủ đề trực quan), nDCG@10 277 (22 thuộc chủ đề
  trực quan).

## 6. Gộp tham lam theo 3 mức (`greedy_union`)

Mức phải đạt ở **mọi** model:

| Mức | Điều kiện trên tập gộp |
|---|---|
| A | thắng > thua |
| B | thắng ≥ 1,5 × thua (và thắng > thua) |
| C | thắng > thua và cận dưới CI95 của Δ > 0 |

Thuật toán:
1. Bắt đầu từ tập rỗng.
2. Ở mỗi bước, xét mọi luật còn lại. Chỉ giữ những luật mà nếu gộp thêm thì tập gộp **vẫn đạt mức** ở mọi model.
3. Trong số đó, chọn luật làm tập gộp lớn thêm nhiều nhất. Nếu bằng nhau, chọn luật có độ trội nhỏ nhất
   (thắng − thua)/(thắng + thua) cao hơn.
4. Lặp đến khi không thêm được luật nào. Sau mỗi bước, assert lại rằng tập gộp vẫn đạt mức.

Chi tiết:
- **Cận dưới ở mức C dùng SE giải tích theo cụm** (`qp._group_stats`, Δ − 1,96·SE), giống nb20, để chạy nhanh. Bảng báo cáo
  (mục 10 của notebook) lại dùng **bootstrap theo cụm** (`qa.cluster_ci`, 1000 lần). Hai cách có thể lệch nhau một chút; ví dụ
  nd10_C_all ở ColQwen có cận dưới giải tích 0,00, bootstrap −0,00.
- **Gộp tham lam không bảo đảm ra tập lớn nhất tuyệt đối**, và kết quả không đơn điệu theo mức: trong mô phỏng, tập mức C có lúc
  lớn hơn tập mức A.
- Chạy 2 thước đo × 2 nhóm luật × 3 mức = 12 tập. Hai nhóm luật là "mọi luật" và "chủ đề trực quan" (luật có điều kiện
  `ctype has` Chart / Image / Infographic / Mixed).
- Notebook in ra từng bước: luật thêm vào, số câu thêm, cỡ tập, và ở mỗi model số thắng / thua / hoà, Δ, cận dưới.

## 7. Đối chứng đổi dấu (`null_runs`)

- Mỗi lần: tung đồng xu cho **mỗi cụm** để giữ hoặc đổi dấu Δ. Cùng một dấu cho cả 3 model và cả 2 thước đo, để giữ tương quan
  giữa các model.
- Sau đó chạy **lại toàn bộ quy trình**: nhóm luật + gộp tham lam, cả 3 mức. Chỉ chạy cho nhóm "mọi luật".
- `N_NULL = 20` lần. So **cỡ tập con** thật với cỡ tập của các lần đối chứng. p ≈ (1 + số lần đối chứng ≥ thật)/(1 + 20), nên p
  nhỏ nhất có thể đạt là 0,048.
- Hạn chế: đổi dấu làm Δ đối xứng quanh 0. Nếu dữ liệu thật nghiêng về thua (QT nghiêng nhẹ) thì đối chứng sẽ "dễ" hơn dữ liệu
  thật. Lần chạy thật thấy đúng như vậy: số luật đạt trung vị ở đối chứng là 1.211 (Hit@1) và 992 (nDCG), so với 431 và 277 ở dữ
  liệu thật.
- Chưa làm: hoán vị theo cụm (giữ nguyên tỉ lệ thắng / thua thật), và chia đôi khám phá / kiểm chứng. User chưa chốt hai việc này.

## 8. Xuất tập con (`export_subset`)

- Mỗi tập con không rỗng được ghi vào `/kaggle/working/qmvu_subset22/subsets/<thước đo>_<mức>_<all|visual>/vidore_v3_<corpus>/{queries,qrels}/`.
- Lọc parquet gốc theo `query_id`, giữ nguyên cột và tên file. Corpus trang **không chép** (dùng corpus gốc).
- Kèm theo: `subset_questions.csv`, `rules.json` (luật kèm ngưỡng số đã cố định), `README.md` (ghi rõ "CHỌN RA SAU KHI PHÂN
  TÍCH", số trên toàn bộ bộ test, dòng đối chứng) và `INDEX.md`.
- Notebook kiểm tra hai điều trước khi ghi: áp lại luật từ `rules.json` phải ra đúng tập; số hàng queries phải bằng số câu.

## 9. Khác với nb20 / nb21 (QMVU τ0,02 cũ), và chỗ phải chọn nếu áp cho QMVU cũ

| | nb20 / nb21 | nb22 |
|---|---|---|
| Biến thể | QMVU τ0,02, 3 seed | QT τ0,07, 1 seed |
| Thắng / thua | theo Δ trung bình 3 seed | theo Δ của 1 lần chạy |
| Đặc trưng | gồm cả đặc trưng phụ thuộc model (`m0_*`, `n_tok`) | chỉ đặc trưng không phụ thuộc model |
| Ngưỡng phân vị | riêng từng model | một lần trên mọi câu |
| Tập gộp | nb21: gộp tay các luật đã chọn, không kiểm sau mỗi bước, nên có thể mất tính "đạt" (27 luật Hit@1 → ColQwen 519/538) | tham lam, kiểm mức sau mỗi bước, nên tập gộp luôn đạt |
| Mức | chỉ "thắng > thua" | A / B / C |
| Đối chứng | nhóm ngẫu nhiên cỡ 300 | đổi dấu theo cụm, chạy lại cả quy trình |
| Xuất bộ test | không | có (queries + qrels) |

Nếu muốn chạy cách của nb22 cho QMVU τ0,02, cần **hỏi user**:
- Δ lấy trung bình 3 seed (như nb21), hay yêu cầu đạt ở cả 3 seed?
- QMVU cũ kém M0 rõ (ΔnDCG −3,31 / −1,28 / −1,52), nên đối chứng đổi dấu sẽ rất "dễ" so với dữ liệu thật. Có nên thêm hoán vị
  theo cụm không?
- Lấy điểm từ nb15 bản 2 (QMVU cũ có sẵn 3 seed ở đó), không phải nb18.

## 10. Kết quả nb22 (QT τ0,07), tóm tắt

Toàn bộ bộ test, TB đều mọi câu (ColQwen / ColPali / ColSmol): ΔnDCG@10 −0,04 / −0,23 / −0,18; ΔHit@1 −0,21 / −0,23 / +0,11.

| Tập | Câu (gồm cả hoà) | Δ trên tập | Đối chứng ≥ thật |
|---|---|---|---|
| hit1_A_all | 13.999 | Hit +0,01 / +0,01 / +0,21 | 19/20 |
| hit1_B_all | 8.730 | Hit +0,74 / +0,70 / +0,87 | 17/20 |
| hit1_C_all | rỗng | — | — |
| nd10_A_all | 11.565 | nDCG −0,01 / −0,07 / +0,09 | 20/20 |
| nd10_B_all | 1.990 | nDCG +0,40 / +0,34 / +1,16 (thắng/thua 269/179 · 248/162 · 280/186) | 1/20 (p ≈ 0,095) |
| nd10_C_all | 8.661 | nDCG +0,17 / +0,17 / +0,29 (thắng/thua 1799/1641 · 1597/1537 · 1662/1588) | 1/20 (p ≈ 0,095) |

- Chủ đề "nội dung trực quan" không thắng với QT: tính trên mọi câu Chart / Image / Infographic / Mixed, ΔnDCG −0,11 / −0,09 /
  +0,21. Mức C của chủ đề này rỗng.
- Hồ sơ của các tập không khớp kịch bản LT1 / LT2.
- Giả thuyết tạm, chưa kiểm chứng: **H_SỐ** — "T riêng từng câu có ích khi câu hỏi trích xuất con số và trang đúng dày chữ số /
  bảng". Căn cứ là luật đầu tiên của nd10_C: `x_md_digit > P50 & x_qtg == extractive` (1.920 câu; +0,46 / +0,39 / +0,50).
