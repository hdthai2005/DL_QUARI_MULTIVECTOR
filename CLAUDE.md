# CLAUDE.md — dự án "QuARI cho multi-vector"

> **ViDoRe v3 · cập nhật 16/12/2026.** Đọc [prompt sửa báo cáo](PROMPT_SUA_REPORT_QMVU_QT_TAU07.md) và [kết quả NB19](results-nb19/ViDoRe_v3_QMVU_vs_QT_tau07.md) trước các ghi chú lịch sử. Bảng hiện hành so QMVU và QT cùng τ = 0,07, seed 0, best theo validation. NB19 còn đủ điểm từng lượt cho ColPali và ColSmol. ColQwen2.5 có M0 và QT ở last từ NB22, để trống QMVU.
>
> **ΔnDCG@10 so với M0 trên B** theo thứ tự ColQwen2.5 / ColPali / ColSmol là QT +0,85 / +0,66 / +1,28 và QMVU — / +0,35 / +0,65. B gồm 12.498 lượt chọn sau khi xem QT. QT − QMVU trên B đạt +0,31 / +0,63, trên Full 14.514 lượt đạt +0,077 / +0,055 với cả hai CI 95% chứa 0. Từ best đến last, chênh lệch trên Full tăng +0,460 / +1,328. Bất biến khi quay đồng thời chỉ chứng minh tính chất của hàm điểm. Chưa xác định nguyên nhân của chênh lệch.
>
> [Bảng chính](SO_LIEU_V4_2000.md) · [Phụ lục](SO_LIEU_V4_2000_THEM.md) · [Mã tái tính](local_tools/nb19_tau07_report.py). MMDocIR NB28 độc lập, chỉ so M0 và QT huấn luyện riêng trên MMDocIR. Không áp dụng B cho bộ này.

> Claude Code tự đọc file này khi mở chat mới trong `C:\hyperencoder\hypernetwork`. Cập nhật chỉ dẫn báo cáo ngày 16/12/2026. Các mục thí nghiệm bên dưới là nhật ký theo ngày.
> Nếu file này mâu thuẫn với code hoặc với notebook kết quả, **tin code/kết quả** và sửa lại file này.

---

## 0. Bắt đầu chat mới: đọc theo thứ tự này

0. **[BAN_GIAO_CHAT_MOI.md](BAN_GIAO_CHAT_MOI.md) (2026-12-11): trạng thái mới nhất, việc đang dở, câu hỏi đang treo.** Đọc ngay sau file này.
1. **File này, toàn bộ**, đặc biệt mục 1 (cách làm việc), 5.4–5.7 (kết quả mới nhất) và 8 (việc kế tiếp).
2. **Memory** ở `C:\Users\Admin\.claude\projects\c--hyperencoder-hypernetwork\memory\` (`MEMORY.md` là mục lục). Quan trọng nhất:
   - `nb17-nb18-preregistered.md`: tiêu chí đặt trước, phải dùng khi chấm nb17 / 18 / 19;
   - `nb16-theory-check-criteria.md`: lý thuyết LT0 / LT1 / LT2 và cách chấm "luật có giải quyết vấn đề QMV > MaxSim không";
   - `priority-understand-right-wrong.md`, `nb15-winloss-v1.md`, `quari-paper-vs-qmv.md`.
3. **Chỉ khi cần chi tiết:**
   - [METHOD_QMV_UPDATE.md](METHOD_QMV_UPDATE.md) (phương pháp + bảng lệch QuARI);
   - [GIAI_THICH_NB15.md](GIAI_THICH_NB15.md) (cách chia nửa / tìm luật, viết dễ hiểu);
   - [KET_QUA_NB18_3MODEL.md](KET_QUA_NB18_3MODEL.md) (nb18 đủ 3 model: bảng, tiêu chí, kết luận);
   - [LY_THUYET_LT1_LT2.md](LY_THUYET_LT1_LT2.md) (LT1 / LT2: phát biểu, dự đoán, kết quả kiểm chứng đến nb17);
   - [BAO_CAO_QMVU_3_MODEL.md](BAO_CAO_QMVU_3_MODEL.md) (báo cáo 3 model, có phần đã cũ);
   - code trong `baselines/`.
4. **File kết quả Kaggle** (`result*.ipynb` ở thư mục này) **rất lớn**. Đừng đọc thẳng: dump phần output sang text bằng script
   (in `cell_type`, `stream`, `text/plain`, `error`), rồi grep / đọc từng đoạn.

**Nhật ký thí nghiệm trước khi đối chiếu lại NB19 (2026-12-05):**
- QMV-Update (τ = 0,02) kém M0 ở cả 3 model (−3,25 / −1,32 / −1,66 điểm Bảng 1). Không có nhóm câu hỏi nào nó thắng.
- nb16: hại đi qua q′. Mạng đẩy q′ lệch xa q rồi dùng T bù lại; mọi điểm bị nén, tương đương tăng τ. T riêng từng câu gần như
  không được dùng.
- nb18 ColQwen:
  - τ = 0,07 (như QuARI) bỏ được đường vòng đó và lấy lại +2,96 điểm, nhưng vẫn −0,37 so với M0.
  - Biến thể "chỉ T" ở τ = 0,07 không khác M0 và không hơn TA, nên lõi QuARI chưa đạt.
  - **nb18 đủ 3 model (mục 5.12, [KET_QUA_NB18_3MODEL.md](KET_QUA_NB18_3MODEL.md)):**
    - H_τ ỦNG HỘ 3/3.
    - QT τ0,07: ColQwen −0,04, ColPali −0,23, ColSmol −0,26; kém TA ở 2/3 → lõi QuARI **HẠI (2/3), ĐẠT 0/3**.
  - nb19 từng chạy đủ 3 model, hiện còn điểm từng lượt cho 2 model (2 lần chạy; mục 5.14, [KET_QUA_NB19_3MODEL.md](KET_QUA_NB19_3MODEL.md)): kết luận như nb18.
    Thêm: QT τ0,07 ở ColPali đổi thứ hạng "như nhiễu"; Δ dương ổn định duy nhất là TA (kính chung) ở ColSmol (Hit@1 +0,45).
- nb17 (CPU, 3 model, mục 5.8):
  - Phần QMVU đổi thứ hạng (phần dư sau khi bỏ nén) tốt hơn nhiễu cùng cỡ khoảng +1,4 điểm, nhưng vẫn hại.
  - Luật "M0 kém chắc thì hại" của nb16 là hiệu ứng chung của mọi nhiễu (2/3 model).
  - LT1 ở mức mảnh từ: không đạt, ngược hướng ở cả 3 model.
  - LT2: tiền đề không đúng (trang sai không khớp header/footer nhiều hơn), nên không kết luận.

---

## 1. Cách làm việc với user (bắt buộc)

- **MMDocIR (user chốt 14/12/2026)** Khi làm MMDocIR chỉ xét MMDocIR. Không tự đưa ViDoRe v3 vào thiết kế thí nghiệm, input, đánh giá, phân tích hoặc báo cáo, trừ khi user yêu cầu rõ. Kế hoạch cũ trong các file chỉ để tra lịch sử.

- User viết **tiếng Việt**, trả lời bằng tiếng Việt. Giải thích dễ hiểu (ví dụ đời thường, bảng ngắn), đưa khuyến nghị cụ thể
  thay vì liệt kê nhiều lựa chọn.
- **Hỏi trước khi bắt đầu một task** có nhiều cách làm, và trước mọi việc xoá hoặc ghi đè file.
- **Trung thực tuyệt đối:** không báo số chưa đo. Ước lượng (thời gian, dung lượng…) phải ghi rõ là ước lượng. Kết quả
  âm thì nói thẳng.
- **Báo số thật của model ĐÃ TRAIN.** Không bao giờ để checkpoint khởi tạo (= model gốc) thay cho kết quả train. User đã
  rất bực khi bảng kết quả in lại đúng M0.
- **Mục tiêu là QuARI.** Mọi thay đổi phải đối chiếu với paper QuARI, và **nêu ngay mọi chỗ lệch**. Đừng âm thầm làm theo
  một spec đã lệch mục tiêu: đã từng có bản viết theo kiểu Hypencoder, và user phải tự phát hiện ra.
- User chạy GPU trên **Kaggle, offline**, thao tác tay (import notebook, Add Input, Save & Run All, tải `.ipynb` về).
  Claude **không chạy được GPU**: chỉ code, test trên CPU local, sinh notebook, rồi đọc file kết quả user gửi về.
- **Không sửa tay file `.ipynb`.** Notebook được sinh bằng builder (mục 6).
- Khi nhận file kết quả, kiểm tra trước: đúng notebook, đúng phiên bản (VERSION, fingerprint, selftest), không có lỗi.
- Không sửa hoặc xoá tài liệu ở thư mục cha `C:\hyperencoder` (nghiên cứu nền về Hypencoder/QuARI, paper PDF).
- **Chốt tiêu chí TRƯỚC khi có kết quả.** Ghi vào markdown của notebook và vào memory; khi chấm thì không đổi. User yêu cầu xét
  mọi kết quả theo câu hỏi "có giải quyết được vấn đề *trên lý thuyết QMV > MaxSim* không", và báo **chân thực, khách quan**.
- **Bẫy thống kê đã từng mắc** (đừng lặp lại):
  - CI phải theo **cụm câu hỏi** (6 bản dịch + câu cùng tập trang đúng), không theo từng câu.
  - Nhóm chọn theo dấu thắng/thua (W3 / L3) thì tổng thay đổi tự cùng dấu (tautology). Khi thang điểm bị nén, phải bỏ phần nén
    trước khi tách đóng góp.
  - Luật tìm trên nửa khám phá phải được kiểm chứng trên nửa còn lại.
  - Bảng có nhiều phép so thì chỉ để mô tả.
  - Ước lượng thời gian của Claude từng thấp hơn thực tế (nb15: 10–20 phút, thực tế 1,13 giờ; nb18: 45–75 phút, thực tế
    1,44 giờ), và cũng có lần cao hơn (nb17: 20–60 phút, thực tế 0,14 giờ), nên phải ghi rõ "chỉ là ước lượng".
- Khi nộp notebook mới: chạy selftest + mô phỏng CPU (`dev_tools/sim_*.py`). Báo rõ cần gắn input nào, chạy GPU hay CPU, và
  ước lượng thời gian.

---

## 2. Mục tiêu nghiên cứu

**"QuARI cho multi-vector"** là mục tiêu quan trọng nhất:
- Lấy **QuARI** (arXiv 2505.21647): hypernetwork đọc câu hỏi, sinh một phép chiếu tuyến tính T riêng cho câu hỏi đó, áp
  lên vector tài liệu, rồi tính cosine. Paper gốc làm cho model **single-vector** (CLIP/SigLIP).
- Đưa sang retrieval **multi-vector** dạng ColPali (late interaction, MaxSim) cho bài **câu hỏi văn bản → trang tài liệu**.
- Backbone (ColQwen2.5-v0.2, ColPali v1.3, ColSmol-256M) **luôn đóng băng**. Chỉ học hypernetwork khoảng 3,7 triệu tham số.
- Benchmark: **ViDoRe v3** (arXiv 2601.08620), 8 corpus công khai, so theo Bảng 1 / 9 / 10 của paper.
- Hướng tới viết bài cho hội thảo. Không được hứa trước khả năng được nhận, và không gọi là "novel" khi chưa rà soát tài liệu.

**Ghi nhớ về paper QuARI (đã đọc toàn văn bản arXiv v1):**
- Kiến trúc: transformer 4 lớp; token U/V khởi tạo 0; positional sinusoidal; r = 64; batch 320; τ = 0,07;
  AdamW lr cosine 1e-5 → 2e-7.
- Train: nhiễu q + U[0,1]·N(0,1); semi-positive top-2 trong 100 láng giềng. **Không ghi số vòng lặp L.**
- Ablation: bỏ nhiễu mất 15,3; bỏ vòng lặp mất 6,8–8,5; bỏ semi-positive mất 5,0.
- Cơ chế cốt lõi là **chuẩn hoá T·d** sau phép chiếu. Nếu chỉ dùng tích vô hướng thì q′·(Td) = (Tᵀq′)·d, tức là chỉ đang
  sửa câu hỏi.

---

## 3. Phương pháp hiện hành: QMV-Update

Chi tiết đầy đủ ở [METHOD_QMV_UPDATE.md](METHOD_QMV_UPDATE.md); code ở [baselines/qmv_update.py](baselines/qmv_update.py)
(`VERSION = 2`, `DATA_VERSION = 1`).

```
Q (m token × 128) --(+ nhiễu σ·u·ε, chỉ vào đầu vào hypernetwork, chỉ khi train)--> MLP + pos + type
[m token câu hỏi | 128 token U | 128 token V] -> Transformer 4 lớp (d=256, 8 head, FFN 1024), lặp L = 4
  dec_q: q′_i = normalize(q_i + Δ_i)     dec_u/dec_v: U, V ∈ R^{128×128} (= P + Δ)     T = U Vᵀ (MỘT T cho cả câu hỏi)
Điểm trang: s = (1/m) Σ_i max_j cos(q′_i, T d_j)
```

- **Khởi tạo:** U = V = P (cơ sở PCA đủ 128 chiều) và lớp cuối của decoder bằng 0, nên ban đầu T = I, q′ = q, và điểm
  khởi tạo **đúng bằng M0**.
- **Đối chứng TA:** một T = (P + dU)(P + dV)ᵀ học được, dùng chung cho mọi câu hỏi (baseline mà paper QuARI so trực tiếp).
- **Dữ liệu train:**
  - ColPali train set + VDR tiếng Anh, tối đa 15k câu hỏi mỗi nguồn, tối đa 36k trang.
  - Loại cả nhóm tài liệu nếu trùng khớp chính xác (ảnh hoặc câu hỏi) với ViDoRe v3 ở cả 6 ngôn ngữ. Near-duplicate chưa
    được kiểm, đây là một giới hạn.
  - Val 5% chia theo nhóm tài liệu, dùng 1024 câu hỏi.
- **Mỗi câu hỏi trong batch:** 7 hard negative (≤ 3 trang anh em cùng tài liệu, negative của VDR, M0 hạng 4..100) và
  2 semi-positive (softmax(cos/0,05) trên 100 láng giềng, bỏ trang anh em).
- **Train:**
  - Batch 32 (16 ColPali + 16 VDR), 41 cột. τ = 0,02.
  - Loss đối xứng: hàng là câu hỏi → trang, mục tiêu mềm; cột là trang đúng → câu hỏi, CE.
  - AdamW 1e-5 → 2e-7, warmup 5%, 5000 bước, bf16. Đo val mỗi 500 bước.
- **Chọn checkpoint (VERSION 2):** `best.pt` là checkpoint có val cao nhất **trong các checkpoint đã train**. Nếu `best.pt`
  vẫn là bước −1 thì notebook dừng với lỗi. `last.pt` vẫn được lưu.
- **Đánh giá:**
  - Rerank top-100 của M0n (cách chấm MTEB) lấy từ output nb11. IDCG tính trên toàn bộ qrels.
  - Mốc chính là **"M0 (cùng đường chấm)"**, tức `initial.pt` chấm bằng cùng code.
  - CI95 bootstrap theo câu hỏi, trung bình đều theo corpus.
- **Ngưỡng đặt trước:** Δ (Bảng 1) ≥ +0,5 điểm, thắng ≥ 4/8 corpus, cận dưới CI95 > 0.
- **Quy tắc dừng:** nếu |M0 − M0n| TB > 0,5 điểm hoặc một corpus lệch > 1 điểm thì không diễn giải kết quả.
- **4 GPU = 4 lần train song song:** QMVU seed 0, 1, 2 và TA seed 0.

**Các chỗ lệch so với QuARI (phải luôn nêu khi viết):**
- Multi-vector: mỗi token có q′ riêng, dùng MaxSim.
- Hạng 128/128 thay vì 64; khởi tạo T = I thay vì ngẫu nhiên.
- **Token U/V ban đầu = type embedding + embedding chỉ số cột, KHÔNG phải 0.** Docstring đầu `qmv_update.py` ghi "khởi tạo 0"
  là sai so với code. Còn treo quyết định: sửa docstring, hay đổi code về 0 cho đúng QuARI.
- Positional embedding học được; q′ dạng residual.
- σ = 0,1 thay vì 1; τ = 0,02 thay vì 0,07; batch 32 thay vì 320.
- Thêm hard negative; L = 4 là giả định; dữ liệu nhỏ hơn paper rất nhiều.

---

## 4. Pipeline notebook và Kaggle

**Môi trường Kaggle hiện tại:**
- GPU **L4 ×4** (24 GB mỗi card), 48 CPU, Internet OFF, `/kaggle/working` khoảng 20 GB.
- Mỗi GPU chạy một tiến trình spawn.
- Bộ thư viện cố định (cài offline từ wheels): `colpali-engine==0.3.18`, `transformers==5.14.1`, `peft==0.20.0`;
  torch dùng bản có sẵn của image.

| Notebook | Làm gì | Gắn input | Trạng thái |
|---|---|---|---|
| [10_vidore_v3_models_download_online](notebooks/10_vidore_v3_models_download_online.ipynb) | Tải model ColPali, ColSmol (Internet ON) → dataset `colpali-colsmol` (`bl_models/…`, `bl_models.json`) | — | Đã chạy |
| [11_vidore_v3_baselines_offline](notebooks/11_vidore_v3_baselines_offline.ipynb) | Chạy 3 model nguyên bản theo MTEB trên 8 corpus × 6 ngôn ngữ, so với Bảng 1/9/10; lưu embedding `bl/emb/<model>/<corpus>/` và top-100 `bl/results/units/<model>__<corpus>.npz` (khoảng 14 GB) | core, eval, colpali-colsmol | **Đã chạy** (kết quả: `original-colpali-colsmol-colqwen.ipynb`) |
| `12_qmvu_encode_<model>` (colqwen / colpali / colsmol) | Chọn dữ liệu train (loại trùng ViDoRe v3), encode trang + câu hỏi → `qmvu_enc/<model>/train/` | core, eval, train, vdr, (colpali-colsmol cho ColPali/ColSmol) | **Đã chạy** cả 3 model (fingerprint dữ liệu `e7a69473…`, 30k câu hỏi, 36k trang; ColQwen 6,9 GB) |
| `13_qmvu_train_eval_<model>` | Tài nguyên (PCA, đào negative trên 4 GPU, khoảng 30 phút), train 4 lần song song, rerank ViDoRe v3, in bảng | core, eval, output nb12 cùng model, output nb11 | ColQwen đã chạy bằng **VERSION 1** (`result_13-qmvu-train-eval-colqwen.ipynb`); ColPali, ColSmol đã chạy bằng **VERSION 2** (`result-13-qmvu-train-eval-colpali.ipynb`, `result-13-qmvu-train-eval-colsmol.ipynb`) |
| [14_qmvu_eval_ckpt_colqwen](notebooks/14_qmvu_eval_ckpt_colqwen.ipynb) | **Chỉ cho ColQwen.** Chấm `last.pt` của 4 lần chạy + `best.pt` của TA từ output nb13 ColQwen (VERSION 1) trên ViDoRe v3, không train lại | core, eval, output nb11, output nb13 ColQwen | **Đã chạy** (0,26 giờ; kết quả: `result-nb14-eval-fixed-colqwen2-5.ipynb`) |
| [15_qmvu_winloss_analysis](notebooks/15_qmvu_winloss_analysis.ipynb) | Phân tích thắng/thua Hit@1 theo từng câu hỏi cho 3 model (đặc trưng, cơ chế bbox, trang gần trùng, luật khám phá → kiểm chứng, ví dụ). Không train | core, eval, colpali-colsmol, output nb11, output nb13 **của cả 3 model**, (output nb12 cho tập val) | **Bản 2 đã chạy** (2026-12-01, 1,13 giờ; `result2-notebook-15-qmv-update.ipynb`). Bản 1 (`result-notebook-15-qmv-update.ipynb`) có lỗi phân tích, không trích |
| [16_qmvu_why_analysis](notebooks/16_qmvu_why_analysis.ipynb) | **Vì sao đúng / sai**: nhiều thước đo (Recall@k, lấy-đủ@k, MRR, nDCG…), nhãn theo ΔnDCG@10, luật hai phía, hồi quy (cả trong cùng câu hỏi), bật/tắt q′ và T, mảnh từ, **tìm trên toàn kho**. Không train | như nb15 + **output nb15 bản 2** (điểm + `per_query.pkl`) | **Đã chạy** (nhận 2026-12-04, 0,87 giờ; `result_notebook-16-qmv-update.ipynb`). Phần 5c (mảnh từ) bị lẫn hiệu ứng nén thang điểm, không trích |
| [17_qmvu_probe_cpu](notebooks/17_qmvu_probe_cpu.ipynb) | **(A) Chỉ CPU, không train, không chấm lại.** A1: QMVU = a + c·M0 + phần dư, đối chứng "xáo phần dư" (nhiễu cùng cỡ); A2: mảnh từ sau khi bỏ phần nén (sửa 5c nb16); A3: LT2 = khớp vào header/footer (dải 10%) | core, eval, colpali-colsmol, output nb11, **output nb15 bản 2** | **Đã chạy** (2026-12-05, 0,14 giờ đo thật; `result-notebook-17-qmv-update-cpu.ipynb`; mục 5.8) |
| `18_qmvu_tau_qt_<model>` (colqwen / colpali / colsmol) | **(B) Train 4 biến thể, seed 0:** `QMVU_tau07_s0`, `QT_tau02_s0`, `QT_tau07_s0` (QT = chỉ T, q′ = q, **lệch QuARI**), `TA_tau07_s0`; chấm best + last; so với bản cũ bằng CI theo cụm; chẩn đoán c / qshift / T; kết luận theo tiêu chí đặt trước | core, eval, output nb12 + **nb13** cùng model (dùng lại tài nguyên), output nb11, **output nb15 bản 2** | **Đã chạy cả 3 model** (ColQwen 1,44 giờ; ColPali 2,03 giờ; ColSmol 1,74 giờ; `result-notebook-18-qmv-update-{425480,colpali,colsmol}.ipynb`; mục 5.7, 5.12; tổng hợp ở [KET_QUA_NB18_3MODEL.md](KET_QUA_NB18_3MODEL.md)) |
| [19_qmvu_eval_nb18](notebooks/19_qmvu_eval_nb18.ipynb) | Đánh giá output nb18 của **mọi model đã gắn** (model không gắn thì bỏ qua): kiểm khớp nb18/nb15, Bảng 1/9/10, nhiều thước đo, theo ngôn ngữ, thắng/thua, độ nén c + đối chứng xáo phần dư, kết luận từng model + **gộp ≥ 2/3 model**. CPU; tự chấm lại bằng GPU nếu thiếu file điểm | core, eval, output nb11, **output nb15 bản 2**, **output nb18 của từng model đã chạy** | **Đã chạy đủ 3 model qua 2 lần**: ColQwen (2026-12-05, 0,04 giờ) và ColPali + ColSmol (2026-12-06, 0,06 giờ); cùng tên file `result-notebook-19-qmv-update-425480.ipynb`, lần 2 **ghi đè** lần 1; mục 5.10, 5.14; tổng hợp ở [KET_QUA_NB19_3MODEL.md](KET_QUA_NB19_3MODEL.md) |
| [20_qmvu_rules_fulldata](notebooks/20_qmvu_rules_fulldata.ipynb) | **QMVU cũ (τ0,02), TOÀN BỘ bộ test, khám phá (user yêu cầu, không kiểm chứng):** (A) đặc trưng ở câu QMVU thắng (sửa được % / làm hỏng % theo mọi metadata: 4 cột sinh câu hỏi, đáp án, vị trí trang, markdown, trùng từ, vị trí bbox…); (B) luật 1–2 điều kiện QMVU > M0 + mức ngẫu nhiên; (C) bộ luật khả năng cao (gộp 3 model, cận dưới CI > 0, 3/3 seed, ≥ 2/3 model) + hồ sơ nhóm để liên hệ LT1/LT2. Báo cáo môn học: gọi là "quan sát / giả thuyết gợi ý" kèm số luật đã thử | core, eval, **output nb15 bản 2**, (nên) output nb16 | **Đã chạy** (2026-12-05, 3,3 phút CPU; `result-notebook-20-qmv-update-cpu.ipynb`; mục 5.9) |
| [21_qmvu_consensus_3models](notebooks/21_qmvu_consensus_3models.ipynb) | **QMVU cũ: nhóm (luật 1–2 điều kiện, mọi metadata) mà ở CẢ 3 model số câu thắng > thua** (thắng = ΔnDCG@10 TB 3 seed > 0), xếp theo độ trội nhỏ nhất; thêm bản Hit@1, mức chung, mức ngẫu nhiên, hồ sơ nhóm. Khám phá | như nb20 | **Đã chạy** (2026-12-05, 2,4 phút CPU; `result-notebook-21-qmv-update-cpu.ipynb`; mục 5.11) |
| [22_qt_subset_3models](notebooks/22_qt_subset_3models.ipynb) | **QT τ0,07 (`QT_tau07_s0`), khám phá, CHỌN SAU khi xem kết quả:** tập con lớn nhất ghép từ luật 1–2 điều kiện mà ở CẢ 3 model thắng > thua M0. Chỉ đặc trưng **không phụ thuộc model** (bỏ `n_tok`, `m0_*`, `x_md_img`, `x_md_head`) → một tập chung. Gộp tham lam 3 mức (A thắng > thua; B thắng ≥ 1,5 × thua; C + cận dưới CI > 0) × {Hit@1, nDCG@10} × {mọi luật, chỉ luật content_type Chart/Image/Infographic/Mixed}; đối chứng đổi dấu theo cụm 20 lần (chạy lại cả quy trình); hồ sơ; **xuất queries + qrels** theo định dạng ViDoRe v3 (corpus không chép) + README. Tự kiểm: M0 khớp nb15, QT khớp file ndcg10 nb18, thắng/thua Hit@1 khớp nb19 (266/296, 259/292, 333/317) | core, eval, **output nb15 bản 2**, **output nb18 của cả 3 model, mỗi model một bản** (ColQwen notebook; ColPali dataset `hehesdsd`; ColSmol dataset `colsmol`); output nb11 chỉ khi notebook báo thiếu `eval_inputs` | **Đã chạy** (2026-12-07, 8,3 phút CPU; `result-notebook-22-qmv-update-cpu.ipynb`; mục 5.15) |
| [23_nd10C_themes](notebooks/23_nd10C_themes.ipynb) | **Điểm từng nhóm chủ đề của tập nd10_C_all (nb22)**: 4 nhóm (con số / bảng; không phải chữ; vùng bằng chứng sát mép; khác) + "mép + khác" gộp; mỗi câu thuộc nhóm của luật đầu tiên chứa nó. Hit@1 và nDCG@10 (M0, QT, Δ, CI cụm, thắng/thua/hoà), mức A/B/C ở cả 3 model. Mô tả, chia nhỏ tập chọn sau. Tự kiểm: thắng/thua nDCG từng nhóm khớp số tính tay từ bảng gộp nb22 | **chỉ output nb22** | **Đã chạy** (2026-12-09, < 1 phút CPU; `notebook-23.ipynb`; mục 5.15) |
| [24_nd10C_clean](notebooks/24_nd10C_clean.ipynb) | **User yêu cầu (2026-12-10, môn học muốn số đẹp):** bỏ khỏi nd10_C_all các câu QT thua M0 theo nDCG@10 ở **cả 3 model**; success = con số / bảng + không phải chữ (LT1/LT2), research gap = mép + khác; điểm trước / sau lọc (CI cụm, mức A/B/C); xuất `nd10_C_clean` (queries + qrels + `removed_questions.csv` + README ghi bước lọc). Tự kiểm: trước lọc khớp nb22/23; sau lọc thắng giữ nguyên, thua giảm đúng số câu bỏ | **chỉ output nb22** | Sinh 2026-12-10, mô phỏng `dev_tools/sim_clean.py` OK; **chưa chạy, KHÔNG dùng nữa**: cùng ngày user đổi yêu cầu (bỏ 20% câu thua nặng nhất, không bỏ hết) và chọn tính trên máy bằng `local_tools/nb22_local.py` |
| [25_mmdocir_download](notebooks/25_mmdocir_download.ipynb) | **MMDocIR giai đoạn 1.** Tải bộ test MMDocIR (`MMDocIR_pages.parquet` 1,6 GB + annotations), kiểm thứ tự dòng (doc_name / domain / passage_id khớp `page_indices`), đổi sang BEIR như ViDoRe (`mmdocir_beir/`: corpus, queries, qrels, `questions.pkl` có lĩnh vực + loại bằng chứng), kiểm trùng khớp chính xác với dữ liệu train nb12 | (không bắt buộc) output nb12 một model bất kỳ | Sinh 2026-12-12; CPU, **Internet ON**; chưa chạy |
| `26_mmdocir_eval_<model>` (colqwen / colpali / colsmol) | Encode 20.395 trang + 1.658 câu (`bl.run_model`, như nb11), chấm M0 + QT τ0,07 nb18 (best/last) + QMVU cũ τ0,02 nb13 (3 seed, checkpoint chính) **trong từng tài liệu** (từ 2026-12-12 chỉ QT, không TA) (cách chấm của paper MMDocIR); bảng kiểu Bảng 5 paper (R@1/3/5 macro/micro), Δ có CI theo cụm tài liệu, theo loại bằng chứng / lĩnh vực; lưu embedding để dùng lại | core, (colpali-colsmol), **output nb25**, **output nb18 cùng model**, (nên) output nb13 cùng model | Sinh 2026-12-12; GPU L4 ×4, offline; ước lượng 0,9 / 0,4 / 1,2 giờ; mô phỏng ColSmol OK (`sim_mmdocir.py`); chưa chạy |
| [27_mmdocir_train_select](notebooks/27_mmdocir_train_select.ipynb) | **MMDocIR giai đoạn 2.** Chọn 30k câu chia đều 7 nguồn train MMDocIR, đọc 7 parquet (49 GB), chặn tài liệu gần trùng test MMDocIR / ViDoRe v3, thu nhỏ ảnh 1024 px → `mmdocir_train/` | output nb25, core, eval | Sinh 2026-12-12; CPU, **Internet ON**; ước lượng 1–2,5 giờ; mô phỏng OK (`sim_mmdocir_train.py`); chưa chạy |
| `28_mmdocir_train_<model>` (colqwen / colpali / colsmol) | Encode dữ liệu nb27, train `MMD_QT_tau07_s0/1/2/3` (chỉ QT, không TA), chấm MMDocIR (embedding nb26) + ViDoRe v3 (nb11), kết luận theo tiêu chí đặt trước | core, eval, (colpali-colsmol), **output nb27, nb25, nb26 cùng model, nb11**, (nên) nb15 bản 2, nb18 cùng model; **không** gắn nb12/13 | Sinh 2026-12-12; GPU L4 ×4, offline; ước lượng 3–4,5 / 2–3 / 3,5–5 giờ; mô phỏng ColSmol OK (cả chạy lại); chưa chạy |
| [29_mmdocir_eval_qmvu07](notebooks/29_mmdocir_eval_qmvu07.ipynb) (builder riêng `build_mmdocir_qmvu07_notebook.py`) | **User yêu cầu 2026-12-23 (slide MMDocIR thiếu QMVU):** chấm `QMVU_tau07_s0` của nb18 (train ViDoRe, không train MMDocIR) trên MMDocIR cho mọi model có đủ input; chấm lại QT_tau07_s0 nb18 để tự kiểm với nb26 (M0 phải khớp tuyệt đối); chép QMVU cũ τ0,02 TB3 từ nb26; checkpoint chính best | core, **output nb26** + **output nb18** của từng model | **Đã chạy** (2026-12-24, 0,05 giờ; `resultsnb29/`): tự kiểm M0 + QT nb18 khớp nb26 (lệch 0). QMVU τ0,07 best − M0 nDCG@10 micro +0,00 [−0,51; +0,49] / −0,25 [−0,72; +0,22] / +0,14 [−0,43; +0,63] → không khác M0 3/3; QT nb18 − QMVU nb18 −0,15 / −0,09 / −0,48 (CI chứa 0). Slide riêng: `slide/slide_mmdocir_qmvu.pdf` (`figures/draw_mmdocir_qmvu_slide.py`), **dùng QMVU train ViDoRe — user muốn QMVU train MMDocIR (nb30)** |
| `30_mmdocir_train_qmvu_<model>` (builder `build_mmdocir_qmvu_train_notebook.py`) | **User yêu cầu 2026-12-24:** như nb28 nhưng kính QMVU: train `MMD_QMVU_tau07_s0..3` trên cùng dữ liệu MMDocIR (vân tay `190c3b8c…`, tự kiểm), chấm chỉ MMDocIR test; so với QT-MMD nb28 (TB4 và từng seed); tiêu chí đặt trước như nb28 | core, **output nb28 + nb26 cùng model** (dùng lại encode + tài nguyên nb28); không có nb28 thì thêm eval, colpali-colsmol, nb27, nb25 | Sinh 2026-12-24; L4 ×4, offline; ước lượng ~1 giờ / model khi dùng lại nb28; mô phỏng `dev_tools/sim_mmdocir_qmvu_train.py` OK; **Đã chạy 3 model** (RTX PRO 6000, 0,86 / 0,95 / 1,11 giờ; kết quả `colqwen/`, `colpali/`, `colsmol/`; tổng hợp [KET_QUA_NB30_MMDOCIR_QMVU.md](KET_QUA_NB30_MMDOCIR_QMVU.md)): hợp lệ, M0 + QT-MMD chấm lại lệch 0. QMVU-MMD TB4 − M0 nDCG@10 +0,29 / +0,05 / +0,34 (CI chứa 0) → KHÔNG ĐẠT 3/3; − QT-MMD TB4 +0,02 / +0,24 / +0,08 (CI chứa 0) |
| [31_mmdocir_qmvu_mmd_summary](notebooks/31_mmdocir_qmvu_mmd_summary.ipynb) (builder `build_mmdocir_qmvu_summary_notebook.py`) | **Eval gộp nb30 (user yêu cầu 2026-12-24):** không train, không chấm lại; đọc `results_mmd_qmvu/` của 3 output nb30, kiểm hợp lệ (nb30, không SMOKE, vân tay `190c3b8c…`, best ≥ 0, 1.658 câu, lệch số cũ ≤ 0,05), bảng gộp 3 model, từng seed, kiểu Bảng 5, Δ có CI theo tài liệu (QMVU-MMD TB4 − M0 / − QT-MMD TB4 / từng seed), theo loại bằng chứng, kết luận đặt trước + gộp ≥ 2/3 | **chỉ output nb30** ×3 | Sinh 2026-12-24; CPU, offline, ước lượng < 5 phút; mô phỏng `dev_tools/sim_mmdocir_qmvu_summary.py` OK; **không cần chạy** (kết quả nb30 đã tính trên máy) |

**Kaggle Datasets của user** (notebook tự tìm bằng `bl.find_paths` dưới `/kaggle/input`, không cần sửa đường dẫn):

| Dataset | Nội dung |
|---|---|
| `qb-offline-core` | `wheels/`, ColQwen2.5 (base + adapter v0.2), `vidore_v3_hr`, `tatdqa_test` |
| `qb-offline-eval` | 7 corpus ViDoRe v3 còn lại (finance_en, finance_fr, computer_science, energy, industrial, pharmaceuticals, physics) |
| `qb-offline-train` | ColPali train set (16 shard parquet) |
| `qb-offline-vdr` | `llamaindex/vdr-multilingual-train`, phần tiếng Anh |
| `colpali-colsmol` | output nb10: trọng số ColPali v1.3 + ColSmol-256M |

Output notebook được gắn qua **Add Input → tab Notebooks** (không phải tab Datasets), chọn đúng version đã chạy xong.
Đường dẫn quan sát được: `/kaggle/input/datasets/guiniever/<dataset>/…` và `/kaggle/input/notebooks/guinievere/<notebook>/…`.

---

## 5. Kết quả (đều là số đo thật trên Kaggle)

### 5.1 Baseline nb11 (2026-11-21, 2,28 giờ, đủ 24/24 đơn vị): nDCG@10, mình đo (paper)

| Model | Bảng 1 (6 ngôn ngữ) | Bảng 9 (EN) | Bảng 10 (FR) |
|---|---|---|---|
| ColQwen2.5 | 55,2 (52,5) | 63,3 (61,2) | 52,8 (51,2) |
| ColPali v1.3 | 43,9 (43,0) | 55,2 (54,8) | 41,3 (39,1) |
| ColSmol-256M | 27,7 (—) | 55,6 (48,2) | 37,5 (—) |

- **Protocol MTEB đã xác minh:**
  - Bảng 1 = trung bình đều 6 ngôn ngữ, gồm cả ngôn ngữ gốc. Bảng 9 = câu hỏi EN trên 5 corpus EN. Bảng 10 = câu hỏi FR
    trên physics/energy/finance_fr.
  - nDCG dùng gain tuyến tính.
  - Số trong paper là MTEB **v1** (task `Vidore3*Retrieval`, dữ liệu `vidore/vidore_v3_*_mteb_format`, trùng khớp với dữ
    liệu của mình). Task `.v2` ghép thêm OCR nên không so được.
- **So với paper:**
  - ColPali coi như tái lập được (+0,97 điểm, 13/48 ô âm).
  - ColQwen cao hơn có hệ thống (+2,8, 48/48 ô dương). ColSmol cao hơn (+6,95).
  - Đã loại trừ các nguyên nhân: dữ liệu, trọng số, độ phân giải, JPEG.
  - Giả thuyết chưa kiểm: MTEB chạy fp16 và gặp NaN. Trên L4, ColQwen fp16 cho NaN/Inf nên mình chạy bf16.
  - **Không ảnh hưởng kết luận QMVU**, vì QMVU so với M0 trong cùng pipeline.

### 5.2 QMV-Update ColQwen, nb13 VERSION 1 (2026-11-22, 1,24 giờ)

- **Pipeline đúng:** M0 cùng đường chấm 55,25 so với M0n 55,24 (Bảng 1); corpus lệch nhiều nhất 0,09 điểm.
- **QMVU:** val tụt ngay khi train, và **không bao giờ** vượt khởi tạo.

  | Bước | s0 | s1 | s2 | TA |
  |---|---|---|---|---|
  | khởi tạo (= M0) | 0,9010 | 0,9010 | 0,9010 | 0,9010 |
  | 499 | 0,8660 | 0,8689 | 0,8695 | 0,9010 |
  | tốt nhất đã train | 0,8962 (4999) | 0,8986 (3999) | 0,8985 (2499) | 0,9032 (4499) |
  | 4999 (cuối) | 0,8962 | 0,8977 | 0,8951 | 0,9032 |

  - Mất mát val chủ yếu ở nguồn ColPali: val CT 0,837 → 0,825–0,83; nguồn VDR hồi về ngang M0.
  - ‖T − I‖ vọt lên 4–8 trong lúc warmup (bước 200–400), rồi về khoảng 2,3. TA chỉ đi tới 0,73.
  - Loss train của QMVU (khoảng 0,7) **thấp hơn** TA (khoảng 1,1), nhưng val lại kém hơn.
  - VERSION 1 cho khởi tạo tham gia chọn checkpoint, nên bảng test của nb13 chỉ in lại M0 (Δ = 0).
  - Lần chạy này không lưu checkpoint QMVU tốt nhất đã train, chỉ còn `last.pt`; theo val, `last.pt` gần với checkpoint
    tốt nhất (lệch 0 / 0,09 / 0,34 điểm val). **Số test thật của `last.pt` có ở mục 5.4 (nb14).**
- **TA (best bước 4499):** test Bảng 1 Δ −0,06 [−0,13; +0,01], thắng 3/8; Bảng 9 +0,08; Bảng 10 +0,12.
  → **Không có hiệu quả.**
- **Giả thuyết vì sao QMVU tụt (chưa kiểm):**
  1. Vế cột của loss ([qmv_update.py](baselines/qmv_update.py), `loss_fn`) so sánh điểm giữa các T_q khác nhau. Lúc test
     không bao giờ có phép so sánh này, nên mô hình có thể "lách". TA dùng T chung nên không bị.
  2. LR 1e-5 quá lớn với hypernetwork, đẩy T đi xa ngay trong warmup.

### 5.3 Lịch sử trước QMV-Update (đều âm tính; code và tài liệu đã chuyển sang lưu trữ, mục 7)

Các số dưới đây là trên ViDoRe v3, 9 corpus (gồm TAT-DQA), câu hỏi tiếng Anh, gain 2^rel−1, **không so trực tiếp** được
với protocol MTEB ở trên.

| Lần | Thiết kế | Kết quả rerank macro (M0n 0,6065) |
|---|---|---|
| v2 "QuARI-Bind" | T = I + chỉnh nhỏ (kiểu Hypencoder, **lệch QuARI**) | M4 kém khoảng −2,8%; M1 ≈ M2 ≈ M3 |
| nb03 QMV_B | r32, 20k ColPali, 15k bước × 3 seed | 0,5189 (−0,0876), thua 9/9 |
| nb04 QMV_A | r64, VDR EN 18k câu hỏi | 0,5774 (−0,0290) |
| nb05 QMV_A | r64, ColPali 10k + VDR EN 10k | 0,5825 (−0,0240), tốt nhất trong các bản cũ |
| nb06 QMV_A | r64, toàn bộ ColPali + VDR 5 ngôn ngữ, 3 epoch | 0,5653 (−0,0411) |

**nb08 tách khoản −0,0411 của nb06:**
- Cắt token câu hỏi: −0,0073.
- Nén PCA 128 → 64: −0,0167, thua 9/9 corpus.
- Bản thân việc train: −0,0170. Train làm test giảm dù val tăng; `last.pt` kém hơn nữa (−0,0579).

QMV-Update sửa phần nén (dùng hạng 128) và phần cắt token (dùng mọi token). **Riêng phần "train làm hỏng" thì chưa được
giải quyết**, và nb13 ColQwen cho thấy nó vẫn còn.

### 5.4 QMV-Update trên cả 3 model: số test thật của model ĐÃ TRAIN (nDCG@10, Bảng 1)

| Model | M0 | QMVU (TB 3 seed) | Δ | TA | Corpus thắng (QMVU) |
|---|---|---|---|---|---|
| ColQwen2.5 (nb14, `last.pt`) | 55,25 | 52,00 | −3,25 | 55,19 | 0/8 |
| ColPali v1.3 (nb13 V2, `best.pt`) | 43,92 | 42,60 | −1,32 | 43,84 | 0/8 |
| ColSmol-256M (nb13 V2, `best.pt`) | 27,68 | 26,02 | −1,66 | 27,74 | 0/8 |

- Chi tiết ở [BAO_CAO_QMVU_3_MODEL.md](BAO_CAO_QMVU_3_MODEL.md). **Không phương pháp nào đạt ngưỡng đặt trước.**
- **CI95 trong nb13, nb14 và báo cáo quá hẹp (nb15 bản 2 đo được: hẹp hơn khoảng 1,5–1,8 lần ở Bảng 1; kết luận âm không đổi):** `qmv_update.macro_bootstrap` bốc mẫu từng câu hỏi, coi 6 bản dịch là độc lập.
  Hàm này **chưa sửa** (sửa sẽ làm đổi nb12–14). CI theo cụm lấy từ nb15 bản 2, mục 8b.

### 5.5 nb15 bản 2: thắng/thua theo câu hỏi (2026-12-01; CI theo cụm câu hỏi)

- **Hợp lệ:** đúng notebook, VERSION 2, Bảng 1 tái lập −3,25 / −1,32 / −1,66; 100% câu hỏi nhận ra đủ 6 bản dịch, 2.341 cụm;
  mọi model chung một cách chia. 33,9% câu hỏi có `gold_best` đổi theo model (xác nhận lỗi chia nửa của bản 1).
- **ΔHit@1 (TB 3 seed):** ColQwen −3,63 [−4,45; −2,81]; ColPali −1,43 [−2,11; −0,85]; ColSmol −1,12 [−1,66; −0,59].
  Thắng/thua ở cả 3 seed (W3 / L3): 452 / 871, 309 / 486, 300 / 483.
- **Bảng 1 ΔnDCG với CI theo cụm:** −3,25 [−3,65; −2,84]; −1,32 [−1,62; −1,03]; −1,66 [−1,96; −1,35]. 9/9 seed âm. CI cũ (theo câu
  hỏi) hẹp hơn khoảng 1,5–1,8 lần. QMVU − TA (Bảng 1): −3,19 / −1,24 / −1,71, đều âm. TA không khác M0.
- **Luật chính KHÔNG ĐẠT:** khoảng 4.700 luật; luật gộp tốt nhất đã có cận dưới −0,20 ngay ở nửa khám phá; kiểm chứng −0,73
  [−2,24; +0,71], ΔnDCG −1,57 [−2,29; −0,86]. Không có "bộ test mà QMVU thắng".
- **Ngôn ngữ (cặp bản dịch, EN − TB 5 ngôn ngữ):** ColQwen ΔHit@1 +3,66, ΔnDCG +2,60; ColPali +1,07 / +0,80; ColSmol −0,61 / +0,51.
  Riêng tiếng Anh, ΔnDCG vẫn âm ở cả 3 model (−1,14 / −0,61 / −1,09).
- **Độ chắc của M0:** ở ColQwen, nhóm 25% điểm hạng 1 thấp nhất có ΔHit@1 −9,2; nhóm cao nhất −0,02 (nDCG vẫn −1,06).
- **Cơ chế bbox:** Δ tỉ lệ token khớp vào vùng bằng chứng = −1,4 / +0,2 / −0,8 trên 100 token, kể cả ở W3. Bbox ≤ 25% trang:
  M0 khớp gấp 2,3–2,4 lần ngẫu nhiên (phép đo có tín hiệu).
- **Nhãn thiếu:** coi trang gần trùng chữ (Jaccard ≥ 0,3; nền ≤ 0,4%) là đúng thì Δ vẫn −3,72 / −1,56 / −1,27. Soi 12 ví dụ: khoảng
  3/8 thắng rõ, 3/8 nghi nhãn thiếu, 4/4 thua rõ (không phải mẫu ngẫu nhiên).
- **Đừng trích:** bảng `SMD W − SMD L` (bị ảnh hưởng bởi độ khó, kể cả khi thay đổi là ngẫu nhiên).

**Dữ liệu train so với 3 model gốc (đã kiểm model card, 2026-12-03):** phần dạy truy hồi của ColQwen2.5-v0.2, ColPali v1.3,
ColSmol-256M đều là ColPali train set, *"fully English by design"*, 127.460 cặp. QMVU train trên ColPali train + **VDR tiếng
Anh** (`language == "en"`, cài cứng trong `qmv_update`). VDR gốc có 5 ngôn ngữ (de, en, es, fr, it), **không có tiếng Bồ**.
**Quyết định của user:** chỉ train QMVU đa ngữ khi 3 model gốc cũng được train đa ngữ (nếu không, so sánh không công bằng).

### 5.6 nb16: vì sao đúng / sai (kết quả nhận 2026-12-04; chấm theo tiêu chí đặt trước, xem memory `nb16-theory-check-criteria`)

- **Hợp lệ:** VERSION why 1 / analysis 2, 4 selftest OK, dùng per_query bản 2, dùng lại 24 điểm nb15. nDCG@10 tính lại khớp nb15
  (lệch 0). Điểm toàn kho so với rerank lệch tối đa 1,5e-4, dưới ngưỡng 1e-3 nhưng lớn hơn bản mô phỏng (1,8e-7). Nguyên nhân có
  lẽ là bf16 với cỡ lô 4 vs 8, chưa kiểm.
- **Mọi thước đo đều âm** (Hit@1, MRR, nDCG@10, R-prec, AP, Recall@5/10/20, lấy-đủ@10/20) ở cả 3 model. TA ≈ 0. Các nhãn
  theo nDCG / Recall / lấy-đủ hầu như không ngược nhau.
- **Toàn kho:** QMVU lấy thêm 1,34 / 2,13 / 3,20% trang đúng nằm ngoài 100 ứng viên của M0n, nhưng Recall@100 vẫn giảm
  −2,16 / −0,68 / −1,94. Toàn kho tệ hơn rerank.
- **Bật/tắt (ΔnDCG@10):**

  | | QMVU | chỉ q′ (T = I) | chỉ T (q′ = q) | q′ + T trung bình | TA |
  |---|---|---|---|---|---|
  | ColQwen | −3,31 | −34,6 | −0,14 | −2,85 | −0,05 |
  | ColPali | −1,28 | −25,6 | −0,21 | −1,14 | −0,09 |
  | ColSmol | −1,52 | −2,19 | −0,44 | −1,45 | +0,06 |

  - cos(q′, q) ≈ 0,46 / 0,58 / 0,80 (qshift 0,54 / 0,42 / 0,20).
  - Mọi điểm khớp trên trang đúng bị nén đều còn ≈ 0,47 / 0,53 / 0,79 lần, ≈ cos(q′, q), mọi loại mảnh từ như nhau.
  - spec 0,10–0,24, erank ≈ 126/128.
  - **Giả thuyết (chưa kiểm):** mạng dùng q′ để "hạ âm lượng" mọi điểm (≈ tăng τ hiệu dụng lên 0,043 / 0,037 / 0,025; QuARI
    dùng 0,07), còn T chủ yếu bù lại. T riêng từng câu gần như không được dùng.
- **Luật hai phía (TB 3 seed, ΔnDCG@10):**
  - Mọi nhóm "ít hại hơn" đã xác nhận vẫn **âm**, CI dưới 0: KHÔNG có nhóm QMVU thắng.
  - Gộp 3 model: m0_s1 ≤ P50 −3,27 so với > P50 −1,29 [−1,59; −0,93]. Nửa M0 kém chắc gánh khoảng 71% lỗ (tính tay); nửa còn
    lại vẫn âm rõ.
  - Xác nhận: ColQwen 16/16, ColPali 5, ColSmol 2 (chỉ phía hại).
  - **Sau nb17 (mục 5.8):** độ dốc "M0 kém chắc thì hại" được nhiễu cùng cỡ tái tạo 109% (ColQwen) và 82% (ColPali). Đây là
    hiệu ứng chung của mọi nhiễu, không phải cơ chế riêng của QMVU.
- **Hồi quy:**
  - Hệ số m0_gap12 **dương** (ColQwen +0,57, ColPali +0,21; ColSmol −0,12, không có ý nghĩa thống kê). Đây là **ngược** dự đoán LT1.
  - Trong cùng câu hỏi (6 bản dịch), giữ cố định độ chắc của M0: hệ số ngôn ngữ đều không có ý nghĩa thống kê.
- **Kết luận theo tiêu chí:**
  - Không nhóm nào "lý thuyết đúng".
  - LT1 bị bác ở ColQwen / ColPali; ColSmol không kết luận. Sau nb17, phần lớn độ dốc theo gap12 cũng xuất hiện ở nhiễu đối
    chứng, nên khi viết nên nói "LT1 không được ủng hộ" thay vì "bị bác". A2 của nb17 cũng không ủng hộ LT1.
  - LT2 chưa kiểm trực tiếp; dấu hiệu gián tiếp không ủng hộ.
  - Phần "vì sao" mới giải thích được một phần.
- **Đừng trích:** phần 5c (mảnh từ). W3 / L3 được chọn theo dấu, nên khi thang điểm bị nén ×0,47, khoảng cách nào cũng tự co về 0.
  Đây lại là bẫy tautology.

### 5.7 nb18 ColQwen (nhận 2026-12-05, 1,44 giờ; `result-notebook-18-qmv-update-425480.ipynb`; 1 seed mỗi biến thể)

- **Hợp lệ:**
  - selftest OK, exit code 0;
  - dùng lại tài nguyên của nb13;
  - M0 của nb18 = M0 của nb15 (lệch 0); |M0 − M0n| = 0,01.
- **Thời gian:** thực tế 1,44 giờ. Ước lượng 45–75 phút trước đó là **thấp**; riêng phần train mất 76 phút.
- **Bảng 1, checkpoint `last` (như bản cũ), CI theo cụm:**

  | So sánh | Δ nDCG@10 |
  |---|---|
  | QMVU τ0,07 − M0 | −0,37 [−0,57; −0,17] (checkpoint `best`: −0,23) |
  | QMVU τ0,07 − τ0,02 | **+2,96 [+2,57; +3,36]** |
  | QT τ0,02 − M0 | **−6,96** [−7,59; −6,33] |
  | QT τ0,07 − M0 | −0,04 [−0,18; +0,09], thắng 4/8 |
  | QT τ0,07 − TA τ0,07 | −0,06 [−0,19; +0,07] |
  | TA τ0,07 − M0 | +0,02 |
  | thêm q′ ở τ0,07 (QMVU − QT) | −0,33 [−0,48; −0,17] |

- **Chẩn đoán:**
  - QMVU τ0,07: c 1,02, qshift 0,02 (bản τ0,02: c 0,41, qshift 0,544).
  - QT τ0,02: ‖T − I‖ khoảng 8–13 khi train, c 0,71, erank 107: không có q′ thì mạng làm méo T.
- **Val (cùng phân phối train):** không biến thể "riêng từng câu" nào vượt M0. QMVU τ0,07 cao nhất 0,9008, QT τ0,07 cao nhất
  0,9004, M0 0,9010. Chỉ TA τ0,07 vượt (0,9036).
- **Kết luận theo tiêu chí đặt trước (chỉ ColQwen):**
  - **H_τ ỦNG HỘ:** τ = 0,02 là nguyên nhân chính của đường vòng q′ và phần lớn mức hại.
  - **Lõi QuARI KHÔNG ĐẠT:** QT τ0,07 không khác M0 và không hơn TA.
  - QT τ0,02 HẠI.
  - Kết luận chung cần thêm ColPali / ColSmol.
- **Không trích như kết quả:** Bảng 9 (EN), QT τ0,07 +0,26 [+0,00; +0,52]. Đây chỉ là mô tả; có nhiều phép so nên dễ có số
  "đẹp" do ngẫu nhiên.

### 5.8 nb17 (CPU, nhận 2026-12-05, 0,14 giờ; `result-notebook-17-qmv-update-cpu.ipynb`; QMVU τ0,02 cũ, 3 model × 3 seed)

- **Hợp lệ:**
  - 5 selftest OK; probe VERSION 1, analysis VERSION 2; không lỗi;
  - dùng lại 24/24 đơn vị điểm của nb15 bản 2;
  - ΔnDCG@10 tính lại khớp nb15 (lệch 0);
  - Δ thật (−3,31 / −1,28 / −1,52 nDCG; −3,63 / −1,43 / −1,12 Hit@1) khớp nb15 / nb16;
  - 87.084/87.084 trang khớp số token.
- **A1, nhiễu đối chứng:**
  - c trung vị 0,41 / 0,47 / 0,65; < 1% câu có c ≤ 0. Vậy riêng a + c·M0 giữ nguyên thứ hạng của M0, và **mọi thay đổi thứ
    hạng đều đến từ phần dư**. Phần dư bằng 0,60 / 0,56 / 0,87 lần độ trải của M0.
  - "Thật − đối chứng" (nDCG@10): +1,38 [+1,00; +1,71] / +1,33 [+1,03; +1,63] / +1,55 [+1,27; +1,82]; gộp +1,42.
    → Theo tiêu chí: **phần dư có thông tin hữu ích nhưng không bù được**. Nói cách khác: tốt hơn nhiễu ngẫu nhiên cùng cỡ,
    nhưng vẫn kém "không đổi gì" (Δ thật âm).
  - Q1 − Q4 theo m0_s1: thật −5,76 / −2,23 / −0,67; đối chứng −6,26 / −1,82 / +0,81 (CI < 0 ở ColQwen, ColPali)
    → **luật "M0 kém chắc thì hại" là hiệu ứng chung** ở 2/3 model. ColSmol: đối chứng không có độ dốc này.
  - Mô tả (không phải tiêu chí): theo m0_gap12, đối chứng cũng tái tạo 81–98% độ dốc thật. "Thật − đối chứng" ở nhóm gap12
    thấp không lớn hơn ở nhóm cao, nên không thấy dấu hiệu của LT1. Hệ số gap12 dương trong nb16 có thể phần lớn là hiệu ứng
    chung (nb16 hồi quy có kiểm soát biến khác, nên không so trực tiếp được).
- **A2, mảnh từ sau khi bỏ nén:** "mỗi mảnh: nội dung − còn lại" ở W3 = −0,15 [−0,23; −0,07] / −0,17 [−0,26; −0,09] /
  −0,66 [−0,80; −0,52].
  → **LT1 không đạt, ngược hướng ở cả 3 model.**
  - Token đệm (aug) có phần dư trên mỗi mảnh lớn nhất ở cả W3 lẫn L3 (theo hai chiều ngược nhau). Diễn giải (chưa kiểm):
    token đệm dao động mạnh nhất, kiểu nhiễu, không nhắm vào nội dung.
- **A3, LT2 (dải 10%):**
  - Tiền đề (a) sai ở cả 3 model: trang sai của M0 **không** khớp vào header/footer nhiều hơn trang đúng (−0,44 / −0,24 /
    −0,84; ColSmol CI < 0). Tỉ lệ khớp dải (15–20%) ≤ tỉ lệ ngẫu nhiên (19%).
  - → **LT2 KHÔNG KẾT LUẬN** ở 3/3 model. Trên dữ liệu này, kịch bản "khớp nhầm header/footer" không phải nguyên nhân M0 sai.
  - Mô tả: QMVU còn **tăng** khớp dải trên trang sai ở ColQwen (+1,20) và ColSmol (+0,79), ngược cơ chế LT2.

### 5.9 nb20: QMVU cũ thắng ở đâu — khám phá trên TOÀN BỘ bộ test (2026-12-05; không kiểm chứng)

- **Hợp lệ:** 5 selftest OK; dùng `why_per_query.pkl` của nb16; 43.542 dòng; đọc đủ metadata.
  - Hai đặc trưng **vô dụng**: `x_md_img` (markdown không có thẻ ảnh, luôn bằng 0) và `x_md_head` (gần như luôn bằng 0). Mọi
    luật dùng chúng là chia ngẫu nhiên theo thứ hạng, không được trích.
- **(A) Từng đặc trưng một, gộp 3 model:** KHÔNG có giá trị nào cho ΔnDCG > 0; tốt nhất là "M0 chắc chắn (m0_s1 Q4)" −0,76.
  - Khoảng cách hạng 1–2 nhỏ (Q1): QMVU **sửa được** 5,9% câu M0 sai (gấp 1,47 lần mức chung) nhưng **làm hỏng** 26,3% câu M0
    đúng (gấp 2,48 lần). Ròng −2,29.
  - computer_science: sửa được gấp 1,96 lần mức chung nhưng ΔnDCG vẫn −2,77.
- **(B) Luật 1–2 điều kiện, khoảng 14.600 luật mỗi bảng.**

  | | ColQwen | ColPali | ColSmol |
  |---|---|---|---|
  | Luật có cận dưới CI > 0 (nDCG) | 0 | 1 | 10 |
  | Luật có cận dưới CI > 0 (Hit@1) | 1 | 4 | 65 |

  - Gộp 3 model: chỉ 6 luật có TB nDCG > 0, và 0 luật có cận dưới CI > 0.
  - Mức ngẫu nhiên: nhóm ngẫu nhiên 300 câu có cận dưới > 0 ở 0–1,3% số lần. Với chừng ấy luật thử, số luật "có ý nghĩa" như
    trên **không tách được khỏi may rủi**.
- **(C) Bộ luật khả năng cao** (gộp 3 model, cận dưới CI > 0, 3/3 seed, ≥ 2/3 model): **0 luật** cho cả nDCG và Hit@1.
- **Cụm duy nhất có hình thù, chỉ ở ColSmol + pharmaceuticals:**
  - Chung corpus: ΔHit@1 +1,48 [+0,14; +2,91] (nb15), sửa gấp 1,67 lần mức chung.
  - pharma & trùng từ câu–trang thấp: ΔnDCG +2,56 [+1,18; +3,95], 3/3 seed.
  - pharma & Chart: +2,37 [+0,88; +3,86].
  - pharma & trang nhiều số: +2,07.
  - Hồ sơ pharma & Chart: M0 ít sai vì trang anh em (0,08 so với 0,31 chung) và M0 đã khớp tốt vào vùng bằng chứng (0,74 so
    với 0,36). Vì vậy nhóm này **không** khớp kịch bản LT1 (trang anh em na ná) hay LT2 (M0 khớp nhầm).
  - Không lặp lại ở ColQwen / ColPali.
- **Cách dùng trong báo cáo môn học:** trình bày là "quan sát khám phá" kèm số luật đã thử. Có thể nêu (1) cụm ColSmol–pharma,
  (2) QMVU thay đổi thứ hạng nhiều hơn ở câu khó tách (sửa 1,47 lần nhưng hỏng 2,48 lần). Không nói là đã chứng minh LT1 / LT2.

### 5.10 nb19, CHỈ ColQwen (nhận 2026-12-05, 0,04 giờ; file `result-notebook-19-qmv-update-425480.ipynb` đã bị lần chạy 5.14 ghi đè, số chỉ còn ở đây và trong KET_QUA_NB19_3MODEL.md)

- **Hợp lệ:**
  - 5 selftest OK; probe VERSION 3; không lỗi;
  - chỉ có output nb18 ColQwen (ColPali / ColSmol bị bỏ qua);
  - nDCG cũ − nb15 = 0; biến thể − nb18 = 0; điểm M0 nb18 − nb15 = 1,2e-7; không chấm lại.
- **Kết luận đặt trước:** trùng hoàn toàn mục 5.7 (H_τ ủng hộ; QT τ0,07 không khác M0; QT τ0,02 hại). Kết luận chung: **1/3
  model, CHƯA ĐỦ.**
- **Mới (chỉ mô tả):**
  - QMVU τ0,07 âm ở mọi thước đo (Hit@1 −0,79 [−1,35; −0,30]). QT τ0,07: mọi CI chứa 0, trừ Recall@20 −0,27 [−0,42; −0,11].
  - Theo ngôn ngữ, QMVU τ0,07: EN +0,12 (CI chứa 0), 5 ngôn ngữ còn lại −0,31 đến −0,52 (4/5 CI < 0). QT τ0,07: EN +0,23
    [−0,01; +0,48], các ngôn ngữ khác ≈ 0.
  - Đối chứng xáo phần dư: thật − đối chứng = QMVU τ0,07 +0,68, QT τ0,07 +0,32, TA +0,11 (last) → "có thông tin hữu ích"
    nhưng net ≤ 0.
  - Chẩn đoán QT τ0,07: tdev 0,149 (TA 0,09), spec 0,36 → T có thay đổi theo câu thật, nhưng không đổi thành điểm.
- **Bảng tổng hợp ColQwen, chỉ so với M0 cùng pipeline** (nDCG@10 tuyệt đối; Δ so với M0, CI theo cụm, số corpus thắng; ColQwen
  dùng checkpoint `last`). Chỉ Bảng 1 là phép so đặt trước; Bảng 9 / 10 chỉ để mô tả.

  | | Bảng 1 (6 ngôn ngữ) | Bảng 9 (EN) | Bảng 10 (FR) |
  |---|---|---|---|
  | M0 | 55,25 | 63,28 | 52,84 |
  | QMVU τ0,02 cũ (TB 3 seed) | 52,00 · −3,25 [−3,69; −2,85] · 0/8 | 62,66 · −0,62 [−1,08; −0,13] · 0/5 | 51,13 · −1,71 [−2,47; −0,97] · 0/3 |
  | TA τ0,02 cũ | 55,19 · −0,06 [−0,14; +0,03] · 3/8 | 63,36 · +0,08 [−0,11; +0,27] · 3/5 | 52,96 · +0,12 [−0,09; +0,34] · 3/3 |
  | QMVU τ0,07 | 54,88 · −0,37 [−0,57; −0,17] · 1/8 | 63,42 · +0,14 [−0,17; +0,48] · 3/5 | 53,00 · +0,16 [−0,32; +0,63] · 2/3 |
  | QT τ0,02 (chỉ T) | 48,29 · −6,96 [−7,60; −6,27] · 0/8 | 57,27 · −6,01 [−6,86; −5,11] · 0/5 | 46,61 · −6,23 [−7,50; −4,92] · 0/3 |
  | QT τ0,07 (chỉ T) | 55,21 · −0,04 [−0,17; +0,10] · 4/8 | 63,54 · +0,26 [−0,01; +0,52] · 4/5 | 53,15 · +0,30 [−0,03; +0,63] · 3/3 |
  | TA τ0,07 | 55,26 · +0,02 [−0,07; +0,11] · 5/8 | 63,44 · +0,16 [−0,00; +0,35] · 3/5 | 53,08 · +0,24 [−0,02; +0,51] · 3/3 |

  - Số paper ViDoRe v3 (52,46 / 61,18 / 51,23) **không dùng để so biến thể**: M0 của mình đã cao hơn paper sẵn +2,79 (mục
    5.1, chưa rõ nguyên nhân). User chọn chỉ so với M0 (2026-12-05).

### 5.11 nb21: nhóm mà cả 3 model đều thắng > thua (QMVU cũ, khám phá, 2026-12-05)

- **Mức chung (thắng / thua theo ΔnDCG@10, TB 3 seed):** ColQwen 3664 / 6142 (0,60); ColPali 4045 / 5192 (0,78); ColSmol
  3284 / 4297 (0,76). Ở mọi model, QMVU thua nhiều hơn thắng.
- **Theo nDCG@10:** thử 18.141 luật, chỉ **4** đạt, và đều đạt rất sát.
  - Độ trội nhỏ nhất 0,008–0,053; có model chỉ hơn 1 câu (66 / 65).
  - Δ trung bình trái dấu giữa các model.
  - Nhóm ngẫu nhiên: 0/300 đạt.
- **Theo Hit@1:** **27** luật đạt. Phần lớn câu trong nhóm là hoà. Không có bảng mức ngẫu nhiên riêng cho Hit@1.
- **Chủ đề Hit@1 lặp lại ở cả 3 model:** nội dung **trực quan** và tài liệu ngành dược.
  - Biểu đồ trên trang ít chữ số: 24/10, 20/14, 20/13; ΔHit +6,6 / +2,6 / +1,4; 32 cụm.
  - Nội dung hỗn hợp + câu hỏi về con số: +3,4 / +5,6 / +2,8.
  - Ảnh + câu trích đoạn: +1,2 / +2,1 / +5,9.
  - Dược + infographic / câu ngắn / M0 tự tin.
  - Dùng để trình bày vấn đề 2.3 ("nội dung biểu đồ"), dưới dạng quan sát gợi ý.
- **Nhóm nDCG "nội dung không phải văn bản + câu do Gretel sinh"** (20 cụm): M0 sai vì trang anh em 57% (chung 31%). Đây là
  nhóm duy nhất khớp kịch bản LT1 hẹp, nhưng rất nhỏ.

### 5.12 nb18 ColPali + ColSmol → đủ 3 model (nhận 2026-12-05 tối; review 2026-12-06; chi tiết ở [KET_QUA_NB18_3MODEL.md](KET_QUA_NB18_3MODEL.md))

- **Hợp lệ:**
  - selftest OK, exit 0;
  - fingerprint `e7a69473…`;
  - M0 nb18 = M0 nb15 (lệch 0); |M0 − M0n| 0,01 (lớn nhất 0,02 / 0,03).
- **Thời gian:** 2,03 giờ (ColPali), 1,74 giờ (ColSmol). Ước lượng 1,5 giờ là thấp với ColPali.
- **Bảng 1, `best`, CI theo cụm (ColPali / ColSmol):**

  | So sánh | ColPali | ColSmol |
  |---|---|---|
  | QMVU τ0,07 − M0 | −0,34 [−0,50; −0,17] | −0,30 [−0,47; −0,13] |
  | τ0,07 − τ0,02 | +1,11 [+0,78; +1,45] | +1,09 [+0,76; +1,41] |
  | QT τ0,02 − M0 | −4,48 | −1,90 |
  | QT τ0,07 − M0 | −0,23 [−0,36; −0,10], 1/8 | −0,26 [−0,43; −0,10], 2/8 |
  | QT τ0,07 − TA τ0,07 | −0,21 [−0,36; −0,06] | −0,43 [−0,57; −0,30] |
  | TA τ0,07 − M0 | −0,02 | +0,17 [+0,06; +0,27], 6/8 |

- **Kết luận đặt trước, gộp 3 model:**
  - H_τ ỦNG HỘ 3/3 (c ≈ 1,0; qshift ≤ 0,02).
  - QT τ0,07 HẠI 2/3, ĐẠT 0/3.
  - QT τ0,02 HẠI 3/3.
- **Mô tả:**
  - `last` kém `best` rõ ở các biến thể riêng theo câu (ColSmol QMVU τ0,07 −2,08, QT −0,64), còn TA không đổi.
  - Kính QT có phần riêng theo câu thật (spec 0,25–0,36) nhưng không đổi thành điểm.
  - **Val:**
    - ColPali: val tốt nhất ở bước 499, không vượt M0 rõ.
    - ColSmol: mọi biến thể vượt M0 trên val (QT 0,8338 so với 0,8257) nhưng kém trên test → khoảng cách train / test.
  - **Bảng 9, QT τ0,07 − M0:** ColPali −0,19, ColSmol −0,13. Tín hiệu +0,26 của ColQwen không lặp lại. H_EN chưa được chốt
    trước nên đây chỉ là kiểm tra sau.

### 5.13 nb21 bản có tập gộp (nhận 2026-12-06, 2,6 phút CPU; QMVU cũ τ0,02; khám phá, chọn SAU khi xem kết quả)

Tập gộp = hợp các nhóm (luật), không tính trùng. Các số trong bảng là của từng model: ColQwen / ColPali / ColSmol.

| Tập gộp | Số câu mỗi model | Hit@1 thắng / thua | ΔHit@1 | ΔnDCG@10 |
|---|---|---|---|---|
| 4 luật "nội dung trực quan" (biểu đồ + ít chữ số; hỗn hợp + câu số; ảnh + trích đoạn; dược + infographic) | 1.056 (176 cụm) | 110/84 · 103/85 · 114/71 | +1,29 · +1,64 · +2,27 (CI đều chứa 0) | −1,96 (CI < 0) · −0,03 · +0,32 |
| 6 luật (4 luật trên + dược & câu ngắn + dược & M0 tự tin) | 1.563 / 1.657 / 1.522 | 136/111 · 135/123 · 152/103 | +0,83 · +0,74 · +1,86 (chỉ ColSmol CI > 0) | −1,28 (CI < 0) · −0,42 · +0,08 |
| Cả 27 luật Hit@1 | khoảng 6.600 | **519/538** · 527/502 · 515/444 | −0,50 · +0,15 · +0,29 | −2,01 · −0,70 · −0,76 |
| 4 luật nDCG | 852 (141 cụm) | 66/59 · 70/64 · 64/45 | +0,35 · +0,35 · +1,64 | −0,17 · −0,65 · +0,31 (nDCG thắng / thua 249/237 · 257/241 · 207/189) |

- So với toàn bộ bộ test: ΔHit@1 −3,63 / −1,43 / −1,12; ΔnDCG −3,31 / −1,28 / −1,52.
- **Bài học:**
  - Gộp nhiều nhóm "đạt" lại thì **không chắc** tập gộp còn đạt. Với cả 27 luật, ColQwen thua nhiều hơn thắng.
  - Muốn có tập lớn mà vẫn thắng > thua thì phải gộp **có chọn lọc** (tham lam, kiểm điều kiện sau mỗi lần thêm một luật).
  - Tập "nội dung trực quan" thắng về Hit@1 ở 3/3 model, nhưng nDCG của ColQwen vẫn âm rõ.

### 5.14 nb19 ColPali + ColSmol (nhận 2026-12-06, 0,06 giờ; `result-notebook-19-qmv-update-425480.ipynb`; chi tiết ở [KET_QUA_NB19_3MODEL.md](KET_QUA_NB19_3MODEL.md))

- **Hợp lệ:**
  - 5 selftest OK; probe VERSION 3;
  - nDCG khớp nb15 / nb18 (lệch 0); điểm M0 lệch 6e-8; không chấm lại.
  - ColQwen **không được gắn** (đã có từ 5.10). ColSmol bị gắn 2 bản, notebook dùng bản dataset; số vẫn khớp.
- **Kết luận đặt trước:** trùng nb18. Gộp với 5.10: H_τ ỦNG HỘ 3/3; QT τ0,07 HẠI 2/3, ĐẠT 0/3; QT τ0,02 HẠI 3/3.
- **Mô tả:**
  - QT τ0,07 hại ở nDCG / Recall@10 / lấy đủ@10 (ColPali −0,23 / −0,36 / −0,33), không ở Hit@1.
  - Hit@1 thắng / thua của QT τ0,07: 259 / 292 (ColPali), 333 / 317 (ColSmol).
  - Đối chứng xáo phần dư, QT τ0,07: ColPali +0,09 [−0,04; +0,21] → **như nhiễu**; ColSmol +0,53.
  - TA τ0,07 ColSmol dương ổn định: Hit@1 +0,45, MRR +0,33, nDCG +0,19, AP +0,18 (mọi CI > 0); thắng / thua 194 / 128. Đây
    là kính CHUNG, dưới ngưỡng +0,5.
  - Theo ngôn ngữ: QT τ0,07 không dương rõ ở ngôn ngữ nào; Đức và Ý âm ở cả ColPali lẫn ColSmol.

### 5.15 nb22: tập con QT τ0,07 thắng > thua ở cả 3 model (nhận 2026-12-07, 8,3 phút CPU; khám phá, CHỌN SAU khi xem kết quả)

- **Hợp lệ:** 6 selftest OK; M0 − nb15 = 0; QT − file ndcg10 nb18 = 0; thắng/thua Hit@1 khớp nb19 (266/296, 259/292, 333/317);
  `eval_inputs` lấy từ nb18 cả 3 model; 14.514 câu, 0 cột lệch giữa các model; 12.505 luật thử mỗi thước đo.
- **Toàn bộ bộ test (TB đều mọi câu, không phải Bảng 1):** ΔnDCG@10 −0,04 / −0,23 / −0,18; ΔHit@1 −0,21 / −0,23 / +0,11.
- **Tập con (số câu; ΔnDCG@10 hoặc ΔHit@1 theo thước đo chọn) và đối chứng đổi dấu (20 lần, chạy lại cả quy trình):**

  | Tập | Câu | Δ (ColQwen / ColPali / ColSmol) | Đối chứng ≥ thật |
  |---|---|---|---|
  | hit1_A_all | 13.999 | Hit +0,01 / +0,01 / +0,21 | 19/20 |
  | hit1_B_all | 8.730 | Hit +0,74 / +0,70 / +0,87 | 17/20 |
  | hit1_C | rỗng | — | — |
  | nd10_A_all | 11.565 | nDCG −0,01 / −0,07 / +0,09 | 20/20 |
  | nd10_B_all | 1.990 | nDCG +0,40 / +0,34 / +1,16 | 1/20 (p ≈ 0,095) |
  | nd10_C_all | 8.661 | nDCG +0,17 / +0,17 / +0,29 | 1/20 (p ≈ 0,095) |

  - Đối chứng đổi dấu cho nhiều luật đạt hơn dữ liệu thật (trung vị 1.211 so với 431 Hit@1; 992 so với 277 nDCG), vì dữ liệu
    thật nghiêng nhẹ về thua. Tập Hit@1 và mức A **không tách được khỏi nhiễu**. Chỉ nd10_B / nd10_C vượt 19/20 lần đối chứng,
    nhưng p ≈ 0,095 (N = 20 thì p nhỏ nhất là 0,048), nên **chưa đạt 5%**.
  - nd10_C_all: CI bootstrap ColQwen [−0,00; +0,35] (chọn bằng SE giải tích nên sát 0). Phần còn lại (5.853 câu) tính tay
    ≈ −0,35 / −0,82 / −0,88: tập con chỉ là nửa dương của một Δ gần 0.
  - Luật đầu của nd10_C: `x_md_digit > P50 & x_qtg == extractive` (1.920 câu; +0,46 / +0,39 / +0,50). Chủ đề: trang nhiều
    số / bảng + câu hỏi trích xuất / con số. Hồ sơ nd10_C: mật độ `|` 17,8 (chung 12,6), tỉ lệ chữ số 0,057 (0,044).
- **Nội dung trực quan KHÔNG thắng với QT:** mọi câu Chart/Image/Infographic/Mixed: ΔnDCG −0,11 / −0,09 / +0,21, ΔHit −0,51 /
  −0,08 / +0,73 (chỉ ColSmol CI > 0). Mức C cho chủ đề này rỗng. Chủ đề "trực quan" của nb21 (QMVU cũ) không lặp lại ở QT.
- **Hồ sơ so với LT1 / LT2 (mô tả):** nd10_C gần như y hệt toàn bộ (gap12, M0 sai vì trang anh em, khớp vùng bằng chứng). Tập
  trực quan thì M0 ít sai vì trang anh em hơn (0,21 so với 0,27) và khớp vùng bằng chứng tốt hơn (0,43 so với 0,34), ngược
  kịch bản LT1 / LT2 (giống cụm ColSmol–pharma ở nb20).
- Đã xuất 9 tập con (queries + qrels + README + rules.json) vào `/kaggle/working/qmvu_subset22/subsets/`.
- Tài liệu: [PHUONG_PHAP_NB22.md](PHUONG_PHAP_NB22.md) (phương pháp, viết cho chat Claude khác) và [REVIEW_NB22.md](REVIEW_NB22.md) (review cho người ngoài dự án).
- **User chọn tập nd10_C_all (2026-12-09).** [BAO_CAO_NB22_LY_THUYET.md](BAO_CAO_NB22_LY_THUYET.md): luật của tập này KHÔNG nối trực tiếp LT1/LT2 (đặc trưng LT bị loại vì phụ thuộc model; hồ sơ ≈ toàn bộ); bản 2 (cùng ngày) viết lại LT1/LT2 theo `CO_SO_LY_THUYET_QT.html` mục 7–8 (rộng hơn các phép kiểm cũ): mỗi lý thuyết = phát biểu chung + 3 mức (a) nơi xảy ra, (b) triệu chứng ở M0, (c) cơ chế của kính, mỗi mức có điều kiện bác bỏ. nd10_C khớp mức (a) của LT1 và LT2 (56% luật số/bảng, 20% không phải chữ), (b) không khớp, (c) chưa đo. Điểm: kính chung đủ 9, LT3 encoder yếu 8, LT1 chung 5, LT2 chung 4, trực quan 3, còn lại 2. `LY_THUYET_LT1_LT2.md` vẫn là bản hẹp cũ (chưa sửa, chờ user).
- **Thắng/thua nDCG từng nhóm của nd10_C (chính xác, hiệu các bước gộp nb22; ColQwen · ColPali · ColSmol):** số/bảng 1055/888 · 847/833 · 960/836; không phải chữ 359/336 · 344/315 · 332/321; mép 65/90 · 72/83 · 67/86; khác 320/327 · 334/306 · 303/345; mép+khác 385/417 · 406/389 · 370/431 (thua > thắng ở 2/3). **nb23 (đã chạy 2026-12-09, tự kiểm OK):** số/bảng (4.876 câu) ΔnDCG +0,30 [+0,07; +0,54] · +0,24 [+0,03; +0,48] · +0,44 [+0,16; +0,73] → mức C nDCG, Hit@1 chỉ mức A (+0,06 · +0,41 · +0,62, CI chứa 0); không phải chữ: nDCG mức A (+0,07 · −0,05 · +0,56), Hit@1 không đạt; mép, khác, mép+khác: không đạt cả hai thước đo; cả nd10_C với bootstrap 2.000: CI ColQwen / ColPali sát 0 (−0,01 / −0,00) → chỉ mức A. Bản nb23 chạy trên Kaggle có hàm `level()` cũ (cùng ý nghĩa, khác cách in), notebook trong repo đã đồng bộ lại với builder.
- **[BAO_CAO_CHIA_TAP_VA_LY_THUYET_MOI.md](BAO_CAO_CHIA_TAP_VA_LY_THUYET_MOI.md) (2026-12-10):** chia nd10_C thành Phần 1 con số / bảng (4.876 câu, nDCG mức C) và Phần 2 còn lại (3.785 câu, thắng ≈ thua; điểm Phần 2 tính tay từ bảng nb23, chưa có CI); 5 lý thuyết, mỗi lý thuyết nêu điểm yếu của MaxSim + cách kính xử lý (yêu cầu của user): LT8 sửa đúng hướng nhưng trả giá 8, LT3 encoder yếu 8 (chấm lại: B 1, D 2), LT-SỐ 5, LT7 luật chấm không học 4, LT10 ngôn ngữ 2; LT9 (τ) và Đ (kính chung đủ) để riêng vì không nói về điểm yếu MaxSim.
- **Tính trên máy `local_tools/nb22_local.py` (2026-12-10, dữ liệu user tải vào `du_lieu_nb22/qmvu_subset22`, kết quả `ket_qua_local/`; tự kiểm OK: 30 luật áp lại ra đúng 8.661 câu, trước lọc khớp nb22/23).** Số nhóm theo ảnh `image.png` (luật đầu tiên): số/bảng 4.876, không phải chữ **1.767**, mép 384, khác 1.634 (695 là thắng + thua, không phải số câu).
  - (A) Câu QT thua M0 nDCG ở cả 3 model trong nd10_C: chỉ **113** (không phải 200–300); bỏ 20% thua nặng nhất = 23 câu (TB 3 model ≤ −7,86) → 8.638 câu. Cả tập: ΔnDCG +0,20 · +0,20 · +0,33, CI đều > 0 → **mức C** (trước lọc chỉ A). Số/bảng +0,33 · +0,27 · +0,47 (C); success gộp +0,26 · +0,19 · +0,50 (C, trước lọc chỉ A); không phải chữ A; research gap không đạt. Đã xuất `ket_qua_local/nd10_C_clean20`.
  - (B) Toàn bộ 14.514 câu, khớp bất kỳ luật của nhóm: hàng 1 (số/bảng) 5.036 câu ΔnDCG +0,28 · +0,23 · +0,45 (A; CI ColPali sát 0); hàng 2 (không phải chữ) 3.198 câu +0,17 · +0,28 · +0,79 (A); hàng 1 + 2 = 6.815 câu (trùng 1.419) +0,22 · +0,18 · +0,48 (A); Khác 7.699 câu −0,26 · −0,60 · −0,77 (CI đều < 0).
  - **2026-12-11:** user giữ bản (A) bỏ 23 câu làm **bản 1** (một version nộp thầy). **Bản 2** = (B) + lọc 20% câu thua nặng nhất trên toàn bộ 14k (`local_tools/nb22_local_v2.py`, `ket_qua_local/B2_full14k_clean20_*`): 241 câu thua ở cả 3 model, bỏ 48 → 14.466 câu. Sau lọc: hàng 1 +0,31 · +0,26 · +0,48 (**C**), hàng 2 +0,19 · +0,32 · +0,83 (A), hàng 1 + 2 +0,24 · +0,21 · +0,51 (**C**), Khác −0,22 · −0,55 · −0,71, toàn bộ −0,01 · −0,20 · −0,14. Chi tiết ở BAN_GIAO_CHAT_MOI.md mục 4.
  - **V3 / V4 (2026-12-11, `local_tools/nb22_local_v3.py`, `ket_qua_local/V_all_versions_*`):** 14k bỏ N câu "Khác" có ΔnDCG TB 3 model thấp nhất (N = 2.000 / 2.500 / 3.000), V4 bỏ thêm 16 câu thua hàng 1 + 2. Tốt nhất V4-3000 (11.498 câu) +0,70 · +0,58 · +1,06 (C), Hit@1 +0,98 · +1,13 · +1,64 (A, B, C). Trong V3/V4, Khác còn lại cao hơn hàng 1 + 2. Luật cho V3/V4-3000 (2026-12-12, `nb22_local_v34_rules.py` + `nb22_local_v34_profile.py`, `ket_qua_local/R34_*`): gộp tham lam kiểu nb22 suy biến; 3.000 câu bỏ không có luật metadata mô tả tốt (tốt nhất 64% so với nền 39%); nhóm mạnh nhất trong V4-3000 là hr và câu mở + trang ít bảng / số (chủ yếu Khác), yếu nhất là Infographic / Chart / tài chính dày số (chủ yếu hàng 1 + 2). Chi tiết ở BAN_GIAO_CHAT_MOI.md.
- **Giả thuyết tạm (user cho phép ghi tạm, CHƯA kiểm chứng):** "H_SỐ: kính T riêng từng câu có ích khi câu hỏi trích xuất con
  số và trang đúng dày chữ số / bảng". Chỉ dựa trên 1 luật chọn sau, 1 seed, p toàn quy trình ≈ 0,095.


### 5.16 MMDocIR (đã kiểm tra cả 3 kết quả nb28 ngày 14/12/2026)

**Trạng thái mới nhất** xem [KET_QUA_NB28_MMDOCIR.md](KET_QUA_NB28_MMDOCIR.md). Các ghi chú lập kế hoạch bên dưới có trước khi nhận kết quả.

- **User chốt:** cả 3 model; làm 2 giai đoạn lần lượt: (1) chỉ test kính đã train ở nb18 trên bộ test MMDocIR; (2) xem kết quả
  rồi mới quyết có train trên MMDocIR không. Cách chấm: **theo đúng paper** (user bảo tìm hiểu). Kế hoạch:
  `C:\Users\Admin\.claude\plans\b-y-gi-t-i-mu-n-functional-sun-of-62c7cd6e-ce5f-41bb-ad1e-be876562035f.md`.
- **Sự thật đã kiểm (paper arXiv 2501.08828 v3, code github.com/mmdocrag/mmdocir, file HF tải về máy):**
  - bộ test: 313 tài liệu, 1.658 câu (abstract ghi 1.685), 20.395 trang, 2.107 nhãn trang (1,27 / câu), 10 lĩnh vực; "News" chỉ
    1 tài liệu nhưng 137 câu; tài liệu dài nhất 844 trang; ảnh trang nhỏ (612×792 JPEG);
  - code chấm (`search.py`, `metric_eval.py`): mỗi câu chỉ tìm trong trang của tài liệu mình (`encoded_page[start:end+1]`);
    `page_id` = vị trí trong tài liệu (đếm từ 0); Recall@k = |top-k ∩ đúng| / |đúng|; macro = TB đều 10 lĩnh vực, micro = TB
    mọi câu; parquet: `doc_name` không có đuôi .pdf, `passage_id` = vị trí trong tài liệu (khớp cả 20.395 dòng);
  - paper dùng ColPali **v1.1** (R@1/3/5 macro 53,0 / 74,7 / 80,8) và ColQwen2 v1.0, không có ColSmol → chỉ so gần đúng;
  - trường `type`: 2 bộ nhãn (MMLongBench-Doc: list Chart/Table/Figure/Pure-text/Generalized-text; DocBench: text-only,
    multimodal-t, multimodal-f, meta-data). Gộp nhóm của mình: Bảng 451, Biểu đồ / hình 492, Chữ 544, meta-data 153, không ghi 18;
  - bộ train trên HF: 7 file parquet 48,9 GB (ArxivQA, DUDE, MP-DocVQA, SciQAG, SlideVQA, TAT-DQA, **Wiki-ss**); paper ghi
    73.843 câu và có CUAD (không có trên HF) → lệch giữa paper và dữ liệu. Paper không kiểm trùng train / test.
  - **2 bài:** tìm trang (Recall@1/3/5) và tìm layout (170.338 layout MinerU, 2.638 nhãn bbox, Recall@1/5/10 theo độ chồng
    bbox). **Mình chỉ làm bài tìm trang** (nb25 không tải layout). File nhãn train trên HF chỉ có nhãn trang (1 đúng + 1
    negative / câu), 65.319 câu (đếm thật); sau lọc còn 57.723; nb27 lấy 30.000 (bằng cỡ dữ liệu train cũ). `train_dataset.py`
    của tác giả mặc định không có MP-DocVQA. Tóm tắt cho user: [MMDOCIR_CACH_TRAIN_TEST.md](MMDOCIR_CACH_TRAIN_TEST.md).
- **Giai đoạn 1 đã sinh (chưa chạy):** nb25, nb26 ×3, module `baselines/mmdocir.py` (selftest OK), mô phỏng
  `dev_tools/sim_mmdocir.py`, phân tích trên máy `local_tools/mmdocir_local.py` (mức A/B/C như phần ViDoRe, CI theo cụm tài liệu).
- **Giai đoạn 2 (user chốt 2026-12-12, làm song song với giai đoạn 1):** chỉ dữ liệu train MMDocIR; 4 GPU = QT τ0,07 seed 0/1/2/3
  (user bỏ TA cùng ngày: từ giờ chỉ chạy QT, QMVU cũ τ0,02 giữ làm mốc so; memory `feedback-only-qt`). nb27 (CPU, Internet ON: chọn 30k câu chia đều 7 nguồn, chặn tài liệu gần trùng test bằng thumbnail 32×32 cos
  ≥ 0,99, thu nhỏ ảnh về 1024 px) → nb28 ×3 (GPU: encode, train, chấm MMDocIR + ViDoRe v3). Chi tiết + số thật về bước chọn câu ở
  BAN_GIAO_CHAT_MOI.md mục 8; tiêu chí đặt trước ở memory `mmdocir-phase2-criteria`. Chưa chạy.

---

## 6. Code và quy trình sửa

| File | Vai trò |
|---|---|
| [baselines/vidore_bl.py](baselines/vidore_bl.py) | Lõi baseline: nạp model (sửa ánh xạ adapter), encode, MaxSim, nDCG kiểu MTEB, `SETTINGS` Bảng 1/9/10, `find_paths`, `load_emb`/`save_emb`, `selftest` |
| [baselines/qmv_update.py](baselines/qmv_update.py) | QMV-Update: `CFG` (mọi siêu tham số), chọn dữ liệu (`build_manifest`), encode, `QMVU` model, `build_resources`, `TrainData`, `loss_fn`, `train_worker`, `eval_checkpoint` / `eval_worker` / `run_eval_checkpoints`, `prepare_eval`, `collect` / `report` / `outcome`, `selftest`. Thêm cho nb18: `KINDS` (QMVU / QT / TA), `run_spec` / `run_cfg`, `query_diag`, `save_scores` |
| [build_baseline_notebooks.py](build_baseline_notebooks.py) | Sinh notebook 10, 11 |
| [baselines/qmvu_analysis.py](baselines/qmvu_analysis.py) | Module của nb15 (`VERSION = 2`): nhóm câu hỏi từ qrels (`make_groups`), CI/p theo cụm, bảng theo câu hỏi, cơ chế bbox, trang gần trùng, tìm + kiểm chứng luật, ví dụ, `selftest`. Không dùng `gold_best` để chia nhóm hay tìm luật |
| [build_qmvu_notebooks.py](build_qmvu_notebooks.py) | Sinh notebook 12, 13 (3 model), 14 (chỉ ColQwen), 15, 16, 17 và 18 (3 model); nhúng module bằng `%%writefile` |
| [baselines/qmvu_probe.py](baselines/qmvu_probe.py) | Module của nb17 + phần đọc kết quả nb18 (`VERSION = 1`): `affine_fit`, `perm_scores`, `probe_unit`, `token_decomp_adj`, `margin_table` / `lt2_tests` / `lt2_verdict`, `variant_frame`, `macro_delta` / `compare_table`, `verdict_tau` / `verdict_qt`, `selftest` |
| [dev_tools/sim_probe.py](dev_tools/sim_probe.py) | Mô phỏng nb15 → nb17 → nb18 (ColSmol + ColQwen, có chạy lại) → nb19 (bỏ qua ColPali, có ca chấm lại) trên CPU |
| [METHOD_QMV_UPDATE.md](METHOD_QMV_UPDATE.md) | Mô tả phương pháp chi tiết + bảng lệch so với QuARI |
| [dev_tools/sim_notebook11.py](dev_tools/sim_notebook11.py), [dev_tools/sim_qmvu.py](dev_tools/sim_qmvu.py) | Mô phỏng notebook 11 → 12 → 13 trên CPU bằng dữ liệu giả + ColSmol thật (số không có ý nghĩa nghiên cứu) |
| [dev_tools/sim_analysis.py](dev_tools/sim_analysis.py) | Mô phỏng notebook 15 trên CPU (dữ liệu giả, processor thật của 3 model) |
| [baselines/qmvu_why.py](baselines/qmvu_why.py) | Module của nb16 (`VERSION = 1`): thước đo từ thứ hạng, điểm toàn kho (khớp `sim_matrix`), biến thể q′/T, chẩn đoán T, luật hai phía + Holm, hồi quy cụm / trong cùng câu, tách theo loại mảnh từ, `selftest` |
| [dev_tools/sim_why.py](dev_tools/sim_why.py) | Mô phỏng notebook 15 → 16 trên CPU |
| [baselines/qmvu_subset.py](baselines/qmvu_subset.py) | Module của nb22 (`VERSION = 1`): `find_inputs` (điểm QT nb18, M0 nb15, `eval_inputs` nb18 → nb15 → nb11), `eval_unit`, `question_table` (kiểm cột giống nhau ở mọi model), `conditions` (ngưỡng ghi lại), `rule_pool` (vector hoá), `greedy_union` (mức A/B/C), `subset_report`, `null_runs` / `null_compare`, `profile22`, `apply_conds`, `export_subset`, `readme`, `selftest` |
| [dev_tools/sim_subset.py](dev_tools/sim_subset.py) | Mô phỏng notebook 22 trên CPU bằng dữ liệu giả (không cần processor); `SIM_NB` = đường dẫn notebook nếu chưa chép vào `notebooks/` |
| [dev_tools/sim_themes.py](dev_tools/sim_themes.py) | Mô phỏng notebook 23 bằng output nb22 giả |
| [dev_tools/sim_clean.py](dev_tools/sim_clean.py) | Mô phỏng notebook 24 bằng output nb22 mô phỏng (kèm parquet queries/qrels) |
| [local_tools/nb22_local.py](local_tools/nb22_local.py) | **Tính trên máy từ output nb22** (user tải `per_query22.pkl`, `questions22.pkl`, `subsets/nd10_C_all/` vào `du_lieu_nb22/`): (A) bỏ `--frac` (0,2) câu thua nặng nhất trong số câu QT thua M0 nDCG@10 ở cả 3 model, điểm trước / sau lọc, xuất `nd10_C_clean20`; (B) áp 8 luật con số / bảng và 8 luật không phải chữ (ngưỡng trong rules.json) lên toàn bộ 14.514 câu, chấm từng nhóm riêng, phần còn lại = "Khác". Tự kiểm: áp lại 30 luật ra đúng 8.661 câu. Kết quả → `ket_qua_local/`. **Từ giờ phân tích theo câu của QT τ0,07 tự tính bằng các file này, không cần user chạy Kaggle** |
| [local_tools/nb22_local_v2.py](local_tools/nb22_local_v2.py) | **Bản 2** (2026-12-11): lọc `--frac` câu thua nặng nhất trên toàn bộ 14.514 câu, rồi chấm hàng 1 / hàng 2 / hàng 1 + 2 / Khác trước và sau lọc; dùng lại hàm của `nb22_local.py`; tự kiểm trước lọc khớp việc B → `ket_qua_local/B2_full14k_clean20_*` |
| [dev_tools/sim_local22.py](dev_tools/sim_local22.py) | Chạy thử `nb22_local.py` bằng dữ liệu mô phỏng |
| [local_tools/nb22_local_v3.py](local_tools/nb22_local_v3.py), [nb22_local_v34_rules.py](local_tools/nb22_local_v34_rules.py), [nb22_local_v34_profile.py](local_tools/nb22_local_v34_profile.py) | So mọi version (V0–V4) và luật / hồ sơ cho V3/V4-3000 → `ket_qua_local/V_all_versions_*`, `R34_*` |
| [local_tools/v4_2000_report.py](local_tools/v4_2000_report.py), [v4_2000_extra.py](local_tools/v4_2000_extra.py) | Số liệu tập V4-2000 (12.498 câu, user gọi là bộ test ViDoRe v3 trong report `report-qt/`): QT τ0,07 + QMVU τ0,02 so với M0 theo nhóm luật / bộ con → `SO_LIEU_V4_2000.md`; theo ngôn ngữ, cùng / khác ngôn ngữ tài liệu, nhãn gốc ctype / qtype → `SO_LIEU_V4_2000_THEM.md` |
| [local_tools/vidore_per_corpus.py](local_tools/vidore_per_corpus.py) | Điểm từng bộ con ViDoRe v3 (M0, QT τ0,07, Δ + CI cụm, nDCG@10 / Hit@1, 3 model); tự kiểm TB 8 bộ = Bảng 1 → `ket_qua_local/vidore_per_corpus.csv` |
| [baselines/mmdocir.py](baselines/mmdocir.py) | Module MMDocIR (`VERSION = 1`): đọc annotations, nhãn loại bằng chứng, `convert_to_beir` (kiểm thứ tự dòng), `make_subset`, `overlap_check`, `find_nb18_runs`, `doc_scores` (chấm trong tài liệu bằng `qmv_update.net_score`, thêm M0raw), `query_metrics` (Recall@k như `metric_eval.py`), `paper_table`, `delta_table` (CI theo cụm tài liệu), `selftest` |
| [build_mmdocir_notebooks.py](build_mmdocir_notebooks.py) | Sinh notebook 25, 26 ×3 (dùng lại helper của `build_qmvu_notebooks.py`) |
| [dev_tools/sim_mmdocir.py](dev_tools/sim_mmdocir.py) | Mô phỏng nb25 → nb26 (ColSmol thật, CPU) trên vài tài liệu đầu của bộ test MMDocIR thật; cần file parquet + annotations đã tải về máy |
| [local_tools/mmdocir_local.py](local_tools/mmdocir_local.py) | Phân tích trên máy từ output nb26 (`du_lieu_mmdocir/<model>/`): bảng kiểu paper, Δ có CI, mức A/B/C theo nhóm → `ket_qua_local/MMD_*` |
| [baselines/mmdocir_train.py](baselines/mmdocir_train.py) | Module MMDocIR giai đoạn 2 (`VERSION = 1`): `quotas`, `candidates` (lọc câu trùng test / cùng chữ khác trang / lặp), `thumb` / `near_dup` / `block_docs` (gần trùng bằng thumbnail), `shrink`, `stream_source`, `reference`, `finalize`, `scan_subset` (→ `qmv_update.build_manifest`, nhãn kỹ thuật `vdr`), `selftest` |
| [dev_tools/sim_mmdocir_train.py](dev_tools/sim_mmdocir_train.py), [dev_tools/sim_mmdocir_local.py](dev_tools/sim_mmdocir_local.py) | Mô phỏng nb11 → 25 → 26 → 27 (HF giả lập) → 28 ColSmol CPU; chạy thử `mmdocir_local.py` bằng điểm ngẫu nhiên trên 1.658 câu thật |
| [GIAI_THICH_NB15.md](GIAI_THICH_NB15.md) | Giải thích nb15 (bản 2) cho người mới, kèm review kết quả và câu hỏi mở |
| [BAO_CAO_QMVU_3_MODEL.md](BAO_CAO_QMVU_3_MODEL.md) | Báo cáo 3 model so với baseline |
| `original-colpali-colsmol-colqwen.ipynb` | Kết quả nb11 (đã chạy) |
| `result_13-qmvu-train-eval-colqwen.ipynb` | Kết quả nb13 ColQwen, VERSION 1 (đã chạy) |
| `result-nb14-eval-fixed-colqwen2-5.ipynb`, `result-13-qmvu-train-eval-colpali.ipynb`, `result-13-qmvu-train-eval-colsmol.ipynb` | Kết quả nb14 ColQwen, nb13 ColPali và ColSmol (VERSION 2) |
| `result-notebook-15-qmv-update.ipynb`, `result2-notebook-15-qmv-update.ipynb` | Kết quả nb15 bản 1 (có lỗi phân tích) và **bản 2** |
| `result_notebook-16-qmv-update.ipynb` | Kết quả nb16 (mục 5.6) |

**Quy trình sửa code:**
1. Sửa `baselines/*.py`.
2. Chạy selftest: `python -I -X utf8 -c "import sys; sys.path.insert(0,'baselines'); import qmv_update as q; print(q.selftest())"`.
3. `python -X utf8 build_qmvu_notebooks.py` (hoặc `build_baseline_notebooks.py`) để sinh lại notebook.
4. Nếu cần, mô phỏng bằng `dev_tools/sim_*.py`.
5. Báo user import lại notebook. Nếu notebook đang mở trên Kaggle thì phải Restart kernel.

- **Fingerprint:** đổi cách train thì tăng `VERSION` (chặn resume checkpoint của thiết kế khác). Chỉ tăng `DATA_VERSION` khi
  đổi cách chọn dữ liệu, vì nó làm đổi fingerprint của output nb12.

**Môi trường local (Windows):**
- Python 3.12 CPU (`C:\Users\Admin\AppData\Local\Programs\Python\Python312`), có torch, numpy, pandas, safetensors, pyarrow.
- Mô phỏng cần `colpali-engine==0.3.18` + `torchvision==0.28.0+cpu` cài bằng `pip install --no-deps --target <scratchpad>/pylib`
  (dùng qua `PYTHONPATH`), và file cấu hình processor/tokenizer của 3 model (`huggingface_hub.snapshot_download`, chỉ `*.json`,
  `*.txt`, `*.jinja`, `*.model`) vào `<scratchpad>/hf2`. Scratchpad có thể bị dọn: ngày 2026-12-04 file `.py` của pylib và
  snapshot HF đã mất, phải cài / tải lại.
- Luôn chạy với `-X utf8` (in tiếng Việt). `-I` bỏ qua `PYTHONIOENCODING`.
- Script dùng multiprocessing spawn phải có `if __name__ == "__main__":`.
- Đường dẫn bash `/c/...` → dùng `cygpath -w` khi đưa cho Python.

---

## 7. Sự thật kỹ thuật đã kiểm chứng (đừng kiểm lại)

- **ColQwen2.5-v0.2:** LoRA trên `colqwen2.5-base`, dim 128, tối đa 768 token ảnh/trang. Câu hỏi có thêm 10 token
  augmentation `<|endoftext|>`. MTEB dùng prefix `"Query: "`.
- **transformers 5.14.1:**
  - Tên key của adapter ColPali/ColQwen không khớp, cần `_checkpoint_conversion_mapping` của colpali-engine (nếu không,
    model âm thầm chạy bản base). ColSmol khớp trực tiếp.
  - ColPali để `lm_head.weight` (tied) ở meta, phải nối lại; dùng `logits_to_keep=1` để khỏi tính logits 257k từ.
- **Trên L4:** ColQwen chạy fp16 cho NaN/Inf, nên `DTYPE="auto"` dùng bf16 cho ColQwen, fp16 cho ColPali/ColSmol (như MTEB).
- **Trong module**, kiểm tra thiết bị bằng `torch.device(x).type`, không dùng `startswith("cuda")`, vì bản mô phỏng thay
  "cuda" → "cpu".
- **Không glob `**` trên `/kaggle/input`:** một lần chạy cũ mất 3 giờ chỉ để quét. Dùng `bl.find_paths` (độ sâu giới hạn).
- Bbox ViDoRe v3 là toạ độ pixel ảnh gốc. Tokenizer Qwen tách chữ số thành từng ký tự.
- `P` (cơ sở PCA) là buffer trong state_dict của `QMVU`, nên chấm checkpoint không cần `pca.pt` hay dữ liệu train.

---

## 8. Việc kế tiếp

1. **Ưu tiên cũ (2026-12-03): hiểu QMVU đúng / sai ở đâu và vì sao**, đối chiếu với lý thuyết "QMV > MaxSim"; không
   đi tìm cách thắng. User chọn làm cả (A) nb17 và (B) nb18 (2026-12-04).
   - **Trạng thái 2026-12-05:**
     - nb18 **đã chạy cả 3 model** (mục 5.7, 5.12). **nb17 đã chạy** (mục 5.8). **nb19 đã chạy chỉ với ColQwen** (mục
       5.10).
     - **nb19 đã có đủ 3 model** (mục 5.10 + 5.14). Chuỗi nb17–19 đã xong; bước tiếp theo phải hỏi user (xem "Câu hỏi mở"
       bên dưới).
   - Khi nhận kết quả:
     - kiểm tra hợp lệ trước;
     - chấm **đúng tiêu chí đặt trước** (markdown của notebook 17/18/19 và memory `nb17-nb18-preregistered`);
     - kết luận chung cần ≥ 2/3 model.
   - Code đi kèm trong `qmv_update`:
     - kind `QT`;
     - `run_spec` / `run_cfg` (override theo từng lần chạy, tên riêng);
     - `cfg["eval"]["save_scores"]`;
     - `query_diag`;
     - qshift trong log.
   - Cấu hình mặc định và fingerprint không đổi (selftest khoá cứng). nb12–16 sinh lại chỉ khác ở cell nhúng `qmv_update.py`.
   - **Câu hỏi mở sau nb18 ColQwen:** τ = 0,07 bỏ được phần lớn mức hại, nhưng T riêng từng câu vẫn không hơn M0 / TA, kể cả
     trên val. Nếu ColPali / ColSmol cũng vậy thì lõi QuARI không giúp trên dữ liệu này. Khi đó các hướng còn lại, đều **phải
     hỏi user trước**:
     - các ablation ở mục 8.4;
     - dữ liệu train lớn hơn;
     - giữ q′ nhưng ràng buộc nó.

     Chỉ đề xuất, không tự làm.
   - `GIAI_THICH_NB15.md` chưa có phần nb16–19 (chỉ viết thêm nếu user yêu cầu).
   - **nb20 (2026-12-05):** user muốn tìm luật QMVU cũ thắng trên toàn bộ dữ liệu rồi liên hệ với LT1/LT2 cho báo cáo môn học (không nộp báo). Giúp diễn giải nhưng mọi số phải là số thật; ghi rõ là khám phá, kèm số luật đã thử và mức ngẫu nhiên (nb15 đã cho thấy luật thắng tốt nhất ở nửa khám phá +1,68 Hit@1 → nửa kiểm chứng −0,73).
   - **nb22 (sinh và chạy 2026-12-07, kết quả ở mục 5.15):** user yêu cầu tìm tập con mà QT τ0,07 thắng > thua ở cả 3 model rồi xuất thành bộ
     test. Lựa chọn user đã chốt: dữ liệu từ output nb18 ×3; chỉ đặc trưng không phụ thuộc model (một tập chung); chạy 3 mức
     A/B/C cạnh nhau; chủ đề "nội dung trực quan" làm đơn giản (sau sẽ liên hệ LT1 / LT2 hoặc tìm lý thuyết mới); có đối chứng
     đổi dấu; xuất chỉ queries + qrels. Nếu rút ra lý thuyết mới thì được ghi tạm, kiểm chứng sau. Chia đôi khám phá / kiểm
     chứng **chưa làm** (user chưa chốt). Khi nhận kết quả: luôn báo kèm toàn bộ bộ test, ghi "chọn ra sau khi phân tích".
2. Sửa `BAO_CAO_QMVU_3_MODEL.md` bằng CI theo cụm của nb15 bản 2 (mục 8b) và nhận xét 3, mục 8–10 đã cũ: **chờ user đồng ý**.
   Chờ user quyết: sửa `qmv_update.macro_bootstrap` sang CI theo cụm (phải sinh lại nb12–14).
3. Nếu muốn ColQwen dùng đúng cùng quy trình chọn checkpoint VERSION 2: chạy lại nb13 ColQwen, gắn thêm output nb13 cũ để
   dùng lại `resources.json` và `pca.pt` (ước lượng khoảng 45 phút).
4. **Hướng sửa phần "train làm hỏng"** (đề xuất cũ, chưa làm; nb18 làm trước phần τ / chỉ T; các biến thể dưới đây để sau,
   hỏi user trước). Một vòng ablation, 4 GPU = 4 biến thể:
   - (a) chỉ dùng loss hàng;
   - (b) LR 1e-6 và warmup dài hơn;
   - (c) đo val mỗi 50 bước trong 1000 bước đầu;
   - (d) TA chỉ dùng loss hàng.
5. **Quyết định còn treo:** token U/V ban đầu. Sửa docstring cho khớp code, hay đổi code về khởi tạo 0 như QuARI (khi đó
   phải sinh lại nb13).

---

## 9. Lưu trữ

Mọi thứ của các giai đoạn trước (package `quari_bind/`, `build_notebooks.py`, notebook 00–08 và kết quả, tài liệu
v2/QMV_A/B, đề cương, AI.md cũ) đã được chuyển sang **`C:\hyperencoder\_luu_tru_hypernetwork_cu`**. Chỉ mở khi cần tra
lịch sử. Pipeline hiện tại **không phụ thuộc** vào thư mục đó.
