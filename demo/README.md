# Quari · Demo RAG theo trang tài liệu

Bản Kaggle dùng một mô hình truy hồi **ColQwen2.5-v0.2**. Theo bảng ở mục 3 trong tài liệu hướng dẫn, điểm M0 nDCG@10 trên ViDoRe v3 của ColQwen2.5 là 55,25, ColPali 43,92 và ColSmol 27,68. Chênh lệch QT so với M0 của ColQwen2.5 là −0,04 điểm. [Notebook 19](../notebooks/19_qmvu_eval_nb18.ipynb) chọn `last.pt` cho ColQwen2.5. Khi có `final.json` cùng thư mục, web kiểm tra tên lần chạy và fingerprint. Nếu gắn tệp rời, cần tự xác nhận nguồn vì `last.pt` không lưu tên backbone.

## Chạy trên Kaggle

1. Import [24_quari_rag_kaggle.ipynb](../notebooks/24_quari_rag_kaggle.ipynb) vào một notebook riêng. File đã nhúng mã nguồn, font và giao diện. Bật **Internet** và chọn **T4 ×2** hoặc **L4**. Với hai GPU, vLLM dùng GPU 0 và ColQwen dùng GPU 1. Với một L4, vLLM dùng ngân sách 48% VRAM. Với một T4, ColQwen sẽ chạy trên CPU nếu bật vLLM, nên lập chỉ mục sẽ chậm. Trên P100, notebook tự tắt vLLM và dùng PyTorch cu126 để chạy truy hồi. [vLLM 0.11.2 yêu cầu compute capability từ 7.0](https://docs.vllm.ai/en/v0.11.2/getting_started/installation/gpu/).
2. Để dùng QT, chọn **Add Input** và gắn dataset **Quari ColQwen QT** hoặc output phiên bản [notebook 18 ColQwen](../notebooks/18_qmvu_tau_qt_colqwen.ipynb) có thư mục `qmvu_runs/colqwen2.5/`. Notebook 24 tự tìm `qmvu_runs/colqwen2.5/runs/QT_tau07_s0/last.pt`. Nếu chỉ có Input bản ColSmol, đặt `VERSIONS = (1, 2, 3)` để notebook dùng [KaggleHub](https://github.com/Kaggle/kagglehub#download-notebook-outputs) thử lần lượt version 1, 2, 3 của notebook nguồn. Có thể sửa `VERSIONS` nếu số phiên bản khác. Nếu file nằm riêng, điền đường dẫn vào `CHECKPOINT`. Chỉ dùng đúng trọng số ColQwen2.5, do các backbone có thể có cùng kích thước tham số. Thiếu checkpoint thì chỉ bật M0.
3. Chạy lần lượt các ô trong phiên tương tác. Notebook cài hai môi trường tách biệt cho ColQwen2.5 và vLLM, tải trọng số và ảnh, lập chỉ mục rồi thử hỏi về an toàn thực phẩm. Lần đầu cần tải nhiều GB. Đặt `USE_VLLM=False` nếu chỉ cần demo truy hồi hoặc `USE_SAMPLE=False` để bắt đầu bằng kho trống trong phiên mới.
4. Ô cuối mở Cloudflare Quick Tunnel cho web, in liên kết và mật khẩu của tài khoản `demo`. Cổng vLLM chỉ chạy trên loopback. Giữ phiên Kaggle mở. Mọi người dùng cùng liên kết và mật khẩu sẽ thấy cùng một kho. Dừng phiên để ngắt kết nối và xóa dữ liệu tạm trong `/tmp/quari`. Tránh chia sẻ output chứa mật khẩu.
5. Ô khởi động vLLM kiểm tra liên kết CUDA và in `CUDA link OK` trước khi nạp mô hình. Nếu Kaggle chỉ có `libcuda.so.1`, ô này tạo liên kết `/tmp/quari/cuda-link/libcuda.so` và thêm thư mục đó vào [LIBRARY_PATH của GCC](https://gcc.gnu.org/onlinedocs/gcc/Environment-Variables.html) cho tiến trình vLLM. Nếu bản cũ gặp `ld: cannot find -lcuda`, thay riêng ô `def start` bằng ô tương ứng trong bản mới và chạy tiếp từ đó.
6. Nếu khởi động thất bại, xem `/tmp/quari/vllm.log`, `quari.log` và `tunnel.log` trong cùng thư mục. Khởi động lại phiên trước khi chạy lại toàn bộ để giải phóng GPU và cổng mạng.

Trên L4, ColQwen và QT dùng BF16 như khi đánh giá. Trên T4 và P100, ColQwen dùng FP16 cho văn bản và FP32 cho mạng thị giác, QT dùng FP32. Thứ hạng có thể lệch nhẹ do độ chính xác số khác nhau. Chỉ mục được lưu riêng theo kiểu dữ liệu. Nếu không thấy đường dẫn kết thúc bằng `QT_tau07_s0/last.pt` ở dòng `Checkpoint`, kiểm tra lại Input trước khi demo QT.

## Demo trong trình duyệt

- Chọn câu **How does McDonald’s ensure food safety?** và mở trang qua ảnh thu nhỏ hoặc số trích dẫn. Mỗi câu hỏi được xử lý độc lập. Lịch sử nằm trong trình duyệt, chọn lại để chỉnh hoặc chạy lại.
- Dùng nút **+** để tải PDF không khóa tối đa 30 trang hoặc ảnh JPG, PNG, WebP, tối đa 20 MB mỗi tệp. Sau khi lập chỉ mục, web chọn riêng tệp vừa tải. Đổi sang **All documents** để tìm trên toàn kho.
- Chọn **M0** hoặc **QT** rồi gửi câu hỏi. M0 dùng tổng MaxSim. QT xếp lại tối đa 100 trang đầu, hiện điểm trung bình và chênh lệch thứ hạng với M0. So sánh thứ hạng vì hai thang điểm khác nhau.
- Trong **Settings**, chọn 3, 5 hoặc 10 kết quả. Khi bật **Generate answers**, ứng dụng gửi câu hỏi và ảnh của tối đa hai trang đầu qua API `/v1/chat/completions`. Số [1] và [2] là thứ tự nguồn trong kết quả. Nếu trình sinh lỗi, vẫn xem được các trang.

## Chạy tại máy

Từ thư mục gốc của repo, dùng Python 3.12 và uv. Ví dụ dưới đây chạy bản xem trước trên CPU Linux bằng ColSmol để thử giao diện trên máy ít RAM. Bản này không nạp QT. Khi dùng T4 hoặc L4, bỏ dòng export QUARI_CPU_PREVIEW, cài PyTorch cho CUDA và chạy lại prepare.py để dùng ColQwen2.5 như trên Kaggle. Hai bộ vector được lưu riêng.

```bash
export QUARI_CPU_PREVIEW=1
uv venv --python 3.12
uv pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r demo/requirements.txt
.venv/bin/python demo/prepare.py
.venv/bin/uvicorn app:app --app-dir demo --host 127.0.0.1 --port 7860
```

Mở [localhost:7860](http://127.0.0.1:7860). Lần đầu lập chỉ mục trên CPU có thể mất vài phút. Các lần tiếp theo dùng lại vector. Máy cục bộ mặc định chỉ truy hồi. Nếu có sẵn máy chủ vLLM hỗ trợ ảnh, đặt các biến phù hợp **trước** lệnh uvicorn:

```bash
export VLLM_BASE_URL=http://127.0.0.1:8000/v1
export VLLM_MODEL=Qwen/Qwen2.5-VL-3B-Instruct
# Chỉ dùng khi chạy ColQwen2.5
export QT_CHECKPOINT=/path/to/qmvu_runs/colqwen2.5/runs/QT_tau07_s0/last.pt
```

Có thể đặt `VLLM_API_KEY` và `DEMO_PASSWORD` trong môi trường. Mặc định máy cục bộ không có mật khẩu, chỉ bind loopback. Dữ liệu tải lên, ảnh mẫu và chỉ mục nằm trong `demo/.runtime/`, trọng số trong `.cache/`. Để dựng lại notebook khi sửa web, chạy `.venv/bin/python demo/package_notebook.py`.

## Nguồn và giới hạn

- [Notebook 18](../notebooks/18_qmvu_tau_qt_colqwen.ipynb) cung cấp nguyên hai cell viết `vidore_bl.py` và `qmv_update.py`. [engine.py](engine.py) dùng Encoder, encode_queries_typed, maxsim_rows và rerank_scores. Điểm M0 hiển thị nhân lại với độ dài câu hỏi để ra tổng. Bản demo nhỏ giữ vector trong RAM và lưu từng trang trên đĩa.
- [ViDoRe v2 ESG](https://huggingface.co/datasets/vidore/esg_reports_v2) cung cấp 24 ảnh từ hai báo cáo RBI và McDonald’s. [prepare.py](prepare.py) liệt kê corpus-id. Số trang tính theo thứ tự trong từng tài liệu, có thể lệch số in trên ảnh. Đây là tập minh họa, không dùng để báo cáo điểm benchmark.
- Mô hình sinh mặc định là [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct) qua [vLLM](https://docs.vllm.ai/en/latest/features/multimodal_inputs/). Kiểm tra trích dẫn bằng cách mở ảnh gốc.
- Thiết kế Editorial greeting, seed 1343248264, không rút lại mẫu. Tông xanh biển theo yêu cầu, logo và hình sách vẽ bằng SVG. Trang chính tập trung vào câu hỏi, trang kết quả giúp đối chiếu thứ hạng và nguồn. Tiêu đề chính 45 px trên desktop để làm nổi bật ô hỏi. Instrument Sans dùng cho thao tác, Lora cho tiêu đề, Manrope bổ sung ký tự tiếng Việt. Giấy phép OFL nằm trong `static/`.
