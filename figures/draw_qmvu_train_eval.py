"""Slide chữ: cách train + đánh giá QMVU / QT (không ghi số lượng mẫu). Giá trị lấy từ qmv_update.CFG + τ = 0,07.
Chạy: python -X utf8 figures/draw_qmvu_train_eval.py  ->  figures/qmvu_train_eval.{png,pdf,svg}"""
from _slidetext import Slide

s = Slide("Training and evaluation")

x, y = s.col_header(0.55, "Training")
rows = [
    ("Trainable", r"only $H_\theta$ (≈3.7M params), backbone frozen"),
    ("Data", "ViDoRe run: ColPali train + VDR (EN)\nMMDocIR run: MMDocIR train"),
    ("Per query", "in-batch gold pages + 7 hard negatives\n+ 2 semi-positives"),
    ("Loss", r"symmetric contrastive, $\tau = 0.07$"),
    ("Optimizer", "AdamW, weight decay 0.01"),
    ("LR", r"$10^{-5} \rightarrow 2\cdot10^{-7}$, cosine, 5% warmup"),
    ("Steps", "batch 32 · 5,000 steps · grad clip 1.0 · bf16"),
    ("Noise", r"$\sigma = 0.1$ on $H_\theta$ input, training only"),
    ("Checkpoint", "best val nDCG@10 (every 500 steps)"),
]
s.kv(x, y, rows, key_w=1.75)

x, y = s.col_header(7.15, "Evaluation")
y = s.sub(x, y, "ViDoRe v3")
y = s.bullets(x, y, ["re-rank the top-100 pages of M0 with $s(q,p)$",
                     "nDCG@10, Hit@1  ·  Δ vs M0, same pipeline",
                     "95% CI: bootstrap over question clusters"])
y = s.sub(x, y - 0.25, "MMDocIR")
s.bullets(x, y, ["rank every page of the query's own document",
                 "Recall@1/3/5, nDCG@10, Hit@1",
                 "95% CI: bootstrap over documents"])

s.save("qmvu_train_eval")
