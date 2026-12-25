"""Bảng phân công 6 người (nội dung lấy từ PHAN_CONG_6_NGUOI.md) -> team_table.pdf / .png.

Viết HTML, in ra PDF bằng Edge headless, cắt sát nội dung bằng pymupdf, rồi xuất PNG.
Chạy: python -X utf8 figures/draw_team_table.py
"""
import html
import pathlib
import subprocess

import pymupdf

HERE = pathlib.Path(__file__).resolve().parent
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

# (tên, task, contribution). Không ghi số liệu; "adapted QuARI architectures" = cả 2 biến thể (user chốt 1 tên chung).
ROWS = [
    ("Hoàng Danh Thái",
     ["Survey how to adapt the original QuARI to multi-vector retrieval",
      "Design the adapted QuARI architectures"],
     ["Identified what must change when QuARI moves from one vector to many: where the query-specific transform is applied and how pages are scored",
      "Designed the architectures so that, before training, they score exactly like the baseline",
      "Implemented the hypernetwork and checked it with unit tests",
      "Documented every deviation from the original QuARI"]),
    ("Hồ Việt Quang",
     ["Survey the motivation: MaxSim in multi-vector models and the original QuARI method",
      "Find and prepare training and test data"],
     ["Explained why one fixed MaxSim score for every query can be a weakness, and how a query-specific transform addresses it",
      "Selected two benchmarks (ViDoRe v3, MMDocIR) and their training sets",
      "Converted all data to one common format",
      "Removed training documents that overlap the test sets",
      "Documented differences between the published datasets and the papers"]),
    ("Lê Huy Dũng",
     ["Find and select backbone models (ColQwen2.5, ColPali, ColSmol)",
      "Encode all pages and queries",
      "Evaluate the baseline with MaxSim"],
     ["Set up the frozen backbones offline and fixed loading issues that silently changed the model",
      "Chose the numeric precision for each backbone to avoid invalid outputs",
      "Produced the page and query embeddings reused by every training and evaluation run",
      "Reported baseline scores on both benchmarks and compared them with the published papers"]),
    ("Nguyễn Hữu Tuấn Tú",
     ["Mine hard negatives and semi-positives",
      "Train the adapted QuARI architectures on ViDoRe v3",
      "Evaluate on ViDoRe v3 by reranking the baseline's top candidates"],
     ["Built the training pipeline: negatives, contrastive loss, checkpoint selection on validation",
      "Ran training on Kaggle GPUs for all three backbones",
      "Compared the adapted architectures with the baseline on ViDoRe v3",
      "Exported per-query scores for the analysis stage"]),
    ("Phạm Hiền Mai",
     ["Train the adapted QuARI architectures on MMDocIR, several seeds each",
      "Evaluate within each document, following the MMDocIR protocol"],
     ["Reused the training pipeline on MMDocIR data",
      "Ran several seeds per backbone to measure run-to-run variation",
      "Compared the adapted architectures with the baseline on MMDocIR",
      "Query-refinement variant on the full MMDocIR test set: gains outweigh losses on all three backbones",
      "On the two motivation groups (table evidence, recurring noisy pages): clearly higher than the baseline",
      "Adapted the training to run on a single GPU"]),
    ("Đoàn Trọng Hòa",
     ["Find, select and define metrics",
      "Analyse results by corpus, language, query group and evidence type"],
     ["Chose metrics that follow each benchmark's official protocol",
      "Added confidence intervals that account for related queries (translations, same document)",
      "Set the pass / fail criteria before seeing the results",
      "Found query groups where the adapted architectures help or hurt, and linked them to the motivation"]),
]
NOTE = "Baseline = MaxSim scoring of the frozen backbone, without the hypernetwork."


def ul(items):
    # nội dung do mình viết, chỉ có thẻ <sup>; escape phần còn lại
    out = []
    for s in items:
        s = html.escape(s).replace("&lt;sup&gt;", "<sup>").replace("&lt;/sup&gt;", "</sup>")
        out.append(f"<li>{s}</li>")
    return "<ul>" + "".join(out) + "</ul>"


def build_html():
    rows = "".join(
        f"<tr><td class='no'>{i}</td><td class='name'>{html.escape(n)}</td>"
        f"<td class='task'>{ul(t)}</td><td class='contrib'>{ul(c)}</td></tr>"
        for i, (n, t, c) in enumerate(ROWS, 1))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
@page {{ size: 200mm 400mm; margin: 0; }}
body {{ margin: 10mm 8mm; font-family: "Times New Roman", Times, serif; font-size: 9.6pt; color: #000; }}
h1 {{ text-align: center; font-size: 12.5pt; font-weight: bold; margin: 0 0 9pt; letter-spacing: .2pt; }}
table {{ width: 100%; border-collapse: collapse; border-top: 1.1pt solid #000; border-bottom: 1.1pt solid #000; }}
th {{ text-align: left; font-weight: bold; padding: 3pt 5pt; border-bottom: .6pt solid #000; }}
td {{ vertical-align: top; padding: 4pt 5pt 5pt; line-height: 1.22; }}
td.no {{ width: 14pt; }} td.name {{ width: 84pt; }} td.task {{ width: 165pt; }}
ul {{ margin: 0; padding-left: 9pt; }}
li {{ margin: 0 0 1.2pt; }}
sup {{ font-size: 70%; line-height: 0; }}
p.note {{ font-size: 8.4pt; margin: 4pt 0 0; }}
</style></head><body>
<h1>TEAM MEMBERS AND CONTRIBUTIONS</h1>
<table><thead><tr><th>No</th><th>Name</th><th>Task</th><th>Contribution</th></tr></thead>
<tbody>{rows}</tbody></table>
<p class="note">{html.escape(NOTE)}</p>
</body></html>"""


def main():
    src = HERE / "team_table.html"
    raw = HERE / "_team_table_raw.pdf"
    src.write_text(build_html(), encoding="utf-8")
    subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={raw}", src.as_uri()], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    doc = pymupdf.open(raw)
    assert len(doc) == 1, f"bảng tràn sang {len(doc)} trang, tăng chiều cao @page"
    page = doc[0]
    boxes = [pymupdf.Rect(b[:4]) for b in page.get_text("blocks")]
    boxes += [d["rect"] for d in page.get_drawings()]
    bb = boxes[0]
    for b in boxes[1:]:
        bb |= b
    clip = pymupdf.Rect(bb.x0 - 14, bb.y0 - 14, bb.x1 + 14, bb.y1 + 14) & page.rect
    out = pymupdf.open()
    out.new_page(width=clip.width, height=clip.height).show_pdf_page(
        pymupdf.Rect(0, 0, clip.width, clip.height), doc, 0, clip=clip)
    out.save(HERE / "team_table.pdf")
    page.get_pixmap(clip=clip, dpi=300).save(HERE / "team_table.png")
    out.close()
    doc.close()
    raw.unlink()
    print("OK", HERE / "team_table.png", f"{clip.width:.0f}x{clip.height:.0f} pt")


if __name__ == "__main__":
    main()
