"""Prepare notebook 18 modules, ColQwen2.5 weights and a small ViDoRe v2 corpus."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import io
import os
import sys

import httpx
from huggingface_hub import snapshot_download
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".runtime"
CACHE = ROOT.parent / ".cache"
DATA.mkdir(exist_ok=True)
PREVIEW = os.getenv("QUARI_CPU_PREVIEW") == "1"
RETRIEVER = "colsmol" if PREVIEW else "colqwen2.5"
# First 51 rows belong to RBI and the following rows to McDonald's.
ROWS = [0, 2, 3, 7, 8, 10, 16, 19, 20, 33, 51, 52, 64, 71, 72, 74, 77, 79, 80, 81, 82, 90, 91, 95]
DATASET = "vidore/esg_reports_v2"


def modules():
    notebook = ROOT.parent / "notebooks/18_qmvu_tau_qt_colqwen.ipynb"
    for cell in json.loads(notebook.read_text())["cells"]:
        src = cell["source"]
        if not src or not src[0].startswith("%%writefile "):
            continue
        name = Path(src[0].strip().split()[-1]).name
        if name in ("vidore_bl.py", "qmv_update.py"):
            (DATA / name).write_text("".join(src[1:]))


def sample():
    manifest = DATA / "sample.json"
    if manifest.exists():
        return
    with httpx.Client(timeout=60, follow_redirects=True, transport=httpx.HTTPTransport(retries=3)) as client:
        params = dict(dataset=DATASET, config="corpus", split="test", offset=0, length=100)
        rows = client.get("https://datasets-server.huggingface.co/rows", params=params).raise_for_status().json()["rows"]

        def download(i):
            row = rows[i]["row"]
            doc = row["doc-id"]
            first = 0 if doc == "restaurant_brands_international_2023" else 51
            assert doc in ("restaurant_brands_international_2023", "mcdonalds_2023_2024")
            assert row["corpus-id"] == i
            pid = f"esg-{i}"
            path = DATA / (pid + ".jpg")
            if not path.exists():
                img = Image.open(io.BytesIO(client.get(row["image"]["src"]).raise_for_status().content))
                img.thumbnail((1800, 1800))
                img.convert("RGB").save(path, quality=92)
            return dict(id=pid, file="RBI 2023" if not first else "McDonald’s 2023–2024",
                        page=i-first+1, corpus_id=i, source=DATASET)

        with ThreadPoolExecutor(max_workers=4) as pool:
            manifest.write_text(json.dumps(list(pool.map(download, ROWS)), ensure_ascii=False))


def models():
    sys.path.insert(0, str(DATA))
    import vidore_bl as bl
    spec = bl.MODELS[RETRIEVER]
    for name in (spec["base"], spec["adapter"]):
        snapshot_download("vidore/" + name, local_dir=CACHE / name,
                          allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja", "*.yaml"])


if __name__ == "__main__":
    modules()
    if os.environ.get("VIDORE_SAMPLE", "1") == "1":
        sample()
    models()
