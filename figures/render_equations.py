"""Chụp figures/qmvu_equations.html (KaTeX) bằng Edge headless -> qmvu_equations.png (cắt viền trắng) + .pdf.
Chạy: python -X utf8 figures/render_equations.py   (cần Internet để tải KaTeX từ jsDelivr)"""
import os
import subprocess

from PIL import Image, ImageChops

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
HERE = os.path.dirname(os.path.abspath(__file__))
html = os.path.join(HERE, "qmvu_equations.html")
url = "file:///" + html.replace("\\", "/")
raw = os.path.join(HERE, "_eq_raw.png")
SCALE = 3

common = [EDGE, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=20000"]
subprocess.run(common + [f"--force-device-scale-factor={SCALE}", "--window-size=1520,1400", f"--screenshot={raw}", url],
               check=True, capture_output=True)
im = Image.open(raw).convert("RGB")
bbox = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
pad = 18 * SCALE
im = im.crop((max(0, bbox[0] - pad), max(0, bbox[1] - pad), min(im.width, bbox[2] + pad), min(im.height, bbox[3] + pad)))
out = os.path.join(HERE, "qmvu_equations")
im.save(out + ".png", dpi=(300, 300))
im.save(out + ".pdf", resolution=300)
os.remove(raw)
print("saved", out, im.size)
