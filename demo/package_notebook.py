"""Build an importable Kaggle notebook from the app and notebook 18 source."""
import base64
import io
import json
import textwrap
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NB = ROOT.parent / "notebooks"
cells = []


def cell(text, kind="code"):
    src = textwrap.dedent(text).strip().splitlines(keepends=True)
    meta = dict(outputs=[], execution_count=None) if kind == "code" else {}
    cells.append(dict(cell_type=kind, metadata={}, source=src, **meta))


def bundle():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        files = [ROOT / f for f in ("app.py", "prepare.py", "engine.py", "requirements.txt")]
        for path in sorted(files + list((ROOT / "static").glob("*"))):
            archive.write(path, "demo/" + path.relative_to(ROOT).as_posix())
        name = "18_qmvu_tau_qt_colqwen.ipynb"
        blocks = [c for c in json.loads((NB / name).read_text())["cells"]
                  if c["source"] and c["source"][0].strip().endswith(("/vidore_bl.py", "/qmv_update.py"))]
        assert len(blocks) == 2
        archive.writestr("notebooks/"+name, json.dumps({"cells": blocks}))
    return base64.b64encode(buffer.getvalue()).decode()


cell("""
# Quari · ColQwen2.5-v0.2 + QT + vLLM

Bật **Internet**, chọn **GPU T4 ×2** hoặc **L4**, gắn dataset **Quari ColQwen QT**.
Trên P100, notebook chỉ chạy truy hồi M0/QT. Nếu chỉ có Input Notebook 18 ColSmol,
đặt VERSIONS = (1, 2, 3) để KaggleHub thử tìm checkpoint ColQwen2.5.
Cũng có thể gắn riêng tệp last.pt từ colqwen2.5/runs/QT_tau07_s0 và điền đường dẫn vào
CHECKPOINT. Nếu không có checkpoint, chỉ chạy M0.

Chạy các ô theo thứ tự trong phiên tương tác. Web có mật khẩu riêng, dùng chung kho tài liệu
trong phiên. Không công khai output chứa thông tin đăng nhập. Dừng phiên để đóng đường dẫn.
""","markdown")
cell("""
CHECKPOINT = ""  # để trống để tự tìm đúng đường dẫn trong /kaggle/input
VERSIONS = ()  # đã gắn dataset Quari ColQwen QT. Đặt (1, 2, 3) để dò các bản Notebook 18.
USE_VLLM = True
USE_SAMPLE = True
MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
""")
cell("""
import base64, io, os, re, secrets, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path
import requests
from IPython.display import display, Markdown

root = Path("/tmp/quari")
root.mkdir(exist_ok=True)
os.chdir(root)
with zipfile.ZipFile(io.BytesIO(base64.b64decode(PACKAGE))) as bundle:
    bundle.extractall(root)
print("Đã giải nén web và các module của notebook 18.")
""".replace("b64decode(PACKAGE)", 'b64decode("""\n' + "\n".join(textwrap.wrap(bundle(), 120)) + '\n""")'))
cells[-1]["metadata"] = {"jupyter": {"source_hidden": True}}
cell("""
target = "qmvu_runs/colqwen2.5/runs/QT_tau07_s0/last.pt"
paths = list(Path("/kaggle/input").rglob(target))
if not CHECKPOINT and len(paths)>1:
    raise ValueError(f"Chọn CHECKPOINT cụ thể trong các đường dẫn {paths}")
ckpt = CHECKPOINT or (str(paths[0]) if paths else "")
if not ckpt and VERSIONS:
    import kagglehub
    slug = "notebook-18-qmv-update-colsmol"
    mounted = list(Path("/kaggle/input/notebooks").glob("*/" + slug))
    owner = mounted[0].parent.name if len(mounted) == 1 else "guinievere"
    for version in VERSIONS:
        try:
            file = kagglehub.notebook_output_download(
                f"{owner}/{slug}/versions/{version}", path=target)
        except Exception as exc:
            print(f"Version {version}: {str(exc)[:180]}")
            continue
        if Path(file).is_file() and Path(file).as_posix().endswith("/" + target):
            ckpt = file
            print(f"Đã tìm thấy ColQwen2.5 ở version {version}")
            break
    if not ckpt:
        print("Không lấy được last.pt của ColQwen2.5. Kiểm tra quyền truy cập hoặc gắn file riêng.")
CHECKPOINT = ckpt
""")
cell("""
ckpt = CHECKPOINT
if ckpt and not Path(ckpt).is_file():
    raise FileNotFoundError(ckpt)
print("Checkpoint", ckpt or "chưa gắn, dùng M0")
gpus = subprocess.check_output(["nvidia-smi","--query-gpu=name,compute_cap,memory.total",
                                "--format=csv,noheader,nounits"],text=True).splitlines()
print(gpus)
if not gpus:
    raise RuntimeError("Bật GPU trước khi chạy.")
caps = [float(row.split(",")[-2]) for row in gpus]
if USE_VLLM and caps[0] < 7:
    print("GPU này không hỗ trợ vLLM 0.11.2. Chạy tìm trang M0/QT. Chọn T4 ×2 hoặc L4 để sinh câu trả lời.")
    USE_VLLM = False
retrieval_gpu = 1 if USE_VLLM and len(gpus)>1 else 0
retrieval_device = "cuda"
if USE_VLLM and len(gpus)==1 and int(gpus[0].split(",")[-1]) < 22000:
    retrieval_device = "cpu"
    print("Một GPU ít VRAM: dành GPU cho vLLM, ColQwen chạy trên CPU. Lập chỉ mục sẽ chậm.")
elif caps[retrieval_gpu] < 8:
    print(f"ColQwen GPU {retrieval_gpu}: FP32 ảnh, FP16 văn bản, QT FP32.")
else:
    print(f"ColQwen GPU {retrieval_gpu}: BF16.")
# Hai phiên bản Transformers khác nhau. Dùng uv để chia sẻ bộ nhớ đệm các wheel torch.
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
uv = [sys.executable, "-m", "uv"]
os.environ.update(UV_CACHE_DIR=str(root/"uv-cache"), HF_HOME=str(root/"hf"), HF_HUB_DISABLE_XET="1")
def install(name, *args):
    py = root/name/"bin/python"
    if not py.exists():
        subprocess.run(uv+["venv","--python","3.12",name],check=True)
    subprocess.run(uv+["pip","install","--python",str(py),*args],check=True)
    return str(py)
# PyTorch 2.9 cu128 omits Pascal kernels; the cu126 build includes sm_60.
backend = ["--torch-backend=cu126"] if caps[retrieval_gpu] < 7 else []
web_py = install("retrieval","torch==2.9.0","torchvision==0.24.0","-r","demo/requirements.txt",*backend)
if USE_VLLM:
    llm_py = install("generation", "vllm==0.11.2", "transformers==4.57.3")
env = dict(os.environ, VIDORE_SAMPLE=str(int(USE_SAMPLE)), QT_CHECKPOINT=ckpt,
           DEMO_HOST="Kaggle", QUARI_CPU_PREVIEW="0", RETRIEVER_DEVICE=retrieval_device)
if not USE_SAMPLE:
    (root/"demo/.runtime/sample.json").unlink(missing_ok=True)
subprocess.run([web_py,"demo/prepare.py"],check=True,env=env)
""")
cell(r"""
def cuda_link_env(settings):
    # FlashInfer links with -lcuda. Some Kaggle images expose only libcuda.so.1.
    import ctypes
    driver = ctypes.CDLL("libcuda.so.1")
    library = next(Path(line.split(maxsplit=5)[-1]) for line in
                   Path("/proc/self/maps").read_text().splitlines() if "/libcuda.so." in line)
    directory = root / "cuda-link"
    directory.mkdir(exist_ok=True)
    link = directory / "libcuda.so"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(library.resolve(strict=True))
    search = os.pathsep.join(filter(None, [str(directory), settings.get("LIBRARY_PATH")]))
    settings = dict(settings, LIBRARY_PATH=search)
    # Test the same compiler and flag as Ninja before starting the model.
    probe = subprocess.run(["c++", "-shared", "-x", "c++", "-", "-lcuda", "-o", os.devnull],
                           input="", text=True, capture_output=True, env=settings)
    if probe.returncode:
        raise RuntimeError(probe.stderr)
    print("CUDA link OK", link.resolve())
    return settings

def start(name, args, settings, endpoint, timeout=900, auth=None):
    log = root/(name+".log")
    with log.open("w") as out:
        proc = subprocess.Popen(args,env=settings,stdout=out,stderr=subprocess.STDOUT)
    for _ in range(timeout//3):
        if proc.poll() is not None:
            break
        try:
            if requests.get(endpoint,timeout=3,auth=auth).ok:
                print(name, "đã sẵn sàng")
                return proc
        except requests.RequestException:
            pass
        time.sleep(3)
    status = proc.poll()
    if status is None:
        proc.terminate()
    lines = log.read_text(errors="replace").splitlines()
    errors = [line[:600] for line in lines if re.search(
        r"(/ld:|nvcc fatal|fatal error:|[A-Za-z]+Error:|Exception:|out of memory|No space left)", line, re.I)]
    reason = "Hết thời gian chờ" if status is None else f"Exit code {status}"
    details = list(dict.fromkeys(errors))[:15] + [line[:600] for line in lines[-8:]]
    raise RuntimeError(f"{name} · {reason} · {log}\n" + "\n".join(details))

env["VLLM_BASE_URL"] = ""
if USE_VLLM:
    env.update(VLLM_BASE_URL="http://127.0.0.1:8000/v1", VLLM_MODEL=MODEL)
    llm = start("vllm", [llm_py,"-m","vllm.entrypoints.openai.api_server",
        "--host","127.0.0.1","--port","8000","--model",MODEL,
        "--dtype","half" if caps[0]<8 else "bfloat16","--enforce-eager","--max-model-len","6144",
        "--max-num-seqs","1","--gpu-memory-utilization","0.80" if len(gpus)>1 else "0.48",
        "--mm-processor-kwargs",'{"max_pixels":1658944}',
        "--limit-mm-per-prompt",'{"image":2,"video":0}'],
        cuda_link_env(dict(env,CUDA_VISIBLE_DEVICES="0")), env["VLLM_BASE_URL"]+"/models")
""")
cell("""
env["CUDA_VISIBLE_DEVICES"] = str(retrieval_gpu)
secret = secrets.token_urlsafe(16)
web = start("quari", [web_py,"-m","uvicorn","app:app","--app-dir","demo",
            "--host","127.0.0.1","--port","7860"], dict(env, DEMO_PASSWORD=secret),
            "http://127.0.0.1:7860/api/info", auth=("demo",secret),
            timeout=3600 if retrieval_device=="cpu" else 900)
""")
cell("""
if USE_SAMPLE:
    reply = requests.post("http://127.0.0.1:7860/api/search", auth=("demo",secret),
        headers={"X-Quari":"1"}, timeout=160,
        json=dict(question="How does McDonald’s ensure food safety?", scope="sample",
                  mode="qt" if ckpt else "m0", k=3, generate=USE_VLLM))
    reply.raise_for_status()
    result = reply.json()
    for hit in result["hits"]:
        print(hit["file"],hit["page"], "M0",hit["rank_m0"], "QT",hit["rank_qt"])
    print(result["answer"] or result["error"] or "Retrieval only")
    if result["error"]:
        print((root/"vllm.log").read_text()[-1200:])
""")
cell("""
# Chỉ mở web có mật khẩu. vLLM chỉ lắng nghe trên loopback.
tunnel_bin = root/"cloudflared"
if not tunnel_bin.exists():
    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64",tunnel_bin)
    tunnel_bin.chmod(0o755)
log = root/"tunnel.log"
if "tunnel" not in globals() or tunnel.poll() is not None:
    with log.open("w") as out:
        tunnel = subprocess.Popen([str(tunnel_bin),"tunnel","--url","http://127.0.0.1:7860",
            "--protocol","http2","--no-autoupdate"],stdout=out,stderr=subprocess.STDOUT)
else:
    print("Đang dùng lại đường dẫn Quari trong phiên này.")
for _ in range(60):
    if tunnel.poll() is not None:
        detail = log.read_text()[-1600:]
        if "status 429" in detail:
            raise RuntimeError("Cloudflare giới hạn yêu cầu tạo link. Giữ phiên Kaggle và chờ trước khi thử lại ô này.")
        raise RuntimeError(detail)
    match = re.search(r"https://[a-z0-9-]+[.]trycloudflare[.]com", log.read_text())
    if match:
        quari_url = match.group()
        display(Markdown(f"[Mở Quari]({quari_url})"))
        print(quari_url)
        print("Tài khoản: demo   Mật khẩu:",secret)
        break
    time.sleep(1)
else:
    raise RuntimeError(log.read_text()[-1600:])
""")
cell("""Giữ phiên Kaggle hoạt động khi demo. Để xem lại liên kết và mật khẩu, chạy `print(quari_url, "demo", secret)` trong ô mới. Khi xong, dừng phiên hoặc chạy `tunnel.terminate()` để ngắt liên kết.""","markdown")
out = NB / "24_quari_rag_kaggle.ipynb"
out.write_text(json.dumps(dict(cells=cells, metadata={"kernelspec": dict(name="python3",display_name="Python 3",language="python")},
                                nbformat=4, nbformat_minor=4), ensure_ascii=False, indent=1))
print(out)
