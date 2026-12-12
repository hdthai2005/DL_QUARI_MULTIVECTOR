import json
import os
import sys
from pathlib import Path
from threading import Lock

import numpy as np
import torch
from PIL import Image

from prepare import CACHE, DATA, PREVIEW, RETRIEVER

sys.path.insert(0, str(DATA))
import vidore_bl as bl
import qmv_update as qu


def native_bf16(device):
    # is_bf16_supported() can include emulation on pre-Ampere GPUs.
    return torch.device(device).type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8


def load_encoder(device):
    spec = bl.MODELS[RETRIEVER]
    dtype = torch.float32
    if torch.device(device).type == "cuda":
        dtype = torch.bfloat16 if native_bf16(device) else torch.float16
    enc = bl.Encoder(RETRIEVER, str(CACHE / spec["base"]), str(CACHE / spec["adapter"]),
                     device=device, dtype=dtype)
    if dtype == torch.float16:
        # Only text probes run during Encoder initialization. Before the first
        # image, promote the vision tower including its patch merger. HF casts
        # its output back to the text dtype in Qwen2_5_VLModel.forward.
        enc.model.visual.float()
    print(f"{RETRIEVER} on {device}: text={dtype}, "
          f"vision={enc.model.visual.dtype if not PREVIEW else dtype}", flush=True)
    return enc


def load_qt(path, device):
    path = Path(path)
    if PREVIEW or path.name != "last.pt" or any(
        part in {"colsmol", "colpali"} or (part.startswith(("QT_", "TA_", "QMVU_")) and part != "QT_tau07_s0")
        for part in path.parts
    ):
        raise ValueError("Expected ColQwen2.5 / QT_tau07_s0 / last.pt.")
    # Notebook 18 saves last.pt as a resume checkpoint, without kind or seed.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("step", 0) <= 0 or state.get("kind", "QT") != "QT"
            or state.get("seed", 0) != 0 or not state.get("fingerprint")):
        raise ValueError("Expected a trained QT_tau07_s0 checkpoint.")
    metadata = path.with_name("final.json")
    if metadata.exists():
        run = json.loads(metadata.read_text())
        if (run.get("name"), run.get("kind"), run.get("seed"), run.get("fingerprint")) != (
                "QT_tau07_s0", "QT", 0, state["fingerprint"]):
            raise ValueError("Checkpoint does not match QT_tau07_s0 metadata.")
    # Fixed-query QT leaves dec_q's final layer at its zero initialization.
    if any(torch.count_nonzero(state["model"][f"dec_q.fc2.{key}"]) for key in ("weight", "bias")):
        raise ValueError("The checkpoint modifies query embeddings. Expected QT.")
    net = qu.build_net("QT", torch.eye(128), qu.CFG["model"])
    net.load_state_dict(state["model"])
    return net.to(device).eval()


def rank(qf, pf, net, device):
    """Same scoring functions as notebook 18, with raw MaxSim summed for display."""
    q, mask, _ = qf.pad([0], device)
    scores = []
    for start in range(0, len(pf), 32):
        docs, valid, _ = pf.pad(range(start, min(start+32, len(pf))), device)
        scores.append(qu.maxsim_rows(q, mask, docs, valid)[0].cpu())
    m0 = torch.cat(scores).numpy() * q.shape[1]
    candidates = np.argsort(-m0, kind="stable")[:100].tolist()
    hits = [dict(index=i, m0=float(m0[i]), rank_m0=r, qt=None, rank_qt=None)
            for r, i in enumerate(candidates, 1)]
    if net is not None:
        amp = torch.bfloat16 if native_bf16(device) else None
        qt = qu.rerank_scores(net, qf, [0], pf, [candidates], device, amp)[0]
        if not np.isfinite(qt).all():
            raise FloatingPointError("QT returned invalid scores.")
        for r, j in enumerate(np.argsort(-qt, kind="stable"), 1):
            hits[j].update(qt=float(qt[j]), rank_qt=r)
    return hits


class Engine:
    def __init__(self):
        self.lock = Lock()
        self.device = "cpu" if PREVIEW else os.getenv("RETRIEVER_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            torch.set_num_threads(min(5, torch.get_num_threads()))
        self.label = "ColSmol-256M · CPU preview" if PREVIEW else "ColQwen2.5-v0.2"
        self.enc = load_encoder(self.device)
        self.cache_suffix = ".npy" if PREVIEW else f".colqwen2.5-v0.2.{self.enc.dtype}.npy"
        checkpoint = os.getenv("QT_CHECKPOINT")
        self.net = load_qt(checkpoint, self.device) if checkpoint else None
        self.pages = []
        self.embs = {}
        for name in ("sample", "uploads"):
            manifest = DATA / (name + ".json")
            if manifest.exists():
                self.add(json.loads(manifest.read_text()))

    def add(self, pages):
        with self.lock:
            new = {}
            for row in pages:
                pid = row["id"]
                # Only the original ColSmol preview used unversioned vector files.
                path = DATA / (pid + self.cache_suffix)
                if not path.exists():
                    with Image.open(DATA / (pid + ".jpg")) as img:
                        embeddings, _ = self.enc.encode_images([img.convert("RGB")], 1)
                    np.save(path, embeddings[0].numpy())
                new[pid] = torch.from_numpy(np.load(path))
            updated = self.pages + pages
            if pages and not pages[0].get("source"):
                temp = DATA / "uploads.tmp"
                temp.write_text(json.dumps([p for p in updated if not p.get("source")]))
                temp.replace(DATA / "uploads.json")
            self.embs.update(new)
            self.pages = updated

    def search(self, question, mode, k, scope):
        with self.lock:
            pages = [p for p in self.pages if scope=="all" or
                     (scope=="sample" and p.get("source")) or (scope=="uploads" and not p.get("source"))
                     or scope == p.get("doc")]
            if not pages:
                raise ValueError("This library is empty. Upload a document first.")
            if mode == "qt" and self.net is None:
                raise ValueError("ColQwen2.5 QT checkpoint not loaded.")
            qe, types = qu.encode_queries_typed(self.enc, [question])
            if len(qe[0]) > qu.CFG["model"]["max_len"]:
                raise ValueError("Your question exceeds 256 tokens. Try a shorter question.")
            qf = qu.Flat.from_list(qe, [types[0].numpy()])
            pf = qu.Flat.from_list([self.embs[row["id"]] for row in pages])
            hits = rank(qf, pf, self.net if mode=="qt" else None, self.device)
            if mode=="qt":
                hits.sort(key=lambda h: h["rank_qt"])
            return [dict(**pages[h.pop("index")], **h) for h in hits[:k]]
