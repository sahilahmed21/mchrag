"""Text to vectors with a local int8 bge-small (ONNX). Writes nothing but the model download."""
import hashlib
import os
import urllib.request
from pathlib import Path

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "research" / "data" / "models" / "bge"
BASE = "https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/ea104dacec62c0de699686887e3f920caeb4f3e3/"
FILES = {  # local name: (remote path, sha256)
    "int8.onnx": ("onnx/model_quantized.onnx", "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4"),
    "tokenizer.json": ("tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
}
MAX_TOKENS = 256


def model_dir(path=None):
    return Path(path or os.environ.get("RADAR_MODEL_DIR") or DEFAULT_DIR)


def _sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(directory):
    """Fetch whichever model files are absent, from a pinned revision, and verify them."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, (remote, digest) in FILES.items():
        target = directory / name
        if target.exists():
            continue
        part = directory / (name + ".part")
        urllib.request.urlretrieve(BASE + remote, part)
        if _sha(part) != digest:
            part.unlink()
            raise ValueError(f"checksum mismatch for {name}")
        part.rename(target)


class Embedder:
    """embedder(texts) -> unit vectors. .id names the model and every setting that changes a vector."""

    def __init__(self, directory=None, max_tokens=MAX_TOKENS, threads=0):
        self.max_tokens, self.threads = max_tokens, threads
        self.dir = model_dir(directory)
        missing = [n for n in FILES if not (self.dir / n).exists()]
        if missing:
            raise FileNotFoundError(f"model files {missing} not in {self.dir}; run: "
                                    f"python -m radar --model-dir {self.dir} model")
        self.id = (f"bge-small-en-v1.5:{_sha(self.dir / 'int8.onnx')[:16]}:"
                   f"{_sha(self.dir / 'tokenizer.json')[:16]}:cls:{max_tokens}")
        self._session = None

    def _load(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer, Truncation
        tokenizer = Tokenizer.from_file(str(self.dir / "tokenizer.json"))
        tokenizer.truncation = Truncation(self.max_tokens)
        self._tokenizer = tokenizer.compile()
        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads  # 0: onnxruntime's default
        self._session = ort.InferenceSession(str(self.dir / "int8.onnx"), options, providers=["CPUExecutionProvider"])
        self._inputs = {i.name for i in self._session.get_inputs()}

    def __call__(self, texts):
        if self._session is None:
            self._load()
        out = []
        # One text per run: int8 activation scales cover the whole batch, so in a batch a vector would
        # depend on its neighbours and a resumed sync would not reproduce a clean one.
        for text in texts:
            ids = np.array([self._tokenizer.encode(text).ids], np.int64)
            feed = {"input_ids": ids, "attention_mask": np.ones_like(ids), "token_type_ids": np.zeros_like(ids)}
            v = self._session.run(None, {k: a for k, a in feed.items() if k in self._inputs})[0][0, 0]
            out.append(v / np.linalg.norm(v))
        return np.array(out, np.float32)
