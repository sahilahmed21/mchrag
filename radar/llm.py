"""The local language model: ask it over loopback, or fetch it and run llama.cpp. Questions stay on this computer."""
import http.client
import json
import os
import platform
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

from .embed import _sha

DEFAULT_URL = "http://127.0.0.1:8766"
DATA = Path(__file__).resolve().parent.parent / "research" / "data" / "models"

MODELS = {  # name: (file, url, sha256, size)
    # for Ask: on six questions over real papers it misread one of the papers it cited; Qwen3-4B misread three in one
    # answer and cited none in another
    "qwen3.5-4b": ("Qwen3.5-4B-Q4_K_M.gguf", "https://huggingface.co/ggml-org/Qwen3.5-4B-GGUF/resolve/"
                   "8d43d974efc48399cb58957ad49c8b26bf5a109c/Qwen3.5-4B-Q4_K_M.gguf",
                   "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14", "3.0 GB"),
    # for bench/answers.py: the small sibling of the paper's reader, Qwen3-32B
    "qwen3-4b": ("Qwen3-4B-Q4_K_M.gguf", "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/"
                 "bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf",
                 "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5", "2.5 GB"),
}
MODEL = "qwen3.5-4b"

BUILD = "b13710"
PROGRAM_DIR = DATA / "llama" / BUILD
PROGRAM_URL = (f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/"
               f"llama-{BUILD}-bin-ubuntu-vulkan-x64.tar.gz")
PROGRAM_SHA = "1dd42dd0b69bb98b264485ddcdd2b4c800de9323a975dc24252cf1055b9cc411"
PROGRAM_SIZE = "30 MB"


class Unavailable(Exception):
    """Nothing listens there, or the model is still loading."""


class Failed(Exception):
    """It answered with something unusable."""


class TimedOut(Exception):
    pass


def _request(method, path, body=None, timeout=180):
    """The JSON the model server sends back. http.client: no proxy settings and no redirects."""
    try:
        url = urlsplit(os.environ.get("RADAR_LLM_URL") or DEFAULT_URL)
        port = url.port         # ValueError unless a number up to 65535
        local = url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")
    except ValueError:
        local = False
    if not local:
        raise Unavailable("RADAR_LLM_URL must be http on 127.0.0.1, localhost or ::1")
    # the port is always passed: without one, http.client would read "::1" as host ":" and port 1
    conn = http.client.HTTPConnection(url.hostname, port or 80, timeout=timeout)
    try:
        conn.request(method, path, body and json.dumps(body).encode(), {"Content-Type": "application/json"})
        response = conn.getresponse()
        status, data = response.status, response.read()
    except ConnectionRefusedError:
        raise Unavailable("The local model is not running. Start it with: python -m radar llm") from None
    except TimeoutError:
        raise TimedOut(f"the model did not answer within {timeout} seconds") from None
    except (OSError, http.client.HTTPException) as e:
        raise Failed(f"the model server broke off: {e!r}") from None
    finally:
        conn.close()
    if status == 503:
        raise Unavailable("The local model is still loading. Try again in a moment.")
    if status != 200:
        raise Failed(f"the model server answered {status}")
    try:
        return json.loads(data)
    except ValueError:
        raise Failed("the model server did not answer with JSON") from None


def complete(messages, max_tokens, timeout=180):
    """One answer: {"text", "model", "cut", "prompt_tokens", "seconds"}; cut means max_tokens ended it."""
    start = time.monotonic()
    # cache_prompt off: a cached prefix can change the result
    data = _request("POST", "/v1/chat/completions", {"messages": messages, "max_tokens": max_tokens,
                    "temperature": 0, "seed": 0, "cache_prompt": False, "stream": False}, timeout)
    try:
        choice = data["choices"][0]
        out = {"text": choice["message"]["content"], "model": data["model"],
               "cut": choice["finish_reason"] == "length", "prompt_tokens": data["usage"]["prompt_tokens"],
               "seconds": time.monotonic() - start}
    except (KeyError, IndexError, TypeError):
        raise Failed("the model server's reply has no answer in it") from None
    if not isinstance(out["text"], str) or not out["text"].strip():
        raise Failed("the model gave an empty answer")
    return out


def ready():
    """The name of the loaded model, or None."""
    try:
        return _request("GET", "/v1/models", timeout=1.5)["data"][0]["id"]
    except Exception:       # whatever is wrong, the answer is "not ready"
        return None


def _download(url, sha, size, target):
    print(f"downloading {target.name} ({size})", flush=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.parent / (target.name + ".part")
    urllib.request.urlretrieve(url, part)
    if _sha(part) != sha:
        part.unlink()
        raise ValueError(f"checksum mismatch for {target.name}")
    part.rename(target)


def _program():
    """The llama-server to run, fetching the pinned build on Linux x86-64 if it is not there."""
    if given := os.environ.get("RADAR_LLAMA_SERVER"):
        return given
    if sys.platform != "linux" or platform.machine() != "x86_64":
        if found := shutil.which("llama-server"):
            return found
        raise RuntimeError("no llama-server on PATH; install llama.cpp")
    folder = PROGRAM_DIR / f"llama-{BUILD}"
    if not (folder / "llama-server").exists():
        archive = PROGRAM_DIR / "llama.tar.gz"
        _download(PROGRAM_URL, PROGRAM_SHA, PROGRAM_SIZE, archive)
        # unpack aside and rename, so that an interrupted unpack is not taken for a whole one
        aside = PROGRAM_DIR / "unpack.part"
        shutil.rmtree(aside, ignore_errors=True)
        with tarfile.open(archive) as tar:
            tar.extractall(aside, filter="data")
        shutil.rmtree(folder, ignore_errors=True)
        (aside / folder.name).rename(folder)
        aside.rmdir()
        archive.unlink()
    return str(folder / "llama-server")


def run(port, name=MODEL, directory=None):
    """Become llama-server on this port (so Ctrl-C stops it), after fetching what is absent."""
    program = _program()
    file, url, sha, size = MODELS[name]
    model = Path(directory or os.environ.get("RADAR_LLM_DIR") or DATA / "llm") / file
    if not model.exists():      # checked after the download only: hashing 3 GB at every start takes seconds
        _download(url, sha, size, model)
    # -ub 128: the Intel graphics driver resets a context whose work runs too long at a stretch, after which every
    # answer fails (seen once); smaller pieces read just as fast here (88 against 86 tokens per second)
    # the last four: no chat page, no endpoint showing recent prompts, no answers readable by other web pages,
    # no downloads by the server
    os.execv(program, [program, "-m", str(model), "--alias", name, "--host", "127.0.0.1", "--port", str(port),
                       "-c", "8192", "-ub", "128", "-np", "1", "--reasoning", "off", "--no-ui", "--no-slots",
                       "--cors-origins", "localhost", "--offline"])
