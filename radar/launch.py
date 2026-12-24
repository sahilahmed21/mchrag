"""`app`: open the page in its own window, starting the server if needed. `install`: a desktop launcher."""
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from . import embed
from .jobs import ROOT

BROWSERS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
STARTUP = 180       # seconds: loading the model and the map on a busy machine


def ping(port):
    """The database a radar on this port serves; None if nothing listens. ValueError for anything else."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/api/ping")
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status == 200 and data.get("app") == "radar":
            return data["db"]
    except ConnectionRefusedError:
        return None
    except (OSError, ValueError, AttributeError, KeyError, http.client.HTTPException):
        pass
    finally:
        conn.close()
    raise ValueError(f"port {port} is in use by another program; use --port")


def start_server(db_path, port, model_dir=None):
    """Make sure a radar server for db_path listens on port. The server keeps running afterwards."""
    db = str(Path(db_path).resolve())
    serving, child, log = ping(port), None, f"{db}.serve.log"
    if serving is None:
        model = ["--model-dir", str(Path(model_dir).resolve())] if model_dir else []
        with open(log, "ab") as out:
            child = subprocess.Popen([sys.executable, "-m", "radar", "--db", db, *model, "serve", "--port", str(port)],
                                     cwd=ROOT, stdin=subprocess.DEVNULL, stdout=out, stderr=out,
                                     start_new_session=True)
    end = time.monotonic() + STARTUP
    while serving is None:
        stopped = child.poll() is not None
        serving = ping(port)        # also finds a server another launch started first
        if serving is None:
            if stopped or time.monotonic() > end:
                raise RuntimeError(f"the server did not start; see {log}")
            time.sleep(0.3)
    if serving != db:
        raise ValueError(f"port {port} already serves {serving}; use --port")


def open_window(url):
    for name in BROWSERS:
        if browser := shutil.which(name):
            subprocess.Popen([browser, f"--app={url}"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, start_new_session=True)
            return
    webbrowser.open(url)


def app(db_path, port=8765, model_dir=None):
    start_server(db_path, port, model_dir)
    open_window(f"http://127.0.0.1:{port}/")


def _quote(arg):
    """One Exec argument, by the desktop entry rules."""
    for char in ('\\', '"', '`', '$'):
        arg = arg.replace(char, "\\" + char)
    return '"' + arg.replace("\\", "\\\\").replace("%", "%%") + '"'     # backslashes are unescaped twice


def install(db_path, port=8765, model_dir=None):
    """Write the launcher and return its path."""
    data = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    command = [sys.executable, "-m", "radar", "--db", str(Path(db_path).resolve()),
               "--model-dir", str(embed.model_dir(model_dir).resolve()), "app", "--port", str(port)]
    if any("\n" in part for part in command + [str(ROOT)]):
        raise ValueError("a path contains a line break")
    target = data / "applications" / "research-radar.desktop"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("[Desktop Entry]\nType=Application\nName=Research radar\n"
                      "Comment=What is worth reading on arXiv\n"
                      f"Exec={' '.join(map(_quote, command))}\nPath={ROOT}\nIcon={ROOT / 'assets' / 'icon.svg'}\n"
                      "Terminal=false\nCategories=Science;\n")
    return target
