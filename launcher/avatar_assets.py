"""The avatar's character and animations, from Aikeya (github.com/aikeyaorg/aikeya), pinned to one commit.

They are downloaded on first use and kept out of git: the model's licence lets anyone use it but not
redistribute it. The phone app's build downloads the same files.
"""
from __future__ import annotations

import ssl
import threading
import urllib.request
from pathlib import Path

COMMIT = "640fd29b411ed3ace5725c124eb3dbd5a467d2b2"
FILES = ["models/utsuwa.vrm", "animations/talking.vrma"] + [
    f"animations/{name}.vrma" for name in ("idle", "idle_2", "idle_3", "idle_4", "idle_5")
]
DIR = Path(__file__).parent / "static" / "avatar" / "aikeya"

_lock = threading.Lock()


def _tls() -> ssl.SSLContext:
    # Some Python installs have no CA certificates of their own; certifi's bundle (a requests dependency) does.
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def ready() -> bool:
    return all((DIR / path).is_file() for path in FILES)


def fetch(log=print) -> bool:
    """Download whatever is missing. Safe to call more than once; returns True when everything is there."""
    with _lock:
        for path in FILES:
            target = DIR / path
            if target.is_file():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            url = f"https://raw.githubusercontent.com/aikeyaorg/aikeya/{COMMIT}/static/{path}"
            try:
                with urllib.request.urlopen(url, timeout=60, context=_tls()) as response, open(part, "wb") as out:
                    while chunk := response.read(1 << 16):
                        out.write(chunk)
                part.replace(target)
            except OSError as exc:
                part.unlink(missing_ok=True)
                log(f"[launcher] Avatar: couldn't download {path}: {exc}")
                return False
        return True
